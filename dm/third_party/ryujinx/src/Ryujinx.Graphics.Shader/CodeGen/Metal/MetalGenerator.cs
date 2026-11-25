using Ryujinx.Graphics.Shader.IntermediateRepresentation;
using Ryujinx.Graphics.Shader.StructuredIr;
using Ryujinx.Graphics.Shader.Translation;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;

namespace Ryujinx.Graphics.Shader.CodeGen.Metal
{
    sealed class MetalGenerator
    {
        private readonly CodeGenParameters _parameters;
        private readonly Dictionary<AstOperand, string> _locals = new();
        private readonly Dictionary<int, BufferDefinition> _buffers = new();
        private readonly StringBuilder _body = new();
        private bool _threadId;
        private bool _groupId;
        private bool _boundedRead;

        private MetalGenerator(CodeGenParameters parameters)
        {
            _parameters = parameters;
        }

        public static string Generate(StructuredProgramInfo info, CodeGenParameters parameters)
        {
            if (parameters.Definitions.Stage != ShaderStage.Compute || info.Functions.Count != 1)
            {
                throw Unsupported("stage or multiple functions");
            }

            return new MetalGenerator(parameters).Generate(info.Functions[0]);
        }

        private string Generate(StructuredFunction main)
        {
            foreach (AstOperand local in main.Locals)
            {
                string name = $"v{_locals.Count}";
                _locals.Add(local, name);
                Line(1, $"{TypeName(local.VarType)} {name};");
            }
            Block(main.MainBlock, 1);

            StringBuilder output = new("#include <metal_stdlib>\nusing namespace metal;\n");
            if (_boundedRead)
            {
                output.AppendLine("inline uint dm_storage_read(device const uint* words, int index, uint before, uint total)");
                output.AppendLine("{");
                output.AppendLine("    bool valid = as_type<uint>(index) + before < total;");
                output.AppendLine("    uint word = words[select(0, index, valid)];");
                output.AppendLine("    return select(0u, word, valid);");
                output.AppendLine("}");
            }

            List<string> args = new();
            if (_buffers.Count != 0)
            {
                output.AppendLine("struct spvDescriptorSetBuffer0\n{");
                int id = 0;
                foreach (BufferDefinition buffer in _buffers.Values.OrderBy(b => !_parameters.Properties.ConstantBuffers.ContainsKey(b.Binding)).ThenBy(b => b.Binding))
                {
                    string pointer = _parameters.Properties.ConstantBuffers.ContainsKey(buffer.Binding) ? "constant uint4*" : "device uint*";
                    output.AppendLine($"    {pointer} {buffer.Name} [[id({id++})]];");
                }
                output.AppendLine("};");
                args.Add("constant spvDescriptorSetBuffer0& resources [[buffer(0)]]");
            }
            if (_threadId) args.Add("uint3 tid [[thread_position_in_threadgroup]]");
            if (_groupId) args.Add("uint3 gid [[threadgroup_position_in_grid]]");

            ShaderDefinitions def = _parameters.Definitions;
            int threads = checked(def.ComputeLocalSizeX * def.ComputeLocalSizeY * def.ComputeLocalSizeZ);
            output.AppendLine($"[[max_total_threads_per_threadgroup({threads})]]");
            output.AppendLine($"kernel void main0({string.Join(", ", args)})");
            output.AppendLine("{");
            return output.Append(_body).AppendLine("}").ToString();
        }

        private void Block(AstBlock block, int depth)
        {
            foreach (IAstNode node in block)
            {
                switch (node)
                {
                    case AstAssignment assignment:
                        var dest = (AstOperand)assignment.Destination;
                        Line(depth, $"{_locals[dest]} = {As(assignment.Source, dest.VarType)};");
                        break;
                    case AstBlock nested:
                        Line(depth, nested.Type switch
                        {
                            AstBlockType.If => $"if ({As(nested.Condition, AggregateType.Bool)})",
                            AstBlockType.ElseIf => $"else if ({As(nested.Condition, AggregateType.Bool)})",
                            AstBlockType.Else => "else",
                            AstBlockType.DoWhile => "do",
                            AstBlockType.While => $"while ({As(nested.Condition, AggregateType.Bool)})",
                            _ => throw Unsupported(nested.Type),
                        });
                        Line(depth, "{");
                        Block(nested, depth + 1);
                        Line(depth, nested.Type == AstBlockType.DoWhile ? $"}} while ({As(nested.Condition, AggregateType.Bool)});" : "}");
                        break;
                    case AstOperation operation:
                        Statement(operation, depth);
                        break;
                    case AstComment:
                        break;
                    default:
                        throw Unsupported(node.GetType().Name);
                }
            }
        }

        private void Statement(AstOperation op, int depth)
        {
            switch (op.Inst)
            {
                case Instruction.Return when op.SourcesCount == 0:
                    Line(depth, "return;");
                    break;
                case Instruction.LoopBreak:
                    Line(depth, "break;");
                    break;
                case Instruction.LoopContinue:
                    Line(depth, "continue;");
                    break;
                case Instruction.Store when op.StorageKind == StorageKind.StorageBuffer:
                    (string buffer, string index, int binding) = Storage(op, 4);
                    string value = As(op.GetSource(3), AggregateType.U32);
                    if (StorageBounds(binding) is { } bounds)
                    {
                        Line(depth, $"if (as_type<uint>({index}) + {bounds.Before} < {bounds.Total})");
                        Line(depth, "{");
                        Line(depth + 1, $"{buffer}[{index}] = {value};");
                        Line(depth, "}");
                    }
                    else
                    {
                        Line(depth, $"{buffer}[{index}] = {value};");
                    }
                    break;
                default:
                    throw Unsupported($"{op.Inst} ({op.StorageKind})");
            }
        }

        private (string, AggregateType) Expression(IAstNode node)
        {
            if (node is AstOperand operand)
            {
                return operand.Type switch
                {
                    OperandType.LocalVariable => (_locals[operand], operand.VarType),
                    OperandType.Constant => ($"as_type<int>(0x{unchecked((uint)operand.Value):x8}u)", AggregateType.S32),
                    OperandType.Undefined => ("0", AggregateType.S32),
                    _ => throw Unsupported(operand.Type),
                };
            }

            AstOperation op = (AstOperation)node;
            Instruction inst = op.Inst & Instruction.Mask;
            if (op.ForcePrecise || (op.Inst & (Instruction.FP32 | Instruction.FP64)) != 0)
            {
                throw Unsupported($"precision of {op.Inst}");
            }
            if (inst == Instruction.Copy) return Expression(op.GetSource(0));
            if (inst == Instruction.Load) return Load(op);

            string Arg(int i) => As(op.GetSource(i), InstructionInfo.GetSrcVarType(op.Inst, i));
            string Binary(string symbol) => $"({Arg(0)} {symbol} {Arg(1)})";
            string Wrap(string symbol) => $"as_type<int>({As(op.GetSource(0), AggregateType.U32)} {symbol} {As(op.GetSource(1), AggregateType.U32)})";
            string expr = inst switch
            {
                Instruction.Add => Wrap("+"),
                Instruction.Subtract => Wrap("-"),
                Instruction.Multiply => Wrap("*"),
                Instruction.Negate => $"as_type<int>(0u - {As(op.GetSource(0), AggregateType.U32)})",
                Instruction.BitwiseAnd => Binary("&"),
                Instruction.BitwiseOr => Binary("|"),
                Instruction.BitwiseExclusiveOr => Binary("^"),
                Instruction.BitwiseNot => $"(~{Arg(0)})",
                Instruction.ShiftLeft => Wrap("<<"),
                Instruction.ShiftRightS32 or Instruction.ShiftRightU32 => Binary(">>"),
                Instruction.CompareEqual => Binary("=="),
                Instruction.CompareNotEqual => Binary("!="),
                Instruction.CompareLess or Instruction.CompareLessU32 => Binary("<"),
                Instruction.CompareLessOrEqual or Instruction.CompareLessOrEqualU32 => Binary("<="),
                Instruction.CompareGreater or Instruction.CompareGreaterU32 => Binary(">"),
                Instruction.CompareGreaterOrEqual or Instruction.CompareGreaterOrEqualU32 => Binary(">="),
                Instruction.LogicalAnd => Binary("&&"),
                Instruction.LogicalOr => Binary("||"),
                Instruction.LogicalExclusiveOr => Binary("!="),
                Instruction.LogicalNot => $"(!{Arg(0)})",
                Instruction.ConditionalSelect => $"({Arg(0)} ? {Arg(1)} : {Arg(2)})",
                _ => throw Unsupported(op.Inst),
            };
            return (expr, InstructionInfo.GetDestVarType(op.Inst));
        }

        private (string, AggregateType) Load(AstOperation op)
        {
            if (op.StorageKind == StorageKind.Input && op.SourcesCount == 2)
            {
                string index = As(op.GetSource(1), AggregateType.S32);
                switch ((IoVariable)Constant(op.GetSource(0)))
                {
                    case IoVariable.ThreadId:
                        _threadId = true;
                        return ($"tid[{index}]", AggregateType.U32);
                    case IoVariable.CtaId:
                        _groupId = true;
                        return ($"gid[{index}]", AggregateType.U32);
                }
            }
            if (op.StorageKind == StorageKind.StorageBuffer)
            {
                (string buffer, string index, int binding) = Storage(op, 3);
                if (StorageBounds(binding) is { } bounds)
                {
                    _boundedRead = true;
                    return ($"dm_storage_read({buffer}, {index}, {bounds.Before}, {bounds.Total})", AggregateType.U32);
                }
                return ($"{buffer}[{index}]", AggregateType.U32);
            }
            if (op.StorageKind == StorageKind.ConstantBuffer && op.SourcesCount == 4 && Constant(op.GetSource(1)) == 0)
            {
                int binding = Constant(op.GetSource(0));
                int row = Constant(op.GetSource(2));
                int component = Constant(op.GetSource(3));
                return (UniformWord(binding, row, component), AggregateType.U32);
            }
            throw Unsupported($"{op.Inst} ({op.StorageKind})");
        }

        private (string, string, int) Storage(AstOperation op, int count)
        {
            if (op.SourcesCount != count || Constant(op.GetSource(1)) != 0)
            {
                throw Unsupported("storage buffer access shape");
            }
            int binding = Constant(op.GetSource(0));
            BufferDefinition buffer = _parameters.Properties.StorageBuffers[binding];
            if (buffer.Type.Fields.Length != 1 || buffer.Type.Fields[0].Type != (AggregateType.Array | AggregateType.U32))
            {
                throw Unsupported("storage buffer layout");
            }
            return (UseBuffer(buffer), As(op.GetSource(2), AggregateType.S32), binding);
        }

        private (string Before, string Total)? StorageBounds(int binding)
        {
            var props = _parameters.Properties;
            if (!props.BoundedStorageBuffers.TryGetValue(binding, out int slot)) return null;
            return (UniformWord(props.StorageLengthsBinding, slot / 2, slot % 2 * 2),
                UniformWord(props.StorageLengthsBinding, slot / 2, slot % 2 * 2 + 1));
        }

        private string UniformWord(int binding, int row, int component)
        {
            BufferDefinition buffer = _parameters.Properties.ConstantBuffers[binding];
            if (buffer.Type.Fields.Length != 1 ||
                (buffer.Type.Fields[0].Type & ~AggregateType.ElementTypeMask) != (AggregateType.Array | AggregateType.Vector4) ||
                (buffer.Type.Fields[0].Type & AggregateType.ElementTypeMask) is not (AggregateType.FP32 or AggregateType.U32) ||
                row < 0 || row >= buffer.Type.Fields[0].ArrayLength || (uint)component >= 4)
            {
                throw Unsupported("uniform buffer layout or offset");
            }
            return $"{UseBuffer(buffer)}[{row}].{"xyzw"[component]}";
        }

        private string UseBuffer(BufferDefinition buffer)
        {
            if (buffer.Set != 0) throw Unsupported($"descriptor set {buffer.Set}");
            _buffers[buffer.Binding] = buffer;
            return $"resources.{buffer.Name}";
        }

        private string As(IAstNode node, AggregateType target)
        {
            (string expr, AggregateType type) = Expression(node);
            if (target == type) return expr;
            if (target == AggregateType.Bool) return $"(as_type<uint>({expr}) != 0u)";
            if (type == AggregateType.Bool) expr = $"({expr} ? -1 : 0)";
            return $"as_type<{TypeName(target)}>({expr})";
        }

        private static int Constant(IAstNode node) => node is AstOperand { Type: OperandType.Constant } c ? c.Value : throw Unsupported("dynamic resource or uniform index");

        private static string TypeName(AggregateType type) => type switch
        {
            AggregateType.Bool => "bool",
            AggregateType.S32 => "int",
            AggregateType.U32 => "uint",
            AggregateType.FP32 => "float",
            _ => throw Unsupported(type),
        };

        private void Line(int depth, string line) => _body.Append(' ', depth * 4).AppendLine(line);

        private static NotSupportedException Unsupported(object feature) => new($"Direct Metal does not support {feature}.");
    }
}
