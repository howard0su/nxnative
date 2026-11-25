using Ryujinx.Graphics.Shader.IntermediateRepresentation;
using Ryujinx.Graphics.Shader.StructuredIr;
using Ryujinx.Graphics.Shader.Translation;
using System.Collections.Generic;

namespace Ryujinx.Graphics.Shader.CodeGen.Metal
{
    static class VertexInputTypes
    {
        public static uint InferIntegerInputs(IReadOnlyList<Function> functions, uint candidates)
        {
            if (candidates == 0) return 0;
            uint integer = 0, other = 0;
            foreach (Function function in functions)
            {
                foreach (BasicBlock block in function.Blocks)
                {
                    foreach (INode node in block.Operations)
                    {
                        if (node is not Operation { Inst: Instruction.Load, StorageKind: StorageKind.Input, SourcesCount: 3 } load ||
                            load.GetSource(0) is not { Type: OperandType.Constant, Value: (int)IoVariable.UserDefined } ||
                            load.GetSource(1) is not { Type: OperandType.Constant } location || (uint)location.Value >= 32)
                        {
                            continue;
                        }

                        uint bit = 1u << location.Value;
                        if ((candidates & ~other & bit) == 0) continue;

                        var (hasInteger, hasOther) = Uses(load.Dest);
                        if (hasInteger) integer |= bit;
                        if (hasOther) other |= bit;
                    }
                }
            }
            return integer & ~other;
        }

        private static (bool Integer, bool Other) Uses(Operand source)
        {
            // Register copies and phi nodes preserve bits. A location can use an
            // integer fetch only when none of its components needs a float fetch.
            HashSet<Operand> visited = [];
            Queue<Operand> pending = new();
            pending.Enqueue(source);
            bool integer = false;
            while (pending.TryDequeue(out Operand value))
            {
                if (!visited.Add(value)) continue;
                foreach (INode use in value.UseOps)
                {
                    if (use is PhiNode phi)
                    {
                        pending.Enqueue(phi.Dest);
                    }
                    else if (use is Operation { Inst: Instruction.Copy, Dest.Type: OperandType.LocalVariable } copy)
                    {
                        pending.Enqueue(copy.Dest);
                    }
                    else if (use is Operation op && op is not TextureOperation &&
                        op.Inst is not (Instruction.Copy or Instruction.Call or Instruction.Load or Instruction.Store))
                    {
                        for (int i = 0; i < op.SourcesCount; i++)
                        {
                            if (op.GetSource(i) != value) continue;
                            if (InstructionInfo.GetSrcVarType(op.Inst, i) is not (AggregateType.S32 or AggregateType.U32))
                            {
                                return (integer, true);
                            }
                            integer = true;
                        }
                    }
                    else
                    {
                        return (integer, true);
                    }
                }
            }
            return (integer, false);
        }
    }
}
