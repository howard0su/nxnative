using Ryujinx.Graphics.Shader.IntermediateRepresentation;
using Ryujinx.Graphics.Shader.Translation;
using System.Linq;

namespace Ryujinx.Graphics.Shader.StructuredIr
{
    static class AstHelper
    {
        public static bool IsIntegerToFloat(IAstNode node)
        {
            if (node is AstOperand { Type: OperandType.LocalVariable, AddressTaken: false } local &&
                local.Defs.Count == 1 && local.Defs.First() is AstAssignment assignment)
            {
                node = assignment.Source;
            }

            return node is AstOperation { Inst: Instruction.ConvertS32ToFP32 or Instruction.ConvertU32ToFP32 };
        }

        public static bool UniformElementInRow(IAstNode elem)
        {
            if (elem is AstOperand { Type: OperandType.Constant } constant)
            {
                return (uint)constant.Value < 4;
            }

            if (elem is AstOperand { Type: OperandType.LocalVariable, AddressTaken: false } local &&
                local.Defs.Count == 1 && local.Defs.First() is AstAssignment assignment)
            {
                elem = assignment.Source;
            }

            return elem is AstOperation { Inst: Instruction.BitwiseAnd, SourcesCount: 2 } mask &&
                (mask.GetSource(0) is AstOperand { Type: OperandType.Constant, Value: >= 0 and <= 3 } ||
                 mask.GetSource(1) is AstOperand { Type: OperandType.Constant, Value: >= 0 and <= 3 });
        }

        public static void AddUse(IAstNode node, IAstNode parent)
        {
            if (node is AstOperand operand && operand.Type == OperandType.LocalVariable)
            {
                operand.Uses.Add(parent);
            }
        }

        public static void AddDef(IAstNode node, IAstNode parent)
        {
            if (node is AstOperand operand && operand.Type == OperandType.LocalVariable)
            {
                operand.Defs.Add(parent);
            }
        }

        public static void RemoveUse(IAstNode node, IAstNode parent)
        {
            if (node is AstOperand operand && operand.Type == OperandType.LocalVariable)
            {
                operand.Uses.Remove(parent);
            }
        }

        public static void RemoveDef(IAstNode node, IAstNode parent)
        {
            if (node is AstOperand operand && operand.Type == OperandType.LocalVariable)
            {
                operand.Defs.Remove(parent);
            }
        }

        public static AstAssignment Assign(IAstNode destination, IAstNode source)
        {
            return new AstAssignment(destination, source);
        }

        public static AstOperand Const(int value)
        {
            return new AstOperand(OperandType.Constant, value);
        }

        public static AstOperand Local(AggregateType type)
        {
            AstOperand local = new(OperandType.LocalVariable)
            {
                VarType = type,
            };

            return local;
        }

        public static IAstNode InverseCond(IAstNode cond)
        {
            return new AstOperation(Instruction.LogicalNot, cond);
        }

        public static IAstNode Next(IAstNode node)
        {
            return node.LLNode.Next?.Value;
        }

        public static IAstNode Previous(IAstNode node)
        {
            return node.LLNode.Previous?.Value;
        }
    }
}
