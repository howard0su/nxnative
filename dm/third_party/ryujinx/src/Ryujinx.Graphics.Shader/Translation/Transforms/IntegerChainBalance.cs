using Ryujinx.Graphics.Shader.IntermediateRepresentation;
using System.Collections.Generic;

namespace Ryujinx.Graphics.Shader.Translation.Transforms
{
    // nxnative: Apple's Metal front end refuses a source that nests past 256 brackets ("bracket nesting level exceeded maximum of
    // 256"). A reduction the game unrolled is a long chain of one operation, and both backends turn it into a deep nest: the Metal
    // path propagates every single-use temporary into its use (AstOptimizer with inlineLocalMetalExpressions), and spirv-cross
    // folds the temporaries the same way. Ocarina of Time's compute shader 2931f56608980ca4 has 256 max calls over 257 values, and
    // needs -fbracket-depth=262 (docs/reference/shaders.md, "Bracket nesting past the front end's 256").
    // Rebuild such a chain as a balanced tree: integer min/max and the bitwise operations are associative and commutative, so the
    // value does not depend on how the operands are grouped, and n operands then nest about log2(n) deep instead of n. Doing it on
    // the IR, before either backend sees the chain, also gives SPIR-V the shorter dependency chain. Chains shorter than
    // MinimumChainLength are left exactly as they are, so the source of nearly every shader does not change.
    // Floating point Add, Multiply, Maximum and Minimum are never touched, being neither associative nor commutative once rounding
    // and NaN get a vote, and the instruction alone cannot tell them from their integer twins - those carry the FP32 or FP64 flag.
    // Integer Add and Multiply are associative but are left alone too, being the most common operations in a shader and this pass's
    // blast radius.
    // Every operation of the chain is reused with its own destination, and all of them move to just before the chain's root, the
    // only one whose value leaves the chain. That is safe because every operation of the chain reaches the root through single
    // uses, so it dominates the root and so do the other values it reads: the new position is never earlier than a value read.
    class IntegerChainBalance : ITransformPass
    {
        // A chain this long nests this many brackets deep once propagated. Shorter chains are left alone, so the pass changes
        // almost no shader: the front end's limit is 256, and this is the only reason to touch the source at all.
        const int MinimumChainLength = 32;

        public static bool IsEnabled(IGpuAccessor gpuAccessor, ShaderStage stage, TargetLanguage targetLanguage, FeatureFlags usedFeatures)
        {
            return true;
        }

        public static LinkedListNode<INode> RunPass(TransformContext context, LinkedListNode<INode> node)
        {
            Operation root = (Operation)node.Value;

            if (!IsChainOperation(root) || root.DestsCount != 1 || ConsumedByChain(root))
            {
                return node;
            }

            List<Operation> chain = [];
            List<Operand> operands = [];

            // A balanced tree over n values holds n - 1 operations, which is what the chain must have.
            if (!TryCollect(root, chain, operands) || chain.Count < MinimumChainLength || chain.Count != operands.Count - 1)
            {
                return node;
            }

            if (!Detach(context, chain))
            {
                return node;
            }

            // The tree is filled in post-order, deepest first, and each operation is put in front of the root as it is filled in,
            // so a parent always follows its children.
            List<Operation> pool = new(chain);

            pool.Reverse();
            pool.RemoveAt(pool.Count - 1);   // the root, which stays where it is

            int next = 0;

            for (int index = 0; index < 2; index++)
            {
                int from = index * operands.Count / 2;
                int to = (index + 1) * operands.Count / 2;

                root.SetSource(index, Build(pool, ref next, operands, from, to, node));
            }

            return node;
        }

        static bool TryCollect(Operation operation, List<Operation> chain, List<Operand> operands)
        {
            if (chain.Contains(operation) || !IsChainOperation(operation) || operation.DestsCount != 1)
            {
                return false;
            }

            chain.Add(operation);

            for (int index = 0; index < 2; index++)
            {
                Operand source = operation.GetSource(index);
                Operation child = source.Type == OperandType.LocalVariable && source.AsgOp is Operation asg ? asg : null;

                // Only a value the chain alone consumes can be regrouped: its use list holds this operation and nothing else.
                if (child != null && child != operation && source.UseOps.Count == 1 && IsSameOperation(child, operation))
                {
                    if (!TryCollect(child, chain, operands))
                    {
                        return false;
                    }
                }
                else
                {
                    operands.Add(source);
                }
            }

            return true;
        }

        static Operand Build(List<Operation> pool, ref int next, List<Operand> operands, int from, int to, LinkedListNode<INode> root)
        {
            if (to - from == 1)
            {
                return operands[from];
            }

            int middle = (from + to) / 2;
            Operand left = Build(pool, ref next, operands, from, middle, root);
            Operand right = Build(pool, ref next, operands, middle, to, root);
            Operation operation = pool[next++];

            root.List.AddBefore(root, operation);

            operation.SetSource(0, left);
            operation.SetSource(1, right);

            return operation.Dest;
        }

        static bool Detach(TransformContext context, List<Operation> chain)
        {
            HashSet<Operation> wanted = new(chain);
            List<LinkedListNode<INode>> nodes = [];

            for (int blkIndex = 0; blkIndex < context.Blocks.Length && wanted.Count != 0; blkIndex++)
            {
                for (LinkedListNode<INode> node = context.Blocks[blkIndex].Operations.First; node != null; node = node.Next)
                {
                    if (node.Value is Operation operation && wanted.Remove(operation))
                    {
                        nodes.Add(node);
                    }
                }
            }

            if (wanted.Count != 0)
            {
                return false;
            }

            foreach (LinkedListNode<INode> node in nodes)
            {
                if (node.Value != chain[0])
                {
                    node.List.Remove(node);
                }
            }

            return true;
        }

        static bool ConsumedByChain(Operation operation)
        {
            foreach (INode use in operation.Dest.UseOps)
            {
                if (use is Operation user && IsSameOperation(user, operation))
                {
                    return true;
                }
            }

            return false;
        }

        static bool IsSameOperation(Operation operation, Operation other)
        {
            return (operation.Inst & Instruction.Mask) == (other.Inst & Instruction.Mask) &&
                operation.Index == other.Index;
        }

        static bool IsChainOperation(Operation operation)
        {
            return operation.SourcesCount == 2 &&
                (operation.Inst & (Instruction.FP32 | Instruction.FP64)) == 0 &&
                (operation.Inst & Instruction.Mask) switch
                {
                    Instruction.Maximum or Instruction.MaximumU32 or Instruction.Minimum or Instruction.MinimumU32 or
                    Instruction.BitwiseAnd or Instruction.BitwiseOr or Instruction.BitwiseExclusiveOr => true,
                    _ => false,
                };
        }
    }
}
