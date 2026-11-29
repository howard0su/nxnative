using Ryujinx.Graphics.Shader.IntermediateRepresentation;
using Ryujinx.Graphics.Shader.Translation;
using System;
using System.Collections.Generic;

using static Ryujinx.Graphics.Shader.StructuredIr.AstHelper;

namespace Ryujinx.Graphics.Shader.StructuredIr
{
    // nxnative: Apple's Metal front end refuses a source that nests past 256 brackets, and spirv-cross
    // writes the same shape, so both routes hit it (docs/reference/shaders.md, "Bracket nesting past the
    // front end's 256"). One shape that reaches it is not an expression but a statement ladder: an unrolled
    // loop with an early exit becomes, after the structurizer, a chain of `if`s each holding the next one as
    // its last statement - `if (c0) { …; if (c1) { …; if (c2) { …`, and the source nests as deep as the
    // ladder is long. Ocarina of Time's compute shaders 1f78730053feb036 and e172bd7ec218ab8e are two such
    // ladders about 256 levels deep, 257 brackets on both routes.
    // Cut the ladder into a flat sequence of sibling ifs guarded by one bool: level i ends by storing its own
    // condition into the guard, and level i+1 runs on the guard alone. The guard is false before the first
    // level, so a level runs exactly when every condition above it held, as nested. Every condition is still
    // evaluated exactly once and only on the path that used it, and the statements of a level stay in the
    // same order, so nothing else about the shader changes.
    // Only a ladder whose levels are straight lines followed by their nested if qualifies: a level holding a
    // loop or another if is left alone, because then the condition moved here is not necessarily reached in
    // the order the level's own statements were, and a ladder whose nested if has an else, or anything else
    // after it, is left alone for the same reason. Ladders shorter than MinimumLadderDepth are left as they
    // are, so the source of nearly every shader does not change - this is a bracket-limit change, not a
    // preference; the chain of the same shape is what the front end's limit counts.
    static class IfLadderFlattening
    {
        public const int MinimumLadderDepth = 32;

        public static void Flatten(AstBlock block, Func<AggregateType, AstOperand> newTemp)
        {
            // Innermost ladders first: a ladder whose last level ends in another ladder is then already flat,
            // and the outer one is measured with what is left.
            foreach (IAstNode node in Nodes(block))
            {
                if (node is AstBlock child)
                {
                    Flatten(child, newTemp);
                }
            }

            IAstNode level = block.First;

            while (level != null)
            {
                IAstNode next = Next(level);

                if (level is AstBlock head && head.Type == AstBlockType.If)
                {
                    List<AstBlock> ladder = Ladder(head);

                    if (ladder.Count >= MinimumLadderDepth)
                    {
                        Cut(ladder, block, newTemp);
                    }
                }

                level = next;
            }
        }

        // The chain of ifs nested in the tail of each other, starting at head.
        private static List<AstBlock> Ladder(AstBlock head)
        {
            List<AstBlock> ladder = [head];

            while (Tail(ladder[^1]) is AstBlock nested)
            {
                ladder.Add(nested);
            }

            return ladder;
        }

        // The if a level ends with, or null when the level is not a straight line into one nested if: the
        // nested if must be its last node, nothing may follow it (that would be its else), and no other
        // block may sit among the level's statements.
        private static AstBlock Tail(AstBlock level)
        {
            if (level.Last is not AstBlock nested ||
                nested.Type != AstBlockType.If ||
                Next(nested) != null)
            {
                return null;
            }

            for (IAstNode node = level.First; node != nested; node = Next(node))
            {
                if (node is AstBlock)
                {
                    return null;
                }
            }

            return nested;
        }

        private static void Cut(List<AstBlock> ladder, AstBlock block, Func<AggregateType, AstOperand> newTemp)
        {
            AstOperand guard = newTemp(AggregateType.Bool);

                block.AddBefore(ladder[0], Assign(guard, Const(IrConsts.False)));

            for (int index = 0; index < ladder.Count - 1; index++)
            {
                AstBlock level = ladder[index];
                AstBlock nested = ladder[index + 1];

                IAstNode condition = nested.Condition;

                nested.Condition = null;

                // The level ends by handing its own condition to the guard, which the next level reads.
                level.AddBefore(nested, Assign(guard, condition));

                // The level owns the nested if until now: remove it from its own block, not from the one the
                // ladder is being flattened into.
                level.Remove(nested);
                block.AddAfter(level, nested);

                nested.Condition = guard;
            }
        }

        private static IAstNode[] Nodes(AstBlock block)
        {
            List<IAstNode> nodes = [];

            for (IAstNode node = block.First; node != null; node = Next(node))
            {
                nodes.Add(node);
            }

            return nodes.ToArray();
        }
    }
}
