// Synthetic deep integer reductions and deep if ladders through the Direct Metal backend: the fixture for the bracket-limit passes.
// Isolates the two shapes in docs/reference/shaders.md, "Bracket nesting past the front end's 256". With it,
// dm/gfx/tests/test_dmsh_bracket_passes.py measures what AstOptimizer's Metal propagation and IntegerChainBalance do to
// the source, to the Metal front end and to the GPU (docs/reports/direct-metal-boundary.md section 6).
// The two shapes are the ones the passes were written for, from that entry: Ocarina of Time's compute shader 2931f56608980ca4, a chain of
// 256 integer max over 257 values that needs 262 brackets, and 1f78730053feb036 / e172bd7ec218ab8e, ladders about 256 ifs deep that need 257.
// Between the IR and the source runs only what the fixture and the switched passes run: Ssa.Rename and IntegerChainBalance (what
// TransformPasses.RunPass<IntegerChainBalance> does for the Direct route), then StructuredProgram.MakeStructuredProgram and MetalGenerator.
// The Optimizer's passes (constant folding, copy propagation, GlobalToStorage, Bindless*, DirectCbeWrites) resolve bindings and extents and are
// not part of what is measured here, so they do not run.
// Which of the remaining passes runs is the library's choice, not this program's: the test builds against a source tree whose passes read
// DMSH_PASS_OFF=inline,chain,propagate (through -p:RyuSrc=, as DMSH_TEST_RYU_SRC does for the other fixtures), so the shipped translator is untouched
// and no chain version moves. Run once per setting, each time into its own output directory.
// The chain defaults to debug=true; the classic-* controls use debug=false to expose its different propagation behavior.
// Inputs are shared read-only words. Every invocation writes a disjoint 2048-word output slice, so there is no inter-invocation race.
// Usage: BracketPasses <output dir>   writes chain<N>.metal and ladder<N>.metal for the sizes below
using Ryujinx.Graphics.Shader;
using Ryujinx.Graphics.Shader.CodeGen;
using Ryujinx.Graphics.Shader.CodeGen.Metal;
using Ryujinx.Graphics.Shader.IntermediateRepresentation;
using Ryujinx.Graphics.Shader.StructuredIr;
using Ryujinx.Graphics.Shader.Translation;
using Ryujinx.Graphics.Shader.Translation.Transforms;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using static Ryujinx.Graphics.Shader.IntermediateRepresentation.OperandHelper;

static class Program
{
    // 8, 31 and 32 are below IntegerChainBalance's 32-operation threshold; 33 values meet it.
    // Ladders remain nested at every size: they regress the depth flag after removing ladder flattening.
    // 257 is the measured shape, 600 what is beyond it: the flag (-fbracket-depth=1024) still covers it.
    static readonly int[] Sizes = [8, 31, 32, 33, 257, 600];
    public const int Words = 4096;      // input prefix plus one output slice; the runner extends it for more invocations
    public const int Output = 2048;     // the first word a fixture may write; the inputs come before it

    sealed class Accessor : IGpuAccessor
    {
        public ReadOnlySpan<ulong> GetCode(ulong address, int minimumSize) =>
            throw new InvalidOperationException("The IR fixture does not decode machine code.");
        public SetBindingPair CreateConstantBufferBinding(int index) => new(0, index + 2);
        public SetBindingPair CreateStorageBufferBinding(int index) => new(0, index + 1);
        public SetBindingPair CreateImageBinding(int count, bool buffer) => new(0, 10);
        public SetBindingPair CreateTextureBinding(int count, bool buffer) => new(0, 20);
        public int QuerySamplerArrayLengthFromPool() => 1;
        public int QueryTextureArrayLengthFromBuffer(int index) => 1;
        public int QueryTextureArrayLengthFromPool() => 1;
    }

    static void Main(string[] args)
    {
        string directory = args.Length > 0 ? args[0] : ".";
        Directory.CreateDirectory(directory);
        foreach (int n in Sizes) Chain(directory, n);
        foreach (int n in Sizes) Ladder(directory, n);
        Chain(directory, 257, false);
        Ladder(directory, 257, false);
        Console.WriteLine($"fixture: {Sizes.Length * 2} shapes, passes off: {Environment.GetEnvironmentVariable("DMSH_PASS_OFF") ?? "(none)"}");
    }

    // A reduction the game unrolled: words[0..n-1] reduced by n-1 single-use integer max, the same shape as 2931f56608980ca4's
    // 256 max calls over 257 values. Propagated, it is one expression n-1 deep; balanced, log2(n) deep; neither, n-1 statements.
    static void Chain(string directory, int n, bool debugMode = true)
    {
        EmitterContext c = new();
        Operand max = c.Load(StorageKind.StorageBuffer, 1, Const(0), Const(0));
        for (int i = 1; i < n; i++)
        {
            max = c.IMaximumS32(max, c.Load(StorageKind.StorageBuffer, 1, Const(0), Const(i)));
        }
        Operand output = c.IAdd(Const(Output), c.IMultiply(c.IAdd(c.Load(StorageKind.Input, IoVariable.ThreadId, Const(0)), c.IMultiply(c.Load(StorageKind.Input, IoVariable.CtaId, Const(0)), Const(32))), Const(Words - Output)));
        c.Store(StorageKind.StorageBuffer, 1, Const(0), output, max);
        c.Return();
        Write(directory, $"{(debugMode ? "" : "classic-")}chain{n}", c, debugMode);
    }

    // An unrolled loop with an early exit: level i runs only when every level above it ran, and its own condition stops the ladder.
    // words[0] is the limit and words[1+i] level i's value, so a run stops after words[0] levels; each level that ran writes its own word,
    // and a final flag is written only if every level ran. The GPU check covers immediate, boundary and full traversal exits.
    static void Ladder(string directory, int n, bool debugMode = true)
    {
        EmitterContext c = new();
        Operand output = c.IAdd(Const(Output), c.IMultiply(c.IAdd(c.Load(StorageKind.Input, IoVariable.ThreadId, Const(0)), c.IMultiply(c.Load(StorageKind.Input, IoVariable.CtaId, Const(0)), Const(32))), Const(Words - Output)));
        Operand limit = c.Load(StorageKind.StorageBuffer, 1, Const(0), Const(0));
        Operand[] skip = Enumerable.Range(0, n).Select(_ => Label()).ToArray();
        for (int i = 0; i < n; i++)
        {
            Operand value = c.Load(StorageKind.StorageBuffer, 1, Const(0), Const(1 + i));
            c.BranchIfFalse(skip[i], c.Add(Instruction.CompareLess, Local(), value, limit));
            c.Store(StorageKind.StorageBuffer, 1, Const(0), c.IAdd(output, Const(i)), Const(i + 1));
        }
        c.Store(StorageKind.StorageBuffer, 1, Const(0), c.IAdd(output, Const(n)), Const(1));   // reached by no level when one of them stops the ladder
        for (int i = n - 1; i >= 0; i--) c.MarkLabel(skip[i]);
        c.Return();
        Write(directory, $"{(debugMode ? "" : "classic-")}ladder{n}", c, debugMode);
    }

    static void Write(string directory, string name, EmitterContext emitter, bool debugMode)
    {
        Accessor accessor = new();
        AttributeUsage usage = new(accessor);
        ShaderDefinitions definitions = new(ShaderStage.Compute, 32, 1, 1);
        ResourceManager resources = new(ShaderStage.Compute, accessor, new ResourceReservations(false, false));
        resources.Properties.AddOrUpdateStorageBuffer(new BufferDefinition(BufferLayout.Std430, 0, 1, "fixture_data",
            new StructureType([new(AggregateType.Array | AggregateType.U32, "words", 0)])));

        List<Function> functions = [];
        BasicBlock[] blocks = ControlFlowGraph.Create(emitter.GetOperations()).Blocks;
        Ssa.Rename(blocks);     // as TranslatorContext does before the transform passes: a single-use definition dominates its use

        FeatureFlags usedFeatures = FeatureFlags.None;
        TransformContext context = new(new HelperFunctionManager(functions, ShaderStage.Compute, TargetLanguage.Metal), blocks, definitions,
            resources, accessor, TargetApi.Vulkan, TargetLanguage.Metal, ShaderStage.Compute, false, ref usedFeatures);
        if (IntegerChainBalance.IsEnabled(accessor, ShaderStage.Compute, TargetLanguage.Metal, usedFeatures))
        {
            // TransformPasses.RunPass<IntegerChainBalance>, and only it: which chains it rebalances is what the chain shapes measure
            for (int blkIndex = 0; blkIndex < blocks.Length; blkIndex++)
            {
                for (LinkedListNode<INode> node = blocks[blkIndex].Operations.First; node != null; node = node.Next)
                {
                    if (node.Value is Operation)
                    {
                        node = IntegerChainBalance.RunPass(context, node);
                    }
                }
            }
        }

        functions.Add(new Function(blocks, "main", false, 0, 0));
        StructuredProgramInfo info = StructuredProgram.MakeStructuredProgram(functions, usage, definitions, resources, TargetLanguage.Metal, debugMode);
        HostCapabilities capabilities = new(false, false, false, false, false, false, false, false, false, false, false);
        CodeGenParameters parameters = new(usage, definitions, resources.Properties, capabilities, accessor, TargetApi.Vulkan);
        File.WriteAllText(Path.Combine(directory, name + ".metal"), MetalGenerator.Generate(info, parameters));
    }
}
