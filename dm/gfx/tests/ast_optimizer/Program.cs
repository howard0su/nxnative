// Ordinary compute IR only: no explicit continuation mode or native/game code.
using System;
using System.IO;
using Ryujinx.Graphics.Shader;
using Ryujinx.Graphics.Shader.CodeGen;
using Ryujinx.Graphics.Shader.CodeGen.Metal;
using Ryujinx.Graphics.Shader.CodeGen.Spirv;
using Ryujinx.Graphics.Shader.IntermediateRepresentation;
using Ryujinx.Graphics.Shader.StructuredIr;
using Ryujinx.Graphics.Shader.Translation;
using static Ryujinx.Graphics.Shader.IntermediateRepresentation.OperandHelper;

static class Program
{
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

    static Function Finish(EmitterContext context, string name, bool returns, int input, int output) =>
        new(ControlFlowGraph.Create(context.GetOperations()).Blocks, name, returns, input, output);

    static void Generate(string directory, string name, bool debug, TargetLanguage language)
    {
        Accessor accessor = new();
        AttributeUsage usage = new(accessor);
        ShaderDefinitions definitions = new(ShaderStage.Compute, 1, 1, 1);
        ResourceManager resources = new(ShaderStage.Compute, accessor, new ResourceReservations(false, false));
        resources.Properties.AddOrUpdateStorageBuffer(new BufferDefinition(BufferLayout.Std430, 0, 1, "test_data",
            new StructureType([new(AggregateType.Array | AggregateType.U32, "words", 0)])));
        int shared = resources.Properties.AddSharedMemory(new MemoryDefinition("test_shared", AggregateType.Array | AggregateType.U32, 4));
        int threadMemory = resources.Properties.AddLocalMemory(new MemoryDefinition("test_private", AggregateType.Array | AggregateType.U32, 2, zeroInit: true));

        EmitterContext main = new(), outer = new(), inner = new(), effect = new();
        Operand result = Local(), output = Local(), unusedOutput = Local();
        main.Copy(unusedOutput, Const(999)); // Its value is dead; its call-output storage is required.
        Operand expression = main.IAdd(Const(3), Const(4));
        main.Add(new Operation(Instruction.Call, 0, [result, output, unusedOutput], [Const(1), Const(6), expression]));
        main.Add(new Operation(Instruction.Call, Local(), Const(3))); // Unused return, live storage effect.
        main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(0), result);
        main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(1), output);

        Operand snapshot = main.Load(StorageKind.StorageBuffer, 1, Const(0), Const(3));
        main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(3), Const(99));
        main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(4), main.IAdd(snapshot, Const(7)));
        Operand outputSnapshot = main.Copy(output);
        main.Add(new Operation(Instruction.Call, 0, [Local(), output, unusedOutput], [Const(1), Const(10), Const(11)]));
        main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(5), outputSnapshot);
        main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(6), output);
        main.AtomicAdd(StorageKind.StorageBuffer, 1, Const(0), Const(7), Const(5)); // Unused atomic result.
        Operand fp = main.Load(StorageKind.StorageBuffer, 1, Const(0), Const(10));
        Operand other = main.Load(StorageKind.StorageBuffer, 1, Const(0), Const(11));
        Operand unsigned = main.Load(StorageKind.StorageBuffer, 1, Const(0), Const(12));
        main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(8), main.FPMaximum(other, main.FPTruncate(fp)));
        main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(9), main.IConvertU32ToFP32(unsigned));
        Operand bits = main.Load(StorageKind.StorageBuffer, 1, Const(0), Const(13));
        main.Store(StorageKind.SharedMemory, Const(shared), Const(2), main.BitfieldExtractU32(bits, Const(8), Const(12)));
        main.Barrier();
        main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(14), main.Load(StorageKind.SharedMemory, Const(shared), Const(2)));
        if (language == TargetLanguage.Metal)
        {
            Operand nan = main.Load(StorageKind.StorageBuffer, 1, Const(0), Const(15));
            Operand infinity = main.Load(StorageKind.StorageBuffer, 1, Const(0), Const(16));
            Operand ne = main.Add(Instruction.CompareNotEqual | Instruction.FP32, Local(), nan, fp);
            Operand different = main.Add(Instruction.CompareNotEqual | Instruction.FP32, Local(), fp, other);
            main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(17), main.IsNan(nan));
            main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(18), ne);
            main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(19), different);
            main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(20), main.IsNan(infinity, 0));
            Operand packed = main.PackHalf2x16(fp, other);
            main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(21), packed);
            main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(22), main.UnpackHalf2x16High(packed));
            main.Add(Instruction.SubgroupMemoryBarrier);
            main.GroupMemoryBarrier();
            main.MemoryBarrier();
            main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(23), main.Ballot(different, 0));
            main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(24), main.Ballot(different, 1));
            Operand lane = main.Load(StorageKind.Input, IoVariable.SubgroupLaneId);
            Operand mask = main.Load(StorageKind.Input, IoVariable.SubgroupLtMask, null, Const(0));
            main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(25), main.FindMSBU32(bits));
            main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(26), main.FindMSBU32(lane));
            main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(27), main.BitCount(mask));
            main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(28), main.Shuffle(fp, lane));
            Operand old = main.AtomicMinU32(StorageKind.StorageBuffer, 1, Const(0), Const(30), Const(7));
            main.AtomicMaxU32(StorageKind.StorageBuffer, 1, Const(0), Const(30), Const(8));
            main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(29), old);
            main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(31), main.Load(StorageKind.LocalMemory, Const(threadMemory), Const(1)));
            main.Store(StorageKind.LocalMemory, Const(threadMemory), Const(1), bits);
            main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(32), main.Load(StorageKind.LocalMemory, Const(threadMemory), Const(1)));
            Operand a = main.Load(StorageKind.StorageBuffer, 1, Const(0), Const(33));
            Operand b = main.Load(StorageKind.StorageBuffer, 1, Const(0), Const(34));
            Operand rounded = main.FPAdd(main.FPMultiply(a, b), ConstF(-1f));
            main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(35), rounded);
            main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(36), main.FPFusedMultiplyAdd(a, b, ConstF(-1f)));
            Operand prior = main.AtomicOr(StorageKind.StorageBuffer, 1, Const(0), Const(37), Const(128));
            main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(38), prior);
            Operand dividend = main.Load(StorageKind.StorageBuffer, 1, Const(0), Const(10));
            Operand divisor = main.Load(StorageKind.StorageBuffer, 1, Const(0), Const(11));
            main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(39), main.FPModulo(dividend, divisor));
            Operand zero = main.Load(StorageKind.StorageBuffer, 1, Const(0), Const(40));
            main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(40), main.FindLSB(zero));
            main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(41), main.FindLSB(unsigned));
            Operand swapped = main.AtomicCompareAndSwap(StorageKind.StorageBuffer, 1, Const(0), Const(42), Const(42), Const(123));
            Operand notSwapped = main.AtomicCompareAndSwap(StorageKind.StorageBuffer, 1, Const(0), Const(42), Const(42), Const(456));
            main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(43), swapped);
            main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(44), notSwapped);
        }
        main.Return();

        // Forward formal input values through another by-reference call. Its
        // outputs must be read after the call, even if the return is used later.
        Operand nestedReturn = Local(), nestedOutput = Local(), nestedUnused = Local();
        outer.Copy(nestedUnused, Const(123));
        outer.Add(new Operation(Instruction.Call, 0, [nestedReturn, nestedOutput, nestedUnused],
            [Const(2), Argument(0), Argument(1)]));
        outer.Copy(Argument(2), nestedOutput);
        outer.Copy(Argument(3), nestedUnused);
        outer.Return(nestedReturn);
        inner.Copy(Argument(2), inner.IAdd(Argument(0), Argument(1)));
        inner.Copy(Argument(3), inner.ISubtract(Argument(0), Argument(1)));
        inner.Return(inner.IMultiply(Argument(0), Argument(1)));
        effect.Store(StorageKind.StorageBuffer, 1, Const(0), Const(2), Const(77));
        effect.Return(Const(99));

        Function[] functions = [Finish(main, "main", false, 0, 0), Finish(outer, "outer", true, 2, 2),
            Finish(inner, "inner", true, 2, 2), Finish(effect, "effect", true, 0, 0)];
        StructuredProgramInfo info = StructuredProgram.MakeStructuredProgram(functions, usage, definitions,
            resources, language, debug);
        HostCapabilities capabilities = new(false, false, false, false, false, false, false, false, false, false, false);
        CodeGenParameters parameters = new(usage, definitions, resources.Properties, capabilities, accessor, TargetApi.Vulkan);
        if (language == TargetLanguage.Metal)
        {
            File.WriteAllText(Path.Combine(directory, name + ".metal"), MetalGenerator.Generate(info, parameters));
        }
        else
        {
            File.WriteAllBytes(Path.Combine(directory, name + ".spv"), SpirvGenerator.Generate(info, parameters));
        }
    }

    static void GenerateTextures(string directory)
    {
        Accessor accessor = new();
        AttributeUsage usage = new(accessor);
        ShaderDefinitions definitions = new(ShaderStage.Compute, 1, 1, 1);
        ResourceManager resources = new(ShaderStage.Compute, accessor, new ResourceReservations(false, false));
        resources.Properties.AddOrUpdateStorageBuffer(new BufferDefinition(BufferLayout.Std430, 0, 1, "test_data",
            new StructureType([new(AggregateType.Array | AggregateType.U32, "words", 0)])));
        resources.Properties.AddOrUpdateImage(new TextureDefinition(0, 10, 1, false, "test_image",
            SamplerType.Texture2D, TextureFormat.R32Uint, TextureUsageFlags.ImageStore));
        resources.Properties.AddOrUpdateImage(new TextureDefinition(0, 11, 1, false, "test_atomic_image",
            SamplerType.Texture2D, TextureFormat.R32Sint, TextureUsageFlags.ImageStore));
        resources.Properties.AddOrUpdateTexture(new TextureDefinition(0, 20, "test_texture", SamplerType.Texture2D));
        const SamplerType depthArray = SamplerType.Texture2D | SamplerType.Array | SamplerType.Shadow;
        resources.Properties.AddOrUpdateTexture(new TextureDefinition(0, 21, "test_depth", depthArray));
        const SamplerType cubeArray = SamplerType.TextureCube | SamplerType.Array;
        resources.Properties.AddOrUpdateTexture(new TextureDefinition(0, 22, "test_cube", cubeArray));
        resources.Properties.AddOrUpdateTexture(new TextureDefinition(0, 23, 8192, false, "cp_t2d_cb4_2", SamplerType.Texture2D,
            TextureFormat.Unknown, TextureUsageFlags.None, uniformHandleTable: true));
        const SamplerType msaa = SamplerType.Texture2D | SamplerType.Multisample;
        resources.Properties.AddOrUpdateTexture(new TextureDefinition(0, 24, "test_msaa", msaa));
        resources.Properties.AddOrUpdateConstantBuffer(new BufferDefinition(BufferLayout.Std140, 0, 2, "test_uniform",
            new StructureType([new(AggregateType.Array | AggregateType.Vector4 | AggregateType.U32, "rows", 16)])));
        resources.Properties.AddOrUpdateConstantBuffer(new BufferDefinition(BufferLayout.Std140, 0, 3, "test_size",
            new StructureType([new(AggregateType.Array | AggregateType.Vector4 | AggregateType.U32, "rows", 1)])));
        resources.Properties.AddBoundedConstantBuffer(2, 0);
        resources.Properties.UniformSizesBinding = 3;
        resources.Properties.AddOrUpdateConstantBuffer(new BufferDefinition(BufferLayout.Std140, 0, SupportBuffer.Binding,
            "support_buffer", SupportBuffer.GetStructureType()));

        EmitterContext main = new();
        Operand pixel = Local(), texel = Local(), sample = Local(), gathered = Local(), offsetSample = Local();
        main.Add(new TextureOperation(Instruction.ImageLoad, SamplerType.Texture2D, TextureFormat.R32Uint,
            TextureFlags.None, 0, 10, 1, [pixel], [Const(0), Const(0)]));
        main.Add(new TextureOperation(Instruction.ImageStore, SamplerType.Texture2D, TextureFormat.R32Uint,
            TextureFlags.None, 0, 10, 1, [], [Const(1), Const(0), main.IAdd(pixel, Const(13))]));
        main.TextureSample(SamplerType.Texture2D, TextureFlags.IntCoords | TextureFlags.LodLevel | TextureFlags.Offset,
            new(0, 20), 1, [texel], [Const(2), Const(0), Const(0), Const(-1), Const(0)]);
        Operand x = main.Load(StorageKind.StorageBuffer, 1, Const(0), Const(2));
        main.TextureSample(SamplerType.Texture2D, TextureFlags.LodLevel,
            new(0, 20), 1, [sample], [x, ConstF(0.5f), ConstF(0.0f)]);
        main.TextureSample(SamplerType.Texture2D, TextureFlags.Gather,
            new(0, 20), 8, [gathered], [ConstF(0.5f), ConstF(0.5f), Const(0)]);
        main.TextureSample(SamplerType.Texture2D, TextureFlags.Offset,
            new(0, 20), 1, [offsetSample], [ConstF(0.25f), ConstF(0.5f), Const(1), Const(0)]);
        main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(0), texel);
        main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(1), sample);
        main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(3), gathered);
        main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(4), offsetSample);
        Operand width = main.TextureQuerySize(SamplerType.Texture2D, TextureFlags.Gather | TextureFlags.Offsets,
            new(0, 20), 0, [Const(0)]);
        Operand row = main.Load(StorageKind.StorageBuffer, 1, Const(0), Const(5));
        Operand outOfRange = main.Load(StorageKind.StorageBuffer, 1, Const(0), Const(6));
        main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(5), main.Load(StorageKind.ConstantBuffer, 2, Const(0), row, Const(1)));
        main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(6), main.Load(StorageKind.ConstantBuffer, 2, Const(0), outOfRange, Const(1)));
        main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(7), width);
        for (int layer = 0; layer < 2; layer++)
        {
            Operand comparison = Local();
            main.TextureSample(depthArray, TextureFlags.None, new(0, 21), 1, [comparison],
                [ConstF(0.5f), ConstF(0.5f), Const(layer), ConstF(0.5f)]);
            main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(8 + layer), comparison);
        }
        Operand scale = main.Load(StorageKind.ConstantBuffer, SupportBuffer.Binding, Const((int)SupportBufferField.RenderScale), row);
        main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(10), scale);
        for (int i = 0; i < 2; i++)
        {
            Operand old = Local();
            main.Add(new TextureOperation(Instruction.ImageAtomic, SamplerType.Texture2D, TextureFormat.R32Sint,
                TextureFlags.AtomicMetal, 0, 11, 0, [old], [Const(-i), Const(0), Const(-3)]));
            main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(11 + i), old);
        }
        Operand cubeSample = Local();
        main.TextureSample(cubeArray, TextureFlags.LodLevel, new(0, 22), 1, [cubeSample],
            [ConstF(-1f), ConstF(0f), ConstF(0f), Const(1), ConstF(1f)]);
        main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(13), cubeSample);
        Operand[] gatheredOffsets = [Local(), Local(), Local(), Local()];
        main.TextureSample(SamplerType.Texture2D, TextureFlags.Gather | TextureFlags.Offsets,
            new(0, 20), 15, gatheredOffsets,
            [ConstF(0.5f), ConstF(0.5f), Const(1), Const(0), Const(0), Const(0),
                Const(0), Const(0), Const(1), Const(0), Const(0)]);
        for (int i = 0; i < 4; i++)
        {
            main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(14 + i), gatheredOffsets[i]);
        }
        for (int i = 0; i < 2; i++)
        {
            Operand indexedSample = Local();
            Operand index = main.Load(StorageKind.StorageBuffer, 1, Const(0), Const(18 + i));
            main.TextureSample(SamplerType.Texture2D, TextureFlags.LodLevel, new(0, 23), 1, [indexedSample],
                [index, ConstF(0.25f), ConstF(0.5f), ConstF(0f)]);
            main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(18 + i), indexedSample);
        }
        Operand msaaSample = Local();
        main.TextureSample(msaa, TextureFlags.IntCoords, new(0, 24), 1, [msaaSample], [Const(0), Const(0), Const(2)]);
        main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(20), msaaSample);
        Operand component = main.Load(StorageKind.StorageBuffer, 1, Const(0), Const(21));
        Operand dynamicGather = Local();
        main.TextureSample(SamplerType.Texture2D, TextureFlags.Gather, new(0, 20), 8, [dynamicGather],
            [ConstF(0.5f), ConstF(0.5f), component]);
        main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(22), dynamicGather);
        Operand[] dynamicOffsets = [Local(), Local(), Local(), Local()];
        main.TextureSample(SamplerType.Texture2D, TextureFlags.Gather | TextureFlags.Offsets,
            new(0, 20), 15, dynamicOffsets,
            [ConstF(0.5f), ConstF(0.5f), Const(1), Const(0), Const(0), Const(0),
                Const(0), Const(0), Const(1), Const(0), component]);
        for (int i = 0; i < 4; i++)
            main.Store(StorageKind.StorageBuffer, 1, Const(0), Const(23 + i), dynamicOffsets[i]);
        main.Return();

        StructuredProgramInfo info = StructuredProgram.MakeStructuredProgram([Finish(main, "main", false, 0, 0)],
            usage, definitions, resources, TargetLanguage.Metal, false);
        HostCapabilities capabilities = new(false, false, false, false, false, false, false, false, false, false, false);
        CodeGenParameters parameters = new(usage, definitions, resources.Properties, capabilities, accessor, TargetApi.Vulkan);
        File.WriteAllText(Path.Combine(directory, "direct_textures.metal"), MetalGenerator.Generate(info, parameters));
    }

    static void GenerateGraphics(string directory, ShaderStage stage)
    {
        Accessor accessor = new();
        AttributeUsage usage = new(accessor);
        bool vertex = stage == ShaderStage.Vertex;
        GpuGraphicsState state = new(!vertex, InputTopology.Triangles, false, TessPatchType.Triangles, TessSpacing.EqualSpacing,
            false, false, false, false, false, 1f, AlphaTestOp.Always, 0f, default, false, default, false, false, true, false);
        var interpolation = new ImapPixelType[32];
        interpolation[0] = new(PixelImap.ScreenLinear, PixelImap.Unused, PixelImap.Unused, PixelImap.Unused);
        ShaderDefinitions definitions = new(stage, state, false, 0, OutputTopology.TriangleStrip, 0,
            interpolation, 0, false, false, false, 0, null);
        ResourceManager resources = new(stage, accessor, new ResourceReservations(false, false));
        EmitterContext main = new();
        if (vertex)
        {
            for (int i = 0; i < 4; i++)
            {
                Operand component = main.Load(StorageKind.Input, IoVariable.UserDefined, null, Const(0), Const(i));
                main.Store(StorageKind.Output, IoVariable.Position, null, Const(i), component);
            }
            Operand instance = main.Load(StorageKind.Input, IoVariable.InstanceIndex);
            Operand baseInstance = main.Load(StorageKind.Input, IoVariable.BaseInstance);
            Operand vertexLane = main.Load(StorageKind.Input, IoVariable.SubgroupLaneId);
            Operand ballot = main.Ballot(main.ICompareEqual(vertexLane, Const(0)), 0);
            Operand instancePair = main.ISubtract(main.IAdd(instance, baseInstance), ballot);
            main.Store(StorageKind.Output, IoVariable.UserDefined, null, Const(0), Const(0), main.IConvertS32ToFP32(instancePair));
            main.Store(StorageKind.Output, IoVariable.PointSize, null, ConstF(1f));
            Operand clip = main.ConditionalSelect(main.ICompareEqual(baseInstance, Const(4)), ConstF(1f), ConstF(-1f));
            main.Store(StorageKind.Output, IoVariable.ClipDistance, null, Const(7), clip);
        }
        else
        {
            Operand value = main.Load(StorageKind.Input, IoVariable.UserDefined, null, Const(0), Const(0));
            main.Store(StorageKind.Output, IoVariable.FragmentOutputColor, null, Const(0), Const(0),
                main.FPFusedMultiplyAdd(value, ConstF(0.03125f), ConstF(0f)));
            Operand unwrittenComponent = main.Load(StorageKind.Input, IoVariable.UserDefined, null, Const(0), Const(3));
            Operand unwrittenVarying = main.Load(StorageKind.Input, IoVariable.UserDefined, null, Const(7), Const(3));
            main.Store(StorageKind.Output, IoVariable.FragmentOutputColor, null, Const(0), Const(1), unwrittenComponent);
            main.Store(StorageKind.Output, IoVariable.FragmentOutputColor, null, Const(0), Const(2), unwrittenVarying);
            Operand lane = main.Load(StorageKind.Input, IoVariable.SubgroupLaneId);
            Operand mask = main.Load(StorageKind.Input, IoVariable.SubgroupLtMask, null, Const(0));
            Operand activeLane = main.ICompareEqual(lane, main.BitCount(mask));
            Operand helper = main.Load(StorageKind.Input, IoVariable.ThreadKill);
            Operand bary = main.Load(StorageKind.Input, IoVariable.BaryCoord, null, Const(0));
            main.Store(StorageKind.Output, IoVariable.FragmentOutputColor, null, Const(0), Const(2),
                main.ConditionalSelect(helper, ConstF(0f), main.ConditionalSelect(activeLane, bary, ConstF(0f))));
            main.Store(StorageKind.Output, IoVariable.FragmentOutputColor, null, Const(0), Const(3),
                ConstF(1f));
        }
        main.Return();
        StructuredProgramInfo info = StructuredProgram.MakeStructuredProgram([Finish(main, "main", false, 0, 0)],
            usage, definitions, resources, TargetLanguage.Metal, false);
        HostCapabilities capabilities = new(false, false, false, false, false, false, false, false, false, false, false);
        CodeGenParameters parameters = new(usage, definitions, resources.Properties, capabilities, accessor, TargetApi.Vulkan);
        File.WriteAllText(Path.Combine(directory, vertex ? "direct_vs.metal" : "direct_ps.metal"),
            MetalGenerator.Generate(info, parameters, requiredVaryings: [7]));
    }

    static void CheckVertexInputTypes()
    {
        EmitterContext main = new();
        Operand Input(int location, int component) =>
            main.Load(StorageKind.Input, IoVariable.UserDefined, null, Const(location), Const(component));

        main.IAdd(Input(0, 0), Const(1));
        main.IAdd(Input(1, 0), Const(1));
        main.FPAdd(Input(1, 1), ConstF(1f));
        main.IAdd(Input(2, 0), Const(1));
        main.FPAdd(Input(3, 0), ConstF(1f));
        main.Return();
        uint inferred = VertexInputTypes.InferIntegerInputs([Finish(main, "main", false, 0, 0)], 0b1011);
        if (inferred != 1)
        {
            throw new InvalidOperationException($"Expected only vertex location 0 to be inferred as integer, got 0x{inferred:x}.");
        }
    }

    static int Main(string[] args)
    {
        try
        {
            Generate(args[0], "optimized", false, TargetLanguage.Spirv);
            Generate(args[0], "debug", true, TargetLanguage.Spirv);
            Generate(args[0], "direct_optimized", false, TargetLanguage.Metal);
            Generate(args[0], "direct_debug", true, TargetLanguage.Metal);
            GenerateTextures(args[0]);
            CheckVertexInputTypes();
            GenerateGraphics(args[0], ShaderStage.Vertex);
            GenerateGraphics(args[0], ShaderStage.Fragment);
            return 0;
        }
        catch (Exception error)
        {
            Console.Error.WriteLine(error);
            return 1;
        }
    }
}
