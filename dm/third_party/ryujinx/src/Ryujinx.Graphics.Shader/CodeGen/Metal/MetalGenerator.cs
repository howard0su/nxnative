using Ryujinx.Graphics.Shader.IntermediateRepresentation;
using Ryujinx.Graphics.Shader.StructuredIr;
using Ryujinx.Graphics.Shader.Translation;
using Ryujinx.Graphics.Shader.Translation.Transforms;
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;

namespace Ryujinx.Graphics.Shader.CodeGen.Metal
{
    sealed partial class MetalGenerator
    {
        // A compute threadgroup of this many threads fits a pipeline that takes the most registers a thread can have
        // (128) on every Apple GPU, so naming the size on the kernel changes its code for no reason below it
        private const int AlwaysFitsThreads = 384;
        private const int MaxThreadgroupThreads = 1024;   // Metal's limit for a compute threadgroup on every Apple GPU
        private readonly CodeGenParameters _parameters;
        private readonly IReadOnlyList<BufferDescriptor> _storageDescriptors;
        private readonly IReadOnlyList<StructuredFunction> _functions;
        private readonly uint _integerInputs;
        private readonly int? _meshMemoryId;
        private readonly bool _meshStage;
        private readonly int _meshPayloadId;
        private readonly bool _meshScratch;
        private bool _spillShared;
        private readonly Dictionary<AstOperand, string> _locals = new();
        private readonly Dictionary<int, BufferDefinition> _buffers = new();
        private readonly SortedDictionary<(int Binding, int Part), (string Type, string Name)> _images = new();
        private readonly Dictionary<string, string> _handleTableElements = new(StringComparer.Ordinal);
        private readonly Dictionary<string, string> _poolKinds = new(StringComparer.Ordinal);
        private readonly Dictionary<int, (bool Read, bool Write)> _imageAccess = new();
        private readonly HashSet<int> _storageWrites = new();
        private readonly SortedDictionary<int, MemoryDefinition> _shared = new();
        private readonly SortedDictionary<int, MemoryDefinition> _private = new();
        private readonly SortedDictionary<string, (AggregateType Type, string Attribute)> _stageInputs = new(StringComparer.Ordinal);
        private readonly HashSet<string> _perVertexInputs = new(StringComparer.Ordinal);
        private readonly Dictionary<AstOperation, List<AstOperand>> _depthSnap = new();
        private readonly Dictionary<string, int> _borderSamplers = new(StringComparer.Ordinal);
        private readonly Dictionary<AstTextureOperation, int> _tileSamples = new();
        private readonly List<MetalTileSample> _tileReads = new();
        private readonly HashSet<string> _otherTextureReads = new(StringComparer.Ordinal);
        private readonly Dictionary<AstOperand, IAstNode> _tileDefinitions = new();
        private readonly SortedDictionary<string, (AggregateType Type, string Attribute)> _stageOutputs = new(StringComparer.Ordinal);
        private readonly SortedSet<string> _vertexBuiltins = new(StringComparer.Ordinal);
        private StringBuilder _body;
        private StructuredFunction _function;
        private readonly HashSet<StructuredFunction> _subgroupReach = new();
        private readonly HashSet<StructuredFunction> _subgroupFunctions = new();
        private readonly Dictionary<AstBlock, MetalLoopSite> _loopSites = new();
        private readonly Dictionary<AstBlock, (AstAssignment Result, AstOperation Swap, IAstNode Value, AstAssignment Retry)> _floatAddLoops = new();
        private bool _nativeFloatAdd;
        private readonly HashSet<int> _barrierFunctions = new();
        private readonly HashSet<StructuredFunction> _loopBudgetFunctions = new();
        private readonly HashSet<IAstNode> _branchConditions = new();   // every node an if or loop condition of the function being emitted reads
        private bool _mayHaveReturned;
        private bool _mayDiscard;
        private readonly SortedDictionary<string, int> _fixedUniformBytes = new(StringComparer.Ordinal);
        private readonly SortedDictionary<int, SortedSet<int>> _driverOffsets = new();
        private readonly HashSet<int> _dynamicDriverReads = new();
        private bool _threadId;
        private bool _groupId;
        private bool _globalId;
        private bool GeometryReader => Stage == ShaderStage.Vertex && _parameters.Properties.StorageBuffers.Values.Any(b => b.Set == 1 && b.Name == "vb_input");
        private bool _laneId;
        private bool _swizzleAdd;
        private bool _mwaBallot;
        private bool _boundedRead;
        private bool _boundedRead4;
        private readonly SortedSet<string> _boundedAtomics = new();
        private readonly SortedSet<string> _casSpaces = new();
        private readonly SortedSet<int> _rawVectorWidths = new();
        private bool _bufferImageLoad;
        private bool _bufferImageStore;
        private bool _rowWrappedFetch;
        private readonly SortedSet<(string Op, string Element, int Dimensions, bool Array)> _imageAtomics = new();
        private bool _indexedFragmentInput;
        private readonly HashSet<int> _atomicImages = new();
        private readonly HashSet<int> _wideAtomicImages = new();
        private readonly SortedSet<(string Op, int Dimensions, bool Array)> _wideImageOps = new();
        private readonly SortedDictionary<string, string> _preciseArithmetic = new(StringComparer.Ordinal);
        private bool _boundedUniform;
        private bool _sharedHalfStore;
        private readonly bool _vertexLayer;
        private readonly bool _writesViewportMask;
        private bool _privatePointSize;
        private bool _vertexViewportMask;
        private bool _farPlane;
        private int[] _screenLocations;
        private readonly HashSet<AstOperand> _viewportUniforms = new();
        private bool _writesDevice;
        private ShaderStage Stage => _parameters.Definitions.Stage;

        private MetalGenerator(CodeGenParameters parameters, IReadOnlyList<StructuredFunction> functions, uint integerInputs,
            int? meshMemoryId, int meshPayloadId, bool meshScratch, bool meshStage, bool vertexLayer, bool writesViewportMask, IReadOnlyList<BufferDescriptor> storageDescriptors)
        {
            _parameters = parameters;
            _storageDescriptors = storageDescriptors ?? [];
            _functions = functions;
            _integerInputs = integerInputs;
            _meshMemoryId = meshMemoryId;
            _meshStage = meshStage;
            _meshPayloadId = meshPayloadId;
            _meshScratch = meshScratch;
            _vertexLayer = vertexLayer;
            _writesViewportMask = writesViewportMask;
        }

        public static string Generate(StructuredProgramInfo info, CodeGenParameters parameters, int[] requiredVaryings = null) =>
            Generate(info, parameters, out _, requiredVaryings);

        public static string Generate(StructuredProgramInfo info, CodeGenParameters parameters, out MetalReflection reflection,
            int[] requiredVaryings, uint integerInputs = 0, int? meshMemoryId = null, int meshPayloadId = -1, bool meshScratch = false, bool meshStage = false,
            (int Location, int Components)[][] transformFeedback = null, bool outputRemap = false, IReadOnlyList<BufferDescriptor> storageDescriptors = null)
        {
            if (parameters.Definitions.Stage is not (ShaderStage.Compute or ShaderStage.Vertex or ShaderStage.Fragment) ||
                parameters.Definitions.TransformFeedbackEnabled || (transformFeedback != null && parameters.Definitions.Stage != ShaderStage.Vertex))
            {
                throw Unsupported("shader stage or transform feedback");
            }

            bool vertexLayer = parameters.Definitions.Stage == ShaderStage.Vertex &&
                info.IoDefinitions.Contains(new IoDefinition(StorageKind.Output, IoVariable.Layer));
            bool writesViewportMask = parameters.Definitions.Stage == ShaderStage.Vertex &&
                info.IoDefinitions.Contains(new IoDefinition(StorageKind.Output, IoVariable.ViewportMask));
            return new MetalGenerator(parameters, info.Functions, integerInputs, meshMemoryId, meshPayloadId,
                meshScratch, meshStage, vertexLayer, writesViewportMask, storageDescriptors).Generate(out reflection, requiredVaryings, transformFeedback, outputRemap);
        }

        private bool NativeHmma(StructuredFunction function) =>
            function.Name == "dmsh_hmma16816_f16" && !_spillShared && !_meshMemoryId.HasValue;

        private bool CallsNativeHmma(IAstNode node) => node switch
        {
            AstBlock block => block.Any(CallsNativeHmma),
            AstAssignment assignment => CallsNativeHmma(assignment.Source),
            AstOperation { Inst: Instruction.Call } call => NativeHmma(_functions[Constant(call.GetSource(0))]),
            _ => false,
        };

        private string EmitBody(StructuredFunction function)
        {
            if (NativeHmma(function))
                return EmitHmmaBody(function);

            _body = new();
            _function = function;
            _mayHaveReturned = false;
            _locals.Clear();
            _branchConditions.Clear();
            CollectBranchConditions(function.MainBlock);
            _viewportUniforms.Clear();
            if (_loopBudgetFunctions.Contains(function))
                Line(1, "uint dm_lg = 0u;");
            if (CallsNativeHmma(function.MainBlock))
            {
                Line(1, "simdgroup_half8x8 dm_hmma_a[4];");
                Line(1, $"simdgroup_half8x8 dm_hmma_acc[{TensorPass.Slots * 2}];");
                Line(1, $"simdgroup_half8x8 dm_hmma_keep[{TensorPass.KeepSlots * 2}];");
            }
            foreach (AstOperand local in function.Locals)
            {
                string name = $"v{_locals.Count}";
                _locals.Add(local, name);
                Line(1, $"{TypeName(local.VarType)} {name};");
            }
            if (Stage == ShaderStage.Fragment && function == _functions[0])
            {
                _tileDefinitions.Clear();
                FindDepthSnap(function.MainBlock);
                if (_depthSnap.Count != 0)
                    Line(1, "float dm_depth_width = fwidth(ctx.stageIn.position.z);");
            }
            Block(function.MainBlock, 1);
            return _body.ToString();
        }

        private string EmitHmmaBody(StructuredFunction function)
        {
            if (function.InArguments.Length != TensorPass.HmmaInArguments || function.OutArguments.Length != 1)
                throw Unsupported("HMMA helper argument layout");
            var (id, memory) = _parameters.Properties.SharedMemories.Single(m => m.Value.Name == "hmma_scratch");
            _shared[id] = memory;
            var shared = _parameters.Properties.SharedMemories.Where(m => m.Key != id).ToArray();
            string sharedWords = "((threadgroup uint*)nullptr)";
            if (shared.Length == 1)
            {
                _shared[shared[0].Key] = shared[0].Value;
                sharedWords = $"ctx.shared{shared[0].Key}";
            }
            string Word(int i) => $"as_type<uint>(a{i})";
            string d0 = TypeName(function.ReturnType);
            string d1 = TypeName(function.OutArguments[0]);
            string output = $"a{function.InArguments.Length}";
            return $$"""
                threadgroup uint* s = ctx.shared{{id}} + {{Word(1)}};
                threadgroup half* h = (threadgroup half*)s;
                uint g = {{Word(0)}} >> 2, t = {{Word(0)}} & 3u;
                const uint flags = {{Word(10)}}, slot = ((flags >> 8) & {{TensorPass.Slots - 1}}u) * 2;
                const uint xs = ((flags >> 12) & 31u) * 2, ys = ((flags >> 17) & 31u) * 2, ks = ((flags >> 22) & 31u) * 2;
                const bool reuse = flags & {{TensorPass.FlagAReuse}}, from_slot = flags & {{TensorPass.FlagCSlot}};
                const bool to_slot = flags & {{TensorPass.FlagDSlot}}, zero = flags & {{TensorPass.FlagCZero}};
                const bool direct = {{(shared.Length == 1 ? "(flags & " + TensorPass.FlagADirect + "u) != 0" : "false")}};
                const bool gather = {{(shared.Length == 1 ? "(flags & " + TensorPass.FlagAGather + "u) != 0" : "false")}};
                const bool from_d = flags & {{TensorPass.FlagAFromD}}, keep_d = flags & {{TensorPass.FlagDKeep}};
                const bool keep_only = flags & {{TensorPass.FlagDKeepOnly}}, bmovm = flags & {{TensorPass.FlagBMovm}};
                if (!reuse && gather) {
                    uint matrix = {{Word(0)}} >> 3, row = {{Word(0)}} & 7u;
                    uint q = {{Word(12)}} == matrix ? 0u : {{Word(13)}} == matrix ? 1u : {{Word(14)}} == matrix ? 2u : 3u;
                    threadgroup uint* src = {{sharedWords}} + ({{Word(11)}} >> 2);
                    threadgroup uint* dst = s + (row + 8u * (q & 1u)) * 8u + 4u * (q >> 1);
                    uint w0 = src[0], w1 = src[1], w2 = src[2], w3 = src[3];
                    dst[0] = w0; dst[1] = w1; dst[2] = w2; dst[3] = w3;
                } else if (!reuse && !direct && !from_d) {
                    s[g * 8 + t] = {{Word(2)}};
                    s[(g + 8) * 8 + t] = {{Word(3)}};
                    s[g * 8 + 4 + t] = {{Word(4)}};
                    s[(g + 8) * 8 + 4 + t] = {{Word(5)}};
                }
                s[128 + g * 8 + t] = bmovm ? {{Word(17)}} : {{Word(6)}};
                s[128 + g * 8 + 4 + t] = bmovm ? {{Word(18)}} : {{Word(7)}};
                if (!from_slot && !zero) {
                    s[192 + g * 4 + t] = {{Word(8)}};
                    s[192 + (g + 8) * 4 + t] = {{Word(9)}};
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_half8x8 b0, b1, c0, c1;
                if (!reuse && direct) {
                    threadgroup half* x = (threadgroup half*){{sharedWords}} + (int(simd_broadcast({{Word(11)}}, ushort(0))) >> 1);
                    ulong stride = ulong({{Word(16)}} >> 1);
                    bool transpose = flags & {{TensorPass.FlagATrans}};
                    simdgroup_load(am[0], x + (int({{Word(12)}}) >> 1), stride, ulong2(0, 0), transpose);
                    simdgroup_load(am[1], x + (int({{Word(14)}}) >> 1), stride, ulong2(0, 0), transpose);
                    simdgroup_load(am[2], x + (int({{Word(13)}}) >> 1), stride, ulong2(0, 0), transpose);
                    simdgroup_load(am[3], x + (int({{Word(15)}}) >> 1), stride, ulong2(0, 0), transpose);
                } else if (!reuse && from_d) {
                    am[0] = dk[xs]; am[2] = dk[xs + 1]; am[1] = dk[ys]; am[3] = dk[ys + 1];
                } else if (!reuse && gather) {
                    bool transpose = flags & {{TensorPass.FlagATrans}};
                    simdgroup_load(am[0], h, 16, ulong2(0, 0), transpose);
                    simdgroup_load(am[1], h + 8, 16, ulong2(0, 0), transpose);
                    simdgroup_load(am[2], h + 128, 16, ulong2(0, 0), transpose);
                    simdgroup_load(am[3], h + 136, 16, ulong2(0, 0), transpose);
                } else if (!reuse) {
                    simdgroup_load(am[0], h, 16, ulong2(0, 0));
                    simdgroup_load(am[1], h, 16, ulong2(8, 0));
                    simdgroup_load(am[2], h, 16, ulong2(0, 8));
                    simdgroup_load(am[3], h, 16, ulong2(8, 8));
                }
                simdgroup_load(b0, h + 256, 16, ulong2(0, 0), !bmovm);
                simdgroup_load(b1, h + 256, 16, ulong2(8, 0), !bmovm);
                if (zero) {
                    c0 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
                    c1 = c0;
                } else if (from_slot) {
                    c0 = acc[slot];
                    c1 = acc[slot + 1];
                } else {
                    simdgroup_load(c0, h + 384, 8, ulong2(0, 0));
                    simdgroup_load(c1, h + 384, 8, ulong2(0, 8));
                }
                simdgroup_float8x8 f0, f1;
                simdgroup_multiply_accumulate(f0, am[0], b0, c0);
                simdgroup_multiply_accumulate(f1, am[2], b0, c1);
                // Ampere rounds the accumulator once per eight products.
                for (uint i = 0; i < 2; i++) {
                    c0.thread_elements()[i] = half(f0.thread_elements()[i]);
                    c1.thread_elements()[i] = half(f1.thread_elements()[i]);
                }
                simdgroup_multiply_accumulate(f0, am[1], b1, c0);
                simdgroup_multiply_accumulate(f1, am[3], b1, c1);
                for (uint i = 0; i < 2; i++) {
                    c0.thread_elements()[i] = half(f0.thread_elements()[i]);
                    c1.thread_elements()[i] = half(f1.thread_elements()[i]);
                }
                if (to_slot) {
                    acc[slot] = c0;
                    acc[slot + 1] = c1;
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    {{output}} = as_type<{{d1}}>(0u);
                    return as_type<{{d0}}>(0u);
                }
                if (keep_d) { dk[ks] = c0; dk[ks + 1] = c1; }
                if (keep_only) {
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    {{output}} = as_type<{{d1}}>(0u);
                    return as_type<{{d0}}>(0u);
                }
                simdgroup_store(c0, h + 384, 8, ulong2(0, 0));
                simdgroup_store(c1, h + 384, 8, ulong2(0, 8));
                simdgroup_barrier(mem_flags::mem_threadgroup);
                uint lo = s[192 + g * 4 + t], hi = s[192 + (g + 8) * 4 + t];
                simdgroup_barrier(mem_flags::mem_threadgroup);
                {{output}} = as_type<{{d1}}>(hi);
                return as_type<{{d0}}>(lo);

            """;
        }

        private string Generate(out MetalReflection reflection, int[] requiredVaryings,
            (int Location, int Components)[][] transformFeedback, bool outputRemap)
        {
            FindFirstStores();
            FindUniformTests();
            FindFloatAtomicAdds();
            if (Stage == ShaderStage.Vertex)
            {
                _farPlane = StoresOneValueInPositionDepthAndW();
                _screenLocations = ScreenLocations();
            }
            // Logical geometry kernels use the geometry dispatch ABI, which has no ordinary-compute loop-state binding.
            if (Stage == ShaderStage.Compute && !_meshMemoryId.HasValue &&
                !_parameters.Properties.StorageBuffers.Values.Any(b => b.Set == 1 && b.Name == "vertex_output"))
                FindLoopSites();
            if (Stage != ShaderStage.Vertex) // Metal has no simd function in a vertex function, and a vertex stage answers subgroups one lane at a time
                FindSubgroupFunctions();
            string[] bodies = _functions.Select(EmitBody).ToArray();
            int sharedBytes = _shared.Where(m => !_meshMemoryId.HasValue || m.Key != _meshPayloadId)
                .Sum(m => SharedBytes(m.Value));
            if (sharedBytes > 0x8000) // DMSH_TG_MAX
            {
                if (Stage != ShaderStage.Compute || _meshMemoryId.HasValue)
                    throw Unsupported("threadgroup memory beyond 32 KiB");
                _spillShared = true;
                _casSpaces.Clear();
                bodies = _functions.Select(EmitBody).ToArray();
            }
            if (Stage == ShaderStage.Vertex)
            {
                foreach (int location in requiredVaryings ?? [])
                {
                    if (location < 0) throw Unsupported("negative paired varying location");
                    _stageOutputs.TryAdd($"v{location}", (AggregateType.Vector4 | AggregateType.FP32, $"user(locn{location})"));
                }
            }
            StringBuilder output = new("#include <metal_stdlib>\nusing namespace metal;\n");
            if (_borderSamplers.Count != 0)
            {
                output.AppendLine("""
                    constant bool dm_border_off [[function_constant(216)]];
                    struct DmBorder { uint mask; float4 k[32]; };
                    template<typename T, typename... A>
                    inline float4 dm_sample_border(T tex, sampler base, sampler twin, constant DmBorder* border, uint bit, A... args)
                    {
                        float4 result = tex.sample(base, args...);
                        if ((!is_function_constant_defined(dm_border_off) || !dm_border_off) && (border->mask & (1u << bit)))
                            result += (tex.sample(twin, args...) - result) * border->k[bit];
                        return result;
                    }
                    """);
            }
            if (_depthSnap.Count != 0)
            {
                output.AppendLine("""
                    inline float dm_depth_snap(float z, float d, float width)
                    {
                        float lo = as_type<float>(as_type<int>(z) - 1) - width * 0x1p-20f;
                        return (z > 0.0f && d < z && d >= lo) ? d : z;
                    }
                    """);
            }
            if (_loopSites.Count != 0)
                output.AppendLine(LoopGuardSource);
            if (_sharedHalfStore)
            {
                output.AppendLine("typedef ushort __attribute__((may_alias)) DmSharedHalfWord;");
            }
            bool meshPayload = _meshMemoryId.HasValue && _shared.ContainsKey(_meshPayloadId);
            if (meshPayload)
            {
                output.AppendLine("struct DmMeshPayload { const device uint* words; uint group; uint operator[](int i) const { return i ? words[i] : group; } };");
            }
            if (_mwaBallot)
            {
                // KK_WORKAROUND_3 (KosmicKrisp's lower_ballot, docs/shader_rewrite_audit.md 19a): Apple's GPU back end answers a
                // simd_ballot reached under divergent control flow with every active lane of the SIMD group, not the lanes of the branch
                // (FB20113490; macOS 15.4-26, repaired in macOS 27). The lane-bit reduction is exact either way, so DMSH_MWA_FC
                // (dmsh_abi.h, default off: issue #3405) decides which form runs; an undefined constant folds the branch away and the
                // emitted code is simd_ballot alone. always_inline keeps the compiler from outlining the wrapper in a large shader, and the
                // lane comes by value because Apple's #2825 reads a by-reference scalar as one value for the whole group.
                output.AppendLine("constant bool dm_mwa3_fc [[function_constant(220)]];   // DMSH_MWA_FC: DM_NVN_METALWA=1 turns the ballot rewrite on");
                output.AppendLine("static inline __attribute__((always_inline)) uint dm_mwa_ballot(bool value, uint lane)");
                output.AppendLine("{");
                output.AppendLine("    if (is_function_constant_defined(dm_mwa3_fc) && dm_mwa3_fc) return simd_or(uint(value) << lane);");
                output.AppendLine("    return uint((simd_vote::vote_t)simd_ballot(value));");
                output.AppendLine("}");
            }
            if (_swizzleAdd)
            {
                output.AppendLine("inline float dm_swizzle_add(float x, float y, uint mask, uint lane)");
                output.AppendLine("{");
                output.AppendLine("#pragma clang fp contract(off) reassociate(off)");
                output.AppendLine("    uint i = (mask >> ((lane & 3u) * 2u)) & 3u;");
                output.AppendLine("    return x * float4(1, -1, 1, 0)[i] + y * float4(1, 1, -1, 1)[i];");
                output.AppendLine("}");
            }
            foreach (var (name, symbol) in _preciseArithmetic)
            {
                output.AppendLine($"inline float dm_{name}(float a, float b)");
                output.AppendLine("{");
                output.AppendLine("#pragma clang fp contract(off) reassociate(off)");
                output.AppendLine($"    return {symbol};");
                output.AppendLine("}");
            }
            if (_boundedUniform)
            {
                output.AppendLine("inline uint dm_uniform_read(constant uint4* words, uint row, uint lane, uint bytes, uint rows)");
                output.AppendLine("{");
                output.AppendLine("    bool valid = row < min(bytes >> 4, rows) && lane < 4u;");
                output.AppendLine("    uint word = words[select(0u, row, valid)][lane & 3u];");
                output.AppendLine("    return select(0u, word, valid);");
                output.AppendLine("}");
            }
            if (_boundedRead)
            {
                output.AppendLine("inline uint dm_storage_read(device const uint* words, int index, uint before, uint total)");
                output.AppendLine("{");
                output.AppendLine("    bool valid = as_type<uint>(index) + before < total;");
                output.AppendLine("    uint word = words[select(0, index, valid)];");
                output.AppendLine("    return select(0u, word, valid);");
                output.AppendLine("}");
            }
            if (_boundedRead4)
            {
                output.AppendLine("inline uint4 dm_storage_read4(device const uint* words, uint byteOffset, uint before, uint total)");
                output.AppendLine("{");
                output.AppendLine("    uint first = byteOffset >> 2;");
                output.AppendLine("    uint4 lanes = uint4(0u, 1u, 2u, 3u);");
                output.AppendLine("    uint4 wide = first + lanes;");
                output.AppendLine("    uint4 index = wide & 0x3fffffffu;");
                // Use the wrapped byte offset's word index for both the check and the load.
                output.AppendLine("    bool4 valid = (index + before) < total;");
                output.AppendLine("    uint4 safe = select(uint4(0), index, valid);");
                output.AppendLine("    uint4 loaded = uint4(words[safe.x], words[safe.y], words[safe.z], words[safe.w]);");
                output.AppendLine("    return select(uint4(0), loaded, valid);");
                output.AppendLine("}");
            }
            foreach (string atomic in _boundedAtomics)
            {
                bool signed = atomic.EndsWith("_s32", StringComparison.Ordinal);
                string word = signed ? "atomic_int" : "atomic_uint", operand = signed ? "int value" : "uint value";
                output.AppendLine($"inline uint dm_storage_{atomic}(device uint* words, int index, uint before, uint total, {operand})");
                output.AppendLine("{");
                output.AppendLine("    if (as_type<uint>(index) + before >= total) return 0u;");
                output.AppendLine($"    return {(signed ? "as_type<uint>(" : "")}atomic_fetch_{FetchName(atomic)}_explicit((device {word}*)&words[index], value, memory_order_relaxed){(signed ? ")" : "")};");
                output.AppendLine("}");
            }
            if (_nativeFloatAdd)
            {
                // The leaf is kept out of line on purpose: AGX3's GlobalISel aborts on an inlined float atomic add
                // ("cannot select"), which is why the legacy route's helper is noinline too (GitHub issue #2825).
                output.AppendLine("#ifndef DM_ATOMIC_ADD_F32\n#define DM_ATOMIC_ADD_F32\n" +
                    "static __attribute__((noinline)) uint dm_atomic_add_f32(device atomic_float* word, float value)\n" +
                    "{\n    return as_type<uint>(atomic_fetch_add_explicit(word, value, memory_order_relaxed));\n}\n#endif\n");
            }
            foreach (string space in _casSpaces)
            {
                output.AppendLine($"inline uint dm_storage_cas({space} uint* word, uint expected, uint value)");
                output.AppendLine("{");
                output.AppendLine("    uint old = expected;");
                output.AppendLine($"    while (!atomic_compare_exchange_weak_explicit(({space} atomic_uint*)word, &old, value, memory_order_relaxed, memory_order_relaxed) && old == expected) {{}}");
                output.AppendLine("    return old;");
                output.AppendLine("}");
            }
            foreach (int width in _rawVectorWidths)
            {
                // Keep word alignment without turning the vector into a packed array of scalar loads.
                output.AppendLine($"typedef uint{width} dm_uint{width}_a4 __attribute__((aligned(4)));");
                output.AppendLine($"inline uint dm_raw_load{width}(ulong address, thread uint* words)");
                output.AppendLine("{");
                output.AppendLine($"    uint{width} v = *reinterpret_cast<device const dm_uint{width}_a4*>(address);");
                    for (int i = 1; i < width; i++)
                    {
                        output.AppendLine($"    words[{i - 1}] = v[{i}];");
                    }
                output.AppendLine("    return v.x;");
                output.AppendLine("}");
            }

            if (_bufferImageLoad)
            {
                output.AppendLine("template<typename T, access A> inline vec<T, 4> dm_buffer_image_load(texture_buffer<T, A> image, uint coord, uint bias) {");
                output.AppendLine("    uint width = image.get_width();");
                output.AppendLine("    return bias <= width && coord < width - bias ? image.read(coord + bias) : vec<T, 4>(0);");
                output.AppendLine("}");
            }
            if (_bufferImageStore)
            {
                output.AppendLine("template<typename T, access A> inline void dm_buffer_image_store(texture_buffer<T, A> image, uint coord, uint bias, vec<T, 4> value) {");
                output.AppendLine("    uint width = image.get_width();");
                output.AppendLine("    if (bias <= width && coord < width - bias) image.write(value, coord + bias);");
                output.AppendLine("}");
            }
            if (_rowWrappedFetch)
            {
                output.AppendLine("inline float4 dm_row_fetch(texture2d<float> image, uint2 coord, uint lod, uint bias, uint width) {");
                output.AppendLine("    if (!width) return image.read(coord, lod);");
                output.AppendLine("    uint linear = coord.x | (coord.y << 14);");
                output.AppendLine("    if (linear >= width || linear > 0xffffffffu - bias) return float4(0);");
                output.AppendLine("    uint moved = linear + bias;");
                output.AppendLine("    return image.read(uint2(moved & 0x3fffu, moved >> 14), lod);");
                output.AppendLine("}");
            }
            foreach (var (op, element, dims, array) in _imageAtomics.Concat(
                _wideImageOps.Select(o => (o.Op, "ulong", o.Dimensions, o.Array))))
            {
                bool wide = element == "ulong";
                bool buffer = dims == 1;
                string shape = ImageShape(dims, array);
                string sizes = "image.get_width(), image.get_height()" + (dims == 3 ? ", image.get_depth()" : "");
                string layerParam = array ? ", uint layer" : "";
                string layerGuard = array ? " && layer < image.get_array_size()" : "";
                string layerArg = array ? ", layer" : "";
                string parameters = wide ? "uint lo, uint hi" : op == "cas" ? $"{element} compare, {element} value" : $"{element} value";
                string coords = buffer ? "uint coord, uint bias" : $"uint{dims} coord{layerParam}";
                output.AppendLine($"inline {(wide ? "uint" : element)} dm_image_{op}{(wide ? "64" : "")}(texture{shape}<{element}, access::read_write> image, {coords}, {parameters})");
                output.AppendLine("{");
                if (buffer)
                {
                    output.AppendLine("    uint width = image.get_width();");
                    output.AppendLine("    if (bias > width || coord >= width - bias) return 0;");
                    output.AppendLine("    coord += bias;");
                }
                else
                {
                    output.AppendLine($"    if (!(all(coord < uint{dims}({sizes})){layerGuard})) return 0;");
                }
                if (wide)
                {
                    output.AppendLine($"    image.atomic_{op}(coord{layerArg}, ulong4(as_type<ulong>(uint2(lo, hi))));");
                    output.AppendLine("    return 0u;"); // The IR can keep an unused destination for a reduction.
                }
                else if (op == "cas")
                {
                    output.AppendLine($"    {element}4 expected(compare);");
                    output.AppendLine($"    while (!image.atomic_compare_exchange_weak(coord{layerArg}, &expected, {element}4(value)) && expected.x == compare) {{}}");
                    output.AppendLine("    return expected.x;");
                }
                else
                {
                    string method = op == "exchange" ? "atomic_exchange" : $"atomic_fetch_{op}";
                    output.AppendLine($"    return image.{method}(coord{layerArg}, value).x;");
                }
                output.AppendLine("}");
            }

            List<string> args = new();
            List<MetalArgument> resources = new();
            bool captureVertex = Stage == ShaderStage.Vertex && _stageOutputs.ContainsKey("position");
            bool feedbackVertex = transformFeedback != null && transformFeedback.Any(stream => stream.Length != 0);
            if (feedbackVertex)
                output.AppendLine("struct DmFeedback { uint4 offset; uint4 args; device const uint* order; uint first, count, base_instance, pad; ulong reserved; };");
            if (captureVertex)
            {
                output.AppendLine("struct DmGeometryCapture { device uint* dst; uint4 info; uint stride; short slot[144]; };");
                output.AppendLine("inline void dm_capture_word(constant DmGeometryCapture& g, device uint* p, uint k, uint v) { short s = g.slot[k]; if (s >= 0) p[s] = v; }");
            }
            bool hasResources = _buffers.Count != 0 || _images.Count != 0;
            if (hasResources)
            {
                if (_poolKinds.ContainsValue("texture"))
                {
                    output.AppendLine("""
                        constant bool dm_pool_mark_off [[function_constant(218)]];
                        template<typename P> inline uint dm_pool_mark(constant P* p, uint i)
                        {
                            if (!is_function_constant_defined(dm_pool_mark_off) || !dm_pool_mark_off)
                            {
                                device uint* word = reinterpret_cast<device uint*>(p->seen) + (i >> 5);
                                uint bit = 1u << (i & 31u);
                                if (!(*word & bit)) atomic_fetch_or_explicit(reinterpret_cast<device atomic_uint*>(word), bit, memory_order_relaxed);
                            }
                            return i;
                        }
                        """); // DMSH_POOL_MARK_FC and dmsh_reflect.py POOL_MARK
                }
                foreach (var (name, element) in _handleTableElements.OrderBy(p => p.Key, StringComparer.Ordinal))
                {
                    string bias = _poolKinds.ContainsKey(name) && element.StartsWith("texture_buffer<", StringComparison.Ordinal) ? " uint bias;" : "";
                    output.AppendLine($"struct DmHandleTable_{name} {{ uint n;{bias} ulong seen; array<{element}, 1> e; }};");
                }
                output.AppendLine("struct spvDescriptorSetBuffer0\n{");
                foreach (BufferDefinition buffer in _buffers.Values.OrderBy(b => b.Set != 0 || !_parameters.Properties.ConstantBuffers.ContainsKey(b.Binding)).ThenBy(BufferBinding))
                {
                    // A storage slot the shader never writes is const: the compiler may keep its reads in registers (shader_rewrite_audit.md 12).
                    bool uniform = buffer.Set == 0 && _parameters.Properties.ConstantBuffers.ContainsKey(buffer.Binding);
                    string pointer = uniform ? "constant uint4*" : buffer.Set == 1 && buffer.Name == "vertex_output" ? "const volatile device uint*" :
                        _storageWrites.Contains(BufferBinding(buffer)) ? "device uint*" : "const device uint*";
                    resources.Add(new(resources.Count, BufferBinding(buffer), buffer.Name, pointer, false));
                }
                foreach (var ((binding, part), (type, name)) in _images)
                {
                    resources.Add(new(resources.Count, binding, name, type, part == 0 && _atomicImages.Contains(binding),
                        _handleTableElements.GetValueOrDefault(name), _poolKinds.GetValueOrDefault(name), part == 2));
                }
                if (_borderSamplers.Count != 0)
                {
                    foreach (var sampler in resources.Where(r => _borderSamplers.ContainsKey(r.Name)).ToArray())
                        resources.Add(sampler with { Id = resources.Count, Name = sampler.Name + "_w", BorderBit = _borderSamplers[sampler.Name] });
                    resources.Add(new(resources.Count, -1, "dm_border", "constant DmBorder*", false));
                }
                foreach (MetalArgument resource in resources)
                {
                    output.AppendLine($"    {resource.Type} {resource.Name} [[id({resource.Id})]];");
                }
                output.AppendLine("};");
                args.Add("constant spvDescriptorSetBuffer0& resources [[buffer(0)]]");
            }
            if (_threadId) args.Add("uint3 tid [[thread_position_in_threadgroup]]");
            if (_groupId) args.Add("uint3 gid [[threadgroup_position_in_grid]]");
            else if (_spillShared) args.Add("uint3 dm_tgid [[threadgroup_position_in_grid]]");
            if (_globalId) args.Add("uint3 globalId [[thread_position_in_grid]]");
            if (_spillShared)
            {
                args.Add("uint3 dm_ntg [[threadgroups_per_grid]]");
                args.Add("device uchar* dm_tg [[buffer(30)]]"); // DMSH_TG_SLOT
            }
            if (_laneId) args.Add("uint lane [[thread_index_in_simdgroup]]");
            if (_loopSites.Count != 0) args.Add("device DmLoopState& dm_loop [[buffer(28)]]"); // DMSH_LOOP_SLOT
            foreach (string name in _vertexBuiltins) args.Add($"uint {name} [[{name}]]");
            MetalInterfaceField[] inputs = InterfaceFields(_stageInputs, _perVertexInputs);
            MetalInterfaceField[] outputs = InterfaceFields(_stageOutputs);
            int Location(MetalInterfaceField field) => int.Parse(field.Attribute.AsSpan(10, field.Attribute.Length - 11));
            bool vertexPull = Stage == ShaderStage.Vertex && !_vertexLayer && inputs.Length != 0 &&
                inputs.All(f => f.Attribute.StartsWith("attribute(", StringComparison.Ordinal) &&
                    f.Type is "float4" or "uint4" or "int4");
            MetalInterfaceField[] shadowInputs = Stage == ShaderStage.Vertex && inputs.All(f =>
                f.Attribute.StartsWith("attribute(", StringComparison.Ordinal) && Location(f) < 16)
                ? inputs.Where(f => f.Type is "int4" or "uint4").Take(15).ToArray() : [];
            var vertexShadows = shadowInputs.Select((f, i) => new MetalVertexShadow(Location(f), 16 + i,
                16 + shadowInputs.Length + i <= 30 ? 16 + shadowInputs.Length + i : null, f.Type == "uint4")).ToArray();
            if (inputs.Length != 0)
            {
                EmitInterface(output, "DmStageIn", inputs);
                args.Add("DmStageIn stageIn [[stage_in]]");
            }
            if (vertexPull)
            {
                using var reader = new StreamReader(typeof(MetalGenerator).Assembly.GetManifestResourceStream("dmsh_pull.metal"));
                output.AppendLine(reader.ReadToEnd());
            }
            if (vertexShadows.Length != 0)
            {
                var fields = inputs.ToList();
                for (int i = 0; i < vertexShadows.Length; i++)
                {
                    var shadow = vertexShadows[i];
                    string name = shadowInputs[i].Name;
                    fields.Add(new(name + "_vf", "float4", $"attribute({shadow.Float})"));
                    if (shadow.Other is int other)
                        fields.Add(new(name + "_vo", shadow.SignedOther ? "int4" : "uint4", $"attribute({other})"));
                }
                EmitInterface(output, "DmShadowIn", fields.ToArray());
            }
            if (_indexedFragmentInput)
            {
                output.AppendLine("inline float dm_fragment_input(thread const DmStageIn& input, uint location, uint component)");
                output.AppendLine("{");
                output.AppendLine("    switch (location) {");
                for (int i = 0; i < Constants.MaxAttributes; i++)
                {
                    output.AppendLine($"        case {i}: return input.v{i}[component];");
                }
                output.AppendLine("        default: return 0.0f;");
                output.AppendLine("    }");
                output.AppendLine("}");
            }
            if (outputs.Length != 0) EmitInterface(output, "DmStageOut", outputs);
            bool tileSamples = _tileReads.Count != 0;
            bool tileFetch = Stage == ShaderStage.Fragment && (tileSamples || outputRemap) && outputs.Length is >= 1 and <= 4 &&
                outputs.All(f => f.Attribute.StartsWith("color(", StringComparison.Ordinal) && f.Type == "float4");
            if (tileSamples)
                output.AppendLine($"struct DmTileState {{ int fx[{_tileReads.Count}]; float4 colors[8]; }};");
            if (tileFetch)
            {
                for (int i = 0; i < _tileReads.Count; i++)
                    output.AppendLine($"constant int dm_fx{i} [[function_constant({i})]];");
                if (tileSamples)
                    for (int k = 0; k < 8; k++)
                        output.AppendLine($"constant bool dm_fb{k} [[function_constant({32 + k})]];");
                for (int j = 0; j < outputs.Length; j++)
                    for (int k = 0; k < 8; k++)
                        output.AppendLine($"constant bool dm_om{j}_{k} [[function_constant({64 + 8 * j + k})]];");
                output.AppendLine("struct DmTileStageOut\n{");
                for (int k = 0; k < 8; k++)
                    for (int j = 0; j < outputs.Length; j++)
                        output.AppendLine($"    float4 c{j}_{k} [[color({k}), function_constant(dm_om{j}_{k})]];");
                output.AppendLine("};");
            }
            bool typedOutput = Stage == ShaderStage.Fragment &&
                _stageOutputs.Values.Any(f => f.Attribute.StartsWith("color(", StringComparison.Ordinal));
            MetalInterfaceField[] blendOutputs = Stage == ShaderStage.Fragment
                ? outputs.Where(f => f.Type == "float4" && f.Attribute.StartsWith("color(", StringComparison.Ordinal)).ToArray()
                : Array.Empty<MetalInterfaceField>();
            if (blendOutputs.Length != 0)
            {
                EmitBlendFixup(output);
                args.Add("constant DmBlendState& blend [[buffer(28)]]"); // DMSH_BLEND_BUFFER
            }
            bool dualOutput = typedOutput &&
                _stageOutputs.TryGetValue("color0", out var primary) &&
                _stageOutputs.TryGetValue("color1", out var secondary) &&
                (primary.Type & ~AggregateType.ElementTypeMask) == (secondary.Type & ~AggregateType.ElementTypeMask);
            List<(string Type, string Name, string Attribute, string Gate)> logicArgs = new();
            string typedStores = typedOutput ? EmitTypedFragmentInterface(output, dualOutput, logicArgs) : "";
            MetalInterfaceField alphaOutput = Stage == ShaderStage.Fragment
                ? outputs.FirstOrDefault(field => field.Attribute == "color(0)" && field.Type == "float4")
                : null;
            if (alphaOutput != null)
            {
                output.AppendLine(AlphaTestSource);
                if (typedOutput)
                {
                    output.AppendLine("constant bool dm_alpha_on [[function_constant(232)]];"); // DMSH_TYPED_ALPHA_FC
                    output.AppendLine("constant bool dm_has_alpha = is_function_constant_defined(dm_alpha_on) && dm_alpha_on;");
                }
            }

            output.AppendLine("struct DmContext\n{");
            List<string> state = new();
            if (_tileReads.Count != 0)
            {
                output.AppendLine("    thread const DmTileState* tile;");
                state.Add("nullptr");
            }
            if (_loopSites.Count != 0)
            {
                output.AppendLine("    device DmLoopState* loop;");
                state.Add("&dm_loop");
            }
            if (hasResources)
            {
                output.AppendLine("    constant spvDescriptorSetBuffer0* resources;");
                state.Add("&resources");
            }
            if (_threadId)
            {
                output.AppendLine("    uint3 tid;");
                state.Add("tid");
            }
            if (_groupId)
            {
                output.AppendLine("    uint3 gid;");
                state.Add("gid");
            }
            if (_globalId)
            {
                output.AppendLine("    uint3 globalId;");
                state.Add("globalId");
            }
            if (_laneId)
            {
                output.AppendLine("    uint lane;");
                state.Add("lane");
            }
            foreach (string name in _vertexBuiltins)
            {
                output.AppendLine($"    uint {name};");
                state.Add(name);
            }
            if (_stageInputs.Count != 0)
            {
                output.AppendLine("    DmStageIn stageIn;");
                state.Add("stageIn");
            }
            if (_stageOutputs.Count != 0)
            {
                output.AppendLine("    DmStageOut stageOut;");
                state.Add("{}");
            }
            if (_privatePointSize)
            {
                output.AppendLine("    float pointSize;");
                state.Add("1.0f");
            }
            if (_vertexViewportMask)
            {
                output.AppendLine("    int viewportMask;");
                state.Add("1");
            }
            foreach (var (id, memory) in _shared)
            {
                if (meshPayload && id == _meshPayloadId)
                {
                    output.AppendLine($"    DmMeshPayload shared{id};");
                    state.Add("payload");
                    continue;
                }
                output.AppendLine($"    {SharedSpace(id)} {TypeName(memory.Type & AggregateType.ElementTypeMask)}* shared{id};");
                state.Add($"shared{id}");
            }
            foreach (var (id, memory) in _private)
            {
                output.AppendLine($"    thread {TypeName(memory.Type & ~AggregateType.Array)}* local{id};");
                state.Add((memory.Type & AggregateType.Array) != 0 ? $"local{id}" : $"&local{id}");
            }
            output.AppendLine("};");
            for (int i = 1; i < _functions.Count; i++) output.AppendLine(Signature(i) + ";");
            for (int i = 1; i < _functions.Count; i++)
            {
                output.AppendLine(Signature(i)).AppendLine("{").Append(bodies[i]).AppendLine("}");
            }

            ShaderDefinitions def = _parameters.Definitions;
            if (_meshMemoryId.HasValue)
            {
                if (inputs.Length != 0 || outputs.Length != 0 || _vertexBuiltins.Count != 0 ||
                    _shared.Keys.Any(id => id != _meshMemoryId.Value && id != _meshPayloadId))
                {
                    throw Unsupported("mesh body with raster interface or additional threadgroup memory");
                }
                string space = SharedSpace(_meshMemoryId.Value);
                int id = _meshMemoryId.Value;
                List<string> bodyArgs = new();
                if (hasResources) bodyArgs.Add("constant spvDescriptorSetBuffer0& resources");
                if (_threadId) bodyArgs.Add("uint3 tid");
                if (_groupId) bodyArgs.Add("uint3 gid");
                if (_laneId) bodyArgs.Add("uint lane");
                bodyArgs.Add($"{space} uint* shared{id}");
                if (meshPayload) bodyArgs.Add("DmMeshPayload payload");
                output.AppendLine($"inline void dm_stage_body({string.Join(", ", bodyArgs)})");
                output.AppendLine("{");
                EmitPrivateState();
                output.Append(bodies[0]).AppendLine("}");
                reflection = new("main0", null, resources.ToArray(), inputs, outputs,
                    new(hasResources, _threadId, _groupId, _laneId, meshPayload),
                    FixedUniformBytes: _fixedUniformBytes, DriverReads: DriverReads());
                return output.ToString();
            }
            if (Stage == ShaderStage.Compute)
            {
                int threads = checked(def.ComputeLocalSizeX * def.ComputeLocalSizeY * def.ComputeLocalSizeZ);
                // The size goes on the kernel only where a threadgroup of it can be refused. On the GPUs without
                // Dynamic Caching (applegpu_g13* / g14*: the M1, the M2 and their iPhone contemporaries) a pipeline
                // allows fewer threads the more registers its kernel takes, down to 384 at the most a thread can
                // have, so a bigger kernel must be fitted to its size. At or below 384 no register count refuses it
                // and the attribute only changes the code of a kernel that already fits: measured on the 257 compute
                // kernels of Tears of the Kingdom, every one of 1 to 256 threads, whose pipelines without the
                // attribute allow 384 to 1,024 threads, all over their own size. Past Metal's limit the attribute
                // would name a size no device allows (dmsh_rewrite.py max_threads, same rule).
                if (threads > AlwaysFitsThreads && threads <= MaxThreadgroupThreads)
                    output.AppendLine($"[[max_total_threads_per_threadgroup({threads})]]");
            }
            if (Stage == ShaderStage.Vertex && !_stageOutputs.ContainsKey("position")) throw Unsupported("vertex shader without position");
            string qualifier = Stage switch { ShaderStage.Vertex => "vertex", ShaderStage.Fragment => "fragment", _ => "kernel" };
            string returnType = _stageOutputs.Count == 0 ? "void" : "DmStageOut";
            if (_stageOutputs.Count != 0 || feedbackVertex)
            {
                output.AppendLine($"{(_tileReads.Count != 0 ? "__attribute__((always_inline)) " : "")}inline void dm_stage_body(thread DmContext& ctx)");
                output.AppendLine("{").Append(bodies[0]).AppendLine("}");
            }
            void EmitPrivateState()
            {
                foreach (var (id, memory) in _private)
                {
                    string size = (memory.Type & AggregateType.Array) != 0 ? $"[{memory.ArrayLength}]" : "";
                    string init = memory.ZeroInit ? " = {}" : "";
                    output.AppendLine($"    {TypeName(memory.Type & ~AggregateType.Array)} local{id}{size}{init};");
                }
                output.AppendLine($"    DmContext ctx = {{{string.Join(", ", state)}}};");
            }
            // Pool tracking is a host side effect. Its early entry is selected only when
            // the draw does not use alpha testing, alpha-to-coverage or another variant.
            // A shader that may discard takes the entry as well, marked read-only: early tests
            // can count a discarded fragment or update its attachments before the discard, so
            // the host uses this entry only where a read-only depth comparison can reject the
            // fragment, stencil is off and no occlusion report can see what was discarded.
            bool poolEarly = Stage == ShaderStage.Fragment && !def.EarlyZForce &&
                _poolKinds.ContainsValue("texture") && !_writesDevice &&
                !_stageOutputs.ContainsKey("depth") && !_stageOutputs.ContainsKey("sampleMask");
            bool poolEarlyReadOnly = poolEarly && _mayDiscard;
            void EmitEntry(string name, bool remapDepth, bool typed = false, bool alpha = false, bool discard = false, bool capture = false,
                bool feedback = false, bool tile = false, bool pull = false, bool shadow = false)
            {
                if (Stage == ShaderStage.Fragment && (def.EarlyZForce || name == "main0_early"))
                {
                    output.AppendLine("[[early_fragment_tests]]");
                }
                string parameters = string.Join(", ", args);
                if (pull)
                {
                    var pullArgs = args.Where(a => a != "DmStageIn stageIn [[stage_in]]").ToList();
                    foreach (string builtin in new[] { "vertex_id", "instance_id", "base_instance" })
                        if (!_vertexBuiltins.Contains(builtin))
                            pullArgs.Add($"uint {builtin} [[{builtin}]]");
                    pullArgs.Add("constant dm_vlayout& dm_lay [[buffer(16)]]");
                    parameters = string.Join(", ", pullArgs);
                }
                if (shadow)
                    parameters = string.Join(", ", args.Select(a => a == "DmStageIn stageIn [[stage_in]]"
                        ? "DmShadowIn shadowIn [[stage_in]]" : a));
                if (tile && tileSamples)
                    parameters = string.Join(", ", args.Concat(Enumerable.Range(0, 8)
                        .Select(k => $"float4 fb{k} [[color({k}), function_constant(dm_fb{k})]]")));
                if (capture || feedback)
                {
                    List<string> captureArgs = new(args);
                    foreach (string builtin in new[] { "vertex_id", "instance_id" })
                        if (!_vertexBuiltins.Contains(builtin))
                            captureArgs.Add($"uint {builtin} [[{builtin}]]");
                    if (capture)
                        captureArgs.Add("constant DmGeometryCapture& geom [[buffer(13)]]");
                    if (feedback)
                    {
                        for (int stream = 0; stream < transformFeedback.Length; stream++)
                            if (transformFeedback[stream].Length != 0)
                                captureArgs.Add($"device uint* tf{stream} [[buffer({8 + stream})]]");
                        captureArgs.Add("constant DmFeedback& tf [[buffer(14)]]");
                    }
                    parameters = string.Join(", ", captureArgs);
                }
                if (typed)
                {
                    foreach (var (type, argument, attribute, gate) in logicArgs)
                    {
                        if (parameters.Length != 0) parameters += ", ";
                        parameters += $"{type} {argument} [[{attribute}, function_constant({gate})]]";
                    }
                }
                if (alpha || typed && alphaOutput != null)
                {
                    if (parameters.Length != 0) parameters += ", ";
                    parameters += typed
                        ? "constant DmAlphaState& alpha [[buffer(30), function_constant(dm_has_alpha)]]"
                        : "constant DmAlphaState& alpha [[buffer(30)]]"; // DMSH_ALPHA_BUFFER
                }
                output.AppendLine($"{qualifier} {(discard || capture || feedback ? "void" : tile ? "DmTileStageOut" : typed ? "DmTypedStageOut" : returnType)} {name}({parameters})");
                output.AppendLine("{");
                if (pull)
                {
                    output.AppendLine("    DmStageIn stageIn;");
                    foreach (var f in inputs)
                        output.AppendLine($"    stageIn.{f.Name} = as_type<{f.Type}>(dm_fetch(dm_lay, {Location(f)}u, vertex_id, instance_id, base_instance));");
                }
                if (shadow)
                {
                    output.AppendLine("    DmStageIn stageIn;");
                    foreach (var f in inputs)
                    {
                        int i = Array.IndexOf(shadowInputs, f);
                        string v = $"shadowIn.{f.Name}";
                        if (i >= 0)
                        {
                            v += $" | as_type<{f.Type}>(shadowIn.{f.Name}_vf)";
                            if (vertexShadows[i].Other.HasValue)
                                v += $" | as_type<{f.Type}>(shadowIn.{f.Name}_vo)";
                        }
                        output.AppendLine($"    stageIn.{f.Name} = {v};");
                    }
                }
                if (capture)
                {
                    output.AppendLine("    uint v = vertex_id - geom.info.x, i = instance_id - geom.info.z;");
                    output.AppendLine("    if (v >= geom.info.y || i >= geom.info.w) return;");
                    output.AppendLine("    device uint* dst = geom.dst + (ulong(i) * geom.info.y + v) * geom.stride;");
                }
                if (feedback && GeometryReader)
                {
                    output.AppendLine("    uint dm_geometry_linear = (instance_id - tf.base_instance) * tf.count + vertex_id - tf.first;");
                    output.AppendLine("    if (dm_geometry_linear >= tf.args.x) return;");
                    output.AppendLine("    vertex_id = tf.order[dm_geometry_linear];");
                }
                int sharedOffset = 0;
                if (_spillShared)
                {
                    string gid = _groupId ? "gid" : "dm_tgid";
                    output.AppendLine($"    ulong dm_tgbase = ((ulong({gid}.z) * dm_ntg.y + {gid}.y) * dm_ntg.x + {gid}.x) * {sharedBytes}ul;");
                }
                foreach (var (id, memory) in _shared)
                {
                    string type = TypeName(memory.Type & AggregateType.ElementTypeMask);
                    if (_spillShared)
                    {
                        output.AppendLine($"    device {type}* shared{id} = (device {type}*)(dm_tg + dm_tgbase + {sharedOffset});");
                        sharedOffset += SharedBytes(memory);
                    }
                    else
                    {
                        output.AppendLine($"    threadgroup {type} shared{id}[{memory.ArrayLength}];");
                    }
                }
                EmitPrivateState();
                if (tile && tileSamples)
                {
                    output.AppendLine($"    DmTileState tile = {{{{{string.Join(", ", Enumerable.Range(0, _tileReads.Count).Select(i => $"dm_fx{i}"))}}}, {{}}}};");
                    for (int k = 0; k < 8; k++)
                        output.AppendLine($"    if (dm_fb{k}) tile.colors[{k}] = fb{k};");
                    output.AppendLine("    ctx.tile = &tile;");
                }
                if (_stageOutputs.Count == 0)
                {
                    if (feedback) output.AppendLine("    dm_stage_body(ctx);");
                    else output.Append(bodies[0]);
                }
                else
                {
                    if (Stage == ShaderStage.Vertex)
                    {
                        foreach (var field in outputs.Where(f => f.Attribute.StartsWith("user(locn", StringComparison.Ordinal)))
                        {
                            output.AppendLine($"    ctx.stageOut.{field.Name}.w = 1.0f;");
                        }
                    }
                    output.AppendLine("    dm_stage_body(ctx);");
                    if (discard || capture || feedback)
                    {
                        if (capture) EmitCaptureWords(output);
                        if (feedback) EmitFeedbackWords(output, transformFeedback);
                        output.AppendLine("}");
                        return;
                    }
                    if (alpha || typed && alphaOutput != null)
                    {
                        string enabled = typed ? "dm_has_alpha && " : "";
                        output.AppendLine($"    if ({enabled}!dm_alpha_pass(ctx.stageOut.{alphaOutput.Name}.w, alpha)) discard_fragment();");
                    }
                    if (remapDepth)
                    {
                        output.AppendLine("    ctx.stageOut.position.z = fma(ctx.stageOut.position.z, 0.5f, ctx.stageOut.position.w * 0.5f);");
                    }
                    if (_vertexViewportMask)
                    {
                        output.AppendLine("    if ((ctx.viewportMask & 1) == 0) ctx.stageOut.position = float4(2.0f, 0.0f, 0.0f, 1.0f);");
                    }
                    if (!typed)
                    {
                        foreach (var field in blendOutputs)
                        {
                            int color = field.Attribute[6] - '0';
                            output.AppendLine($"    ctx.stageOut.{field.Name} = dm_blend_color(ctx.stageOut.{field.Name}, blend, {color}u);");
                        }
                    }
                    if (typed)
                    {
                        output.AppendLine("    DmStageOut value = ctx.stageOut;");
                        output.AppendLine("    DmTypedStageOut result = {};");
                        output.Append(typedStores).AppendLine("    return result;");
                    }
                    else if (tile)
                    {
                        output.AppendLine("    DmTileStageOut result = {};");
                        for (int j = 0; j < outputs.Length; j++)
                            for (int k = 0; k < 8; k++)
                                output.AppendLine($"    if (dm_om{j}_{k}) result.c{j}_{k} = ctx.stageOut.{outputs[j].Name};");
                        output.AppendLine("    return result;");
                    }
                    else
                    {
                        output.AppendLine("    return ctx.stageOut;");
                    }
                }
                if (feedback) EmitFeedbackWords(output, transformFeedback);
                output.AppendLine("}");
            }
            reflection = new("main0", Stage == ShaderStage.Vertex ? "main0_z" : null, resources.ToArray(), inputs, outputs,
                EntryTyped: typedOutput ? "main0_u" : null, BlendFixup: blendOutputs.Length != 0,
                MayDiscard: _mayDiscard, FixedUniformBytes: _fixedUniformBytes, DriverReads: DriverReads(),
                ThreadgroupSpillBytes: _spillShared ? sharedBytes : 0, LoopSites: _loopSites.Values.ToArray(),
                EntryAlpha: alphaOutput != null ? "main0_a" : null, EntryEarly: poolEarly ? "main0_early" : null,
                EarlyReadOnly: poolEarlyReadOnly,
                EntryTypedDual: dualOutput, EntryTypedLogic: typedOutput,
                EntryDiscard: Stage == ShaderStage.Vertex && _writesDevice ? "main0_discard" : null,
                EntryGeometryCapture: captureVertex ? "main0_gs" : null,
                EntryTransformFeedback: feedbackVertex ? "main0_tf" : null, ViewportMask: _vertexViewportMask,
                FarPlane: _farPlane && !_vertexViewportMask,
                ScreenLocations: _screenLocations,
                TileFetch: tileFetch ? new(_tileReads.ToArray(), _otherTextureReads.Order(StringComparer.Ordinal).ToArray()) : null,
                VertexPull: vertexPull, VertexShadows: vertexShadows, FirstStores: _firstStores.Values.ToArray());
            EmitEntry(reflection.Entry, remapDepth: reflection.EntryZeroDepth != null);
            if (reflection.EntryEarly != null) EmitEntry(reflection.EntryEarly, remapDepth: false);
            if (reflection.EntryZeroDepth != null) EmitEntry(reflection.EntryZeroDepth, remapDepth: false);
            if (reflection.EntryTyped != null) EmitEntry(reflection.EntryTyped, remapDepth: false, typed: true);
            if (reflection.EntryAlpha != null) EmitEntry(reflection.EntryAlpha, remapDepth: false, alpha: true);
            if (reflection.EntryDiscard != null) EmitEntry(reflection.EntryDiscard, remapDepth: false, discard: true);
            if (reflection.EntryGeometryCapture != null) EmitEntry(reflection.EntryGeometryCapture, remapDepth: false, capture: true);
            if (reflection.EntryTransformFeedback != null) EmitEntry(reflection.EntryTransformFeedback, remapDepth: false, feedback: true);
            if (tileFetch) EmitEntry("main0_f", remapDepth: false, tile: true);
            if (vertexPull)
            {
                EmitEntry("main0_p", remapDepth: true, pull: true);
                EmitEntry("main0_z_p", remapDepth: false, pull: true);
            }
            if (vertexShadows.Length != 0)
            {
                EmitEntry("main0_v", remapDepth: true, shadow: true);
                EmitEntry("main0_z_v", remapDepth: false, shadow: true);
            }
            return output.ToString();
        }

        private void EmitFeedbackWords(StringBuilder output, (int Location, int Components)[][] streams)
        {
            output.AppendLine(GeometryReader ? "    uint linear = dm_geometry_linear;" :
                "    uint linear = (instance_id - tf.base_instance) * tf.count + vertex_id - tf.first;");
            output.AppendLine("    if (linear >= tf.args.x) return;");
            for (int stream = 0; stream < streams.Length; stream++)
            {
                if (streams[stream].Length == 0) continue;
                int stride = streams[stream].Sum(x => x.Components);
                output.AppendLine($"    device uint* dst{stream} = tf{stream} + tf.offset[{stream}] / 4u + linear * {stride}u;");
                int word = 0;
                foreach (var (location, count) in streams[stream])
                {
                    for (int component = 0; component < count; component++)
                    {
                        string value = _stageOutputs.ContainsKey($"v{location}") ? $"as_type<uint>(ctx.stageOut.v{location}[{component}])" :
                            component == 3 ? "0x3f800000u" : "0u";
                        output.AppendLine($"    dst{stream}[{word++}] = {value};");
                    }
                }
            }
        }

        private void EmitCaptureWords(StringBuilder output)
        {
            for (int word = 0; word < 144; word++)
            {
                string value = word switch
                {
                    < 4 => $"ctx.stageOut.position[{word}]",
                    4 when _privatePointSize => "ctx.pointSize",
                    4 when _stageOutputs.ContainsKey("pointSize") => "ctx.stageOut.pointSize",
                    >= 5 and <= 12 when _stageOutputs.ContainsKey("clipDistance") => $"ctx.stageOut.clipDistance[{word - 5}]",
                    13 when _stageOutputs.ContainsKey("layer") => "ctx.stageOut.layer",
                    >= 16 when _stageOutputs.ContainsKey($"v{(word - 16) / 4}") => $"ctx.stageOut.v{(word - 16) / 4}[{word % 4}]",
                    _ => null,
                };
                string bits = value != null ? $"as_type<uint>({value})" :
                    word == 4 || word >= 19 && word % 4 == 3 ? "0x3f800000u" : "0u";
                output.AppendLine($"    dm_capture_word(geom, dst, {word}, {bits});");
            }
        }

        // Same state layout and compare functions as dmsh_alpha.py.
        private const string AlphaTestSource = """
            struct DmAlphaState { uint func; float ref; };
            static inline bool dm_alpha_pass(float a, constant DmAlphaState& s)
            {
                switch (s.func)
                {
                    case 1u: return false;
                    case 2u: return a < s.ref;
                    case 3u: return a == s.ref;
                    case 4u: return a <= s.ref;
                    case 5u: return a > s.ref;
                    case 6u: return a != s.ref;
                    case 7u: return a >= s.ref;
                    default: return true;
                }
            }
            """;

        private static void EmitBlendFixup(StringBuilder output)
        {
            // Same draw-state ABI and arithmetic as the legacy blend_zero lowering.
            output.AppendLine("struct DmBlendState { uint zero; uint round; };");
            output.AppendLine("constant bool dm_blend_off [[function_constant(217)]];"); // DMSH_BLEND_OFF_FC
            output.AppendLine("inline float4 dm_blend_color(float4 c, constant DmBlendState& state, uint color)");
            output.AppendLine("{");
            output.AppendLine("    if (is_function_constant_defined(dm_blend_off) && dm_blend_off) return c;");
            output.AppendLine("    uint zero = (state.zero >> (2u * color)) & 3u;"); // DMSH_BLEND_ZERO_BITS
            output.AppendLine("    if ((zero == 1u && c.w == 0.0f) || (zero == 2u && c.w == 1.0f))");
            output.AppendLine("        c.xyz = select(c.xyz, float3(0.0f), (as_type<uint3>(c.xyz) & uint3(0x7f800000u)) == uint3(0x7f800000u));");
            output.AppendLine("    uint roundMode = (state.round >> (3u * color)) & 7u;"); // DMSH_BLEND_ROUND_BITS
            output.AppendLine("    if (roundMode == 0u) return c;");
            output.AppendLine("    if (roundMode == 4u)"); // DMSH_ROUND_F16
            output.AppendLine("    {");
            output.AppendLine("        uint4 bits = as_type<uint4>(c);");
            output.AppendLine("        uint4 exponent = (bits >> 23u) & 0xffu, sign = bits & 0x80000000u;");
            // Keep the mantissa bits representable in half, including on the subnormal grid.
            output.AppendLine("        uint4 truncated = bits & ~((uint4(1u) << (126u - clamp(exponent, 103u, 113u))) - 1u);");
            output.AppendLine("        truncated = select(truncated, sign, exponent < 103u);");
            output.AppendLine("        truncated = select(truncated, sign | 0x477fe000u, exponent > 142u);");
            output.AppendLine("        return as_type<float4>(select(truncated, bits, exponent == 255u));");
            output.AppendLine("    }");
            output.AppendLine("    float4 scale = roundMode == 1u ? float4(255.0f) : (roundMode == 2u ? float4(65535.0f) : float4(1023.0f, 1023.0f, 1023.0f, 3.0f));");
            output.AppendLine("    return rint(precise::clamp(c, 0.0f, 1.0f) * scale) / scale;");
            output.AppendLine("}");
        }

        // Same state layout and normalized conversion as dmsh_logic.py.
        private const string LogicSource = """
            struct DmLogicState { uint op; uint pad0, pad1, pad2; uint4 mask[8]; };
            static inline uint4 dm_logic(uint4 s, uint4 d, constant DmLogicState& l, uint n)
            {
                uint4 r;
                switch (l.op)
                {
                    case 0u: r = uint4(0u); break;
                    case 1u: r = s & d; break;
                    case 2u: r = s & ~d; break;
                    case 4u: r = ~s & d; break;
                    case 5u: r = d; break;
                    case 6u: r = s ^ d; break;
                    case 7u: r = s | d; break;
                    case 8u: r = ~(s | d); break;
                    case 9u: r = ~(s ^ d); break;
                    case 10u: r = ~d; break;
                    case 11u: r = s | ~d; break;
                    case 12u: r = ~s; break;
                    case 13u: r = ~s | d; break;
                    case 14u: r = ~(s & d); break;
                    case 15u: r = uint4(~0u); break;
                    default: r = s; break;
                }
                return r & l.mask[n];
            }
            static inline float4 dm_logic_norm(float4 s, float4 d, constant DmLogicState& l, uint n)
            {
                if (all(l.mask[n] == uint4(0u))) return s;
                float4 scale = float4(l.mask[n]);
                return float4(dm_logic(uint4(floor(saturate(s) * scale + 0.5f)),
                                       uint4(floor(saturate(d) * scale + 0.5f)), l, n)) / scale;
            }
            """;

        private string EmitTypedFragmentInterface(StringBuilder output, bool dual,
            List<(string Type, string Name, string Attribute, string Gate)> logicArgs)
        {
            // Match DMSH_UINT_FC and DMSH_SINT_FC in dmsh_abi.h.
            const int uintConstant = 208, sintConstant = 224;
            StringBuilder members = new(), stores = new();
            if (dual)
            {
                output.AppendLine("constant bool dm_dual_on [[function_constant(234)]];"); // DMSH_TYPED_DUAL_FC
                output.AppendLine("constant bool dm_dual = is_function_constant_defined(dm_dual_on) && dm_dual_on;");
            }
            output.AppendLine(LogicSource);
            output.AppendLine("constant bool dm_logic_on [[function_constant(233)]];"); // DMSH_TYPED_LOGIC_FC
            output.AppendLine($"constant bool dm_has_logic = is_function_constant_defined(dm_logic_on) && dm_logic_on{(dual ? " && !dm_dual" : "")};");
            logicArgs.Add(("constant DmLogicState&", "logic", "buffer(29)", "dm_has_logic")); // DMSH_LOGIC_BUFFER
            foreach (var (name, (type, attribute)) in _stageOutputs)
            {
                if (!attribute.StartsWith("color(", StringComparison.Ordinal))
                {
                    members.AppendLine($"    {TypeName(type)} {name} [[{attribute}]];");
                    stores.AppendLine($"    result.{name} = value.{name};");
                    continue;
                }

                int n = attribute[6] - '0';
                string regular = dual ? " && !dm_dual" : "";
                output.AppendLine($"constant bool dm_uint{n} [[function_constant({uintConstant + n})]];");
                output.AppendLine($"constant bool dm_sint{n} [[function_constant({sintConstant + n})]];");
                output.AppendLine($"constant bool dm_ui{n} = dm_uint{n}{regular};");
                output.AppendLine($"constant bool dm_si{n} = dm_sint{n}{regular};");
                output.AppendLine($"constant bool dm_fp{n} = !dm_ui{n} && !dm_si{n}{(n == 0 ? "" : regular)};");
                output.AppendLine($"constant bool dm_read{n} [[function_constant({200 + n})]];"); // DMSH_LOGIC_FC
                foreach (var (element, suffix) in new[] { (AggregateType.U32, "ui"), (AggregateType.S32, "si"), (AggregateType.FP32, "fp") })
                {
                    AggregateType variant = (type & ~AggregateType.ElementTypeMask) | element;
                    string msl = TypeName(variant);
                    string value = type == variant ? $"value.{name}" : $"as_type<{msl}>(value.{name})";
                    if (type == (AggregateType.FP32 | AggregateType.Vector4) && element == AggregateType.FP32)
                    {
                        value = $"dm_blend_color({value}, blend, {n}u)";
                    }
                    members.AppendLine($"    {msl} {name}_{suffix} [[{attribute}, function_constant(dm_{suffix}{n})]];");
                    stores.AppendLine($"    if (dm_{suffix}{n}) result.{name}_{suffix} = {value};");
                    if (element != AggregateType.S32)
                    {
                        bool integer = element == AggregateType.U32;
                        string scalar = integer ? "uint" : "float";
                        string gate = $"dm_fetch_{suffix}{n}", fetch = $"dm_dst_{suffix}{n}";
                        output.AppendLine($"constant bool {gate} = dm_has_logic && dm_read{n} && dm_{suffix}{n};");
                        logicArgs.Add(($"{scalar}4", fetch, attribute, gate));
                        int width = msl.Length == scalar.Length ? 1 : msl[^1] - '0';
                        string padding = string.Concat(Enumerable.Repeat(integer ? ", 0u" : ", 0.0f", 4 - width));
                        string swizzle = width == 4 ? "" : "." + "xyzw"[..width];
                        string member = $"result.{name}_{suffix}";
                        stores.AppendLine($"    if ({gate}) {member} = {(integer ? "dm_logic" : "dm_logic_norm")}({scalar}4({member}{padding}), {fetch}, logic, {n}u){swizzle};");
                    }
                }
                if (dual && n == 1)
                {
                    AggregateType variant = (type & ~AggregateType.ElementTypeMask) | AggregateType.FP32;
                    string msl = TypeName(variant);
                    string value = type == variant ? $"value.{name}" : $"as_type<{msl}>(value.{name})";
                    members.AppendLine($"    {msl} {name}_dual [[color(0), index(1), function_constant(dm_dual)]];");
                    stores.AppendLine($"    if (dm_dual) result.{name}_dual = {value};");
                }
            }
            output.AppendLine("struct DmTypedStageOut\n{").Append(members).AppendLine("};");
            return stores.ToString();
        }

        private static MetalInterfaceField[] InterfaceFields(
            SortedDictionary<string, (AggregateType Type, string Attribute)> fields, HashSet<string> perVertex = null) =>
            fields.Select(f => new MetalInterfaceField(f.Key,
                f.Value.Attribute == "clip_distance" ? "float[8]" :
                perVertex?.Contains(f.Key) == true ? "vertex_value<float4>" : TypeName(f.Value.Type), f.Value.Attribute)).ToArray();

        private static void EmitInterface(StringBuilder output, string name, MetalInterfaceField[] fields)
        {
            output.AppendLine($"struct {name}\n{{");
            foreach (var (field, type, attribute) in fields)
            {
                output.AppendLine(attribute == "clip_distance" ? $"    float {field} [[clip_distance]] [8];" : $"    {type} {field} [[{attribute}]];");
            }
            output.AppendLine("};");
        }

        private string Signature(int index)
        {
            StructuredFunction function = _functions[index];
            List<string> args = new() { "DmContext ctx" };
            for (int i = 0; i < function.InArguments.Length; i++)
            {
                // Metal can lose the lane-varying shuffle value across nested noinline mesh calls.
                string qualifier = i == 0 && _subgroupFunctions.Contains(function) &&
                    function.Name is "Shuffle" or "ShuffleDown" or "ShuffleUp" or "ShuffleXor"
                    ? "thread const " : "";
                string reference = qualifier.Length != 0 ? "&" : "";
                args.Add($"{qualifier}{TypeName(function.InArguments[i])}{reference} a{i}");
            }
            foreach (AggregateType type in function.OutArguments) args.Add($"thread {TypeName(type)}& a{args.Count - 1}");
            // Apple can crash when inlining mesh helpers that read subgroup values.
            string attribute = _subgroupFunctions.Contains(function) ? "__attribute__((noinline)) " : "";
            if (NativeHmma(function))
            {
                args.Add("thread simdgroup_half8x8 (&am)[4]");
                args.Add($"thread simdgroup_half8x8 (&acc)[{TensorPass.Slots * 2}]");
                args.Add($"thread simdgroup_half8x8 (&dk)[{TensorPass.KeepSlots * 2}]");
                attribute = "__attribute__((always_inline)) ";
            }
            return $"{attribute}{TypeName(function.ReturnType)} dm_func{index}({string.Join(", ", args)})";
        }

        private (string, AggregateType) Call(AstOperation op)
        {
            int index = Constant(op.GetSource(0));
            if (index <= 0 || index >= _functions.Count) throw Unsupported($"function {index}");
            StructuredFunction callee = _functions[index];
            int inputs = callee.InArguments.Length;
            if (op.SourcesCount != 1 + inputs + callee.OutArguments.Length) throw Unsupported("function argument count");
            List<string> args = new() { "ctx" };
            for (int i = 0; i < inputs; i++) args.Add(As(op.GetSource(i + 1), callee.InArguments[i]));
            for (int i = 0; i < callee.OutArguments.Length; i++)
            {
                var (name, type) = LValue(op.GetSource(inputs + i + 1));
                if (type != callee.OutArguments[i]) throw Unsupported("out argument type");
                args.Add(name);
            }
            if (NativeHmma(callee))
            {
                args.Add("dm_hmma_a");
                args.Add("dm_hmma_acc");
                args.Add("dm_hmma_keep");
            }
            return ($"dm_func{index}({string.Join(", ", args)})", callee.ReturnType);
        }

        private (string, AggregateType) LValue(IAstNode node) => node switch
        {
            AstOperand { Type: OperandType.LocalVariable } local => (_locals[local], local.VarType),
            AstOperand { Type: OperandType.Argument } arg => ($"a{arg.Value}", _function.GetArgumentType(arg.Value)),
            _ => throw Unsupported("assignment destination"),
        };

        // A vertex program that stores one value into position's z and w puts every fragment of what it draws at the
        // viewport's far value, which Apple's rasterizer fills up to one step short of it, so the host pins those draws
        // with a constant depth bias and depth clamping (docs/reference/rendering.md, "Depth on the far plane";
        // nvn_mtl.m draw reads the reflection's raster.far). The legacy route finds this in SPIRV-Cross's text
        // (dmsh_reflect.py far_plane, docs/shader_rewrite_audit.md C); here it is proved on the structured AST: the
        // last store of each of the two components of a program that cannot branch, both one constant word other than
        // zero or one local written once. Direct stores position component by component only (StageIo refuses a
        // whole-vector store of it), and the entry's own depth remap keeps z = w, so neither needs a special case; a
        // component the program never stores keeps the entry's fill of 0, 0, 0, 1, which is not the far plane.
        private bool StoresOneValueInPositionDepthAndW()
        {
            IAstNode depth = null, w = null;
            foreach (IAstNode node in _functions[0].MainBlock)
            {
                if (node is AstBlock)
                {
                    return false;   // a store inside a branch is not the one that reaches the rasterizer
                }
                if (node is AstOperation { Inst: Instruction.Return })
                {
                    // What is stored by here is what draws: after a return nothing runs.
                    return depth != null && w != null && SamePositionValue(depth, w);
                }
                if (node is not AstOperation { Inst: Instruction.Store, StorageKind: StorageKind.Output } store ||
                    store.GetSource(0) is not AstOperand { Type: OperandType.Constant } io ||
                    (IoVariable)io.Value != IoVariable.Position)
                {
                    continue;
                }
                if (store.SourcesCount != 3 || store.GetSource(1) is not AstOperand { Type: OperandType.Constant } component ||
                    (uint)component.Value > 3)
                {
                    return false;   // not one fixed component: what it writes is not pinned
                }
                if (component.Value == 2) depth = store.GetSource(2);
                else if (component.Value == 3) w = store.GetSource(2);
            }
            // A callee that writes position at all would put a store outside that order.
            return !_functions.Skip(1).Any(function => WritesPosition(function.MainBlock)) && SamePositionValue(depth, w);
        }

        // That one value: the same constant word other than zero, one local written once, or the same read of one
        // fixed uniform word. A uniform slot keeps its content through a draw and Direct takes no store to a game
        // uniform, so reading one word twice gives one value. Anything else - two calls, a constant for one
        // component and a register for the other - proves nothing about the two agreeing.
        private static bool SamePositionValue(IAstNode depth, IAstNode w)
        {
            if (depth is AstOperand { Type: OperandType.Constant } first && w is AstOperand { Type: OperandType.Constant } second)
            {
                return first.Value == second.Value && first.Value != 0 && first.Value != unchecked((int)0x80000000);
            }
            if (depth is AstOperand one && w is AstOperand other)
            {
                return one == other && one.Type == OperandType.LocalVariable && one.Defs.Count == 1;
            }
            return SameUniformWord(depth, w);
        }

        private static bool SameUniformWord(IAstNode depth, IAstNode w) =>
            UniformWordRead(depth) is int[] first && UniformWordRead(w) is int[] second && first.SequenceEqual(second);

        // A constant-buffer load as (binding, row, component), or null when the read is not at fixed offsets.
        private static int[] UniformWordRead(IAstNode node) =>
            node is AstOperation { Inst: Instruction.Load, StorageKind: StorageKind.ConstantBuffer, SourcesCount: 4 } load &&
            load.GetSource(1) is AstOperand { Type: OperandType.Constant, Value: 0 } &&
            load.GetSource(0) is AstOperand { Type: OperandType.Constant } binding &&
            load.GetSource(2) is AstOperand { Type: OperandType.Constant } row &&
            load.GetSource(3) is AstOperand { Type: OperandType.Constant } lane
                ? new[] { binding.Value, row.Value, lane.Value } : null;

        private static IEnumerable<IAstNode> Statements(AstBlock block)
        {
            foreach (IAstNode node in block)
            {
                yield return node;
                if (node is AstBlock nested)
                    foreach (IAstNode inner in Statements(nested))
                        yield return inner;
            }
        }

        private static bool WritesPosition(AstBlock block) =>
            Statements(block).Any(node => node is AstOperation { Inst: Instruction.Store, StorageKind: StorageKind.Output } store &&
                store.GetSource(0) is AstOperand { Type: OperandType.Constant, Value: (int)IoVariable.Position });

        // One component of a vertex stage output store: its location (-1 for clip position), its component and the
        // value stored. Direct stores position and an attribute component by component (StageIo takes the component
        // from the operation), so a dynamic component or a whole-vector store answers nothing about that component.
        private static bool OutputStore(IAstNode node, out int location, out int component, out IAstNode value)
        {
            location = component = -1;
            value = null;
            if (node is not AstOperation { Inst: Instruction.Store, StorageKind: StorageKind.Output } store ||
                store.GetSource(0) is not AstOperand { Type: OperandType.Constant } io ||
                store.GetSource(1) is not AstOperand { Type: OperandType.Constant } index)
            {
                return false;
            }

            switch ((IoVariable)io.Value)
            {
                case IoVariable.Position when store.SourcesCount == 3:
                    (location, component, value) = (-1, index.Value, store.GetSource(2));
                    break;
                case IoVariable.UserDefined when store.SourcesCount == 4:
                    if ((uint)index.Value >= 32 || store.GetSource(2) is not AstOperand { Type: OperandType.Constant } part ||
                        (uint)part.Value > 3)
                    {
                        return false;
                    }
                    (location, component, value) = (index.Value, part.Value, store.GetSource(3));
                    break;
                default:
                    return false;
            }
            return (uint)component <= 3;
        }

        // The interpolated outputs of a vertex program that carry the screen position of the vertex, as the pixel
        // shader reads it: an output whose x, y and w the entry stores as (P.x + P.w) * 0.5, (P.w - P.y) * 0.5 and P.w,
        // where P is what the entry stores into clip position, holds this pixel's texel coordinate over the draw's
        // render target once the pixel shader divides it by its own w - the projective sample of a same-pass feedback
        // read (docs/reference/rendering.md "Same-pass feedback read from the tile"; nvn_mtl.m scr_proof reads the
        // reflection's raster.screen, and dmsh_fetch.py screen_varyings read this from SPIRV-Cross's text,
        // docs/shader_rewrite_audit.md 42). The host proves the rest at draw time: the viewport is the whole target,
        // its origin is the upper left, and no geometry or tessellation stage sits between this program and the
        // rasterizer. Only the entry's own top-level stores count, the last of each component, and no store of
        // position or of that component may sit in a branch: what reaches the rasterizer must be what is proved. The
        // z component is never read and is not proved.
        private int[] ScreenLocations()
        {
            if (Stage != ShaderStage.Vertex || _functions.Skip(1).Any(function => WritesPosition(function.MainBlock)))
            {
                return null;
            }

            IAstNode[] position = new IAstNode[4];
            IAstNode[,] last = new IAstNode[32, 4];
            int[,] storedAt = new int[32, 4];
            HashSet<(int, int)> branched = new();
            Dictionary<IAstNode, int> statement = new();
            bool positionInBranch = false;
            int at = 0;
            foreach (IAstNode node in _functions[0].MainBlock)
            {
                statement[node] = at++;
                if (node is AstBlock branch)
                {
                    foreach (IAstNode inner in Statements(branch))
                    {
                        if (OutputStore(inner, out int nested, out int part, out _))
                        {
                            if (nested < 0) positionInBranch = true;
                            else branched.Add((nested, part));
                        }
                    }
                    continue;
                }
                if (!OutputStore(node, out int location, out int component, out IAstNode value))
                    continue;
                if (location < 0) position[component] = value;
                else (last[location, component], storedAt[location, component]) = (value, at - 1);
            }
            if (positionInBranch)
                return null;
            // P.x, P.y and P.w: the local the entry stores clip position from, written once. A local written twice, or
            // an expression stored straight into position, gives no name the outputs can be read through.
            Dictionary<IAstNode, string> symbol = new();
            foreach (int component in new[] { 0, 1, 3 })
            {
                if (position[component] is not AstOperand { Type: OperandType.LocalVariable, AddressTaken: false } local ||
                    local.Defs.Count != 1)
                {
                    return null;
                }
                symbol[position[component]] = new[] { "x", "y", "z", "w" }[component];
            }

            Dictionary<string, float>[] want =
            {
                new() { ["x"] = 0.5f, ["w"] = 0.5f },
                new() { ["y"] = -0.5f, ["w"] = 0.5f },
                new() { ["w"] = 1f },
            };
            List<int> locations = new();
            for (int location = 0; location < 32; location++)
            {
                if (branched.Contains((location, 0)) || branched.Contains((location, 1)) || branched.Contains((location, 3)))
                    continue;
                bool holds = true;
                foreach (int component in new[] { 0, 1, 3 })
                {
                    if (last[location, component] == null ||
                        ScreenForm(last[location, component], storedAt[location, component], statement, symbol) is not Dictionary<string, float> form ||
                        !SameForm(form, want[component == 3 ? 2 : component]))
                    {
                        holds = false;
                        break;
                    }
                }
                if (holds) locations.Add(location);
            }
            return locations.Count == 0 ? null : locations.ToArray();
        }

        // The linear form of an expression over P.x, P.y and P.w, as the weights of those three and a constant term (the
        // "" key), or null when it is not one: a product of two non-constant terms, a call, a memory or texture read,
        // or a local written more than once, outside the entry's top level, or after the store being read.
        private Dictionary<string, float> ScreenForm(IAstNode node, int at, IReadOnlyDictionary<IAstNode, int> statement,
            IReadOnlyDictionary<IAstNode, string> symbol)
        {
            if (symbol.TryGetValue(node, out string key))
                return new Dictionary<string, float> { [key] = 1f };
            if (node is AstOperation { Inst: Instruction.Copy } copy)
                return ScreenForm(copy.GetSource(0), at, statement, symbol);
            if (node is AstOperand operand)
            {
                if (operand.Type == OperandType.Constant)
                    return new Dictionary<string, float> { [""] = BitConverter.Int32BitsToSingle(operand.Value) };
                return operand is { Type: OperandType.LocalVariable, AddressTaken: false } && operand.Defs.Count == 1 &&
                    operand.Defs.First() is AstAssignment definition && statement.TryGetValue(definition, out int written) &&
                    written < at
                    ? ScreenForm(definition.Source, at, statement, symbol)
                    : null;
            }
            if (node is not AstOperation operation || operation.SourcesCount < 1)
                return null;

            Instruction inst = operation.Inst & (Instruction.Mask | Instruction.FP32 | Instruction.FP64);
            if (inst is (Instruction.Add | Instruction.FP32) or (Instruction.Subtract | Instruction.FP32))
            {
                if (operation.SourcesCount != 2) return null;
                Dictionary<string, float> left = ScreenForm(operation.GetSource(0), at, statement, symbol),
                    right = ScreenForm(operation.GetSource(1), at, statement, symbol);
                return left != null && right != null ? Scale(Sum(left, right), inst == (Instruction.Subtract | Instruction.FP32) ? -1f : 1f) : null;
            }
            if (inst is Instruction.Negate or (Instruction.Negate | Instruction.FP32))
                return operation.SourcesCount == 1 ? Scale(ScreenForm(operation.GetSource(0), at, statement, symbol), -1f) : null;
            if (inst is (Instruction.Multiply | Instruction.FP32) or (Instruction.Divide | Instruction.FP32))
            {
                if (operation.SourcesCount != 2) return null;
                for (int i = 0; i < 2; i++)
                {
                    Dictionary<string, float> form = ScreenForm(operation.GetSource(i), at, statement, symbol),
                        factor = ScreenForm(operation.GetSource(1 - i), at, statement, symbol);
                    if (form == null || !IsTerm(factor, out float value)) continue;
                    return Scale(form, inst == (Instruction.Multiply | Instruction.FP32) ? value : 1f / value);
                }
                return null;
            }
            return null;
        }

        private static Dictionary<string, float> Sum(Dictionary<string, float> left, Dictionary<string, float> right)
        {
            Dictionary<string, float> sum = new(left);
            foreach ((string key, float value) in right)
                sum[key] = sum.GetValueOrDefault(key) + value;
            return sum;
        }

        private static Dictionary<string, float> Scale(Dictionary<string, float> form, float by) =>
            form == null ? null : form.Where(entry => entry.Value != 0)
                .ToDictionary(entry => entry.Key, entry => entry.Value * by);

        // A form that is only a constant term, and that term.
        private static bool IsTerm(Dictionary<string, float> form, out float value)
        {
            value = 0;
            return form != null && (form.Count == 0 || form.Count == 1 && form.TryGetValue("", out value));
        }

        private static bool SameForm(Dictionary<string, float> got, Dictionary<string, float> want) =>
            got.Count == want.Count && want.All(entry => got.TryGetValue(entry.Key, out float value) && value == entry.Value);

        // The translator writes a float atomic add as a retry loop (InstEmitMemory.cs EmitAtomicAddF32): read the word, add in
        // float32 and swap the sum back until the word was unchanged, because neither SPIR-V as the chain uses it nor Metal's
        // texture atomics answer it. Metal does have a float atomic for device memory, so the loop is one call. This is
        // dmsh_rewrite.py's float_add_msl on the Direct route (shader_rewrite_audit.md 6), and the reason is not only the
        // iteration count of a loop every thread spins on the same word (agl's scene analysis sums the probes' luminance that
        // way) but an AGX3 defect that aborts the compiler service on an inlined float atomic add (GitHub issue #2825), and the
        // loop-cap containment a compute loop costs. A threadgroup word keeps the loop: Apple's atomic_float is not offered for
        // every threadgroup shape, and no game adds a float there; a half-pair add (EmitAtomicAddF16x2) keeps it too, whose
        // per-half sum is not one atomic of a whole word.
        private void FindFloatAtomicAdds()
        {
            void Visit(AstBlock block)
            {
                if (FloatAddLoop(block) is (AstAssignment result, AstOperation swap, IAstNode value, AstAssignment retry))
                    _floatAddLoops[block] = (result, swap, value, retry);
                foreach (AstBlock nested in block.OfType<AstBlock>())
                    Visit(nested);
            }
            foreach (StructuredFunction function in _functions)
                Visit(function.MainBlock);
        }

        // The loop's shape as EmitAtomicAddF32 writes it, and the word it adds into; null for any other loop, so only a loop
        // known to make one unchanged pass keeps the native atomic. The optimizer folds the sum and often the compare into
        // their users, so the steps are found by what they do rather than by where they stand.
        private static (AstAssignment Result, AstOperation Swap, IAstNode Value, AstAssignment Retry)? FloatAddLoop(AstBlock block)
        {
            if (block.Type != AstBlockType.DoWhile) return null;
            AstAssignment read = null, found = null, retry = null, summed = null;
            foreach (IAstNode node in block.Where(node => node is not AstComment))
            {
                if (node is not AstAssignment { Source: AstOperation source } assignment) return null;
                if (source.Inst == Instruction.Load && read == null) read = assignment;
                else if (source.Inst == Instruction.AtomicCompareAndSwap && found == null) found = assignment;
                else if ((source.Inst & (Instruction.Mask | Instruction.FP32)) == (Instruction.Add | Instruction.FP32) && summed == null) summed = assignment;
                else if (source.Inst == Instruction.CompareNotEqual && retry == null) retry = assignment;
                else return null;
            }
            if (read == null || found == null) return null;
            AstOperation swap = (AstOperation)found.Source, load = (AstOperation)read.Source;
            int words = swap.SourcesCount - 2;   // the word's address, then the word expected and the word to leave
            if (load.StorageKind != swap.StorageKind ||
                load.StorageKind is not (StorageKind.GlobalMemory or StorageKind.StorageBuffer) ||
                load.SourcesCount != words || words is not 2 and not 3)
            {
                return null;
            }
            IAstNode added = summed?.Source ?? swap.GetSource(words + 1);
            if (added is not AstOperation sum || (sum.Inst & (Instruction.Mask | Instruction.FP32)) != (Instruction.Add | Instruction.FP32) ||
                sum.SourcesCount != 2)
            {
                return null;
            }
            // The compare that repeats the loop is its condition, usually written as a statement of its own whose local the
            // condition names; that is how the loop reads in Metal's output.
            if ((retry?.Source ?? block.Condition) is not AstOperation { Inst: Instruction.CompareNotEqual } again ||
                again.SourcesCount != 2 ||
                !SameWord(again.GetSource(0), found.Destination, swap) ||
                !SameWord(again.GetSource(1), read.Destination, load))
            {
                return null;
            }
            IAstNode replacement = swap.GetSource(words + 1);
            if (!SameWord(read.Destination, swap.GetSource(words), load) ||
                !(ReferenceEquals(replacement, sum) || summed != null && SameWord(replacement, summed.Destination, sum)))
            {
                return null;
            }
            for (int index = 0; index < words; index++)
            {
                if (!SameWord(load.GetSource(index), swap.GetSource(index))) return null;
            }
            if (sum.GetSource(0) != read.Destination && sum.GetSource(1) != read.Destination) return null;
            if (read.Destination is not AstOperand word) return null;
            foreach (IAstNode use in word.Uses)
            {
                // The loop's own statements and its condition are all the read word is used for; a use after the loop would
                // be left without a value, since only the swap's result is still assigned.
                if (!ReferenceEquals(use, sum) && !ReferenceEquals(use, swap) && !ReferenceEquals(use, again) &&
                    !ReferenceEquals(use, found) && !ReferenceEquals(use, retry) && !ReferenceEquals(use, summed))
                {
                    return null;
                }
            }
            IAstNode value = sum.GetSource(0) == read.Destination ? sum.GetSource(1) : sum.GetSource(0);
            return (found, swap, value, retry);
        }

        // One native float atomic add for the folded loop: the word before the add, as the compare-and-swap returned it.
        private string FloatAtomicAdd(AstOperation swap, IAstNode value)
        {
            int firstValue = swap.SourcesCount - 2;
            string target;
            string guard = null;
            switch (swap.StorageKind)
            {
                case StorageKind.GlobalMemory when firstValue == 2:
                    _writesDevice = true;
                    target = $"reinterpret_cast<device atomic_float*>({GlobalAddress(swap)})";
                    break;
                case StorageKind.StorageBuffer when firstValue == 3:
                    _writesDevice = true;
                    var (words, offset, binding) = Storage(swap, 3 + 2);
                    _storageWrites.Add(BufferBinding(_parameters.Properties.StorageBuffers[binding]));
                    target = $"(device atomic_float*)&{words}[{offset}]";
                    if (StorageBounds(binding) is { } limits)
                        guard = $"as_type<uint>({offset}) + {limits.Before} < {limits.Total}";
                    break;
                default:
                    throw Unsupported($"float atomic add ({swap.StorageKind})");
            }
            _nativeFloatAdd = true;
            string call = $"dm_atomic_add_f32({target}, {As(value, AggregateType.FP32)})";
            return guard != null ? $"({guard} ? {call} : 0u)" : call;
        }

        // A copy-propagated use names the node that defines the value instead of the local it was written to.
        private static bool SameWord(IAstNode a, IAstNode b, IAstNode definition = null) =>
            ReferenceEquals(a, b) || ReferenceEquals(a, definition) || ReferenceEquals(b, definition) ||
            a is AstOperand { Type: OperandType.Constant } first && b is AstOperand { Type: OperandType.Constant } second &&
            first.Value == second.Value;

        private void FindSubgroupFunctions()
        {
            // A function that reaches a subgroup operation, itself or through a callee: the Metal GPU compiler lets a
            // ballot before the only break of its loop see lanes the branch left out (KosmicKrisp 9, unrepaired by Apple).
            bool Subgroup(IAstNode node, bool followCalls) => node switch
            {
                AstBlock block => Subgroup(block.Condition, followCalls) || block.Any(n => Subgroup(n, followCalls)),
                AstAssignment assignment => Subgroup(assignment.Source, followCalls),
                AstOperation op => IsSubgroupOperation(op) ||
                    (followCalls && op.Inst == Instruction.Call && CallReachesSubgroup(op)) ||
                    Enumerable.Range(0, op.SourcesCount).Any(i => Subgroup(op.GetSource(i), followCalls)),
                _ => false,
            };
            for (int i = 0; i < _functions.Count; i++)
                if (Subgroup(_functions[i].MainBlock, false)) _subgroupReach.Add(_functions[i]);
            bool changed;
            do
            {
                changed = false;
                for (int i = 0; i < _functions.Count; i++)
                    if (!_subgroupReach.Contains(_functions[i]) && Subgroup(_functions[i].MainBlock, true))
                        changed |= _subgroupReach.Add(_functions[i]);
            } while (changed);

            bool CallReachesSubgroup(AstOperation op)
            {
                if (op.SourcesCount == 0 || op.GetSource(0) is not AstOperand { Type: OperandType.Constant } target) return false;
                return target.Value >= 0 && target.Value < _functions.Count && _subgroupReach.Contains(_functions[(int)target.Value]);
            }
        }

        // The ballot word of the SIMD group lanes. Rewritten as a lane-bit reduction behind DMSH_MWA_FC when that constant is on (KK_WORKAROUND_3, see the header).
        private string MwaBallot(string value)
        {
            _laneId = _mwaBallot = true;
            return $"dm_mwa_ballot({value}, ctx.lane)";
        }

        // One word of the SIMD group reduced to every lane (Ampere REDUX, see InstEmitAmpereTensor.ARedux): Metal's own reduction
        // instructions, which take the active lanes of the group as the warp's. Bit 8 of the index asks for the signed min or max, the same
        // intrinsic on a signed type; and, or, xor and sum are taken unsigned, as they are there for their bits only.
        private string WarpReduce(AstOperation op)
        {
            int kind = op.Index & ~8;
            bool signed = (op.Index & 8) != 0 && kind is 4 or 5;
            string name = kind switch
            {
                0 => "simd_and",
                1 => "simd_or",
                2 => "simd_xor",
                3 => "simd_sum",
                4 => "simd_min",
                5 => "simd_max",
                _ => throw Unsupported($"warp reduction {op.Index}"),
            };
            string value = As(op.GetSource(0), signed ? AggregateType.S32 : AggregateType.U32);
            return signed ? $"as_type<uint>({name}({value}))" : $"{name}({value})";
        }

        private static bool IsSubgroupOperation(AstOperation op) => (op.Inst & Instruction.Mask) is Instruction.Ballot or
            Instruction.Shuffle or Instruction.ShuffleDown or Instruction.ShuffleUp or Instruction.ShuffleXor or
            Instruction.VoteAll or Instruction.VoteAny or Instruction.VoteAllEqual or Instruction.SubgroupBarrier or Instruction.WarpReduce;

        // Every node an if or loop condition of this function reads, so that a predicate can be asked whether one of its users is still a branch.
        private void CollectBranchConditions(AstBlock block)
        {
            AddConditionUses(block.Condition);

            foreach (IAstNode node in block)
                if (node is AstBlock nested)
                    CollectBranchConditions(nested);
        }

        private void AddConditionUses(IAstNode node)
        {
            if (node == null) return;

            _branchConditions.Add(node);

            if (node is AstOperation operation)
                for (int index = 0; index < operation.SourcesCount; index++)
                    AddConditionUses(operation.GetSource(index));
        }

        // Whether a predicate is read by one of this function's conditions, as the condition itself or inside one.
        private bool BranchTested(IAstNode node) => node != null && (_branchConditions.Contains(node) ||
            node is AstOperand operand && operand.Uses.Any(use => _branchConditions.Contains(use)));

        // The one assignment that gives a local its value, when it has one (AstHelper.IsIntegerToFloat follows a definition the same way).
        private static IAstNode SingleDefinition(IAstNode node) =>
            node is AstOperand { Type: OperandType.LocalVariable, AddressTaken: false } local &&
            local.Defs.Count == 1 && local.Defs.First() is AstAssignment assignment ? assignment.Source : node;

        private static bool IsZero(IAstNode node) => node is AstOperand { Type: OperandType.Constant, Value: 0 };
        private static bool IsOne(IAstNode node) => node is AstOperand { Type: OperandType.Constant, Value: 1 };
        private static bool IsMinusOne(IAstNode node) => node is AstOperand { Type: OperandType.Constant } c && c.Value == -1;

        // The 0 / -1 mask of a value tested against zero, written from the bit it tests and not from its compare. Where the compare has two users, a mask and a
        // branch, Apple's GPU compiler for applegpu_g15 and up can pick a bit-test jump it has no encoding for ("LLVM ERROR: Failed to encode.", which ends the
        // compiler service while a pipeline with the shader is built; PRAGMATA's pixel shader c4ac3ca598cea32e). The legacy route rewrites that shape in text
        // (dmsh_rewrite.bit0_mask); here it is a lowering rule, with the same value. Only bit 0, the bit the mask is taken of, and only while the compare still has
        // its branch, which is what the rule leaves it one user of.
        private string TestedBitMask(IAstNode predicate, bool inverted = false)
        {
            if (predicate == null || !BranchTested(predicate) && !BranchTested(SingleDefinition(predicate))) return null;

            if (SingleDefinition(predicate) is not AstOperation { Inst: Instruction.CompareNotEqual, SourcesCount: 2 } compare ||
                !(IsZero(compare.GetSource(0)) || IsZero(compare.GetSource(1))))
            {
                return null;
            }

            IAstNode value = SingleDefinition(IsZero(compare.GetSource(1)) ? compare.GetSource(0) : compare.GetSource(1));
            if (value is not AstOperation { Inst: Instruction.BitwiseAnd, SourcesCount: 2 } mask ||
                !(IsOne(mask.GetSource(0)) || IsOne(mask.GetSource(1))))
            {
                return null;
            }

            string bit = $"({As(IsOne(mask.GetSource(1)) ? mask.GetSource(0) : mask.GetSource(1), AggregateType.S32)} & 1)";
            return inverted ? $"({bit} - 1)" : $"(-{bit})";
        }

        // A choice's two values must be values. A store, an atomic, a barrier, a discard or a call inside one is not: MSL's ternary runs one arm, so the effect would be
        // skipped or run twice, and an arm with no value at all does not compile. A read is not one of these. The game's own code puts reads there: SEL takes a
        // constant-bank operand of its own (Decoders/InstTable.cs SelC) and a pixel shader chooses between two texture reads with a predicate, so the read already lies
        // inside the ConditionalSelect - of a 1,437-shader sample of Tears of the Kingdom, 772 are that shape (dmsh_dryrun.py, 2026-11-30), every one of which this route
        // built until the check was widened to reads. Reading the arm the predicate chooses is what the translator means.
        private static bool MergeHasEffect(IAstNode node) => node switch
        {
            AstOperation operation => operation.Inst.IsAtomic() || (operation.Inst & Instruction.Mask) is
                Instruction.Store or Instruction.Call or Instruction.ImageStore or Instruction.ImageAtomic or
                Instruction.Barrier or Instruction.SubgroupBarrier or Instruction.MemoryBarrier or
                Instruction.GroupMemoryBarrier or Instruction.Discard ||
                Enumerable.Range(0, operation.SourcesCount).Any(index => MergeHasEffect(operation.GetSource(index))),
            _ => false,
        };

        // A condition's type without building its expression: a vector condition has no MSL ternary form (the compiler wants both operands a vector of the same
        // element size), and casting one to a scalar bool is not what the choice means.
        private static AggregateType ConditionType(IAstNode node) => node switch
        {
            AstOperand operand => operand.VarType,
            AstOperation operation => InstructionInfo.GetDestVarType(operation.Inst),
            _ => AggregateType.Scalar,
        };

        private void FindLoopSites()
        {
            bool HasBarrier(IAstNode node, bool followCalls) => node switch
            {
                AstBlock block => HasBarrier(block.Condition, followCalls) || block.Any(n => HasBarrier(n, followCalls)),
                AstAssignment assignment => HasBarrier(assignment.Source, followCalls),
                AstOperation op => op.Inst is Instruction.Barrier or Instruction.SubgroupBarrier ||
                    (followCalls && op.Inst == Instruction.Call && _barrierFunctions.Contains(Constant(op.GetSource(0)))) ||
                    Enumerable.Range(0, op.SourcesCount).Any(i => HasBarrier(op.GetSource(i), followCalls)),
                _ => false,
            };
            for (int i = 0; i < _functions.Count; i++)
                if (HasBarrier(_functions[i].MainBlock, false)) _barrierFunctions.Add(i);
            bool changed;
            do
            {
                changed = false;
                for (int i = 0; i < _functions.Count; i++)
                    if (!_barrierFunctions.Contains(i) && HasBarrier(_functions[i].MainBlock, true))
                        changed |= _barrierFunctions.Add(i);
            } while (changed);

            void Visit(AstBlock block, int index)
            {
                foreach (AstBlock nested in block.OfType<AstBlock>())
                {
                    if (nested.Type is AstBlockType.While or AstBlockType.DoWhile && !_floatAddLoops.ContainsKey(nested))
                    {
                        bool barrier = HasBarrier(nested, true);
                        _loopSites.Add(nested, new(_loopSites.Count + 1, index == 0 ? "main0" : $"dm_func{index}", barrier));
                        if (!barrier) _loopBudgetFunctions.Add(_functions[index]);
                    }
                    Visit(nested, index);
                }
            }

            for (int i = 0; i < _functions.Count; i++)
            {
                AstBlock main = _functions[i].MainBlock;
                if (!HasSmallLoopBudget(main))
                    Visit(main, i);
            }
        }

        private static bool HasSmallLoopBudget(AstBlock main)
        {
            long checks = 0;
            foreach (AstBlock loop in main.OfType<AstBlock>())
            {
                if (loop.Type != AstBlockType.DoWhile || loop.OfType<AstBlock>().Any() ||
                    loop.OfType<AstOperation>().Any(op => op.Inst == Instruction.LoopContinue) ||
                    loop.LLNode.Previous?.Value is not AstAssignment { Destination: AstOperand counter, Source: AstOperand { Type: OperandType.Constant } start } ||
                    counter.AddressTaken || counter.Defs.Count != 2 ||
                    loop.Last is not AstAssignment { Source: AstOperand updated } backedge || backedge.Destination != counter ||
                    Definition(updated, loop) is not AstOperation { Inst: Instruction.Add } add ||
                    add.GetSource(0) is not AstOperand previous || Definition(previous, loop) != counter ||
                    add.GetSource(1) is not AstOperand { Type: OperandType.Constant, Value: 1 } ||
                    loop.Condition is not AstOperand condition ||
                    Definition(condition, loop) is not AstOperation { Inst: Instruction.LogicalNot } not ||
                    not.GetSource(0) is not AstOperation { Inst: Instruction.CompareGreaterOrEqual } compare ||
                    compare.GetSource(0) != updated ||
                    compare.GetSource(1) is not AstOperand { Type: OperandType.Constant } limit ||
                    start.Value == int.MaxValue)
                    return false;

                // Short-circuiting skips the guard on the final, false condition.
                checks += Math.Max(0L, (long)limit.Value - start.Value - 1);
                if (checks >= 1024)
                    return false;
            }
            return true;

            static IAstNode Definition(AstOperand value, AstBlock loop) =>
                !value.AddressTaken && value.Defs.Count == 1 &&
                value.Defs.First() is AstAssignment assignment && assignment.Parent == loop ? assignment.Source : null;
        }

        // Keep the state layout and budgets in sync with DMSH_LOOP_* and dmsh_rewrite.compute_loops.
        private const string LoopGuardSource = """
            struct DmLoopState
            {
                device atomic_uint* abort;
                atomic_uint hit;
            };
            static inline bool dm_lg_cap(thread uint& n, device DmLoopState& state, uint site)
            {
                if (++n < 262144u) return true;
                if (n == 262144u)
                {
                    atomic_fetch_min_explicit(&state.hit, site, memory_order_relaxed);
                    atomic_store_explicit(state.abort, 1u, memory_order_relaxed);
                }
                return false;
            }
            static inline bool dm_lg_go(thread uint& n, device DmLoopState& state, uint site)
            {
                if (!dm_lg_cap(n, state, site)) return false;
                return (n & 1023u) != 0u || atomic_load_explicit(state.abort, memory_order_relaxed) == 0u;
            }
            """;

        private void FindDepthSnap(AstBlock main)
        {
            var definitions = new Dictionary<AstOperand, (AstBlock Scope, AstOperation[] Depth, AstOperand[] Samples)>();
            var samples = new Dictionary<AstOperand, (AstBlock Scope, int Order)>();
            var depths = new Dictionary<AstOperation, (AstBlock Scope, int Order)>();
            int order = 0;

            static bool InScope(AstBlock scope, AstBlock target)
            {
                for (var block = target; block != null; block = block.Parent)
                    if (block == scope) return true;
                return false;
            }

            (AstOperation[] Depth, AstOperand[] Samples) Trace(IAstNode node, AstBlock scope)
            {
                if (node is AstOperand local && definitions.TryGetValue(local, out var facts) && InScope(facts.Scope, scope))
                    return (facts.Depth, facts.Samples);
                if (node is not AstOperation op) return ([], []);
                if (op.Inst == Instruction.Load && op.StorageKind == StorageKind.Input && op.SourcesCount == 2 &&
                    op.GetSource(0) is AstOperand { Type: OperandType.Constant, Value: (int)IoVariable.FragmentCoord } &&
                    op.GetSource(1) is AstOperand { Type: OperandType.Constant, Value: 2 })
                {
                    depths.TryAdd(op, (scope, order));
                    return ([op], []);
                }
                // A function or another resource access isn't arithmetic on either side of the comparison.
                if (op.Inst is Instruction.Call or Instruction.Load || op is AstTextureOperation)
                    return ([], []);
                var inputs = Enumerable.Range(0, op.SourcesCount).Select(i => Trace(op.GetSource(i), scope)).ToArray();
                if ((op.Inst & Instruction.FP32) != 0 && (op.Inst & Instruction.Mask) is
                    Instruction.CompareEqual or Instruction.CompareNotEqual or Instruction.CompareLess or
                    Instruction.CompareLessOrEqual or Instruction.CompareGreater or Instruction.CompareGreaterOrEqual)
                {
                    Pair(inputs[0], inputs[1]);
                    Pair(inputs[1], inputs[0]);
                }
                return (inputs.SelectMany(f => f.Depth).Distinct().ToArray(),
                    inputs.SelectMany(f => f.Samples).Distinct().ToArray());
            }

            void Pair((AstOperation[] Depth, AstOperand[] Samples) z, (AstOperation[] Depth, AstOperand[] Samples) d)
            {
                if (z.Samples.Length != 0 || d.Depth.Length != 0) return;
                foreach (var depth in z.Depth)
                {
                    var target = depths[depth];
                    foreach (var sample in d.Samples)
                    {
                        var source = samples[sample];
                        if (source.Order >= target.Order || !InScope(source.Scope, target.Scope)) continue;
                        if (!_depthSnap.TryGetValue(depth, out var list)) _depthSnap.Add(depth, list = []);
                        if (!list.Contains(sample)) list.Add(sample);
                    }
                }
            }

            void Visit(AstBlock block)
            {
                foreach (IAstNode node in block)
                {
                    order++;
                    if (node is AstAssignment assignment)
                    {
                        var facts = Trace(assignment.Source, block);
                        if (assignment.Destination is not AstOperand
                            { Type: OperandType.LocalVariable, AddressTaken: false } local || local.Defs.Count != 1) continue;
                        if (assignment.Source is AstTextureOperation texture &&
                            texture.Inst is Instruction.TextureSample or Instruction.ImageLoad &&
                            (texture.Type & SamplerType.Shadow) == 0 && (texture.Flags & TextureFlags.Gather) == 0 &&
                            texture.Index is 1 or 2 or 4 or 8 && local.VarType == AggregateType.FP32)
                        {
                            samples.Add(local, (block, order));
                            facts = ([], [local]);
                        }
                        if (facts.Depth.Length != 0 || facts.Samples.Length != 0)
                            definitions.Add(local, (block, facts.Depth, facts.Samples));
                    }
                    else if (node is AstBlock nested)
                    {
                        if (nested.Condition != null) Trace(nested.Condition, block);
                        Visit(nested);
                    }
                }
            }

            Visit(main);
            foreach (var list in _depthSnap.Values)
                list.Sort((a, b) => samples[a].Order.CompareTo(samples[b].Order));
        }

        private void Block(AstBlock block, int depth)
        {
            string read4 = null;
            int lane = 4;
            foreach (IAstNode node in block)
            {
                switch (node)
                {
                    case AstAssignment assignment:
                        var (name, type) = LValue(assignment.Destination);
                        if (lane == 4 && TryBoundedRead4(assignment) is { } call)
                        {
                            read4 = $"dm_words_{name}";
                            Line(depth, "{");
                            Line(depth + 1, $"uint4 {read4} = {call};");
                            lane = 0;
                        }
                        if (lane < 4)
                        {
                            string word = $"{read4}[{lane++}]";
                            Line(depth + 1, type == AggregateType.U32
                                ? $"{name} = {word};" : $"{name} = as_type<{TypeName(type)}>({word});");
                            if (lane == 4)
                                Line(depth, "}");
                        }
                        else if (assignment.Source is AstOperation { Inst: Instruction.LoadPrivateVector } load)
                        {
                            var (word, _) = PrivateMemory(load, 2);
                            int width = (type & AggregateType.ElementCountMask) == AggregateType.Vector2 ? 2 : 4;
                            if (PrivateVectorWords(load, width) is { } words)
                                Line(depth, $"{name} = {TypeName(type)}({string.Join(", ", words)});");
                            else
                                Line(depth, $"__builtin_memcpy(&{name}, &{word}, sizeof({name}));");
                        }
                        else if (!EmitUniformRowRead(assignment.Source, name, type, depth))
                        {
                            if (assignment.Source is AstTextureOperation { Inst: Instruction.TextureSample } texture)
                            {
                                bool scoped = false;
                                var (expr, sourceType) = Image(texture, (coord, dims) =>
                                {
                                    Line(depth, "{");
                                    scoped = true;
                                    Line(depth + 1, $"float{dims} dm_coord = {coord};");
                                    Line(depth + 1, $"float{dims} dm_safe_coord = select(dm_coord, float{dims}(0.0f), (as_type<uint{dims}>(dm_coord) & 0x7fffffffu) > 0x7f800000u);");
                                    return "dm_safe_coord";
                                });
                                Line(depth + (scoped ? 1 : 0), $"{name} = {Cast(expr, sourceType, type)};");
                                if (scoped) Line(depth, "}");
                            }
                            else
                            {
                                Line(depth, $"{name} = {As(assignment.Source, type)};");
                            }
                        }
                        if (Stage == ShaderStage.Fragment && depth == 1 && _function == _functions[0] &&
                            assignment.Destination is AstOperand { Type: OperandType.LocalVariable, AddressTaken: false } tileLocal &&
                            tileLocal.Defs.Count == 1)
                        {
                            _tileDefinitions.Add(tileLocal, assignment.Source);
                        }
                        if (_writesViewportMask && depth == 1 && _function == _functions[0] &&
                            assignment.Destination is AstOperand { Type: OperandType.LocalVariable, AddressTaken: false } local &&
                            local.Defs.Count == 1 && IsViewportUniform(assignment.Source))
                        {
                            _viewportUniforms.Add(local);
                        }
                        break;
                    case AstBlock nested:
                        if (_floatAddLoops.TryGetValue(nested, out (AstAssignment Result, AstOperation Swap, IAstNode Value, AstAssignment Retry) fold))
                        {
                            var (word, _) = LValue(fold.Result.Destination);
                            Line(depth, $"{word} = {FloatAtomicAdd(fold.Swap, fold.Value)};");
                            if (fold.Retry != null)
                            {
                                // One pass, so the retry test that ended the loop is false: a later read of it still gets that.
                                var (flag, _) = LValue(fold.Retry.Destination);
                                Line(depth, $"{flag} = false;");
                            }
                            break;
                        }
                        if (_loopSites.TryGetValue(nested, out MetalLoopSite site))
                        {
                            int loopDepth = depth;
                            string counter = site.Barrier ? $"dm_lg_b{site.Site}" : "dm_lg";
                            if (site.Barrier)
                            {
                                Line(loopDepth++, "{");
                                Line(loopDepth, $"uint {counter} = 0u;");
                            }
                            string condition = $"({As(nested.Condition, AggregateType.Bool)}) && dm_lg_{(site.Barrier ? "cap" : "go")}({counter}, *ctx.loop, {site.Site}u)";
                            bool doWhile = nested.Type == AstBlockType.DoWhile;
                            Line(loopDepth, doWhile ? "do" : $"while ({condition})");
                            Line(loopDepth, "{");
                            Block(nested, loopDepth + 1);
                            Line(loopDepth, doWhile ? $"}} while ({condition});" : "}");
                            if (site.Barrier) Line(depth, "}");
                            break;
                        }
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

        private bool EmitUniformRowRead(IAstNode source, string destination, AggregateType type, int depth)
        {
            if (source is not AstOperation { Inst: Instruction.Load, StorageKind: StorageKind.ConstantBuffer, SourcesCount: 4 } load ||
                load.GetSource(0) is not AstOperand { Type: OperandType.Constant } binding ||
                load.GetSource(1) is not AstOperand { Type: OperandType.Constant, Value: 0 } ||
                !AstHelper.UniformElementInRow(load.GetSource(3)) ||
                load.GetSource(2) is AstOperand { Type: OperandType.Constant } &&
                load.GetSource(3) is AstOperand { Type: OperandType.Constant })
                return false;

            var props = _parameters.Properties;
            if (!props.BoundedConstantBuffers.TryGetValue(binding.Value, out int slot))
                return false;

            BufferDefinition buffer = GetUniform(binding.Value);
            // cbsize_table caps game uniform sizes at 64 KiB (4096 uint4 rows).
            if (buffer.Type.Fields[0].ArrayLength < 4096)
                return false;
            if (props.UniformSizesBinding < 0) throw Unsupported("bounded uniform without size table");

            _fixedUniformBytes[buffer.Name] = -1;
            RecordDriverRead(buffer.Name, null);
            string words = UseBuffer(buffer);
            string bytes = UniformWord(props.UniformSizesBinding, slot / 4, slot % 4);
            Line(depth, "{");
            if (UniformWordIndex(load) is { } index)
            {
                // The host rounds binding sizes to whole rows, so the word and row predicates are equivalent.
                Line(depth + 1, $"uint dm_index = {As(index, AggregateType.U32)};");
                Line(depth + 1, $"bool dm_valid = dm_index < ({bytes} >> 2);");
                Line(depth + 1, $"uint dm_word = reinterpret_cast<constant uint*>({words})[select(0u, dm_index, dm_valid)];");
            }
            else
            {
                Line(depth + 1, $"uint dm_row = {As(load.GetSource(2), AggregateType.U32)};");
                Line(depth + 1, $"bool dm_valid = dm_row < ({bytes} >> 4);");
                Line(depth + 1, $"uint dm_word = {words}[select(0u, dm_row, dm_valid)][{As(load.GetSource(3), AggregateType.U32)}];");
            }
            string result = "select(0u, dm_word, dm_valid)";
            Line(depth + 1, $"{destination} = {(type == AggregateType.U32 ? result : $"as_type<{TypeName(type)}>({result})")};");
            Line(depth, "}");
            return true;
        }

        private static AstOperand UniformWordIndex(AstOperation load)
        {
            static IAstNode Definition(IAstNode node) =>
                node is AstOperand { Type: OperandType.LocalVariable, AddressTaken: false } local &&
                local.Defs.Count == 1 && local.Defs.First() is AstAssignment assignment ? assignment.Source : node;

            if (Definition(load.GetSource(2)) is not AstOperation { Inst: Instruction.ShiftRightU32 } row ||
                row.GetSource(0) is not AstOperand { Type: OperandType.LocalVariable, AddressTaken: false } index ||
                index.Defs.Count != 1 || row.GetSource(1) is not AstOperand { Type: OperandType.Constant, Value: 2 } ||
                Definition(load.GetSource(3)) is not AstOperation { Inst: Instruction.BitwiseAnd } lane)
                return null;

            if (lane.GetSource(1) == index)
                return lane.GetSource(0) is AstOperand { Type: OperandType.Constant, Value: 3 } ? index : null;
            return lane.GetSource(0) == index &&
                lane.GetSource(1) is AstOperand { Type: OperandType.Constant, Value: 3 } ? index : null;
        }

        private string TryBoundedRead4(AstAssignment first)
        {
            static AstOperation Load(AstAssignment assignment) =>
                assignment.Destination is AstOperand
                    { Type: OperandType.LocalVariable, AddressTaken: false,
                      VarType: AggregateType.U32 or AggregateType.S32 or AggregateType.FP32 } &&
                assignment.Source is AstOperation { Inst: Instruction.Load, StorageKind: StorageKind.StorageBuffer, SourcesCount: 3 } load &&
                load.GetSource(1) is AstOperand { Type: OperandType.Constant, Value: 0 } ? load : null;

            static IAstNode ByteOffset(AstOperation load) =>
                load?.GetSource(2) is AstOperation { Inst: Instruction.ShiftRightU32 } shift &&
                shift.GetSource(1) is AstOperand { Type: OperandType.Constant, Value: 2 } ? shift.GetSource(0) : null;

            AstOperation head = Load(first);
            if (ByteOffset(head) is not AstOperand { Type: OperandType.LocalVariable, AddressTaken: false } offset ||
                head.GetSource(0) is not AstOperand { Type: OperandType.Constant } binding ||
                !_parameters.Properties.BoundedStorageBuffers.ContainsKey(binding.Value))
                return null;

            var node = first.LLNode;
            for (int i = 1; i < 4; i++)
            {
                if (((AstAssignment)node.Value).Destination == offset || node.Next?.Value is not AstAssignment next)
                    return null;
                node = node.Next;

                AstOperation load = Load(next);
                if (ByteOffset(load) is not AstOperation { Inst: Instruction.Add } add ||
                    add.GetSource(0) != offset ||
                    add.GetSource(1) is not AstOperand { Type: OperandType.Constant } delta || delta.Value != i * 4 ||
                    load.GetSource(0) is not AstOperand { Type: OperandType.Constant } other || other.Value != binding.Value)
                    return null;
            }

            var (buffer, _, _) = Storage(head, 3);
            var (before, total) = StorageBounds(binding.Value).Value;
            _boundedRead4 = true;
            return $"dm_storage_read4({buffer}, {As(offset, AggregateType.U32)}, {before}, {total})";
        }

        private bool IsViewportUniform(IAstNode value)
        {
            if (value is AstOperand operand)
                return operand.Type == OperandType.Constant || _viewportUniforms.Contains(operand);
            if (value is not AstOperation op)
                return false;
            if (op.Inst == Instruction.Copy)
                return IsViewportUniform(op.GetSource(0));
            if (op.Inst != Instruction.Load || op.StorageKind != StorageKind.ConstantBuffer || op.SourcesCount != 4 ||
                op.GetSource(0) is not AstOperand { Type: OperandType.Constant } binding ||
                op.GetSource(1) is not AstOperand { Type: OperandType.Constant, Value: 0 } ||
                op.GetSource(2) is not AstOperand { Type: OperandType.Constant } row ||
                op.GetSource(3) is not AstOperand { Type: OperandType.Constant } lane)
                return false;
            return _parameters.Properties.ConstantBuffers.TryGetValue(binding.Value, out BufferDefinition buffer) &&
                buffer.Name != "support_buffer" && row.Value >= 0 && row.Value < buffer.Type.Fields[0].ArrayLength &&
                (uint)lane.Value < 4;
        }

        private void Statement(AstOperation op, int depth)
        {
            switch (op.Inst)
            {
                case Instruction.Return when op.SourcesCount == 0:
                    _mayHaveReturned = true;
                    Line(depth, "return;");
                    break;
                case Instruction.Return:
                    _mayHaveReturned = true;
                    Line(depth, $"return {As(op.GetSource(0), _function.ReturnType)};");
                    break;
                case Instruction.Barrier:
                    if (Stage != ShaderStage.Compute || !_parameters.HostCapabilities.SupportsShaderBarrierDivergence &&
                        (depth != 1 || _mayHaveReturned || _function != _functions[0]))
                    {
                        throw Unsupported("potentially divergent threadgroup barrier");
                    }
                    Line(depth, $"threadgroup_barrier({SharedFenceFlags});");
                    break;
                case Instruction.SubgroupBarrier when Stage == ShaderStage.Compute:
                    Line(depth, $"simdgroup_barrier({SharedFenceFlags});");
                    break;
                case Instruction.SubgroupMemoryBarrier:
                    string flags = _spillShared ? SharedFenceFlags : "mem_flags::mem_threadgroup";
                    Line(depth, $"atomic_thread_fence({flags}, memory_order_seq_cst, thread_scope_simdgroup);");
                    break;
                case Instruction.GroupMemoryBarrier:
                case Instruction.MemoryBarrier:
                    string scope = op.Inst == Instruction.GroupMemoryBarrier ? "threadgroup" : "device";
                    Line(depth, $"atomic_thread_fence(mem_flags::mem_threadgroup | mem_flags::mem_device | mem_flags::mem_texture, memory_order_seq_cst, thread_scope_{scope});");
                    break;
                case Instruction.Call:
                    Line(depth, $"{Call(op).Item1};");
                    break;
                case Instruction.AtomicAdd or Instruction.AtomicOr or Instruction.AtomicMinU32 or Instruction.AtomicMaxU32 or
                    Instruction.AtomicMinS32 or Instruction.AtomicMaxS32 or Instruction.AtomicCompareAndSwap:
                    Line(depth, $"{StorageAtomic(op)};");
                    break;
                case Instruction.ImageStore:
                    _writesDevice = true;
                    Line(depth, $"{Image((AstTextureOperation)op).Item1};");
                    break;
                case Instruction.ImageAtomic:
                    Line(depth, $"{ImageAtomic((AstTextureOperation)op).Item1};");
                    break;
                case Instruction.LoopBreak:
                    // Always true, and it gives the break the convergent exit Apple's back end loses for a ballot before it (KosmicKrisp 9).
                    Line(depth, _subgroupReach.Contains(_function) ? "if ((ulong)simd_active_threads_mask()) break;" : "break;");
                    break;
                case Instruction.LoopContinue:
                    Line(depth, "continue;");
                    break;
                case Instruction.Discard when Stage == ShaderStage.Fragment:
                    _mayDiscard = true;
                    Line(depth, "discard_fragment();");
                    break;
                case Instruction.Store when op.StorageKind == StorageKind.Output && Stage != ShaderStage.Compute:
                    if (Stage == ShaderStage.Vertex && Constant(op.GetSource(0)) == (int)IoVariable.ViewportMask)
                    {
                        if (_vertexViewportMask || _function != _functions[0] || depth != 1 || _mayHaveReturned ||
                            op.SourcesCount != 3 || op.GetSource(1) is not AstOperand { Type: OperandType.Constant, Value: 0 } ||
                            (!GeometryReader && !IsViewportUniform(op.GetSource(2))))
                            throw Unsupported("vertex viewport mask requires one unconditional draw-uniform element-zero store");
                        _vertexViewportMask = true;
                        Line(depth, $"ctx.viewportMask = {As(op.GetSource(2), AggregateType.S32)};");
                        break;
                    }
                    var (target, componentType) = StageIo(op, true);
                    Line(depth, $"{target} = {As(op.GetSource(op.SourcesCount - 1), componentType)};");
                    break;
                case Instruction.Store when op.StorageKind == StorageKind.SharedMemory:
                    (string shared, AggregateType sharedType) = Shared(op, 3);
                    Line(depth, $"{shared} = {As(op.GetSource(2), sharedType)};");
                    break;
                case Instruction.Store when op.StorageKind is StorageKind.SharedMemory8 or StorageKind.SharedMemory16:
                    var (_, wordType) = Shared(op, 3);
                    if (wordType != AggregateType.U32) throw Unsupported("narrow shared store requires uint words");
                    int sharedId = Constant(op.GetSource(0));
                    bool halfWord = op.StorageKind == StorageKind.SharedMemory16;
                    _sharedHalfStore |= halfWord;
                    string narrowType = halfWord ? "DmSharedHalfWord" : "uchar";
                    string narrowIndex = As(op.GetSource(1), AggregateType.U32);
                    if (halfWord) narrowIndex = $"({narrowIndex} >> 1u)";
                    Line(depth, $"(({SharedSpace(sharedId)} {narrowType}*)ctx.shared{sharedId})[{narrowIndex}] = {narrowType}({As(op.GetSource(2), AggregateType.U32)});");
                    break;
                case Instruction.Store when op.StorageKind == StorageKind.LocalMemory:
                    var (local, localType) = PrivateMemory(op, op.SourcesCount - 1);
                    Line(depth, $"{local} = {As(op.GetSource(op.SourcesCount - 1), localType)};");
                    break;
                case Instruction.StorePrivateVector:
                    int width = op.SourcesCount - 2;
                    var (firstWord, _) = PrivateMemory(op, 2);
                    string words = string.Join(", ", Enumerable.Range(2, width).Select(i => As(op.GetSource(i), AggregateType.U32)));
                    Line(depth, "{");
                    Line(depth + 1, $"uint{width} dm_words = uint{width}({words});");
                    if (PrivateVectorWords(op, width) is { } destinations)
                    {
                        for (int i = 0; i < width; i++)
                            Line(depth + 1, $"{destinations[i]} = dm_words[{i}];");
                    }
                    else
                    {
                        Line(depth + 1, $"__builtin_memcpy(&{firstWord}, &dm_words, sizeof(dm_words));");
                    }
                    Line(depth, "}");
                    break;
                case Instruction.Store when op.StorageKind == StorageKind.GlobalMemory:
                    _writesDevice = true;
                    Line(depth, $"{GlobalWord(op, 3)} = {As(op.GetSource(2), AggregateType.U32)};");
                    break;
                case Instruction.Store when op.StorageKind == StorageKind.StorageBuffer:
                    _writesDevice = true;
                    (string buffer, string index, int binding) = Storage(op, 4);
                    _storageWrites.Add(BufferBinding(_parameters.Properties.StorageBuffers[binding]));
                    if (_firstStores.ContainsKey(op))
                    {
                        // Typed reflection still reports this descriptor as bounded. Keep its length-table
                        // argument even when every GPU store moved to the host (dmsh_reflect's ABI check).
                        _ = StorageBounds(binding);
                        break;
                    }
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
                    OperandType.LocalVariable or OperandType.Argument => LValue(operand),
                    OperandType.Constant => (IntLiteral(operand.Value), AggregateType.S32),
                    OperandType.Undefined => ("0", AggregateType.S32),
                    _ => throw Unsupported(operand.Type),
                };
            }

            AstOperation op = (AstOperation)node;
            Instruction inst = op.Inst & Instruction.Mask;
            if (_meshStage && inst is Instruction.Shuffle or Instruction.ShuffleDown or
                Instruction.ShuffleUp or Instruction.ShuffleXor or Instruction.Ballot or
                Instruction.VoteAll or Instruction.VoteAny or Instruction.VoteAllEqual or Instruction.WarpReduce)
            {
                _subgroupFunctions.Add(_function);
            }
            bool fp32 = (op.Inst & Instruction.FP32) != 0;
            if ((op.Inst & Instruction.FP64) != 0)
            {
                throw Unsupported($"precision of {op.Inst}");
            }
            if (inst == Instruction.Copy) return Expression(op.GetSource(0));
            if (inst is Instruction.ImageLoad or Instruction.TextureSample or Instruction.TextureQuerySize or Instruction.Lod) return Image((AstTextureOperation)op);
            if (inst == Instruction.ImageAtomic) return ImageAtomic((AstTextureOperation)op);
            if (inst == Instruction.Load)
            {
                var (value, type) = Load(op);
                if (_depthSnap.TryGetValue(op, out var samples))
                    foreach (var sample in samples)
                        value = $"dm_depth_snap({value}, {As(sample, AggregateType.FP32)}, dm_depth_width)";
                return (value, type);
            }
            if (inst == Instruction.Call) return Call(op);
            if (inst is Instruction.AtomicAdd or Instruction.AtomicOr or Instruction.AtomicMinU32 or Instruction.AtomicMaxU32 or
                Instruction.AtomicMinS32 or Instruction.AtomicMaxS32 or Instruction.AtomicCompareAndSwap)
            {
                return (StorageAtomic(op), AggregateType.U32);
            }
            if (inst == Instruction.VectorExtract)
            {
                var (vector, type) = Expression(op.GetSource(0));
                return ($"({vector})[{As(op.GetSource(1), AggregateType.S32)}]", type & AggregateType.ElementTypeMask);
            }

            string Arg(int i)
            {
                AggregateType type = InstructionInfo.GetSrcVarType(op.Inst, i);
                if (_uniformTests.TryGetValue((op, i), out int[] word))
                {
                    _ = Load((AstOperation)Resolve(op.GetSource(i))); // Keep the ordinary fixed-extent validation and accounting.
                    return Cast($"((const volatile constant uint*){UseBuffer(GetUniform(word[0]))})[{word[1] * 4 + word[2]}]", AggregateType.U32, type);
                }
                return As(op.GetSource(i), type);
            }
            string Binary(string symbol) => $"({Arg(0)} {symbol} {Arg(1)})";
            string Compare(string symbol)
            {
                if (!fp32) return Binary(symbol);
                var guards = new StringBuilder();
                for (int i = 0; i < 2; i++)
                {
                    if (op.GetSource(i) is AstOperand { Type: OperandType.Constant } c)
                    {
                        if (float.IsNaN(BitConverter.Int32BitsToSingle(c.Value)))
                            return "false";
                    }
                    else if (symbol == "!=" && !AstHelper.IsIntegerToFloat(op.GetSource(i)))
                    {
                        guards.Append('!').Append(IsNan(Arg(i), "uint")).Append(" && ");
                    }
                }
                return $"({guards}{Binary(symbol)})";
            }
            string Unsigned(int i) => As(op.GetSource(i), AggregateType.U32);
            string Wrap(string symbol) => $"as_type<int>({UnsignedBinary(op, symbol)})";
            bool contract = _parameters.HostCapabilities.ReducedPrecision && !op.ForcePrecise;
            string FloatArithmetic(string name, string symbol)
            {
                if (contract) return Binary(symbol);
                _preciseArithmetic[name] = $"a {symbol} b";
                return $"dm_{name}({Arg(0)}, {Arg(1)})";
            }
            string FloatModulo()
            {
                _preciseArithmetic["mod"] = "a - b * floor(precise::divide(a, b))";
                return $"dm_mod({Arg(0)}, {Arg(1)})";
            }
            if (inst == Instruction.SwizzleAdd && Stage != ShaderStage.Vertex)
            {
                _laneId = _swizzleAdd = true;
                return ($"dm_swizzle_add({Arg(0)}, {Arg(1)}, {Unsigned(2)}, ctx.lane)", AggregateType.FP32);
            }
            if (inst == Instruction.ConditionalSelect)
            {
                if ((ConditionType(op.GetSource(0)) & AggregateType.ElementCountMask) != 0)
                    throw Unsupported("a select with a vector condition");

                if (MergeHasEffect(op.GetSource(1)) || MergeHasEffect(op.GetSource(2)))
                    throw Unsupported("a select of a store, an atomic, a barrier or a call");

                // The game's own 0 / -1 mask of a tested bit 0, from the bit and not from its compare (see TestedBitMask). A predicate taken negated keeps its
                // branch and swaps the two values, so `!c ? 0 : -1` is the mask of c.
                IAstNode test = op.GetSource(0);
                bool inverted = false;

                if (test is AstOperation { Inst: Instruction.LogicalNot, SourcesCount: 1 } negate)
                {
                    test = negate.GetSource(0);
                    inverted = true;
                }

                IAstNode whenTrue = inverted ? op.GetSource(2) : op.GetSource(1);
                IAstNode whenFalse = inverted ? op.GetSource(1) : op.GetSource(2);

                if (IsMinusOne(whenTrue) && IsZero(whenFalse) && TestedBitMask(test) is string mask)
                    return (mask, InstructionInfo.GetDestVarType(op.Inst));

                if (IsZero(whenTrue) && IsMinusOne(whenFalse) && TestedBitMask(test, true) is string inverse)
                    return (inverse, InstructionInfo.GetDestVarType(op.Inst));
            }
            string expr = inst switch
            {
                Instruction.Add when !fp32 => Wrap("+"),
                Instruction.Subtract when !fp32 => Wrap("-"),
                Instruction.Multiply when !fp32 => Wrap("*"),
                Instruction.MultiplyHighS32 or Instruction.MultiplyHighU32 => $"mulhi({Arg(0)}, {Arg(1)})",
                Instruction.Add => FloatArithmetic("add", "+"),
                Instruction.Subtract => FloatArithmetic("sub", "-"),
                Instruction.Multiply => FloatArithmetic("mul", "*"),
                Instruction.Divide when fp32 && contract => Binary("/"),
                Instruction.Divide when fp32 => $"precise::divide({Arg(0)}, {Arg(1)})",
                Instruction.Ddx when Stage == ShaderStage.Fragment => $"dfdx({As(op.GetSource(0), AggregateType.FP32)})",
                Instruction.Ddy when Stage == ShaderStage.Fragment => $"dfdy({As(op.GetSource(0), AggregateType.FP32)})",
                Instruction.Negate => fp32 ? $"(-{Arg(0)})" : $"as_type<int>(0u - {As(op.GetSource(0), AggregateType.U32)})",
                Instruction.FusedMultiplyAdd when fp32 => $"fma({Arg(0)}, {Arg(1)}, {Arg(2)})",
                Instruction.HalfAdd => $"float(half({Arg(0)}) + half({Arg(1)}))",
                Instruction.HalfMultiply => $"float(half({Arg(0)}) * half({Arg(1)}))",
                Instruction.HalfFusedMultiplyAdd => $"float(fma(half({Arg(0)}), half({Arg(1)}), half({Arg(2)})))",
                Instruction.ConvertS32ToFP32 or Instruction.ConvertU32ToFP32 => $"float({Arg(0)})",
                Instruction.ConvertFP32ToS32 => $"int({Arg(0)})",
                Instruction.ConvertFP32ToU32 => $"uint({Arg(0)})",
                Instruction.Truncate when fp32 => $"trunc({Arg(0)})",
                Instruction.Floor when fp32 => $"floor({Arg(0)})",
                Instruction.Modulo when fp32 => FloatModulo(),
                Instruction.Ceiling when fp32 => $"ceil({Arg(0)})",
                Instruction.Round when fp32 => $"rint({Arg(0)})",
                Instruction.LogarithmB2 when fp32 => $"log2({Arg(0)})",
                Instruction.ExponentB2 when fp32 => $"exp2({Arg(0)})",
                Instruction.SquareRoot when fp32 => $"sqrt({Arg(0)})",
                Instruction.ReciprocalSquareRoot when fp32 => $"rsqrt({Arg(0)})",
                Instruction.Sine when fp32 => $"sin({Arg(0)})",
                Instruction.Cosine when fp32 => $"cos({Arg(0)})",
                Instruction.IsNan => AstHelper.IsIntegerToFloat(op.GetSource(0)) ? "false" :
                    IsNan(As(op.GetSource(0), AggregateType.FP32), "uint"),
                Instruction.PackHalf2x16 => $"as_type<uint>(half2({Arg(0)}, {Arg(1)}))",
                Instruction.UnpackHalf2x16 when op.Index is 0 or 1 => $"float(as_type<half2>({Arg(0)})[{op.Index}])",
                Instruction.Absolute when fp32 => $"fabs({Arg(0)})",
                Instruction.Absolute => $"as_type<int>(abs({Arg(0)}))",
                Instruction.Minimum or Instruction.MinimumU32 => $"{(fp32 ? "precise::min" : "min")}({Arg(0)}, {Arg(1)})",
                Instruction.Maximum or Instruction.MaximumU32 => $"{(fp32 ? "precise::max" : "max")}({Arg(0)}, {Arg(1)})",
                Instruction.Clamp or Instruction.ClampU32 => $"{(fp32 ? "precise::clamp" : "clamp")}({Arg(0)}, {Arg(1)}, {Arg(2)})",
                Instruction.BitwiseAnd => Binary("&"),
                Instruction.BitwiseOr => Binary("|"),
                Instruction.BitwiseExclusiveOr => Binary("^"),
                Instruction.BitwiseNot => $"(~{Arg(0)})",
                Instruction.BitfieldExtractS32 or Instruction.BitfieldExtractU32 => $"extract_bits({Arg(0)}, {Unsigned(1)}, {Unsigned(2)})",
                Instruction.BitfieldInsert => $"as_type<int>(insert_bits({Unsigned(0)}, {Unsigned(1)}, {Unsigned(2)}, {Unsigned(3)}))",
                Instruction.BitfieldReverse => $"as_type<int>(reverse_bits({Unsigned(0)}))",
                Instruction.FindLSB => $"select(int(ctz({Arg(0)})), -1, {Arg(0)} == 0)",
                Instruction.FindMSBU32 => $"(31 - int(clz({Arg(0)})))",
                Instruction.FindMSBS32 => $"(31 - int(clz(as_type<uint>({Arg(0)}) ^ as_type<uint>({Arg(0)} >> 31))))",
                Instruction.BitCount => $"int(popcount({Unsigned(0)}))",
                // Metal vertex functions use the same one-lane model as the legacy backend.
                Instruction.Shuffle or Instruction.ShuffleDown or Instruction.ShuffleUp or Instruction.ShuffleXor
                    when Stage == ShaderStage.Vertex => Arg(0),
                Instruction.Shuffle => $"simd_shuffle({Arg(0)}, ushort({Arg(1)}))",
                Instruction.ShuffleDown => $"simd_shuffle_down({Arg(0)}, ushort({Arg(1)}))",
                Instruction.ShuffleUp => $"simd_shuffle_up({Arg(0)}, ushort({Arg(1)}))",
                Instruction.ShuffleXor => $"simd_shuffle_xor({Arg(0)}, ushort({Arg(1)}))",
                Instruction.Ballot when Stage == ShaderStage.Vertex && op.Index == 0 => $"uint({Arg(0)})",
                Instruction.Ballot when op.Index == 0 => MwaBallot(Arg(0)),
                Instruction.Ballot when op.Index is > 0 and < 4 => "0u",
                Instruction.VoteAll or Instruction.VoteAny when Stage == ShaderStage.Vertex => Arg(0),
                Instruction.VoteAllEqual when Stage == ShaderStage.Vertex => "true",
                Instruction.VoteAll when Stage != ShaderStage.Vertex => $"simd_all({Arg(0)})",
                Instruction.VoteAny when Stage != ShaderStage.Vertex => $"simd_any({Arg(0)})",
                Instruction.VoteAllEqual when Stage != ShaderStage.Vertex => $"(simd_all({Arg(0)}) || !simd_any({Arg(0)}))",
                // A vertex function has no SIMD group to reduce over, so the reduction is the lane's own value (the one-lane answers above)
                Instruction.WarpReduce when Stage == ShaderStage.Vertex => Arg(0),
                Instruction.WarpReduce => WarpReduce(op),
                Instruction.ShiftLeft => Wrap("<<"),
                Instruction.ShiftRightS32 or Instruction.ShiftRightU32 => Binary(">>"),
                Instruction.CompareEqual => Compare("=="),
                Instruction.CompareNotEqual => Compare("!="),
                Instruction.CompareLess or Instruction.CompareLessU32 => Compare("<"),
                Instruction.CompareLessOrEqual or Instruction.CompareLessOrEqualU32 => Compare("<="),
                Instruction.CompareGreater or Instruction.CompareGreaterU32 => Compare(">"),
                Instruction.CompareGreaterOrEqual or Instruction.CompareGreaterOrEqualU32 => Compare(">="),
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
            if (Stage != ShaderStage.Vertex && op.StorageKind == StorageKind.Input && op.SourcesCount == 1 &&
                (IoVariable)Constant(op.GetSource(0)) == IoVariable.SubgroupLaneId)
            {
                _laneId = true;
                if (_meshStage) _subgroupFunctions.Add(_function);
                return ("ctx.lane", AggregateType.U32);
            }
            if (Stage != ShaderStage.Vertex && op.StorageKind == StorageKind.Input && op.SourcesCount == 2 &&
                (IoVariable)Constant(op.GetSource(0)) == IoVariable.SubgroupLtMask)
            {
                if (Constant(op.GetSource(1)) != 0) throw Unsupported("subgroup mask above lane 31");
                _laneId = true;
                if (_meshStage) _subgroupFunctions.Add(_function);
                return ("((1u << ctx.lane) - 1u)", AggregateType.U32);
            }
            if (op.StorageKind is StorageKind.Input or StorageKind.Output && Stage != ShaderStage.Compute)
            {
                return StageIo(op, op.StorageKind == StorageKind.Output);
            }
            if (op.StorageKind == StorageKind.Input)
            {
                IoVariable input = (IoVariable)Constant(op.GetSource(0));
                if (op.SourcesCount == 2)
                {
                    switch (input)
                    {
                        case IoVariable.ThreadId:
                            _threadId = true;
                            return ($"ctx.tid[{As(op.GetSource(1), AggregateType.S32)}]", AggregateType.U32);
                        case IoVariable.GlobalId:
                            _globalId = true;
                            return ($"ctx.globalId[{As(op.GetSource(1), AggregateType.S32)}]", AggregateType.U32);
                        case IoVariable.CtaId:
                            _groupId = true;
                            return ($"ctx.gid[{As(op.GetSource(1), AggregateType.S32)}]", AggregateType.U32);
                    }
                }
                throw Unsupported($"compute input {input}");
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
            if (op.StorageKind == StorageKind.GlobalMemory)
            {
                return (GlobalWord(op, 2), AggregateType.U32);
            }
            if (op.StorageKind == StorageKind.GlobalMemoryVector && op.SourcesCount is (4 or 5))
            {
                int width = Constant(op.GetSource(2));
                int id = Constant(op.GetSource(3));
                MemoryDefinition memory = _parameters.Properties.LocalMemories[id];
                if (width is not (2 or 4) || memory.Type != (AggregateType.Array | AggregateType.U32) ||
                    memory.ArrayLength < width - 1)
                {
                    throw Unsupported("mapped global vector load layout");
                }
                _private[id] = memory;
                _rawVectorWidths.Add(width);
                // A coalesced vector load reached through one of GlobalToStorage's raw helpers carries its byte
                // offset after the local memory; the helper's own address check already chose which mapping to read.
                string address = op.SourcesCount == 4 ? GlobalAddress(op) : RawOffsetAddress(op, 4);
                return ($"dm_raw_load{width}({address}, ctx.local{id})", AggregateType.U32);
            }
            if (op.StorageKind == StorageKind.SharedMemory)
            {
                return Shared(op, 2);
            }
            if (op.StorageKind == StorageKind.LocalMemory)
            {
                return PrivateMemory(op, op.SourcesCount);
            }
            if (op.StorageKind == StorageKind.ConstantBuffer && op.SourcesCount >= 2)
            {
                int binding = Constant(op.GetSource(0));
                int field = Constant(op.GetSource(1));
                var props = _parameters.Properties;
                BufferDefinition buffer = props.ConstantBuffers[binding];
                if ((buffer.Name == "support_buffer" && binding == SupportBuffer.Binding || buffer.Name == "vb_info") && buffer.Layout == BufferLayout.Std140)
                {
                    return LoadSupport(op, buffer, field);
                }
                if (op.SourcesCount != 4 || field != 0) throw Unsupported("uniform buffer access shape");
                bool bounded = props.BoundedConstantBuffers.TryGetValue(binding, out int slot);
                if (op.GetSource(2) is AstOperand { Type: OperandType.Constant } row &&
                    op.GetSource(3) is AstOperand { Type: OperandType.Constant } lane)
                {
                    if (bounded && (long)row.Value * 4 + lane.Value >= props.FixedUniformWords[slot])
                    {
                        throw Unsupported("uniform offset past fixed binding extent");
                    }
                    return (UniformWord(binding, row.Value, lane.Value), AggregateType.U32);
                }

                buffer = GetUniform(binding);
                _fixedUniformBytes[buffer.Name] = -1;
                RecordDriverRead(buffer.Name, null);
                string vec = As(op.GetSource(2), AggregateType.U32);
                string elem = As(op.GetSource(3), AggregateType.U32);
                string words = UseBuffer(buffer);
                if (!bounded)
                {
                    return ($"{words}[{vec}][{elem}]", AggregateType.U32);
                }
                if (props.UniformSizesBinding < 0) throw Unsupported("bounded uniform without size table");
                string bytes = UniformWord(props.UniformSizesBinding, slot / 4, slot % 4);
                _boundedUniform = true;
                return ($"dm_uniform_read({words}, {vec}, {elem}, {bytes}, {buffer.Type.Fields[0].ArrayLength}u)", AggregateType.U32);
            }
            throw Unsupported($"{op.Inst} ({op.StorageKind})");
        }

        private (string, AggregateType) StageIo(AstOperation op, bool output)
        {
            var defs = _parameters.Definitions;
            IoVariable io = (IoVariable)Constant(op.GetSource(0));
            int count = op.SourcesCount - (op.Inst == Instruction.Store ? 1 : 0);
            if (_vertexLayer && output && io == IoVariable.PointSize && count == 1)
            {
                _privatePointSize = true;
                return ("ctx.pointSize", AggregateType.FP32);
            }
            if (Stage == ShaderStage.Vertex && !output && count == 1)
            {
                string builtin = io switch
                {
                    IoVariable.VertexIndex => "vertex_id",
                    IoVariable.InstanceIndex => "instance_id",
                    IoVariable.BaseVertex => "base_vertex",
                    IoVariable.BaseInstance => "base_instance",
                    _ => null,
                };
                if (builtin != null)
                {
                    _vertexBuiltins.Add(builtin);
                    return ($"as_type<int>(ctx.{builtin})", AggregateType.S32);
                }
                if (io == IoVariable.SubgroupLaneId) return ("0u", AggregateType.U32);
            }
            if (Stage == ShaderStage.Vertex && !output && count == 2 &&
                io is IoVariable.SubgroupEqMask or IoVariable.SubgroupGeMask or IoVariable.SubgroupGtMask or
                    IoVariable.SubgroupLeMask or IoVariable.SubgroupLtMask)
            {
                string mask = io is IoVariable.SubgroupEqMask or IoVariable.SubgroupGeMask or IoVariable.SubgroupLeMask
                    ? $"uint({As(op.GetSource(1), AggregateType.S32)} == 0)" : "0u";
                return (mask, AggregateType.U32);
            }
            if (Stage == ShaderStage.Fragment && !output && io == IoVariable.ThreadKill && count == 1)
            {
                return ("simd_is_helper_thread()", AggregateType.Bool);
            }
            if (Stage == ShaderStage.Fragment && !output && io == IoVariable.UserDefinedPerVertex && count == 3)
            {
                int encoded = Constant(op.GetSource(1));
                if ((uint)encoded >= Constants.MaxAttributes * 3u) throw Unsupported("per-vertex attribute location");
                int location = encoded / 3;
                string field = $"v{location}";
                if (_stageInputs.ContainsKey(field) && !_perVertexInputs.Contains(field))
                {
                    throw Unsupported($"attribute {location} read both per vertex and as an ordinary input");
                }
                _perVertexInputs.Add(field);
                _stageInputs[field] = (AggregateType.Vector4 | AggregateType.FP32, $"user(locn{location})");
                string vertex = (encoded % 3) switch { 0 => "first", 1 => "second", _ => "third" };
                return ($"ctx.stageIn.{field}.get(vertex_index::{vertex})[{As(op.GetSource(2), AggregateType.S32)}]", AggregateType.FP32);
            }
            if (Stage == ShaderStage.Fragment && !output && io == IoVariable.UserDefined && defs.IaIndexing && count == 3)
            {
                string Input(int location) => $"ctx.stageIn.v{location}";
                string component = As(op.GetSource(2), AggregateType.S32);
                void Declare(int location)
                {
                    CheckInterpolatedInput(location);
                    _stageInputs[$"v{location}"] = (AggregateType.Vector4 | AggregateType.FP32,
                        $"user(locn{location}){FragmentInterpolation(defs, location)}");
                }
                if (op.GetSource(1) is AstOperand { Type: OperandType.Constant } location)
                {
                    if ((uint)location.Value >= Constants.MaxAttributes) throw Unsupported("indexed fragment attribute location");
                    Declare(location.Value);
                    return ($"{Input(location.Value)}[{component}]", AggregateType.FP32);
                }
                _indexedFragmentInput = true;
                for (int i = 0; i < Constants.MaxAttributes; i++) Declare(i);
                return ($"dm_fragment_input(ctx.stageIn, {As(op.GetSource(1), AggregateType.U32)}, uint({component}))", AggregateType.FP32);
            }
            string name;
            string attribute;
            AggregateType type;
            if (io == IoVariable.UserDefined && count == 3 && defs.HasPerLocationInputOrOutput(io, output))
            {
                int location = Constant(op.GetSource(1));
                if ((uint)location >= 32) throw Unsupported("stage attribute location");
                name = $"v{location}";
                type = defs.GetUserDefinedType(location, output);
                attribute = Stage == ShaderStage.Vertex && !output ? $"attribute({location})" : $"user(locn{location})";
                if (Stage == ShaderStage.Vertex && !output && (_integerInputs & (1u << location)) != 0)
                {
                    type = AggregateType.Vector4 | AggregateType.U32;
                }
                if (Stage == ShaderStage.Fragment && !output)
                {
                    CheckInterpolatedInput(location);
                    attribute += FragmentInterpolation(defs, location);
                }
            }
            else if (Stage == ShaderStage.Fragment && output && io == IoVariable.FragmentOutputColor && count == 3)
            {
                int location = Constant(op.GetSource(1));
                if ((uint)location >= 8) throw Unsupported("fragment color location");
                name = $"color{location}";
                attribute = $"color({location})";
                type = defs.GetFragmentOutputColorType(location);
            }
            else
            {
                (name, attribute, type) = (Stage, output, io, count) switch
                {
                    // Depth and colour passes can use different vertex programs for the same geometry.
                    (ShaderStage.Vertex, true, IoVariable.Position, 2) =>
                        ("position", "position, invariant", AggregateType.FP32 | AggregateType.Vector4),
                    (ShaderStage.Fragment, false, IoVariable.FragmentCoord, 2) =>
                        ("position", "position", AggregateType.FP32 | AggregateType.Vector4),
                    (ShaderStage.Vertex, true, IoVariable.PointSize, 1) =>
                        ("pointSize", "point_size", AggregateType.FP32),
                    (ShaderStage.Vertex, true, IoVariable.ViewportIndex, 1) =>
                        ("viewport", "viewport_array_index", AggregateType.U32),
                    (ShaderStage.Vertex, true, IoVariable.Layer, 1) =>
                        ("layer", "render_target_array_index", AggregateType.U32),
                    (ShaderStage.Vertex, true, IoVariable.ClipDistance, 2) =>
                        ("clipDistance", "clip_distance", AggregateType.FP32 | AggregateType.Array),
                    (ShaderStage.Fragment, true, IoVariable.FragmentOutputDepth, 1) =>
                        ("depth", "depth(any)", AggregateType.FP32),
                    (ShaderStage.Fragment, true, IoVariable.FragmentOutputSampleMask, 1) =>
                        ("sampleMask", "sample_mask", AggregateType.U32),
                    (ShaderStage.Fragment, false, IoVariable.FrontFacing, 1) =>
                        ("frontFacing", "front_facing", AggregateType.Bool),
                    (ShaderStage.Fragment, false, IoVariable.PrimitiveId, 1) =>
                        ("primitiveId", "primitive_id", AggregateType.U32),
                    (ShaderStage.Fragment, false, IoVariable.PointCoord, 2) =>
                        ("pointCoord", "point_coord", AggregateType.FP32 | AggregateType.Vector2),
                    (ShaderStage.Fragment, false, IoVariable.BaryCoord, 2) =>
                        ("baryCoord", "barycentric_coord, center_perspective", AggregateType.FP32 | AggregateType.Vector3),
                    (ShaderStage.Fragment, false, IoVariable.BaryCoordNoPersp, 2) =>
                        ("baryCoordNoPersp", "barycentric_coord, center_no_perspective", AggregateType.FP32 | AggregateType.Vector3),
                    _ => throw Unsupported($"{Stage} {(output ? "output" : "input")} {io}"),
                };
            }
            (output ? _stageOutputs : _stageInputs)[name] = (type, attribute);
            string value = $"ctx.{(output ? "stageOut" : "stageIn")}.{name}";
            AggregateType element = type & AggregateType.ElementTypeMask;
            if (type != element) value += $"[{As(op.GetSource(count - 1), AggregateType.S32)}]";
            return (value, element);
        }

        private void CheckInterpolatedInput(int location)
        {
            if (_perVertexInputs.Contains($"v{location}"))
            {
                throw Unsupported($"attribute {location} read both per vertex and as an ordinary input");
            }
        }

        private (string, AggregateType) LoadSupport(AstOperation op, BufferDefinition buffer, int field)
        {
            StructureField[] fields = buffer.Type.Fields;
            if ((uint)field >= fields.Length) throw Unsupported("support buffer field");
            AggregateType type = fields[field].Type;
            int row = fields.Take(field).Sum(f => (f.Type & AggregateType.Array) != 0 ? f.ArrayLength : 1);
            int index = 2;
            string vec = row.ToString();
            if ((type & AggregateType.Array) != 0 && index < op.SourcesCount)
            {
                vec = $"({row}u + {As(op.GetSource(index++), AggregateType.U32)})";
            }
            string lane = "0";
            if ((type & AggregateType.ElementCountMask) == AggregateType.Vector4 && index < op.SourcesCount)
            {
                lane = As(op.GetSource(index++), AggregateType.U32);
            }
            if (index != op.SourcesCount ||
                op.SourcesCount != 2 + ((type & AggregateType.Array) != 0 ? 1 : 0) +
                    ((type & AggregateType.ElementCountMask) == AggregateType.Vector4 ? 1 : 0))
            {
                throw Unsupported("support buffer access shape");
            }
            AggregateType element = type & AggregateType.ElementTypeMask;
            return ($"as_type<{TypeName(element)}>({UseBuffer(buffer)}[{vec}][{lane}])", element);
        }

        private (string, AggregateType) PrivateMemory(AstOperation op, int count)
        {
            int id = Constant(op.GetSource(0));
            MemoryDefinition memory = _parameters.Properties.LocalMemories[id];
            bool array = (memory.Type & AggregateType.Array) != 0;
            AggregateType type = memory.Type & AggregateType.ElementTypeMask;
            if (memory.Type != (array ? AggregateType.Array | type : type) ||
                count != (array ? 2 : 1) || memory.ArrayLength <= 0)
            {
                throw Unsupported("thread-private memory layout or access shape");
            }
            _private[id] = memory;
            string index = array ? As(op.GetSource(1), AggregateType.S32) : "0";
            return ($"ctx.local{id}[{index}]", type);
        }

        private string[] PrivateVectorWords(AstOperation op, int width)
        {
            int id = Constant(op.GetSource(0));
            MemoryDefinition memory = _private[id];
            if (memory.Type != (AggregateType.U32 | AggregateType.Array) ||
                op.GetSource(1) is not AstOperand { Type: OperandType.Constant, Value: >= 0 } index ||
                index.Value > memory.ArrayLength - width)
            {
                return null;
            }

            // Explicit word accesses let Metal promote fixed private slots without assuming vector alignment.
            return Enumerable.Range(index.Value, width).Select(word => $"ctx.local{id}[{word}]").ToArray();
        }

        private (string, AggregateType) Shared(AstOperation op, int count)
        {
            if (op.SourcesCount != count) throw Unsupported("threadgroup memory access shape");
            int id = Constant(op.GetSource(0));
            MemoryDefinition memory = _parameters.Properties.SharedMemories[id];
            AggregateType type = memory.Type & AggregateType.ElementTypeMask;
            if (memory.Type != (AggregateType.Array | type) || memory.ArrayLength <= 0 || memory.ZeroInit)
            {
                throw Unsupported("threadgroup memory layout");
            }
            _shared[id] = memory;
            return ($"ctx.shared{id}[{As(op.GetSource(1), AggregateType.S32)}]", type);
        }

        private static int SharedBytes(MemoryDefinition memory) => checked((memory.ArrayLength * memory.Type.GetSizeInBytes() + 15) & ~15);
        private string SharedSpace(int id) => _spillShared || _meshScratch && id == _meshMemoryId ? "device" : "threadgroup";
        private string SharedFenceFlags => _spillShared || _meshScratch ? "mem_flags::mem_device | mem_flags::mem_threadgroup" : "mem_flags::mem_threadgroup";

        // Relaxed Metal math may optimize away isnan().
        private static string IsNan(string value, string uintType) =>
            $"((as_type<{uintType}>({value}) & 0x7fffffffu) > 0x7f800000u)";

        private IAstNode TileSource(IAstNode value)
        {
            while (true)
            {
                if (value is AstOperand local && _tileDefinitions.TryGetValue(local, out var source))
                    value = source;
                else if (value is AstOperation { Inst: Instruction.Copy } copy)
                    value = copy.GetSource(0);
                else
                    return value;
            }
        }

        private bool TileUniform(IAstNode node, out int binding, out int field, out int row, out int lane)
        {
            binding = field = row = lane = 0;
            if (TileSource(node) is not AstOperation { Inst: Instruction.Load, StorageKind: StorageKind.ConstantBuffer } load ||
                load.SourcesCount is < 3 or > 4 ||
                load.GetSource(0) is not AstOperand { Type: OperandType.Constant } b ||
                load.GetSource(1) is not AstOperand { Type: OperandType.Constant } f ||
                load.GetSource(2) is not AstOperand { Type: OperandType.Constant } r)
                return false;
            if (load.SourcesCount == 4)
            {
                if (load.GetSource(3) is not AstOperand { Type: OperandType.Constant, Value: >= 0 and < 4 } l)
                    return false;
                lane = l.Value;
            }
            else if (b.Value != SupportBuffer.Binding)
                return false;
            (binding, field, row) = (b.Value, f.Value, r.Value);
            return true;
        }

        private int[] TileCoordinate(IAstNode coordinate, int axis)
        {
            if (TileSource(coordinate) is not AstOperation multiply ||
                (multiply.Inst & (Instruction.Mask | Instruction.FP32 | Instruction.FP64)) != (Instruction.Multiply | Instruction.FP32))
                return null;
            for (int i = 0; i < 2; i++)
            {
                if (!TileUniform(multiply.GetSource(1 - i), out int binding, out int field, out int row, out int lane) ||
                    field != 0 || (uint)row >= 4096 ||
                    !_parameters.Properties.ConstantBuffers.TryGetValue(binding, out var uniform) ||
                    !uniform.Name.StartsWith("fp_c", StringComparison.Ordinal) ||
                    !int.TryParse(uniform.Name.AsSpan(4), out int bank) || bank is < 3 or > 16)
                    continue;
                var pixel = TileSource(multiply.GetSource(i));
                if (pixel is AstOperation divide &&
                    (divide.Inst & (Instruction.Mask | Instruction.FP32 | Instruction.FP64)) == (Instruction.Divide | Instruction.FP32) &&
                    TileUniform(divide.GetSource(1), out int scale, out int member, out int index, out _) &&
                    scale == SupportBuffer.Binding && member == (int)SupportBufferField.RenderScale && index == 0)
                    pixel = TileSource(divide.GetSource(0));
                if (pixel is AstOperation { Inst: Instruction.Load, StorageKind: StorageKind.Input, SourcesCount: 2 } load &&
                    load.GetSource(0) is AstOperand { Type: OperandType.Constant, Value: (int)IoVariable.FragmentCoord } &&
                    load.GetSource(1) is AstOperand { Type: OperandType.Constant } component && component.Value == axis)
                    return [bank - 3, row, lane];
            }
            return null;
        }

        // An interpolated output component: its location and the component read, or -1 for both when the value is not
        // one. StageIo reads a per-location attribute as (location, component) loads of the input.
        private bool TileAttribute(IAstNode node, out int location, out int component)
        {
            location = component = -1;
            if (TileSource(node) is not AstOperation { Inst: Instruction.Load, StorageKind: StorageKind.Input, SourcesCount: 3 } load ||
                load.GetSource(0) is not AstOperand { Type: OperandType.Constant, Value: (int)IoVariable.UserDefined } ||
                load.GetSource(1) is not AstOperand { Type: OperandType.Constant } loc || (uint)loc.Value >= 32 ||
                load.GetSource(2) is not AstOperand { Type: OperandType.Constant } part || (uint)part.Value > 3)
            {
                return false;
            }
            (location, component) = (loc.Value, part.Value);
            return true;
        }

        // The other coordinate a readable-tile sample answers: the one divided by its own w (dmsh_fetch.py _proj,
        // docs/shader_rewrite_audit.md 42). X[axis] / X.w, either as a quotient or as a product with 1 / X.w, with X
        // the interpolated output at the returned location: the screen position the vertex program wrote (its entry
        // is proved in ScreenLocations), divided by the clip w interpolated with it. Metal interpolates a perspective
        // varying so that this quotient is the same at every fragment of the pixel, which is what the tile read of
        // that pixel returns.
        private int TileProjective(IAstNode coordinate, int axis)
        {
            if (TileSource(coordinate) is not AstOperation operation)
                return -1;

            Instruction inst = operation.Inst & (Instruction.Mask | Instruction.FP32 | Instruction.FP64);
            if (inst == (Instruction.Divide | Instruction.FP32) && operation.SourcesCount == 2)
            {
                if (TileAttribute(operation.GetSource(0), out int at, out int ac) && ac == axis &&
                    TileAttribute(operation.GetSource(1), out int bt, out int bc) && bc == 3 && at == bt)
                {
                    return at;
                }
            }
            else if (inst == (Instruction.Multiply | Instruction.FP32) && operation.SourcesCount == 2)
            {
                for (int i = 0; i < 2; i++)
                {
                    if (!TileAttribute(operation.GetSource(i), out int locn, out int comp) || comp != axis ||
                        TileSource(operation.GetSource(1 - i)) is not AstOperation reciprocal ||
                        (reciprocal.Inst & (Instruction.Mask | Instruction.FP32 | Instruction.FP64)) != (Instruction.Divide | Instruction.FP32) ||
                        reciprocal.SourcesCount != 2 ||
                        reciprocal.GetSource(0) is not AstOperand { Type: OperandType.Constant } one ||
                        BitConverter.Int32BitsToSingle(one.Value) != 1f ||
                        !TileAttribute(reciprocal.GetSource(1), out int wl, out int wc) || wc != 3 || wl != locn)
                    {
                        continue;
                    }
                    return locn;
                }
            }
            return -1;
        }

        // A tile read needs both axes at the same thing: the same uniform bank for a pixel-position sample, the same
        // interpolated output for a projective one.
        private bool TileCoordinatePair(AstTextureOperation op, out int[] x, out int[] y, out int locn)
        {
            (x, y) = (null, null);
            locn = -1;
            if (TileCoordinate(op.GetSource(0), 0) is int[] ax && TileCoordinate(op.GetSource(1), 1) is int[] ay)
            {
                (x, y) = (ax, ay);
                return true;
            }
            int first = TileProjective(op.GetSource(0), 0);
            if (first >= 0 && TileProjective(op.GetSource(1), 1) == first)
            {
                locn = first;
                return true;
            }
            return false;
        }

        private (string, AggregateType) Image(AstTextureOperation op, Func<string, int, string> sanitizeCoords = null)
        {
            bool query = op.Inst == Instruction.TextureQuerySize;
            bool queryLod = op.Inst == Instruction.Lod;
            bool sampled = query || queryLod || op.Inst == Instruction.TextureSample;
            bool write = op.Inst == Instruction.ImageStore;
            if (op.Set != 0 && !(op.Set == 2 && sampled && _parameters.Properties.Textures[op.GetTextureSetAndBinding()].Name == "trb_data"))
            {
                throw Unsupported($"texture descriptor set {op.Set}");
            }

            var props = _parameters.Properties;
            var key = op.GetTextureSetAndBinding();
            TextureDefinition def = sampled ? props.Textures[key] : props.Images[key];
            if (sampled && def.Set == 2 && def.Name == "trb_data")
            {
                if (op.Inst != Instruction.TextureSample || op.Type != SamplerType.TextureBuffer ||
                    op.SourcesCount != 1 || op.Index != 1 || op.Flags != TextureFlags.IntCoords)
                    throw Unsupported("geometry topology table access");
                var table = new BufferDefinition(BufferLayout.Std430, def.Set, def.Binding, def.Name,
                    new StructureType([new(AggregateType.Array | AggregateType.U32, "data", 0)]));
                return ($"as_type<float>({UseBuffer(table)}[{As(op.GetSource(0), AggregateType.U32)}])", AggregateType.FP32);
            }
            bool bufferImage = !sampled && op.Type == SamplerType.TextureBuffer;
            bool bufferTexture = sampled && (query ? def.Type : op.Type) == SamplerType.TextureBuffer;
            if (!sampled && _wideAtomicImages.Contains(def.Binding))
                throw Unsupported("ordinary access to a 64-bit atomic image");
            TextureDefinition? separateSampler = op.IsSeparate ? props.Textures[op.GetSamplerSetAndBinding()] : null;
            bool textureIndexed = def.ArrayLength != 1;
            bool samplerIndexed = separateSampler is { ArrayLength: not 1 };
            int tileSlot = -1;
            if (Stage == ShaderStage.Fragment && sampled)
            {
                if (_tileSamples.TryGetValue(op, out int known))
                    tileSlot = known;
                else if (_function == _functions[0] && op.Inst == Instruction.TextureSample &&
                    op.Type == SamplerType.Texture2D && op.Flags == TextureFlags.None &&
                    !textureIndexed && !def.Separate && !op.IsSeparate && op.SourcesCount == 2 &&
                    _tileReads.Count < 32 && TileCoordinatePair(op, out int[] x, out int[] y, out int locn))
                {
                    // A projective sample reads the tile only where the pixel's own input is interpolated with the
                    // clip w it divides by; a flat or screen-linear varying is not (the host's proof cannot tell).
                    if (locn >= 0 && _parameters.Definitions.ImapTypes[locn].GetFirstUsedType() != PixelImap.Perspective)
                        _otherTextureReads.Add(def.Name);
                    else
                    {
                        tileSlot = _tileReads.Count;
                        _tileSamples.Add(op, tileSlot);
                        _tileReads.Add(new(def.Name, x, y, locn));
                    }
                }
                else
                    _otherTextureReads.Add(def.Name);
            }
            bool rowWrapped = !textureIndexed && def.Type == SamplerType.Texture2D && props.BufferRowWidths.ContainsKey(key);
            if ((textureIndexed && !def.UniformHandleTable && !def.BindlessPool) ||
                (samplerIndexed && separateSampler is { BindlessPool: false }) ||
                (props.BufferImageBiases.ContainsKey(key) && !bufferImage) ||
                (props.BufferTextureBiases.ContainsKey(key) && !bufferTexture && !rowWrapped))
            {
                throw Unsupported($"image resource {def.Name} ({def.Type}, array length {def.ArrayLength}, " +
                    $"separate {op.IsSeparate}, table {def.UniformHandleTable}, image bias {props.BufferImageBiases.ContainsKey(key)}, " +
                    $"texture bias {props.BufferTextureBiases.ContainsKey(key)})");
            }

            // Synthetic size queries inherit sampling flags but only consume a mip level.
            SamplerType type = query ? def.Type : op.Type;
            TextureFlags flags = query ? op.Flags & TextureFlags.Bindless : op.Flags;
            SamplerType shape = type & SamplerType.Mask;
            bool array = type.HasFlag(SamplerType.Array);
            bool shadow = type.HasFlag(SamplerType.Shadow);
            bool cube = shape == SamplerType.TextureCube;
            bool fetch = flags.HasFlag(TextureFlags.IntCoords);
            if (bufferTexture)
            {
                if (textureIndexed || op.IsSeparate || (!query && (op.Inst != Instruction.TextureSample ||
                    flags != TextureFlags.IntCoords || op.SourcesCount != 1)))
                    throw Unsupported($"buffer texture {op.Inst}, {op.Flags}");

                _images[(def.Binding, 0)] = ("texture_buffer<float, access::read>", def.Name);
                string resource = $"ctx.resources->{def.Name}";
                string bias = BufferBias(key, props.BufferTextureBiases);
                if (query)
                {
                    if (op.Index != 0) throw Unsupported($"buffer texture size component {op.Index}");
                    string width = $"{resource}.get_width()";
                    return ($"as_type<int>({width} - min({width}, {bias}))", AggregateType.S32);
                }

                if (op.Index is <= 0 or > 15) throw Unsupported($"image result mask {op.Index}");
                _bufferImageLoad = true;
                string components = new("xyzw".Where((_, i) => (op.Index & (1 << i)) != 0).ToArray());
                return ($"dm_buffer_image_load({resource}, {As(op.GetSource(0), AggregateType.U32)}, {bias}).{components}",
                    op.GetVectorType(AggregateType.FP32));
            }
            bool explicitLod = flags.HasFlag(TextureFlags.LodLevel);
            bool lodBias = flags.HasFlag(TextureFlags.LodBias);
            bool offset = flags.HasFlag(TextureFlags.Offset);
            bool offsets = flags.HasFlag(TextureFlags.Offsets);
            bool gather = flags.HasFlag(TextureFlags.Gather);
            bool derivatives = flags.HasFlag(TextureFlags.Derivatives);
            bool multisample = type.HasFlag(SamplerType.Multisample);
            TextureFlags supported = sampled ? TextureFlags.IntCoords | TextureFlags.LodLevel : TextureFlags.None;
            if (op.Inst == Instruction.TextureSample && !shadow && !fetch)
            {
                supported |= TextureFlags.LodBias;
                if (shape is SamplerType.Texture2D or SamplerType.Texture3D) supported |= TextureFlags.Derivatives;
                if (shape == SamplerType.Texture3D) supported |= TextureFlags.Offset;
            }
            if (rowWrapped && fetch && shape == SamplerType.Texture2D)
                supported |= TextureFlags.RowWrap;
            if (sampled && shape == SamplerType.Texture2D)
            {
                supported |= TextureFlags.Offset | TextureFlags.Offsets | TextureFlags.Gather;
            }
            if ((flags & ~supported) != 0 ||
                (gather && (fetch || explicitLod)) ||
                (offsets && (!gather || offset)) ||
                (lodBias && (explicitLod || gather)) ||
                (derivatives && (explicitLod || lodBias || gather)) ||
                (queryLod && (Stage != ShaderStage.Fragment || shadow || flags != TextureFlags.None || (uint)op.Index > 1)) ||
                (multisample && (shape != SamplerType.Texture2D || shadow ||
                    (!query && (op.Inst != Instruction.TextureSample || !fetch ||
                        (flags & ~(TextureFlags.IntCoords | TextureFlags.LodLevel)) != 0)))) ||
                ((shadow || cube) && fetch) ||
                (!bufferImage && shape is not (SamplerType.Texture2D or SamplerType.Texture3D or SamplerType.TextureCube)) ||
                (type & ~(SamplerType.Mask | SamplerType.Array | SamplerType.Shadow | SamplerType.Multisample)) != 0 ||
                (cube && !sampled) ||
                (shadow && (!sampled || shape == SamplerType.Texture3D)) ||
                (array && shape == SamplerType.Texture3D))
            {
                throw Unsupported($"{op.Inst} {type} ({op.Flags})");
            }

            int dims = type.Dimensions;
            int first = (textureIndexed ? 1 : 0) + (samplerIndexed ? 1 : 0);
            if (op.SourcesCount < first) throw Unsupported("missing handle table index");
            string Resource(TextureDefinition resourceDef, int part, string name, string element, int index = 0)
            {
                string resource = $"ctx.resources->{name}";
                if (resourceDef.UniformHandleTable || resourceDef.BindlessPool)
                {
                    _handleTableElements[name] = element;
                    _images[(resourceDef.Binding, part)] = ($"constant DmHandleTable_{name}*", name);
                    string selected = $"min({As(op.GetSource(index), AggregateType.U32)}, {resource}->n)";
                    if (resourceDef.BindlessPool)
                    {
                        string kind = element == "sampler" ? "sampler" : sampled ? "texture" : "image";
                        _poolKinds[name] = kind;
                        if (kind == "texture") selected = $"dm_pool_mark({resource}, {selected})";
                    }
                    return $"(&{resource}->e[0])[{selected}]";
                }
                _images[(resourceDef.Binding, part)] = (element, name);
                return resource;
            }
            string textureType = bufferImage ? "texture_buffer" :
                $"{(shadow ? "depth" : "texture")}{(cube ? "cube" : $"{dims}d")}{(multisample ? "_ms" : "")}{(array ? "_array" : "")}";
            if (query)
            {
                if (shape == SamplerType.Texture2D && !array && !textureIndexed && op.Index == 2)
                {
                    // TXQ has no shape field; a 2D declaration does not prove that the bound texture has only one layer.
                    string name = def.Name + "_depth";
                    _images[(def.Binding, 2)] = ("uint2", name);
                    string metadata = $"ctx.resources->{name}";
                    string level = multisample ? "0u" : As(op.GetSource(first), AggregateType.U32);
                    return ($"as_type<int>({metadata}.y != 0u ? max(1u, {metadata}.x >> min({level}, 31u)) : {metadata}.x)", AggregateType.S32);
                }
                string texture = Resource(def, 0, def.Name, $"{textureType}<float, access::{(multisample ? "read" : "sample")}>");
                if (multisample && op.Index == 3) throw Unsupported("multisample mip count");
                if (op.Index == 3) return ($"as_type<int>({texture}.get_num_mip_levels())", AggregateType.S32);
                int sizeDims = cube ? 2 : dims;
                if (array && op.Index == sizeDims) return ($"as_type<int>({texture}.get_array_size())", AggregateType.S32);
                if ((uint)op.Index >= sizeDims || (!multisample && op.SourcesCount <= first))
                {
                    throw Unsupported($"texture size query {def.Name}, {type}, component {op.Index}, {op.SourcesCount} operands ({first} indices)");
                }
                string lod = multisample ? "" : As(op.GetSource(first), AggregateType.U32);
                string dimension = op.Index switch { 0 => "width", 1 => "height", _ => "depth" };
                if (rowWrapped && op.Index == 0)
                {
                    string width = BufferBias(key, props.BufferRowWidths);
                    return ($"as_type<int>({width} != 0u ? min({width}, 16384u) : {texture}.get_width({lod}))", AggregateType.S32);
                }
                return ($"as_type<int>({texture}.get_{dimension}({lod}))", AggregateType.S32);
            }
            int referenceIndex = first + dims + (array && !queryLod ? 1 : 0);
            int derivativeIndex = referenceIndex + (shadow ? 1 : 0);
            int lodIndex = derivativeIndex + (derivatives ? 2 * dims : 0);
            int offsetIndex = lodIndex + (multisample || explicitLod ? 1 : 0);
            int biasIndex = offsetIndex + (offsets ? dims * 4 : offset ? dims : 0);
            int componentIndex = biasIndex + (lodBias ? 1 : 0);
            int expected = componentIndex + (gather && !shadow ? 1 : 0);
            if (write ? op.SourcesCount <= referenceIndex || op.SourcesCount > referenceIndex + 4 : op.SourcesCount != expected)
            {
                throw Unsupported($"{op.Inst} operand count");
            }
            AggregateType element = sampled ? AggregateType.FP32 : op.Format.GetComponentType();
            if (element is not (AggregateType.FP32 or AggregateType.S32 or AggregateType.U32))
            {
                throw Unsupported($"image component type {element}");
            }
            if (def.Flags.HasFlag(TextureUsageFlags.ImageCoherent)) throw Unsupported("coherent image access");
            string access = multisample ? "read" : "sample";
            if (!sampled)
            {
                var previous = _imageAccess.GetValueOrDefault(def.Binding);
                var used = (Read: previous.Read || !write, Write: previous.Write || write);
                _imageAccess[def.Binding] = used;
                access = used.Read && used.Write ? "read_write" : used.Write ? "write" : "read";
            }
            string image = Resource(def, 0, def.Name, $"{textureType}<{TypeName(element)}, access::{access}>");
            AggregateType coordType = !sampled || fetch ? AggregateType.U32 : AggregateType.FP32;
            string coord;
            if (bufferImage)
            {
                string bias;
                if (def.BindlessPool)
                {
                    string pool = $"ctx.resources->{def.Name}";
                    bias = $"reinterpret_cast<constant uint*>(reinterpret_cast<constant uchar*>({pool}) + {pool}->bias)[min({As(op.GetSource(0), AggregateType.U32)}, {pool}->n)]";
                }
                else
                {
                    bias = BufferBias(key, props.BufferImageBiases);
                }
                coord = $"{As(op.GetSource(first), coordType)}, {bias}";
            }
            else
            {
                coord = $"{TypeName(coordType)}{dims}({string.Join(", ", Enumerable.Range(first, dims).Select(i => As(op.GetSource(i), coordType)))})";
            }
            string layer = array && !queryLod ? $", {As(op.GetSource(first + dims), AggregateType.U32)}" : "";
            string OffsetAt(int index) =>
                $"int{dims}({string.Join(", ", Enumerable.Range(index, dims).Select(i => As(op.GetSource(i), AggregateType.S32)))})";
            string delta = offset ? OffsetAt(offsetIndex) : "int2(0)";
            if (write)
            {
                string values = string.Join(", ", Enumerable.Range(referenceIndex, 4).Select(i =>
                    i < op.SourcesCount ? As(op.GetSource(i), element) : $"{TypeName(element)}(0)"));
                if (bufferImage)
                {
                    _bufferImageStore = true;
                    return ($"dm_buffer_image_store({image}, {coord}, {TypeName(element)}4({values}))", AggregateType.Void);
                }
                return ($"{image}.write({TypeName(element)}4({values}), {coord}{layer})", AggregateType.Void);
            }

            string expr;
            if (bufferImage)
            {
                _bufferImageLoad = true;
                expr = $"dm_buffer_image_load({image}, {coord})";
            }
            else if (!sampled || fetch)
            {
                string lod = multisample || explicitLod ? $", {As(op.GetSource(lodIndex), AggregateType.U32)}" : "";
                if (offset) coord = $"({coord} + as_type<uint2>({delta}))";
                if (flags.HasFlag(TextureFlags.RowWrap))
                {
                    _rowWrappedFetch = true;
                    string level = explicitLod ? As(op.GetSource(lodIndex), AggregateType.U32) : "0u";
                    expr = $"dm_row_fetch({image}, {coord}, {level}, {BufferBias(key, props.BufferTextureBiases)}, {BufferBias(key, props.BufferRowWidths)})";
                }
                else
                {
                    expr = $"{image}.read({coord}{layer}{lod})";
                }
            }
            else
            {
                string samplerName = def.Name + "Smplr";
                TextureDefinition samplerDef = def;
                int samplerIndex = 0;
                int part = 1;
                if (op.IsSeparate)
                {
                    if (op.SamplerSet != 0) throw Unsupported($"sampler set {op.SamplerSet}");
                    TextureDefinition sampler = separateSampler.Value;
                    if (sampler.Type != SamplerType.None) throw Unsupported("invalid sampler");
                    samplerName = sampler.Name;
                    samplerDef = sampler;
                    samplerIndex = textureIndexed ? 1 : 0;
                    part = 0;
                }
                else if (def.Separate)
                {
                    throw Unsupported("sampled texture without a sampler");
                }
                string samplerResource = Resource(samplerDef, part, samplerName, "sampler", samplerIndex);
                if (queryLod)
                {
                    string method = op.Index == 0 ? "calculate_clamped_lod" : "calculate_unclamped_lod";
                    return ($"{image}.{method}({samplerResource}, {coord})", AggregateType.FP32);
                }
                string safeCoords = (sanitizeCoords ?? throw Unsupported("sample outside assignment"))(coord, dims);
                string args = $"{samplerResource}, {safeCoords}{layer}";
                if (gather)
                {
                    string Gather(string d)
                    {
                        if (shadow)
                        {
                            return $"{image}.gather_compare({args}, {As(op.GetSource(referenceIndex), AggregateType.FP32)}, {d})";
                        }
                        if (op.GetSource(componentIndex) is not AstOperand { Type: OperandType.Constant, Value: >= 0 and <= 3 } component)
                        {
                            string selector = As(op.GetSource(componentIndex), AggregateType.U32);
                            // Metal requires a literal component. Keep the four choices explicit; the guest
                            // component selects one gather, including the per-offset form below.
                            string Choice(int c) => $"{image}.gather({args}, {d}, component::{"xyzw"[c]})";
                            return $"(({selector}) == 0u ? {Choice(0)} : ({selector}) == 1u ? {Choice(1)} : ({selector}) == 2u ? {Choice(2)} : {Choice(3)})";
                        }
                        return $"{image}.gather({args}, {d}, component::{"xyzw"[component.Value]})";
                    }
                    // Each explicit offset selects the (i0, j0) texel of its footprint.
                    expr = offsets
                        ? $"float4({string.Join(", ", Enumerable.Range(0, 4).Select(i => Gather(OffsetAt(offsetIndex + i * dims)) + ".w"))})"
                        : Gather(delta);
                }
                else
                {
                    string lod = explicitLod ? $", level({As(op.GetSource(lodIndex), AggregateType.FP32)})" :
                        Stage == ShaderStage.Fragment ? "" : ", level(0.0f)";
                    if (lodBias)
                    {
                        string bias = As(op.GetSource(biasIndex), AggregateType.FP32);
                        lod = Stage == ShaderStage.Fragment ? $", bias({bias})" : $", level({bias})";
                    }
                    if (derivatives)
                    {
                        string Gradient(int start) => $"float{dims}({string.Join(", ", Enumerable.Range(start, dims)
                            .Select(i => As(op.GetSource(i), AggregateType.FP32)))})";
                        lod = $", gradient{dims}d({Gradient(derivativeIndex)}, {Gradient(derivativeIndex + dims)})";
                    }
                    if (shadow)
                    {
                        string reference = As(op.GetSource(referenceIndex), AggregateType.FP32);
                        return ($"{image}.sample_compare({args}, {reference}{lod}{(offset ? $", {delta}" : "")})", AggregateType.FP32);
                    }
                    string offsetArg = offset ? $", {delta}" : "";
                    expr = $"{image}.sample({args}{lod}{offsetArg})";
                    if (element == AggregateType.FP32 && !textureIndexed && !samplerIndexed &&
                        samplerName.EndsWith("Smplr", StringComparison.Ordinal))
                    {
                        if (!_borderSamplers.ContainsKey(samplerName) && _borderSamplers.Count < 32)
                            _borderSamplers.Add(samplerName, _borderSamplers.Count);
                        if (_borderSamplers.TryGetValue(samplerName, out int bit))
                            expr = $"dm_sample_border({image}, {samplerResource}, {samplerResource}_w, ctx.resources->dm_border, {bit}u, {safeCoords}{layer}{lod}{offsetArg})";
                    }
                }
            }

            if (op.Index is <= 0 or > 15) throw Unsupported($"image result mask {op.Index}");
            if (tileSlot >= 0)
                expr = $"(ctx.tile != nullptr && ctx.tile->fx[{tileSlot}] >= 0 ? ctx.tile->colors[ctx.tile->fx[{tileSlot}]] : {expr})";
            string swizzle = new("xyzw".Where((_, i) => (op.Index & (1 << i)) != 0).ToArray());
            return ($"{expr}.{swizzle}", op.GetVectorType(element));
        }

        private static string FragmentInterpolation(ShaderDefinitions defs, int location) => defs.ImapTypes[location].GetFirstUsedType() switch
        {
            PixelImap.Constant => ", flat",
            PixelImap.ScreenLinear => ", center_no_perspective",
            _ => ", center_perspective",
        };

        private static string ImageShape(int dims, bool array) => dims == 1 ? "_buffer" : $"{dims}d{(array ? "_array" : "")}";

        private string BufferBias(SetBindingPair key, IReadOnlyDictionary<SetBindingPair, int> biases)
        {
            if (!biases.TryGetValue(key, out int bias))
                throw Unsupported("buffer resource without an offset table entry");

            string table = UseBuffer(GetUniform(_parameters.Properties.BufferImageBiasBinding));
            return $"{table}[{bias >> 2}][{bias & 3}]";
        }

        private (string, AggregateType) ImageAtomic(AstTextureOperation op)
        {
            _writesDevice = true;
            const TextureFlags metadata = TextureFlags.AtomicMetal | TextureFlags.AtomicDiscardResult;
            string operation = (op.Flags & ~metadata) switch
            {
                TextureFlags.None => "add",
                TextureFlags.BitwiseOr => "or",
                TextureFlags.BitwiseAnd => "and",
                TextureFlags.BitwiseXor => "xor",
                TextureFlags.Swap => "exchange",
                TextureFlags.CAS => "cas",
                TextureFlags.Minimum => "min",
                TextureFlags.Maximum => "max",
                _ => null,
            };
            bool wide = op.Format == TextureFormat.R32G32Uint;
            bool buffer = op.Type == SamplerType.TextureBuffer;
            bool array = op.Type == (SamplerType.Texture2D | SamplerType.Array);
            int dims = buffer ? 1 : op.Type == SamplerType.Texture3D ? 3 : 2;
            int coordinateCount = dims + (array ? 1 : 0);
            if (wide && (operation is not ("min" or "max") || !op.Flags.HasFlag(TextureFlags.AtomicDiscardResult)))
                throw Unsupported("64-bit image atomics require min or max with no result");
            if ((op.Type != SamplerType.Texture2D && !array && dims != 3 && (!buffer || wide)) || op.Set != 0 ||
                (!wide && op.Format is not (TextureFormat.R32Sint or TextureFormat.R32Uint)) ||
                operation == null || op.SourcesCount != coordinateCount + (wide || operation == "cas" ? 2 : 1))
            {
                throw Unsupported($"image atomic {op.Type}, {op.Format}, {op.Flags}, {op.SourcesCount} operands");
            }
            TextureDefinition def = _parameters.Properties.Images[op.GetTextureSetAndBinding()];
            if (def.ArrayLength != 1 || def.Flags.HasFlag(TextureUsageFlags.ImageCoherent))
            {
                throw Unsupported("indexed or coherent image atomic");
            }

            string U(int index) => As(op.GetSource(index), AggregateType.U32);
            string coord;
            if (buffer)
            {
                coord = $"{U(0)}, {BufferBias(op.GetTextureSetAndBinding(), _parameters.Properties.BufferImageBiases)}";
            }
            else
            {
                coord = $"uint{dims}({string.Join(", ", Enumerable.Range(0, dims).Select(U))})";
            }
            string layer = array ? $", {U(dims)}" : "";
            if (wide)
            {
                if (_imageAccess.ContainsKey(def.Binding))
                    throw Unsupported("ordinary access to a 64-bit atomic image");
                _wideAtomicImages.Add(def.Binding);
                _wideImageOps.Add((operation, dims, array));
                _atomicImages.Add(def.Binding);
                _images[(def.Binding, 0)] = ($"texture{ImageShape(dims, array)}<ulong, access::read_write>", def.Name);
                return ($"dm_image_{operation}64(ctx.resources->{def.Name}, {coord}{layer}, {U(coordinateCount)}, {U(coordinateCount + 1)})",
                    AggregateType.U32);
            }
            if (_wideAtomicImages.Contains(def.Binding))
                throw Unsupported("ordinary access to a 64-bit atomic image");
            AggregateType type = op.Format.GetComponentType();
            string element = TypeName(type);
            _imageAtomics.Add((operation, element, dims, array));
            _atomicImages.Add(def.Binding);
            _imageAccess[def.Binding] = (true, true);
            _images[(def.Binding, 0)] = ($"texture{ImageShape(dims, array)}<{element}, access::read_write>", def.Name);
            string operands = string.Join(", ", Enumerable.Range(coordinateCount, op.SourcesCount - coordinateCount)
                .Select(i => As(op.GetSource(i), type)));
            return ($"dm_image_{operation}(ctx.resources->{def.Name}, {coord}{layer}, {operands})", type);
        }

        private string GlobalWord(AstOperation op, int count)
        {
            // A raw load folded into one of GlobalToStorage's coalesced helpers names its byte offset after the
            // address, and a non-zero word mask when two of them share a word: the pair then reads that word.
            bool offset = op.Inst == Instruction.Load && count < op.SourcesCount && op.SourcesCount <= count + 2;
            if (op.SourcesCount != count && !offset) throw Unsupported("mapped global memory access shape");
            string address = offset ? RawOffsetAddress(op, count) : GlobalAddress(op);
            return $"(*reinterpret_cast<device uint*>({address}))";
        }

        // address (low, high) + the helper's byte offset, brought down to a word boundary when its mask says the
        // accesses were folded onto one word (Spirv/Instructions.cs GetStoragePointer, GenerateRawVectorLoad).
        private string RawOffsetAddress(AstOperation op, int offsetSource)
        {
            string address = $"({GlobalAddress(op)} + (ulong){As(op.GetSource(offsetSource), AggregateType.U32)})";
            if (op.SourcesCount > offsetSource + 1 &&
                op.GetSource(offsetSource + 1) is AstOperand { Type: OperandType.Constant, Value: not 0 })
            {
                address = $"({address} & ~3UL)";
            }
            return address;
        }

        private string GlobalAddress(AstOperation op)
        {
            string low = As(op.GetSource(0), AggregateType.U32);
            string high = As(op.GetSource(1), AggregateType.U32);
            return $"as_type<ulong>(uint2({low}, {high}))";
        }

        // The bounded helper is named after the reduction (dm_storage_or, dm_storage_min_s32); Metal's intrinsic keeps
        // the reduction's own name, and only the signed pair carries a suffix. Take the part before the suffix - the
        // unsigned names are not all three letters ("or" is two).
        private static string FetchName(string atomic)
        {
            int suffix = atomic.IndexOf('_');
            return suffix < 0 ? atomic : atomic[..suffix];
        }

        private string StorageAtomic(AstOperation op)
        {
            bool cas = op.Inst == Instruction.AtomicCompareAndSwap;
            int operands = cas ? 2 : 1;
            int firstValue = op.SourcesCount - operands;
            string space = "device";
            string target;
            string guard = null;
            switch (op.StorageKind)
            {
                case StorageKind.GlobalMemory when firstValue == 2:
                    _writesDevice = true;
                    target = $"reinterpret_cast<device uint*>({GlobalAddress(op)})";
                    break;
                case StorageKind.SharedMemory when firstValue == 2:
                    var (shared, type) = Shared(op, 2 + operands);
                    if (type != AggregateType.U32) throw Unsupported("threadgroup atomic storage type");
                    target = $"&{shared}";
                    space = SharedSpace(Constant(op.GetSource(0)));
                    break;
                case StorageKind.StorageBuffer when firstValue == 3:
                    _writesDevice = true;
                    var (words, offset, binding) = Storage(op, 3 + operands);
                    _storageWrites.Add(BufferBinding(_parameters.Properties.StorageBuffers[binding]));
                    target = $"&{words}[{offset}]";
                    if (StorageBounds(binding) is { } limits)
                    {
                        guard = $"as_type<uint>({offset}) + {limits.Before} < {limits.Total}";
                    }
                    break;
                default:
                    throw Unsupported($"{op.Inst} ({op.StorageKind})");
            }

            string value = As(op.GetSource(firstValue), AggregateType.U32);
            if (cas)
            {
                _casSpaces.Add(space);
                string replacement = As(op.GetSource(firstValue + 1), AggregateType.U32);
                string call = $"dm_storage_cas({target}, {value}, {replacement})";
                return guard != null ? $"({guard} ? {call} : 0u)" : call;
            }
            // A signed reduction is a Metal atomic of its own type: atomic_fetch_min/max take atomic_int as well as
            // atomic_uint, so a game's ATOMG/ATOMS.SMIN/SMAX needs no compare-and-swap loop (GlobalToStorage keeps the
            // loop for a target that has no signed atomic of the word).
            string atomic = op.Inst switch
            {
                Instruction.AtomicAdd => "add",
                Instruction.AtomicOr => "or",
                Instruction.AtomicMinU32 => "min",
                Instruction.AtomicMaxU32 => "max",
                Instruction.AtomicMinS32 => "min_s32",
                Instruction.AtomicMaxS32 => "max_s32",
                _ => throw Unsupported(op.Inst),
            };
            bool signed = op.Inst is Instruction.AtomicMinS32 or Instruction.AtomicMaxS32;
            string operand = signed ? $"as_type<int>({As(op.GetSource(firstValue), AggregateType.S32)})" : value;
            if (guard != null)
            {
                var (buffer, index, slot) = Storage(op, 4);
                var bounds = StorageBounds(slot).Value;
                _boundedAtomics.Add(atomic);
                return $"dm_storage_{atomic}({buffer}, {index}, {bounds.Before}, {bounds.Total}, {operand})";
            }
            string reduction = $"atomic_fetch_{FetchName(atomic)}_explicit(({space} atomic_{(signed ? "int" : "uint")}*)({target}), {operand}, memory_order_relaxed)";
            return signed ? $"as_type<uint>({reduction})" : reduction;
        }

        private (string, string, int) Storage(AstOperation op, int count)
        {
            if (op.SourcesCount != count || Constant(op.GetSource(1)) != 0)
            {
                throw Unsupported("storage buffer access shape");
            }
            int binding = Constant(op.GetSource(0));
            BufferDefinition buffer = _parameters.Properties.StorageBuffers[binding];
            if (buffer.Type.Fields.Length != 1 || (buffer.Type.Fields[0].Type != (AggregateType.Array | AggregateType.U32) &&
                !(buffer.Set == 1 && buffer.Type.Fields[0].Type == (AggregateType.Array | AggregateType.FP32))))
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
            BufferDefinition buffer = GetUniform(binding);
            if (row < 0 || row >= buffer.Type.Fields[0].ArrayLength || (uint)component >= 4)
            {
                throw Unsupported("uniform buffer offset");
            }
            if (Stage == ShaderStage.Vertex && buffer.Name == "vp_c0" &&
                row * 16 + component * 4 == Constants.NvnBaseInstanceByteOffset)
            {
                _vertexBuiltins.Add("base_instance");
                return "ctx.base_instance";
            }
            if (!_fixedUniformBytes.TryGetValue(buffer.Name, out int bytes) || bytes >= 0)
            {
                _fixedUniformBytes[buffer.Name] = Math.Max(bytes, (row + 1) * 16);
            }
            RecordDriverRead(buffer.Name, row * 16);
            return $"{UseBuffer(buffer)}[{row}].{"xyzw"[component]}";
        }

        private void RecordDriverRead(string name, int? offset)
        {
            int bank = name.EndsWith("_c0", StringComparison.Ordinal) ? 0 :
                name.EndsWith("_c2", StringComparison.Ordinal) ? 2 : -1;
            if (bank < 0) return;
            if (!_driverOffsets.TryGetValue(bank, out var offsets))
            {
                _driverOffsets.Add(bank, offsets = new());
            }
            if (offset.HasValue) offsets.Add(offset.Value);
            else _dynamicDriverReads.Add(bank);
        }

        private System.Collections.Generic.IReadOnlyDictionary<int, MetalDriverRead> DriverReads() =>
            _driverOffsets.ToDictionary(pair => pair.Key,
                pair => new MetalDriverRead(pair.Value.ToArray(), _dynamicDriverReads.Contains(pair.Key)));

        private BufferDefinition GetUniform(int binding)
        {
            BufferDefinition buffer = _parameters.Properties.ConstantBuffers[binding];
            if (buffer.Type.Fields.Length != 1 ||
                (buffer.Type.Fields[0].Type & ~AggregateType.ElementTypeMask) != (AggregateType.Array | AggregateType.Vector4) ||
                (buffer.Type.Fields[0].Type & AggregateType.ElementTypeMask) is not (AggregateType.FP32 or AggregateType.U32))
            {
                throw Unsupported("uniform buffer layout");
            }
            return buffer;
        }

        // Match the replay ABI's legacy flatten_sets ranges without changing or scanning SPIR-V.
        private static int BufferBinding(BufferDefinition buffer) => buffer.Set switch
        {
            0 => buffer.Binding, 1 => checked(10000 + buffer.Binding), 2 => checked(11000 + buffer.Binding),
            _ => throw Unsupported($"descriptor set {buffer.Set}"),
        };

        private string UseBuffer(BufferDefinition buffer)
        {
            int binding = BufferBinding(buffer);
            if (_buffers.TryGetValue(binding, out var previous) && previous.Name != buffer.Name)
                throw Unsupported($"buffer binding collision at {binding}");
            _buffers[binding] = buffer;
            return $"ctx.resources->{buffer.Name}";
        }

        private string As(IAstNode node, AggregateType target)
        {
            if (node is AstOperand { Type: OperandType.Constant } constant)
            {
                uint bits = unchecked((uint)constant.Value);
                switch (target)
                {
                    case AggregateType.U32:
                        return $"0x{bits:x}u";
                    case AggregateType.Bool:
                        return bits == 0 ? "false" : "true";
                    case AggregateType.FP32:
                        float value = BitConverter.Int32BitsToSingle(constant.Value);
                        if ((bits & 0x7fffffffu) == 0)
                            return bits == 0 ? "0.0f" : "-0.0f";
                        if (!float.IsFinite(value) || float.IsSubnormal(value))
                            return $"as_type<float>(0x{bits:x8}u)";
                        string literal = value.ToString("R", CultureInfo.InvariantCulture);
                        return literal.Contains('.') || literal.Contains('E') ? $"{literal}f" : $"{literal}.0f";
                }
            }
            if (node is AstOperand { Type: OperandType.Undefined } && target == AggregateType.FP32)
                return "0.0f";

            if (target == AggregateType.U32 && node is AstOperation op)
            {
                switch (op.Inst)
                {
                    case Instruction.Add: return UnsignedBinary(op, "+");
                    case Instruction.Subtract: return UnsignedBinary(op, "-");
                    case Instruction.Multiply: return UnsignedBinary(op, "*");
                    case Instruction.ShiftLeft: return UnsignedBinary(op, "<<");
                }
            }

            (string expr, AggregateType type) = Expression(node);
            // A predicate whose compare still has its branch becomes an integer mask as the bit it tests, not as the compare (see TestedBitMask).
            if (type == AggregateType.Bool && (target & AggregateType.ElementTypeMask) is AggregateType.S32 or AggregateType.U32 &&
                TestedBitMask(node) is string mask)
            {
                return Cast(mask, AggregateType.S32, target);
            }
            return Cast(expr, type, target);
        }

        private static string Cast(string expr, AggregateType type, AggregateType target)
        {
            if (target == type) return expr;
            if (target == AggregateType.Bool) return $"(as_type<uint>({expr}) != 0u)";
            if (type == AggregateType.Bool) expr = $"({expr} ? -1 : 0)";
            return $"as_type<{TypeName(target)}>({expr})";
        }

        private string UnsignedBinary(AstOperation op, string symbol) =>
            $"({As(op.GetSource(0), AggregateType.U32)} {symbol} {As(op.GetSource(1), AggregateType.U32)})";

        private static string IntLiteral(int value) => value == int.MinValue
            ? "(-2147483647 - 1)" : value.ToString(CultureInfo.InvariantCulture);

        private static int Constant(IAstNode node) => node is AstOperand { Type: OperandType.Constant } c ? c.Value : throw Unsupported("dynamic resource or uniform index");

        private static string TypeName(AggregateType type)
        {
            if ((type & AggregateType.Array) != 0) throw Unsupported(type);
            string element = (type & AggregateType.ElementTypeMask) switch
            {
                AggregateType.Void when type == AggregateType.Void => "void",
                AggregateType.Bool => "bool",
                AggregateType.S32 => "int",
                AggregateType.U32 => "uint",
                AggregateType.FP32 => "float",
                _ => throw Unsupported(type),
            };
            int count = 1 + ((int)(type & AggregateType.ElementCountMask) >> (int)AggregateType.ElementCountShift);
            return count == 1 ? element : $"{element}{count}";
        }

        private void Line(int depth, string line) => _body.Append(' ', depth * 4).AppendLine(line);

        private static NotSupportedException Unsupported(object feature) => new($"Direct Metal does not support {feature}.");
    }
}
