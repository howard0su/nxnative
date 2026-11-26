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
        private readonly IReadOnlyList<StructuredFunction> _functions;
        private readonly uint _integerInputs;
        private readonly int? _meshMemoryId;
        private readonly int _meshPayloadId;
        private readonly bool _meshScratch;
        private readonly Dictionary<AstOperand, string> _locals = new();
        private readonly Dictionary<int, BufferDefinition> _buffers = new();
        private readonly SortedDictionary<(int Binding, int Part), (string Type, string Name)> _images = new();
        private readonly Dictionary<string, string> _handleTableElements = new(StringComparer.Ordinal);
        private readonly Dictionary<string, string> _poolKinds = new(StringComparer.Ordinal);
        private readonly Dictionary<int, (bool Read, bool Write)> _imageAccess = new();
        private readonly SortedDictionary<int, MemoryDefinition> _shared = new();
        private readonly SortedDictionary<int, MemoryDefinition> _private = new();
        private readonly SortedDictionary<string, (AggregateType Type, string Attribute)> _stageInputs = new(StringComparer.Ordinal);
        private readonly SortedDictionary<string, (AggregateType Type, string Attribute)> _stageOutputs = new(StringComparer.Ordinal);
        private readonly SortedSet<string> _vertexBuiltins = new(StringComparer.Ordinal);
        private StringBuilder _body;
        private StructuredFunction _function;
        private bool _mayHaveReturned;
        private bool _threadId;
        private bool _groupId;
        private bool _laneId;
        private bool _swizzleAdd;
        private bool _boundedRead;
        private readonly SortedSet<string> _boundedAtomics = new();
        private readonly SortedSet<string> _casSpaces = new();
        private readonly SortedSet<int> _rawVectorWidths = new();
        private readonly SortedSet<(string Op, string Element)> _imageAtomics = new();
        private bool _indexedFragmentInput;
        private readonly HashSet<int> _atomicImages = new();
        private readonly SortedDictionary<string, string> _preciseArithmetic = new(StringComparer.Ordinal);
        private bool _boundedUniform;
        private bool _sharedHalfStore;
        private ShaderStage Stage => _parameters.Definitions.Stage;

        private MetalGenerator(CodeGenParameters parameters, IReadOnlyList<StructuredFunction> functions, uint integerInputs,
            int? meshMemoryId, int meshPayloadId, bool meshScratch)
        {
            _parameters = parameters;
            _functions = functions;
            _integerInputs = integerInputs;
            _meshMemoryId = meshMemoryId;
            _meshPayloadId = meshPayloadId;
            _meshScratch = meshScratch;
        }

        public static string Generate(StructuredProgramInfo info, CodeGenParameters parameters, uint requiredVaryings = 0) =>
            Generate(info, parameters, out _, requiredVaryings);

        public static string Generate(StructuredProgramInfo info, CodeGenParameters parameters, out MetalReflection reflection,
            uint requiredVaryings, uint integerInputs = 0, int? meshMemoryId = null, int meshPayloadId = -1, bool meshScratch = false)
        {
            if (parameters.Definitions.Stage is not (ShaderStage.Compute or ShaderStage.Vertex or ShaderStage.Fragment) ||
                parameters.Definitions.TransformFeedbackEnabled)
            {
                throw Unsupported("shader stage or transform feedback");
            }

            return new MetalGenerator(parameters, info.Functions, integerInputs, meshMemoryId, meshPayloadId, meshScratch).Generate(out reflection, requiredVaryings);
        }

        private string EmitBody(StructuredFunction function)
        {
            _body = new();
            _function = function;
            _mayHaveReturned = false;
            _locals.Clear();
            foreach (AstOperand local in function.Locals)
            {
                string name = $"v{_locals.Count}";
                _locals.Add(local, name);
                Line(1, $"{TypeName(local.VarType)} {name};");
            }
            Block(function.MainBlock, 1);
            return _body.ToString();
        }

        private string Generate(out MetalReflection reflection, uint requiredVaryings)
        {
            string[] bodies = _functions.Select(EmitBody).ToArray();
            if (Stage == ShaderStage.Vertex)
            {
                for (int location = 0; location < 32; location++)
                {
                    if ((requiredVaryings & (1u << location)) != 0)
                    {
                        _stageOutputs.TryAdd($"v{location}", (AggregateType.Vector4 | AggregateType.FP32, $"user(locn{location})"));
                    }
                }
            }
            StringBuilder output = new("#include <metal_stdlib>\nusing namespace metal;\n");
            if (_sharedHalfStore)
            {
                output.AppendLine("typedef ushort __attribute__((may_alias)) DmSharedHalfWord;");
            }
            bool meshPayload = _meshMemoryId.HasValue && _shared.ContainsKey(_meshPayloadId);
            if (meshPayload)
            {
                output.AppendLine("struct DmMeshPayload { const device uint* words; uint group; uint operator[](int i) const { return i ? words[i] : group; } };");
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
            foreach (string atomic in _boundedAtomics)
            {
                output.AppendLine($"inline uint dm_storage_{atomic}(device uint* words, int index, uint before, uint total, uint value)");
                output.AppendLine("{");
                output.AppendLine("    if (as_type<uint>(index) + before >= total) return 0u;");
                output.AppendLine($"    return atomic_fetch_{atomic}_explicit((device atomic_uint*)&words[index], value, memory_order_relaxed);");
                output.AppendLine("}");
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
                output.AppendLine($"inline uint dm_raw_load{width}(ulong address, thread uint* words)");
                output.AppendLine("{");
                output.AppendLine($"    uint{width} v = uint{width}(*reinterpret_cast<device const packed_uint{width}*>(address));");
                    for (int i = 1; i < width; i++)
                    {
                        output.AppendLine($"    words[{i - 1}] = v[{i}];");
                    }
                output.AppendLine("    return v.x;");
                output.AppendLine("}");
            }

            foreach (var (op, element) in _imageAtomics)
            {
                output.AppendLine($"inline {element} dm_image_{op}(texture2d<{element}, access::read_write> image, uint2 coord, {element} value)");
                output.AppendLine("{");
                output.AppendLine("    if (!all(coord < uint2(image.get_width(), image.get_height()))) return 0;");
                output.AppendLine($"    return image.atomic_fetch_{op}(coord, value).x;");
                output.AppendLine("}");
            }

            List<string> args = new();
            List<MetalArgument> resources = new();
            bool hasResources = _buffers.Count != 0 || _images.Count != 0;
            if (hasResources)
            {
                if (_poolKinds.ContainsValue("texture"))
                {
                    output.AppendLine("template<typename P> inline uint dm_pool_mark(constant P* p, uint i)");
                    output.AppendLine("{");
                    output.AppendLine("    device uint* word = reinterpret_cast<device uint*>(p->seen) + (i >> 5);");
                    output.AppendLine("    uint bit = 1u << (i & 31u);");
                    output.AppendLine("    if (!(*word & bit)) atomic_fetch_or_explicit(reinterpret_cast<device atomic_uint*>(word), bit, memory_order_relaxed);");
                    output.AppendLine("    return i;");
                    output.AppendLine("}");
                }
                foreach (var (name, element) in _handleTableElements.OrderBy(p => p.Key, StringComparer.Ordinal))
                {
                    output.AppendLine($"struct DmHandleTable_{name} {{ uint n; ulong seen; array<{element}, 1> e; }};");
                }
                output.AppendLine("struct spvDescriptorSetBuffer0\n{");
                foreach (BufferDefinition buffer in _buffers.Values.OrderBy(b => !_parameters.Properties.ConstantBuffers.ContainsKey(b.Binding)).ThenBy(b => b.Binding))
                {
                    string pointer = _parameters.Properties.ConstantBuffers.ContainsKey(buffer.Binding) ? "constant uint4*" : "device uint*";
                    resources.Add(new(resources.Count, buffer.Binding, buffer.Name, pointer, false));
                }
                foreach (var ((binding, part), (type, name)) in _images)
                {
                    resources.Add(new(resources.Count, binding, name, type, part == 0 && _atomicImages.Contains(binding),
                        _handleTableElements.GetValueOrDefault(name), _poolKinds.GetValueOrDefault(name), part == 2));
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
            if (_laneId) args.Add("uint lane [[thread_index_in_simdgroup]]");
            foreach (string name in _vertexBuiltins) args.Add($"uint {name} [[{name}]]");
            MetalInterfaceField[] inputs = InterfaceFields(_stageInputs);
            MetalInterfaceField[] outputs = InterfaceFields(_stageOutputs);
            if (inputs.Length != 0)
            {
                EmitInterface(output, "DmStageIn", inputs);
                args.Add("DmStageIn stageIn [[stage_in]]");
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
            if (typedOutput) EmitTypedFragmentInterface(output);

            output.AppendLine("struct DmContext\n{");
            List<string> state = new();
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
            long sharedBytes = 0;
            foreach (var (id, memory) in _shared)
            {
                if (meshPayload && id == _meshPayloadId)
                {
                    output.AppendLine($"    DmMeshPayload shared{id};");
                    state.Add("payload");
                    continue;
                }
                sharedBytes += (long)memory.ArrayLength * memory.Type.GetSizeInBytes();
                output.AppendLine($"    {SharedSpace(id)} {TypeName(memory.Type & AggregateType.ElementTypeMask)}* shared{id};");
                state.Add($"shared{id}");
            }
            if (sharedBytes > 32768) throw Unsupported("threadgroup memory beyond 32 KiB");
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
                    new(hasResources, _threadId, _groupId, _laneId, meshPayload));
                return output.ToString();
            }
            if (Stage == ShaderStage.Compute)
            {
                int threads = checked(def.ComputeLocalSizeX * def.ComputeLocalSizeY * def.ComputeLocalSizeZ);
                output.AppendLine($"[[max_total_threads_per_threadgroup({threads})]]");
            }
            if (Stage == ShaderStage.Vertex && !_stageOutputs.ContainsKey("position")) throw Unsupported("vertex shader without position");
            string qualifier = Stage switch { ShaderStage.Vertex => "vertex", ShaderStage.Fragment => "fragment", _ => "kernel" };
            string returnType = _stageOutputs.Count == 0 ? "void" : "DmStageOut";
            if (_stageOutputs.Count != 0)
            {
                output.AppendLine("inline void dm_stage_body(thread DmContext& ctx)");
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
            void EmitEntry(string name, bool remapDepth, bool typed = false)
            {
                if (Stage == ShaderStage.Fragment && def.EarlyZForce)
                {
                    output.AppendLine("[[early_fragment_tests]]");
                }
                output.AppendLine($"{qualifier} {(typed ? "DmTypedStageOut" : returnType)} {name}({string.Join(", ", args)})");
                output.AppendLine("{");
                foreach (var (id, memory) in _shared)
                {
                    output.AppendLine($"    threadgroup {TypeName(memory.Type & AggregateType.ElementTypeMask)} shared{id}[{memory.ArrayLength}];");
                }
                EmitPrivateState();
                if (_stageOutputs.Count == 0)
                {
                    output.Append(bodies[0]);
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
                    if (remapDepth)
                    {
                        output.AppendLine("    ctx.stageOut.position.z = fma(ctx.stageOut.position.z, 0.5f, ctx.stageOut.position.w * 0.5f);");
                    }
                    if (!typed)
                    {
                        foreach (var field in blendOutputs)
                        {
                            int shift = 2 * (field.Attribute[6] - '0'); // DMSH_BLEND_ZERO_BITS and DMSH_BLEND_ROUND_BITS
                            output.AppendLine($"    ctx.stageOut.{field.Name} = dm_blend_color(ctx.stageOut.{field.Name}, blend, {shift}u);");
                        }
                    }
                    output.AppendLine(typed
                        ? $"    return dm_type_outputs(ctx.stageOut{(blendOutputs.Length != 0 ? ", blend" : "")});"
                        : "    return ctx.stageOut;");
                }
                output.AppendLine("}");
            }
            reflection = new("main0", Stage == ShaderStage.Vertex ? "main0_z" : null, resources.ToArray(), inputs, outputs,
                EntryTyped: typedOutput ? "main0_u" : null, BlendFixup: blendOutputs.Length != 0);
            EmitEntry(reflection.Entry, remapDepth: reflection.EntryZeroDepth != null);
            if (reflection.EntryZeroDepth != null) EmitEntry(reflection.EntryZeroDepth, remapDepth: false);
            if (reflection.EntryTyped != null) EmitEntry(reflection.EntryTyped, remapDepth: false, typed: true);
            return output.ToString();
        }

        private static void EmitBlendFixup(StringBuilder output)
        {
            // Same draw-state ABI and arithmetic as the legacy blend_zero lowering.
            output.AppendLine("struct DmBlendState { uint zero; uint round; };");
            output.AppendLine("constant bool dm_blend_off [[function_constant(217)]];"); // DMSH_BLEND_OFF_FC
            output.AppendLine("inline float4 dm_blend_color(float4 c, constant DmBlendState& state, uint shift)");
            output.AppendLine("{");
            output.AppendLine("    if (is_function_constant_defined(dm_blend_off) && dm_blend_off) return c;");
            output.AppendLine("    uint zero = (state.zero >> shift) & 3u;");
            output.AppendLine("    if ((zero == 1u && c.w == 0.0f) || (zero == 2u && c.w == 1.0f))");
            output.AppendLine("        c.xyz = select(c.xyz, float3(0.0f), (as_type<uint3>(c.xyz) & uint3(0x7f800000u)) == uint3(0x7f800000u));");
            output.AppendLine("    uint roundMode = (state.round >> shift) & 3u;");
            output.AppendLine("    if (roundMode == 0u) return c;");
            output.AppendLine("    float4 scale = roundMode == 1u ? float4(255.0f) : (roundMode == 2u ? float4(65535.0f) : float4(1023.0f, 1023.0f, 1023.0f, 3.0f));");
            output.AppendLine("    return rint(precise::clamp(c, 0.0f, 1.0f) * scale) / scale;");
            output.AppendLine("}");
        }

        private void EmitTypedFragmentInterface(StringBuilder output)
        {
            // Match DMSH_UINT_FC and DMSH_SINT_FC in dmsh_abi.h.
            const int uintConstant = 208, sintConstant = 224;
            StringBuilder members = new(), stores = new();
            bool blendFixup = false;
            foreach (var (name, (type, attribute)) in _stageOutputs)
            {
                if (!attribute.StartsWith("color(", StringComparison.Ordinal))
                {
                    members.AppendLine($"    {TypeName(type)} {name} [[{attribute}]];");
                    stores.AppendLine($"    result.{name} = value.{name};");
                    continue;
                }

                int n = attribute[6] - '0';
                output.AppendLine($"constant bool dm_ui{n} [[function_constant({uintConstant + n})]];");
                output.AppendLine($"constant bool dm_si{n} [[function_constant({sintConstant + n})]];");
                output.AppendLine($"constant bool dm_fp{n} = !dm_ui{n} && !dm_si{n};");
                foreach (var (element, suffix) in new[] { (AggregateType.U32, "ui"), (AggregateType.S32, "si"), (AggregateType.FP32, "fp") })
                {
                    AggregateType variant = (type & ~AggregateType.ElementTypeMask) | element;
                    string msl = TypeName(variant);
                    string value = type == variant ? $"value.{name}" : $"as_type<{msl}>(value.{name})";
                    if (type == (AggregateType.FP32 | AggregateType.Vector4) && element == AggregateType.FP32)
                    {
                        blendFixup = true;
                        value = $"dm_blend_color({value}, blend, {2 * n}u)";
                    }
                    members.AppendLine($"    {msl} {name}_{suffix} [[{attribute}, function_constant(dm_{suffix}{n})]];");
                    stores.AppendLine($"    if (dm_{suffix}{n}) result.{name}_{suffix} = {value};");
                }
            }
            output.AppendLine("struct DmTypedStageOut\n{").Append(members).AppendLine("};");
            output.AppendLine($"inline DmTypedStageOut dm_type_outputs(DmStageOut value{(blendFixup ? ", constant DmBlendState& blend" : "")})\n{{");
            output.AppendLine("    DmTypedStageOut result = {};");
            output.Append(stores).AppendLine("    return result;\n}");
        }

        private static MetalInterfaceField[] InterfaceFields(SortedDictionary<string, (AggregateType Type, string Attribute)> fields) =>
            fields.Select(f => new MetalInterfaceField(f.Key,
                f.Value.Attribute == "clip_distance" ? "float[8]" : TypeName(f.Value.Type), f.Value.Attribute)).ToArray();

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
            foreach (AggregateType type in function.InArguments) args.Add($"{TypeName(type)} a{args.Count - 1}");
            foreach (AggregateType type in function.OutArguments) args.Add($"thread {TypeName(type)}& a{args.Count - 1}");
            return $"{TypeName(function.ReturnType)} dm_func{index}({string.Join(", ", args)})";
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
            return ($"dm_func{index}({string.Join(", ", args)})", callee.ReturnType);
        }

        private (string, AggregateType) LValue(IAstNode node) => node switch
        {
            AstOperand { Type: OperandType.LocalVariable } local => (_locals[local], local.VarType),
            AstOperand { Type: OperandType.Argument } arg => ($"a{arg.Value}", _function.GetArgumentType(arg.Value)),
            _ => throw Unsupported("assignment destination"),
        };

        private void Block(AstBlock block, int depth)
        {
            foreach (IAstNode node in block)
            {
                switch (node)
                {
                    case AstAssignment assignment:
                        var (name, type) = LValue(assignment.Destination);
                        Line(depth, $"{name} = {As(assignment.Source, type)};");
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
                    Line(depth, "atomic_thread_fence(mem_flags::mem_threadgroup, memory_order_seq_cst, thread_scope_simdgroup);");
                    break;
                case Instruction.GroupMemoryBarrier:
                case Instruction.MemoryBarrier:
                    string scope = op.Inst == Instruction.GroupMemoryBarrier ? "threadgroup" : "device";
                    Line(depth, $"atomic_thread_fence(mem_flags::mem_threadgroup | mem_flags::mem_device | mem_flags::mem_texture, memory_order_seq_cst, thread_scope_{scope});");
                    break;
                case Instruction.Call:
                    Line(depth, $"{Call(op).Item1};");
                    break;
                case Instruction.AtomicAdd or Instruction.AtomicOr or Instruction.AtomicMinU32 or Instruction.AtomicMaxU32 or Instruction.AtomicCompareAndSwap:
                    Line(depth, $"{StorageAtomic(op)};");
                    break;
                case Instruction.ImageStore:
                    Line(depth, $"{Image((AstTextureOperation)op).Item1};");
                    break;
                case Instruction.ImageAtomic:
                    Line(depth, $"{ImageAtomic((AstTextureOperation)op).Item1};");
                    break;
                case Instruction.LoopBreak:
                    Line(depth, "break;");
                    break;
                case Instruction.LoopContinue:
                    Line(depth, "continue;");
                    break;
                case Instruction.Discard when Stage == ShaderStage.Fragment:
                    Line(depth, "discard_fragment();");
                    break;
                case Instruction.Store when op.StorageKind == StorageKind.Output && Stage != ShaderStage.Compute:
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
                case Instruction.Store when op.StorageKind == StorageKind.GlobalMemory:
                    Line(depth, $"{GlobalWord(op, 3)} = {As(op.GetSource(2), AggregateType.U32)};");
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
                    OperandType.LocalVariable or OperandType.Argument => LValue(operand),
                    OperandType.Constant => ($"as_type<int>(0x{unchecked((uint)operand.Value):x8}u)", AggregateType.S32),
                    OperandType.Undefined => ("0", AggregateType.S32),
                    _ => throw Unsupported(operand.Type),
                };
            }

            AstOperation op = (AstOperation)node;
            Instruction inst = op.Inst & Instruction.Mask;
            bool fp32 = (op.Inst & Instruction.FP32) != 0;
            if ((op.Inst & Instruction.FP64) != 0)
            {
                throw Unsupported($"precision of {op.Inst}");
            }
            if (inst == Instruction.Copy) return Expression(op.GetSource(0));
            if (inst is Instruction.ImageLoad or Instruction.TextureSample or Instruction.TextureQuerySize or Instruction.Lod) return Image((AstTextureOperation)op);
            if (inst == Instruction.ImageAtomic) return ImageAtomic((AstTextureOperation)op);
            if (inst == Instruction.Load) return Load(op);
            if (inst == Instruction.Call) return Call(op);
            if (inst is Instruction.AtomicAdd or Instruction.AtomicOr or Instruction.AtomicMinU32 or Instruction.AtomicMaxU32 or Instruction.AtomicCompareAndSwap)
            {
                return (StorageAtomic(op), AggregateType.U32);
            }
            if (inst == Instruction.VectorExtract)
            {
                var (vector, type) = Expression(op.GetSource(0));
                return ($"({vector})[{As(op.GetSource(1), AggregateType.S32)}]", type & AggregateType.ElementTypeMask);
            }

            string Arg(int i) => As(op.GetSource(i), InstructionInfo.GetSrcVarType(op.Inst, i));
            string Binary(string symbol) => $"({Arg(0)} {symbol} {Arg(1)})";
            string Compare(string symbol) => fp32
                ? $"(!{IsNan(Arg(0), "uint")} && !{IsNan(Arg(1), "uint")} && {Binary(symbol)})"
                : Binary(symbol);
            string Unsigned(int i) => As(op.GetSource(i), AggregateType.U32);
            string Wrap(string symbol) => $"as_type<int>({As(op.GetSource(0), AggregateType.U32)} {symbol} {As(op.GetSource(1), AggregateType.U32)})";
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
                Instruction.IsNan => IsNan(As(op.GetSource(0), AggregateType.FP32), "uint"),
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
                Instruction.Ballot when op.Index == 0 => $"uint((simd_vote::vote_t)simd_ballot({Arg(0)}))",
                Instruction.Ballot when op.Index is > 0 and < 4 => "0u",
                Instruction.VoteAll or Instruction.VoteAny when Stage == ShaderStage.Vertex => Arg(0),
                Instruction.VoteAllEqual when Stage == ShaderStage.Vertex => "true",
                Instruction.VoteAll when Stage != ShaderStage.Vertex => $"simd_all({Arg(0)})",
                Instruction.VoteAny when Stage != ShaderStage.Vertex => $"simd_any({Arg(0)})",
                Instruction.VoteAllEqual when Stage != ShaderStage.Vertex => $"(simd_all({Arg(0)}) || !simd_any({Arg(0)}))",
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
                return ("ctx.lane", AggregateType.U32);
            }
            if (Stage != ShaderStage.Vertex && op.StorageKind == StorageKind.Input && op.SourcesCount == 2 &&
                (IoVariable)Constant(op.GetSource(0)) == IoVariable.SubgroupLtMask)
            {
                if (Constant(op.GetSource(1)) != 0) throw Unsupported("subgroup mask above lane 31");
                _laneId = true;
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
            if (op.StorageKind == StorageKind.GlobalMemoryVector && op.SourcesCount == 4)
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
                return ($"dm_raw_load{width}({GlobalAddress(op)}, ctx.local{id})", AggregateType.U32);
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
                if (buffer.Name == "support_buffer" && binding == SupportBuffer.Binding && buffer.Layout == BufferLayout.Std140)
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
            if (Stage == ShaderStage.Fragment && !output && io == IoVariable.UserDefined && defs.IaIndexing && count == 3)
            {
                string Input(int location) => $"ctx.stageIn.v{location}";
                string component = As(op.GetSource(2), AggregateType.S32);
                void Declare(int location)
                {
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
                    (ShaderStage.Vertex, true, IoVariable.Position, 2) or
                    (ShaderStage.Fragment, false, IoVariable.FragmentCoord, 2) =>
                        ("position", "position", AggregateType.FP32 | AggregateType.Vector4),
                    (ShaderStage.Vertex, true, IoVariable.PointSize, 1) =>
                        ("pointSize", "point_size", AggregateType.FP32),
                    (ShaderStage.Vertex, true, IoVariable.ClipDistance, 2) =>
                        ("clipDistance", "clip_distance", AggregateType.FP32 | AggregateType.Array),
                    (ShaderStage.Fragment, true, IoVariable.FragmentOutputDepth, 1) =>
                        ("depth", "depth(any)", AggregateType.FP32),
                    (ShaderStage.Fragment, false, IoVariable.FrontFacing, 1) =>
                        ("frontFacing", "front_facing", AggregateType.Bool),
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

        private string SharedSpace(int id) => _meshScratch && id == _meshMemoryId ? "device" : "threadgroup";
        private string SharedFenceFlags => _meshScratch ? "mem_flags::mem_device | mem_flags::mem_threadgroup" : "mem_flags::mem_threadgroup";

        // Relaxed Metal math may optimize away isnan().
        private static string IsNan(string value, string uintType) =>
            $"((as_type<{uintType}>({value}) & 0x7fffffffu) > 0x7f800000u)";

        private (string, AggregateType) Image(AstTextureOperation op)
        {
            bool query = op.Inst == Instruction.TextureQuerySize;
            bool queryLod = op.Inst == Instruction.Lod;
            bool sampled = query || queryLod || op.Inst == Instruction.TextureSample;
            bool write = op.Inst == Instruction.ImageStore;
            if (op.Set != 0)
            {
                throw Unsupported($"texture descriptor set {op.Set}");
            }

            var props = _parameters.Properties;
            var key = op.GetTextureSetAndBinding();
            TextureDefinition def = sampled ? props.Textures[key] : props.Images[key];
            TextureDefinition? separateSampler = op.IsSeparate ? props.Textures[op.GetSamplerSetAndBinding()] : null;
            bool textureIndexed = def.ArrayLength != 1;
            bool samplerIndexed = separateSampler is { ArrayLength: not 1 };
            if ((textureIndexed && !def.UniformHandleTable && !def.BindlessPool) ||
                (samplerIndexed && separateSampler is { BindlessPool: false }) ||
                props.BufferImageBiases.ContainsKey(key) || props.BufferTextureBiases.ContainsKey(key))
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
                shape is not (SamplerType.Texture2D or SamplerType.Texture3D or SamplerType.TextureCube) ||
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
            string textureType = $"{(shadow ? "depth" : "texture")}{(cube ? "cube" : $"{dims}d")}{(multisample ? "_ms" : "")}{(array ? "_array" : "")}";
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
            string coord = $"{TypeName(coordType)}{dims}({string.Join(", ", Enumerable.Range(first, dims).Select(i => As(op.GetSource(i), coordType)))})";
            string layer = array && !queryLod ? $", {As(op.GetSource(first + dims), AggregateType.U32)}" : "";
            string OffsetAt(int index) =>
                $"int{dims}({string.Join(", ", Enumerable.Range(index, dims).Select(i => As(op.GetSource(i), AggregateType.S32)))})";
            string delta = offset ? OffsetAt(offsetIndex) : "int2(0)";
            if (write)
            {
                string values = string.Join(", ", Enumerable.Range(referenceIndex, 4).Select(i =>
                    i < op.SourcesCount ? As(op.GetSource(i), element) : $"{TypeName(element)}(0)"));
                return ($"{image}.write({TypeName(element)}4({values}), {coord}{layer})", AggregateType.Void);
            }

            string expr;
            if (!sampled || fetch)
            {
                string lod = multisample || explicitLod ? $", {As(op.GetSource(lodIndex), AggregateType.U32)}" : "";
                if (offset) coord = $"({coord} + as_type<uint2>({delta}))";
                expr = $"{image}.read({coord}{layer}{lod})";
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
                string safeCoords = $"select({coord}, float{dims}(0.0f), {IsNan(coord, $"uint{dims}")})";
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
                            throw Unsupported("dynamic gather component");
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
                }
            }

            if (op.Index is <= 0 or > 15) throw Unsupported($"image result mask {op.Index}");
            string swizzle = new("xyzw".Where((_, i) => (op.Index & (1 << i)) != 0).ToArray());
            return ($"{expr}.{swizzle}", op.GetVectorType(element));
        }

        private static string FragmentInterpolation(ShaderDefinitions defs, int location) => defs.ImapTypes[location].GetFirstUsedType() switch
        {
            PixelImap.Constant => ", flat",
            PixelImap.ScreenLinear => ", center_no_perspective",
            _ => ", center_perspective",
        };

        private (string, AggregateType) ImageAtomic(AstTextureOperation op)
        {
            const TextureFlags metadata = TextureFlags.AtomicMetal | TextureFlags.AtomicDiscardResult;
            string operation = (op.Flags & ~metadata) switch
            {
                TextureFlags.None => "add",
                TextureFlags.BitwiseOr => "or",
                _ => null,
            };
            if (op.Type != SamplerType.Texture2D || op.Set != 0 ||
                op.Format is not (TextureFormat.R32Sint or TextureFormat.R32Uint) ||
                operation == null || op.SourcesCount != 3)
            {
                throw Unsupported($"image atomic {op.Type}, {op.Format}, {op.Flags}, {op.SourcesCount} operands");
            }
            TextureDefinition def = _parameters.Properties.Images[op.GetTextureSetAndBinding()];
            if (def.ArrayLength != 1 || def.Flags.HasFlag(TextureUsageFlags.ImageCoherent))
            {
                throw Unsupported("indexed or coherent image atomic");
            }

            AggregateType type = op.Format.GetComponentType();
            string element = TypeName(type);
            _imageAtomics.Add((operation, element));
            _atomicImages.Add(def.Binding);
            _imageAccess[def.Binding] = (true, true);
            _images[(def.Binding, 0)] = ($"texture2d<{element}, access::read_write>", def.Name);
            string coord = $"uint2({As(op.GetSource(0), AggregateType.U32)}, {As(op.GetSource(1), AggregateType.U32)})";
            return ($"dm_image_{operation}(ctx.resources->{def.Name}, {coord}, {As(op.GetSource(2), type)})", type);
        }

        private string GlobalWord(AstOperation op, int count)
        {
            if (op.SourcesCount != count) throw Unsupported("mapped global memory access shape");
            return $"(*reinterpret_cast<device uint*>({GlobalAddress(op)}))";
        }

        private string GlobalAddress(AstOperation op)
        {
            string low = As(op.GetSource(0), AggregateType.U32);
            string high = As(op.GetSource(1), AggregateType.U32);
            return $"as_type<ulong>(uint2({low}, {high}))";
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
                    target = $"reinterpret_cast<device uint*>({GlobalAddress(op)})";
                    break;
                case StorageKind.SharedMemory when firstValue == 2:
                    var (shared, type) = Shared(op, 2 + operands);
                    if (type != AggregateType.U32) throw Unsupported("threadgroup atomic storage type");
                    target = $"&{shared}";
                    space = SharedSpace(Constant(op.GetSource(0)));
                    break;
                case StorageKind.StorageBuffer when firstValue == 3:
                    var (words, offset, binding) = Storage(op, 3 + operands);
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
            string atomic = op.Inst switch
            {
                Instruction.AtomicAdd => "add",
                Instruction.AtomicOr => "or",
                Instruction.AtomicMinU32 => "min",
                Instruction.AtomicMaxU32 => "max",
                _ => throw Unsupported(op.Inst),
            };
            if (guard != null)
            {
                var (buffer, index, slot) = Storage(op, 4);
                var bounds = StorageBounds(slot).Value;
                _boundedAtomics.Add(atomic);
                return $"dm_storage_{atomic}({buffer}, {index}, {bounds.Before}, {bounds.Total}, {value})";
            }
            return $"atomic_fetch_{atomic}_explicit(({space} atomic_uint*)({target}), {value}, memory_order_relaxed)";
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
            BufferDefinition buffer = GetUniform(binding);
            if (row < 0 || row >= buffer.Type.Fields[0].ArrayLength || (uint)component >= 4)
            {
                throw Unsupported("uniform buffer offset");
            }
            return $"{UseBuffer(buffer)}[{row}].{"xyzw"[component]}";
        }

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

        private string UseBuffer(BufferDefinition buffer)
        {
            if (buffer.Set != 0) throw Unsupported($"descriptor set {buffer.Set}");
            _buffers[buffer.Binding] = buffer;
            return $"ctx.resources->{buffer.Name}";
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
