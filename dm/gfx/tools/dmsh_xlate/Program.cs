// Original Switch shaders (Maxwell machine code) → SPIR-V (the Ryujinx.Graphics.Shader translator), for route B's offline metallib build.
// Difference from Ryujinx.ShaderTools: the translator's "queries" are answered truthfully rather than always with defaults -
//   texture type / image format / vertex attribute type / fragment output type / compute thread group size come from the job file (the game profile's answer table shader_facts.tsv, by the slot numbers of the reflection);
//   window origin upper-left; depth is not rewritten (z goes out unchanged, NVN's near=0 convention). A game's depth convention is runtime state (nvnDeviceSetDepthMode: Mario / Metroid etc. keep the default near=-w, the GL convention;
//   Link's Awakening / 13 Sentinels / Engage set near=0), so dmsh_build.py adds the GL rewrite z' = z/2 + w/2 in the MSL as two entry points, main0 (rewritten, GL) and main0_z (unchanged, near=0), and the host picks by the game's convention.
//   This used to rewrite for GL always: a near=0 game's depth was squeezed into 0.5..1, and effects that turn depth into distance (Link's Awakening's outdoor depth of field blurring the whole screen, occlusion) were all wrong.
// Usage: dmsh_xlate <job.json> <output dir>
//   Job: [{ "key", "stage": "vs|ps|cs", "code": machine code file (graphics = 0x50-byte SPH + instructions, compute = instructions),
//           "arch": "sm86" for Ampere code (NVN2, Switch 2: a 0x80-byte SPH and 128-bit instructions; absent = Maxwell),
//           "tex": { "slot": "2d|2darray|cube|cubearray|3d|buffer|1d|1darray|2dms|2dmsarray", ... }, "img": { "slot": { "type", "fmt" } },
//           "attr": { "location": "float|sint|uint" }, "fout": { "target": "float|sint|uint" }, "local": [x, y, z] }]
//   Output: <key>.spv (or <key>.metal with the experimental backend="metal" option) and <key>.res.json (offsets of storage buffer slots in c0, etc.;
//           "fetch1d": the texture slots read by 1D integer fetches translated as wrapped 2D reads, see RecordTexelFetch1D;
//           a texture's or an image's "tbx": a buffer texture's or buffer image's index in the offset table, TranslationFlags.MetalBufferImageBias)
using Ryujinx.Common.Memory;
using Ryujinx.Graphics.Shader;
using Ryujinx.Graphics.Shader.Translation;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Nodes;

static partial class SwshXlate
{
    // NVN's handle tables in c[2], byte offsets, 8 bytes per slot (one layout in every game, see dm/gfx/tools/dmsh_build.py): combined textures 0x20 + 8 r, images 0x120 + 8 r (8 slots),
    // separate textures 0x168 + 8 r (slot 128 + r), separate samplers 0x568 + 8 r
    const int TexBase = 0x20, ImgBase = 0x120, ImgSlots = 8, SepTexBase = 0x168, SepTexSlot0 = 128, SampBase = 0x568;
    // Handle words in c[2]: one every 8 bytes up to the end of the separate sampler table (128 slots), 301 in all. An array of c[2] handles the shader indexes at run time (Ryujinx's
    // texture array from a buffer, BindlessToArray: the index is the handle's byte offset ÷ 8) has one element per word, so any word the shader computes is in it
    const int C2HandleWords = (SampBase + 8 * 128) / 8;

    sealed class Accessor : IGpuAccessor
    {
        readonly byte[] _code; readonly JsonObject _job; int _binding = 1; public readonly List<string> Notes = new();
        readonly byte[] _c1;
        public Accessor(byte[] code, JsonObject job, Dictionary<int, SamplerType> imageTypes = null, Dictionary<int, SamplerType> textureTypes = null) { if (job["rt"] != null) _binding = RayTracingProgram.ReservedBindings; else if (job["geometry_topology"] != null) _binding = 40; _code = code; _job = job; _c1 = job["c1"] is JsonNode h ? Convert.FromHexString((string)h) : Array.Empty<byte>(); _imageTypes = imageTypes; _textureTypes = textureTypes; }
        public bool QueryRawGlobalMemory() => _job["rt"] != null;
        public int[] QueryMetalRequiredVaryings() => _job["metal_required_varyings"] switch
        {
            JsonArray locations => locations.Select(n => (int)n).Distinct().Order().ToArray(),
            // Old standalone jobs used a 32-bit mask. New build jobs carry locations without truncation.
            JsonNode mask => Enumerable.Range(0, 32).Where(i => ((uint)mask & (1u << i)) != 0).ToArray(),
            _ => [],
        };
        public bool QueryMetalOutputRemap() => (bool?)_job["metal_output_remap"] ?? false;
        public bool QueryMetalMeshScratch() => (bool?)_job["metal_mesh_scratch"] == true;
        public bool QueryMetalMeshStage() => (string)_job["mesh_stage"]?["kind"] == "ms";
        public (int Location, int Components)[][] QueryMetalTransformFeedback()
        {
            if (_job["tf"] == null) return null;
            if (_job["tf"] is not JsonArray { Count: 4 } streams)
                throw new ArgumentException("Expected four transform feedback streams.");
            return streams.Select(stream =>
            {
                if (stream is JsonArray { Count: 0 }) return Array.Empty<(int, int)>();
                if (stream is not JsonObject layout || layout["outputs"] is not JsonArray fields ||
                    fields.Any(output => output is not JsonArray { Count: 2 }))
                    throw new ArgumentException("Invalid transform feedback outputs.");
                var outputs = fields.Select(output => ((int)output[0], (int)output[1])).ToArray();
                if (outputs.Length is < 1 or > 128 ||
                    outputs.Any(x => (uint)x.Item1 >= 32 || x.Item2 is < 1 or > 4) ||
                    (int)layout["stride"] != 4 * outputs.Sum(x => x.Item2))
                    throw new ArgumentException("Invalid transform feedback layout.");
                return outputs;
            }).ToArray();
        }
        public uint QueryMetalUnknownVertexInputs()
        {
            uint mask = uint.MaxValue;
            if (_job["attr"] is JsonObject attributes)
            {
                foreach (var attribute in attributes) mask &= ~(1u << int.Parse(attribute.Key));
            }
            return mask;
        }
        public bool QueryHostSupportsImageLoadFormatted() => _job["rt"] == null;
        // A texture query on an image handle (TXQ on c2 0x120 + 8 r: Unreal's GetDimensions on the RWTexture3D a compute shader writes) asks the type of that handle, which a table built
        // without the game's PC shaders does not answer, and the 2D default took a 3D image's depth from its width. The shader's own surface instructions give the image's type: the
        // first translation records that a query went unanswered (ImageQueryGuessed), and Main translates again with the types of the images it found, by c2 handle (ImageTypesOf)
        readonly Dictionary<int, SamplerType> _imageTypes; public bool ImageQueryGuessed;
        public Dictionary<int, SamplerType> ImageTypesOf(ShaderProgram p)
        {
            var types = new Dictionary<int, SamplerType>();
            foreach (var im in p.Info.Images) if (im.CbufSlot == (_job["rt"] != null ? 3 : 2) || im.CbufSlot < 0) types[im.HandleIndex] = im.Type & (SamplerType.Mask | SamplerType.Array);
            return types;
        }
        // The same for a texture (Princess Peach: Showtime!'s size query on a volume it also samples, 1,463 of its shaders). A handle ORs a texture word and a sampler word, and the query's has
        // another sampler word than the sample's, so Ryujinx's merge by handle (MergeTextureMeta) keeps them apart and the query gets its own binding, typed 2D, of a 3D texture: a binding Metal
        // does not define. So the types go by texture slot, as the answer table does (Slot). A binding whose handle a query guessed counts only when it is not the guess: then an instruction typed
        // it, through that merge. A slot two instructions give different types is left out. Only a slot a query guessed and another instruction types otherwise is returned, as nothing else would change
        readonly Dictionary<int, SamplerType> _textureTypes; readonly HashSet<int> _guessedHandles = new();
        public Dictionary<int, SamplerType> TextureTypesOf(ShaderProgram p)
        {
            var types = new Dictionary<int, SamplerType>(); var mixed = new HashSet<int>();
            foreach (var t in p.Info.Textures)
            {
                if (t.ArrayLength != 1) continue;
                SamplerType ty = t.Type & (SamplerType.Mask | SamplerType.Array | SamplerType.Multisample);
                int slot = Slot(t.HandleIndex, t.CbufSlot, false);
                if (slot < 0 || (ty == SamplerType.Texture2D && _guessedHandles.Contains(t.HandleIndex))) continue;
                if (types.TryGetValue(slot, out SamplerType seen) && seen != ty) mixed.Add(slot); else types[slot] = ty;
            }
            var guessed = new HashSet<int>(_guessedHandles.Select(h => Slot(h, -1, false)));
            return types.Where(kv => !mixed.Contains(kv.Key) && guessed.Contains(kv.Key) && kv.Value != SamplerType.Texture2D).ToDictionary(kv => kv.Key, kv => kv.Value);
        }
        // c1 constant segment (the 0x100 bytes before the control segment in the shader package): the jump table of indirect jump BRX lives here (LDC c[1]); without it the translator cannot resolve jump targets and control flow goes wrong (particle shaders loop forever)
        public int QueryConstantBuffer1Size() => _c1.Length;
        public int[] QueryAmpereComputeC0Layout() => _job["nvn2_cs"] is JsonArray l ? l.Select(v => (int)v).ToArray() : null;
        public int[] QueryAmpereStageMemory() => _job["stage_memory"] is JsonArray l ? l.Select(v => (int)v).ToArray() : null;   // a task or mesh shader (dmsh_meshstage.py)
        public int QueryAmpereStageInputWords() => _job["stage_input_words"] is JsonNode n ? (int)n : 0;   // a mesh shader's spilled task payload (dmsh_meshstage.py)
        public uint ConstantBuffer1Read(int offset) { if (offset >= 0 && offset + 4 <= _c1.Length) return BitConverter.ToUInt32(_c1, offset); Notes.Add($"c1 read out of bounds +{offset:X} (c1 length {_c1.Length})"); return 0; }
        // All resources go into set 0, each with a distinct binding number (spirv-cross emits them as one argument buffer); the translator's convention of giving the buffer of constant segment number index binding = index+1 is not relied on
        // The translator's own messages (a bindless read it resolved, or could not and removed, its result 0; an invalid encoding) go into the notes, marked, which dmsh_build.py counts apart
        public void Log(string message) => Notes.Add("translator: " + message);
        public SetBindingPair CreateConstantBufferBinding(int index) => new(0, _binding++);
        public SetBindingPair CreateImageBinding(int count, bool isBuffer) { int b = _binding; _binding += count; return new(0, b); }
        public SetBindingPair CreateStorageBufferBinding(int index) => new(0, _binding++);
        public SetBindingPair CreateTextureBinding(int count, bool isBuffer) { int b = _binding; _binding += count; return new(0, b); }
        // An address past the code is no code: FindBrxTargetsAmpere ends a jump table on it when the words after the table are not code offsets (Yoshi and the Mysterious Book's 23e73eaf528c9c0b, whose slice threw)
        public ReadOnlySpan<ulong> GetCode(ulong address, int minimumSize) => address >= (ulong)_code.Length ? default : MemoryMarshal.Cast<byte, ulong>(new ReadOnlySpan<byte>(_code)[(int)address..]);
        // A texture read whose handle the translator cannot trace to one slot indexes the texture and sampler pools by the handle's IDs (20 and 12 bits); dmsh_build.py turns these
        // arrays into pointers to the pools the replay keeps (pool_arrays), with a run-time bound, so the lengths are the whole ID ranges
        public int QuerySamplerArrayLengthFromPool() => 1 << 12;
        // c[2]: every handle word (C2HandleWords). EA SPORTS FC 27's lights index separate texture i as element 45 + i (c2 byte 0x168 + 8 i), which 32 elements clamped to element 31.
        // The game's own uniform buffers, read through the handles' byte offsets as well: as many 8-byte handles as a uniform buffer of 64 KB holds. Kirby Air Riders' light probes read their
        // atlases at element 390 of c[4], which 32 elements clamped to element 31, and characters got no ambient light. dmsh_build.py pool_arrays turns these arrays into pointers to tables
        // the replay builds from the buffer (nvn_mtl.m htab_gpu), with a run-time bound
        public int QueryTextureArrayLengthFromBuffer(int slot) => slot == 2 ? C2HandleWords : 8192;
        public int QueryTextureArrayLengthFromPool() => 1 << 20;

        string Get(string table, int slot) => _job[table] is JsonObject t && t[slot.ToString()] is JsonNode n ? (n is JsonObject o ? (string)o["type"] : (string)n) : null;
        // A handle's texture or image slot, numbered as dmsh_build.py decode_tex numbers the reflection's (so an answer table row names the slot the reflection shows): the handle ORs two
        // c[2] words in no fixed order, so both are tried (only the first for a combined handle or a constant sampler); -1 when neither is in the table
        int Slot(int handle, int cbufSlot, bool image)
        {
            bool rt = _job["rt"] != null;
            if (cbufSlot >= 0 && (cbufSlot & 0xffff) != (rt ? 3 : 2)) return -1;
            (int w0, int w1, TextureHandleType ty) = TextureHandle.UnpackOffsets(handle);
            foreach (int w in ty == TextureHandleType.CombinedSampler || ty == TextureHandleType.SeparateConstantSamplerHandle ? new[] { w0 } : new[] { w0, w1 })
            {
                int b = w * 4 - (rt ? (int)_job["rt"]["descriptor_offset"] + 0x430 : 0);
                if (b % 8 != 0) continue;
                if (image && b >= ImgBase && b < ImgBase + 8 * ImgSlots) return (b - ImgBase) / 8;
                if (!image && b >= TexBase && b < SepTexBase) return (b - TexBase) / 8;
                if (!image && b >= SepTexBase && b < SampBase) return SepTexSlot0 + (b - SepTexBase) / 8;
            }
            return -1;
        }
        public SamplerType QuerySamplerType(int handle, int cbufSlot = -1)
        {
            int slot = Slot(handle, cbufSlot, false), islot = Slot(handle, cbufSlot, true);
            string t = (slot >= 0 ? Get("tex", slot) : null) ?? (islot >= 0 ? Get("img", islot) : null);
            if (t == null && islot >= 0 && cbufSlot < 0)
            {
                if (_imageTypes != null && _imageTypes.TryGetValue(handle, out SamplerType it)) { Notes.Add($"texture handle {handle:X} is image slot {islot}: type {it} from the shader's image instructions"); return it; }
                ImageQueryGuessed = true;
            }
            if (t == null && slot >= 0 && islot < 0)
            {
                if (_textureTypes != null && _textureTypes.TryGetValue(slot, out SamplerType tt)) { Notes.Add($"texture handle {handle:X} is texture slot {slot}: type {tt} from the shader's other instructions"); return tt; }
                _guessedHandles.Add(handle);
            }
            if (t == null) { Notes.Add($"texture handle {handle:X} (constant buffer {cbufSlot}, slot {slot}) has no type in the answer table, using 2D"); return SamplerType.Texture2D; }
            return t switch
            {
                "1d" => SamplerType.Texture1D, "1darray" => SamplerType.Texture1D | SamplerType.Array,
                "buffer" => SamplerType.TextureBuffer, "2d" => SamplerType.Texture2D, "2darray" => SamplerType.Texture2D | SamplerType.Array,
                "2dms" => SamplerType.Texture2D | SamplerType.Multisample, "2dmsarray" => SamplerType.Texture2D | SamplerType.Multisample | SamplerType.Array,
                "3d" => SamplerType.Texture3D, "cube" => SamplerType.TextureCube, "cubearray" => SamplerType.TextureCube | SamplerType.Array,
                _ => SamplerType.Texture2D,
            };
        }
        // Texture slots read by a 1D integer fetch that the translator made a wrapped 2D read (x & 0x3FFF, x >> 14) for want of a type answer: they may hold a 1D texture or a texture buffer,
        // which only the bound descriptor tells (res "fetch1d"; dmsh_build.py flags their bindings, and the host binds a texture buffer there as 16384-texel rows, nvn_mtl.m tbuf_as_2d)
        public readonly SortedSet<int> Fetch1D = new();
        public void RecordTexelFetch1D(int handle) { int slot = Slot(handle, -1, false); if (slot >= 0) Fetch1D.Add(slot); }
        public TextureFormat QueryTextureFormat(int handle, int cbufSlot = -1)
        {
            int slot = Slot(handle, cbufSlot, true);
            string f = _job["img"] is JsonObject t && slot >= 0 && t[slot.ToString()] is JsonObject o ? (string)o["fmt"] : null;
            if (_job["rt"] != null && (f == null || !Enum.TryParse(f, true, out TextureFormat _)))
                throw new InvalidOperationException($"RT image handle {handle:X} in bank {cbufSlot} has no verified format answer");
            if (f == null) { Notes.Add($"image handle {handle:X} slot {slot} has no format in the answer table, using R8G8B8A8Unorm"); return TextureFormat.R8G8B8A8Unorm; }
            return Enum.TryParse(f, true, out TextureFormat tf) ? tf : TextureFormat.R8G8B8A8Unorm;
        }
        int Local(int i) => _job["local"] is JsonArray a && a.Count > i ? (int)a[i] : 1;
        public int QueryComputeLocalSizeX() => Local(0);
        public int QueryComputeLocalSizeY() => Local(1);
        public int QueryComputeLocalSizeZ() => Local(2);
        public int QueryComputeLocalMemorySize() => _job["compute_local_bytes"] is JsonNode n ? (int)n : 0x1000;
        public int QueryComputeSharedMemorySize() => _job["shared"] is JsonNode n ? (int)n : 0;   // the shared memory size in the compute shader's control section (shader_split.py)
        static AttributeType Attr(string s) => s switch { "sint" => AttributeType.Sint, "uint" => AttributeType.Uint, _ => AttributeType.Float };
        public bool QueryGeometryInputFixed() => _job["geometry_topology"] != null;
        // Compute lowering must emit passthrough vertices explicitly: Metal
        // cannot supply the native NV geometry-passthrough stage afterwards.
        public bool QueryHostSupportsGeometryShaderPassthrough() => _job["geometry_topology"] == null;
        public GpuGraphicsState QueryGraphicsState()
        {
            Array32<AttributeType> attr = default; Array8<AttributeType> fout = default;
            if (_job["attr"] is JsonObject a) foreach (var kv in a) attr[int.Parse(kv.Key)] = Attr((string)kv.Value);
            if (_job["fout"] is JsonObject f) foreach (var kv in f) fout[int.Parse(kv.Key)] = Attr((string)kv.Value);
            bool earlyZ = _job["early_fragment_tests"] is JsonNode ez && (bool)ez;   // control +0x718 (dmsh_build.py job_for): [[early_fragment_tests]] in the MSL
            return new GpuGraphicsState(earlyZ, _job["geometry_topology"] is JsonNode gt ? (InputTopology)(int)gt : InputTopology.Triangles, false, TessPatchType.Triangles, TessSpacing.EqualSpacing,
                false, false, false, false /* depth not rewritten: dmsh_build.py adds the GL entry point (see the file header) */, false, 1f, AlphaTestOp.Always, 0f, attr, false, fout, false,
                false /* no Y flip */, true /* origin upper-left */, false);
        }
        // Metal gather offsets have a signed four-bit range, smaller than the offsets encoded by TLD4.PTP.
        public bool QueryHostSupportsNonConstantTextureGatherOffsets() => false;
        public bool QueryHostSupportsTextureShadowLod() => true;
        public bool QueryHostSupportsDepthClipControl() => false;   // Metal has no -1..1 clip control; the depth convention is not left to the translator, the rewrite is added per entry point in the MSL (see the file header)
        // Job reduced = true: relaxed precision - the translator marks NoContraction only on operations that must be exact (the default marks all: keeps the bit-exact results of Maxwell's separate rounding, at the cost of many optimization-disabled spvFMul etc. in the MSL)
        public bool QueryHostReducedPrecision() => _job["reduced"] is JsonNode n && (bool)n;
        // Job softfloat64 = true: the host has no FP64, so Ryujinx's DoubleToFloat pass lowers double operations to float (Metal has no double type). Set only on the retry of a
        // shader whose first translation declared a 64-bit float (see Main): answering "no" for every shader would also drop the Float64 capability from all the others
        public bool QueryHostSupportsShaderFloat64() => !(_job["softfloat64"] is JsonNode n && (bool)n);
    }

    static JsonObject MetalJson(Ryujinx.Graphics.Shader.CodeGen.Metal.MetalReflection metal)
    {
        static JsonArray Interface(Ryujinx.Graphics.Shader.CodeGen.Metal.MetalInterfaceField[] fields) =>
            new(fields.Select(f => (JsonNode)new JsonObject
            {
                ["name"] = f.Name, ["type"] = f.Type, ["attribute"] = f.Attribute,
            }).ToArray());
        var fixedUniformBytes = new JsonObject();
        if (metal.FixedUniformBytes != null)
            foreach (var (name, bytes) in metal.FixedUniformBytes) fixedUniformBytes[name] = bytes;
        var driverReads = new JsonObject();
        if (metal.DriverReads != null)
            foreach (var (bank, read) in metal.DriverReads)
                driverReads[bank.ToString()] = new JsonObject
                {
                    ["vec4_offsets"] = new JsonArray(read.Vec4Offsets.Select(n => (JsonNode)JsonValue.Create(n)).ToArray()),
                    ["dynamic"] = read.Dynamic,
                };
        return new JsonObject
        {
            ["entry"] = metal.Entry, ["entry_z"] = metal.EntryZeroDepth, ["entry_u"] = metal.EntryTyped,
            ["blend_fixup"] = metal.BlendFixup,
            ["may_discard"] = metal.MayDiscard, ["far_plane"] = metal.FarPlane,
            ["screen_locations"] = new JsonArray((metal.ScreenLocations ?? []).Select(l => (JsonNode)JsonValue.Create(l)).ToArray()),
            ["fixed_uniform_bytes"] = fixedUniformBytes,
            ["tg_spill"] = metal.ThreadgroupSpillBytes,
            ["first_store"] = new JsonArray((metal.FirstStores ?? []).Select(s => (JsonNode)new JsonObject
            {
                ["buffer"] = s.Buffer, ["word"] = s.Word, ["value"] = s.Value,
            }).ToArray()),
            ["entry_alpha"] = metal.EntryAlpha,
            ["entry_early"] = metal.EntryEarly,
            ["early_read_only"] = metal.EarlyReadOnly,
            ["entry_u_dual"] = metal.EntryTypedDual,
            ["entry_u_logic"] = metal.EntryTypedLogic,
            ["entry_discard"] = metal.EntryDiscard,
            ["entry_geometry_capture"] = metal.EntryGeometryCapture,
            ["viewport_mask"] = metal.ViewportMask,
            ["entry_tf"] = metal.EntryTransformFeedback,
            ["loop_sites"] = new JsonArray((metal.LoopSites ?? []).Select(site => (JsonNode)new JsonObject
            {
                ["site"] = site.Site, ["function"] = site.Function, ["barrier"] = site.Barrier,
            }).ToArray()),
            ["driver_reads"] = driverReads,
            ["arguments"] = new JsonArray(metal.Arguments.Select(a => (JsonNode)new JsonObject
            {
                ["arg_id"] = a.Id, ["binding"] = a.Binding, ["msl_name"] = a.Name, ["msl_type"] = a.Type,
                ["atomic"] = a.Atomic, ["table_element"] = a.TableElement, ["pool_kind"] = a.PoolKind,
                ["texture_depth"] = a.TextureDepth,
                ["border_bit"] = a.BorderBit,
            }).ToArray()),
            ["inputs"] = Interface(metal.Inputs), ["outputs"] = Interface(metal.Outputs),
            ["vertex_pull"] = metal.VertexPull,
            ["vertex_shadows"] = new JsonArray((metal.VertexShadows ?? []).Select(s =>
            {
                var shadow = new JsonObject { ["location"] = s.Location, ["float"] = s.Float };
                if (s.Other is int other) shadow[s.SignedOther ? "sint" : "uint"] = other;
                return (JsonNode)shadow;
            }).ToArray()),
            ["tile_fetch"] = metal.TileFetch is { } tile ? new JsonObject
            {
                ["samples"] = new JsonArray(tile.Samples.Select(s =>
                {
                    var sample = new JsonObject { ["texture"] = s.Texture };
                    if (s.Locn >= 0) sample["locn"] = s.Locn;
                    else sample["frag_pos"] = new JsonArray(new JsonArray(s.X.Select(i => (JsonNode)JsonValue.Create(i)).ToArray()),
                        new JsonArray(s.Y.Select(i => (JsonNode)JsonValue.Create(i)).ToArray()));
                    return (JsonNode)sample;
                }).ToArray()),
                ["mixed_textures"] = new JsonArray(tile.MixedTextures.Select(s => (JsonNode)JsonValue.Create(s)).ToArray()),
            } : null,
            ["mesh_body"] = metal.MeshBody is { } body ? new JsonObject
            {
                ["resources"] = body.Resources, ["thread_id"] = body.ThreadId,
                ["group_id"] = body.GroupId, ["lane_id"] = body.LaneId, ["payload"] = body.Payload,
            } : null,
        };
    }

    // True when the SPIR-V declares a 64-bit float type (OpTypeFloat 64): SPIRV-Cross then writes double, which the Metal compiler rejects
    static bool UsesFloat64(byte[] spirv)
    {
        for (int i = 20; i + 12 <= spirv.Length; )
        {
            uint word = BitConverter.ToUInt32(spirv, i);
            if ((word & 0xffff) == 22 && (word >> 16) == 3 && BitConverter.ToUInt32(spirv, i + 8) == 64) return true;
            i += Math.Max(1, (int)(word >> 16)) * 4;
        }
        return false;
    }

    static RayTracingProgram ReadRayTracingProgram(JsonObject spec)
    {
        if (spec == null) return null;
        var entries = spec["entries"].AsArray().Select(node => new RayTracingEntry(
            (ulong)node["address"], (int)node["id"], (int)node["owner"], (RayTracingStage)(int)node["kind"], (int)node["frame"])).ToArray();
        var modules = spec["modules"].AsArray().Select(node => new RayTracingModuleRange((ulong)node["address"], (int)node["length"])).ToArray();
        var moves = spec["moves"].AsArray().Select(node => new RayTracingLogicalMove((ulong)node["address"], (ulong)node["template"], (int)node["id"])).ToArray();
        return new RayTracingProgram(entries, modules, moves, (int)spec["core_offset"], (int)spec["descriptor_offset"]);
    }

    static int Main(string[] args)
    {
        if (args.Length == 1 && args[0] == "--source-sha")   // stamped at publish time from dmsh_chain.py --xlate-source-sha
        {
            Console.WriteLine(SourceSha);
            return 0;
        }
        var jobs = JsonNode.Parse(File.ReadAllText(args[0])).AsArray(); string outDir = args[1]; Directory.CreateDirectory(outDir);
        int ok = 0, bad = 0;
        foreach (JsonObject job in jobs)
        {
            string key = (string)job["key"];
            try
            {
                byte[] code = File.ReadAllBytes((string)job["code"]);
                if ((string)job["backend"] == "metal" && (string)job["stage"] == "gs" && job["geometry_topology"] == null)
                    job["geometry_topology"] = 0;
                var acc = new Accessor(code, job);
                // Job debug = false: turn off DebugMode (DebugMode skips the AST optimizer and the output is full of temporaries; semantics unchanged)
                var flags = TranslationFlags.MetalImageAtomics |
                    (job["rt"] != null ? 0 : TranslationFlags.MetalUniformBounds | TranslationFlags.MetalBufferImageBias | TranslationFlags.MetalStorageBounds) |
                    (job["debug"] is JsonNode dbg && !(bool)dbg ? 0 : TranslationFlags.DebugMode) |
                    ((string)job["stage"] == "cs" ? TranslationFlags.Compute : 0) |
                    ((string)job["arch"] == "sm86" ? TranslationFlags.Ampere : 0);
                RayTracingProgram rt = ReadRayTracingProgram(job["rt"] as JsonObject);
                var target = (string)job["backend"] switch
                {
                    null or "spirv" => TargetLanguage.Spirv,
                    "metal" => TargetLanguage.Metal,
                    string backend => throw new ArgumentException($"Unknown shader backend '{backend}'."),
                };
                bool geometry = job["geometry_topology"] != null;
                if (target == TargetLanguage.Metal && ((string)job["stage"] is not ("cs" or "vs" or "ps" or "gs") || geometry && (string)job["stage"] != "gs" || rt != null))
                {
                    throw new NotSupportedException($"Direct Metal does not support stage '{(string)job["stage"]}' with this geometry or ray-tracing configuration.");
                }
                TranslatorContext Context(Accessor accessor) => rt == null
                    ? Translator.CreateContext(0, accessor, new TranslationOptions(target, TargetApi.Vulkan, flags))
                    : Translator.CreateRayTracingContext(accessor, new TranslationOptions(TargetLanguage.Spirv, TargetApi.Vulkan, flags), rt);
                ShaderProgram geometryReader = null;
                var ctx = Context(acc);
                ShaderProgram p = ctx.Translate(geometry);
                Dictionary<int, SamplerType> imageTypes = null, textureTypes = null;
                if (acc.ImageQueryGuessed && (imageTypes = acc.ImageTypesOf(p)).Count == 0) imageTypes = null;   // a query on an image handle went unanswered: again with the images' types (see Accessor)
                if ((textureTypes = acc.TextureTypesOf(p)).Count == 0) textureTypes = null;   // and on a texture word: again with the types its other instructions gave it
                if (imageTypes != null || textureTypes != null)
                {
                    acc = new Accessor(code, job, imageTypes, textureTypes);
                    ctx = Context(acc);
                    p = ctx.Translate(geometry);
                }
                if (target == TargetLanguage.Spirv && UsesFloat64(p.BinaryCode))   // Tears of the Kingdom 1.4.3: 30 shaders used double and failed in the Metal compiler
                {
                    job["softfloat64"] = true; acc = new Accessor(code, job, imageTypes, textureTypes);
                    ctx = Context(acc);
                    p = ctx.Translate(geometry); acc.Notes.Add("FP64 lowered to FP32 (DoubleToFloat)");
                }
                if (geometry)
                {
                    // A fresh context: translation mutates the decoded program.
                    var reader = Translator.CreateContext(0, new Accessor(code, job, imageTypes, textureTypes), new TranslationOptions(target, TargetApi.Vulkan, flags));
                    geometryReader = reader.GenerateVertexPassthroughForCompute();
                    if (target == TargetLanguage.Metal)
                        File.WriteAllText(Path.Combine(outDir, key + ".reader.metal"), geometryReader.Code);
                    else File.WriteAllBytes(Path.Combine(outDir, key + ".reader.spv"), geometryReader.BinaryCode);
                }
                if (target == TargetLanguage.Metal)
                {
                    File.WriteAllText(Path.Combine(outDir, key + ".metal"), p.Code);
                }
                else
                {
                    File.WriteAllBytes(Path.Combine(outDir, key + ".spv"), VertexCounterLowering.Apply(code, (string)job["stage"], p.BinaryCode, acc.Notes));
                }
                var res = new JsonObject
                {
                    ["key"] = key, ["stage"] = (string)job["stage"], ["notes"] = new JsonArray(acc.Notes.ConvertAll(n => (JsonNode)n).ToArray()),
                    ["cbufs"] = new JsonArray(), ["sbufs"] = new JsonArray(), ["textures"] = new JsonArray(), ["images"] = new JsonArray(),
                    ["geometry_stride"] = geometry ? ctx.GetResourceReservations().OutputSizePerInvocation : 0,
                    ["uses_frag_coord"] = p.Info.UsesFragCoord, ["frag_out_map"] = p.Info.FragmentOutputMap,
                };
                if (p.MetalReflection is { } metal)
                {
                    res["metal"] = MetalJson(metal);
                    if (geometryReader != null)
                    {
                        var readerRes = new JsonObject { ["metal"] = MetalJson(geometryReader.MetalReflection),
                            ["sbufs"] = new JsonArray(), ["cbufs"] = new JsonArray(), ["textures"] = new JsonArray(), ["images"] = new JsonArray() };
                        File.WriteAllText(Path.Combine(outDir, key + ".reader.res.json"), readerRes.ToJsonString());
                    }
                }
                if (rt != null) res["rt"] = new JsonObject
                {
                    ["version"] = 1, ["scene_binding"] = RayTracingProgram.SceneBinding,
                    ["parameters_binding"] = RayTracingProgram.ParametersBinding, ["errors_binding"] = RayTracingProgram.ErrorsBinding,
                    ["instance_sbt_binding"] = RayTracingProgram.InstanceSbtBinding,
                    ["parameter_words"] = (RayTracingProgram.MembershipBase + (rt.Entries.Max(e => e.LogicalId) / 32 + 1) + 3) & ~3,
                    ["image_class_base"] = RayTracingProgram.ImageClassBase, ["membership_base"] = RayTracingProgram.MembershipBase,
                    ["local_bytes"] = rt.LocalMemoryBytes, ["local_bias"] = rt.LocalMemoryBias,
                    ["core_offset"] = rt.CoreOffset, ["descriptor_offset"] = rt.DescriptorOffset,
                    ["entries"] = job["rt"]["entries"].DeepClone(),
                };
                if (rt != null)
                {
                    var slots = new JsonObject();
                    foreach (var pair in ctx.GetRayTracingAccelerationSlots())
                        slots[pair.Key.ToString()] = new JsonArray(pair.Value.Select(slot => (JsonNode)JsonValue.Create(slot)).ToArray());
                    res["rt"]["as_slots_by_module"] = slots;
                }
                foreach (var b in p.Info.CBuffers) res["cbufs"].AsArray().Add((JsonNode)new JsonObject { ["binding"] = b.Binding, ["slot"] = b.Slot, ["fixed"] = b.FixedSize });   // fixed: a game uniform slot's bytes read at fixed offsets (TranslationFlags.MetalUniformBounds), which the host makes readable
                foreach (var b in p.Info.SBuffers) res["sbufs"].AsArray().Add((JsonNode)new JsonObject { ["binding"] = b.Binding, ["slot"] = b.Slot, ["cb_slot"] = b.SbCbSlot, ["cb_offset"] = b.SbCbOffset, ["flags"] = (int)b.Flags });   // flags: 1 written, 2 bounded by the length table (TranslationFlags.MetalStorageBounds; dmsh_reflect.py gives the binding its "sbx")
                foreach (var (list, name) in new[] { (p.Info.Textures, "textures"), (p.Info.Images, "images") })
                    foreach (var t in list)
                    {
                        var o = new JsonObject { ["binding"] = t.Binding, ["type"] = (int)t.Type, ["format"] = t.Format.ToString(), ["cbuf_slot"] = t.CbufSlot, ["handle"] = t.HandleIndex, ["array"] = t.ArrayLength, ["separate"] = t.Separate, ["flags"] = (int)t.Flags };
                        if (t.BufferBias >= 0) o["tbx"] = t.BufferBias;
                        if (t.BufferBias >= 0 && (t.Type & SamplerType.Mask) == SamplerType.Texture2D) o["row_bias"] = true;   // a buffer image's or buffer texture's index in the offset table (TranslationFlags.MetalBufferImageBias; dmsh_reflect.py gives it to the binding, nvn_mtl.m tbuf_lead)
                        res[name].AsArray().Add((JsonNode)o);
                    }
                if (acc.Fetch1D.Count > 0) { var f1 = new JsonArray(); foreach (int h in acc.Fetch1D) f1.Add((JsonNode)JsonValue.Create(h)); res["fetch1d"] = f1; }
                File.WriteAllText(Path.Combine(outDir, key + ".res.json"), res.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
                ok++;
            }
            catch (Exception e) { bad++; Console.Error.WriteLine($"[RED] {key}: {e.GetType().Name}: {e.Message.Split('\n')[0]}"); if (Environment.GetEnvironmentVariable("DMSH_STACK") != null) Console.Error.WriteLine(e.StackTrace); }
        }
        Console.WriteLine($"translated: {ok} ok, {bad} failed");
        return bad == 0 ? 0 : 1;
    }
}

// Tears of the Kingdom 1.4.3 visibility counter (one vertex shader, exact code SHA-256 below): each invocation that passes its test joins a subgroup ballot, and the
// highest active lane adds popcount(ballot) to s1[0]. SPIRV-Cross cannot give a Metal vertex function the subgroup builtins ("Subgroup builtins are not available in
// this type of function"), so the shader never built and its draws were skipped. Lowered to singleton groups: lane id 0 and ballot(true) = (1, 0, 0, 0), so every passing
// invocation adds one; the atomic's result is unused, so the final sum (mod 2^32) is the same. Not a general subgroup fallback: it runs only on these analysed bytes.
// Adapted from MacNativeGames (games/totk/tools/totk_xlate/VertexCounterLowering.cs, https://github.com/ly05010419/MacNativeGames), MIT License: dm/third_party/macnativegames/LICENSE.
static class VertexCounterLowering
{
    const string InstanceCodeHash = "F5F4D23149565ACD852F6B7091F64CC8CB3AA019CCB33BA3F88CED62C6D1FF7B";

    internal static byte[] Apply(byte[] code, string stage, byte[] spirv, List<string> notes)
    {
        if (stage != "vs" || Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(code)) != InstanceCodeHash) return spirv;
        uint[] w = new uint[spirv.Length / 4]; Buffer.BlockCopy(spirv, 0, w, 0, spirv.Length);
        uint lane = 0, uintType = 0, vectorType = 0, trueId = 0; int ballots = 0, loads = 0;
        for (int i = 5; i < w.Length; i += (int)(w[i] >> 16))
        {
            uint op = w[i] & 65535;
            if (op == 71 && w[i + 2] == 11 && w[i + 3] == 41) lane = w[i + 1];   // OpDecorate BuiltIn SubgroupLocalInvocationId
            if (op == 21 && w[i + 2] == 32 && w[i + 3] == 0) uintType = w[i + 1];   // OpTypeInt 32 unsigned
            if (op == 41) trueId = w[i + 2];   // OpConstantTrue
            if (op == 339) { vectorType = w[i + 1]; ballots++; if (w[i + 4] != trueId) throw new InvalidOperationException("visibility counter: ballot predicate changed"); }   // OpGroupNonUniformBallot
        }
        if (lane == 0 || uintType == 0 || vectorType == 0 || ballots != 1) throw new InvalidOperationException("visibility counter: SPIR-V shape changed");
        uint zero = w[3]++, one = w[3]++, mask = w[3]++;   // new ids past the bound
        var result = new List<uint>(w.Length + 16); result.AddRange(w.AsSpan(0, 5).ToArray());
        bool constants = false;
        for (int i = 5; i < w.Length; i += (int)(w[i] >> 16))
        {
            uint op = w[i] & 65535;
            if (op == 54 && !constants)   // before the first OpFunction: uint 0, uint 1, uvec4(1, 0, 0, 0)
            {
                result.AddRange(new uint[] { (4u << 16) | 43, uintType, zero, 0, (4u << 16) | 43, uintType, one, 1, (7u << 16) | 44, vectorType, mask, one, zero, zero, zero });
                constants = true;
            }
            if (op == 61 && w[i + 3] == lane) { result.AddRange(new uint[] { (4u << 16) | 83, w[i + 1], w[i + 2], zero }); loads++; }   // OpLoad lane id -> OpCopyObject 0
            else if (op == 339) result.AddRange(new uint[] { (4u << 16) | 83, w[i + 1], w[i + 2], mask });   // ballot(true) -> OpCopyObject (1, 0, 0, 0)
            else result.AddRange(w.AsSpan(i, (int)(w[i] >> 16)).ToArray());
        }
        if (loads != 1 || !constants) throw new InvalidOperationException("visibility counter: lane id use changed");
        notes.Add("visibility counter lowered to singleton groups (one atomic add per passing vertex)");
        byte[] output = new byte[result.Count * 4]; Buffer.BlockCopy(result.ToArray(), 0, output, 0, output.Length);
        return output;
    }
}
