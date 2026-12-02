# Direct Metal: every Python shader rewrite, one by one

The legacy NVN shader route rewrites the translator's result twice in Python: once in the
SPIR-V the translator emits, before SPIRV-Cross, and once in the MSL SPIRV-Cross emits, before
`metal` compiles it (`docs/reference/shaders.md`, `dm/gfx/tools/dmsh_build.py` `finish`).
The Direct Metal backend (`metal_direct=true`, `dmsh_xlate/Program.cs` `backend="metal"`,
`Ryujinx.Graphics.Shader/CodeGen/Metal/MetalGenerator.cs`) skips both: `finish_direct`
(`dm/gfx/tools/dmsh_build.py:1085`) takes the translator's MSL and its typed
`res["metal"]` metadata, and never runs SPIRV-Cross or `dmsh_rewrite.py`.

This is the audit of what those Python passes do, one policy per row, and what each needs in
the new backend. Read it with [Direct Metal: reach parity](shader_improvement.md) (the source
audit and the rollout gate) and [the work plan](shader_work_plan.md).

## How to read a row

- **Where** — the file and line of the policy, and the `dmsh_build.py` call site that runs it.
- **Trigger** — the text or binary shape the pass looks for; a pass that matches SPIRV-Cross's
  output shape cannot run over Direct MSL, which is a different text.
- **Why** — the semantics or the compiler defect it fixes, with the game it was found on.
- **Direct** — what the new backend does today, checked in `MetalGenerator.cs` / the translator
  and, where it could be measured, by translating the same program both ways (see
  [Evidence](#evidence)).
- **Verdict** — `done` (the backend does it, nothing to carry), `port` (the behaviour is needed
  and Direct lacks it), `host` (the pass only feeds the host, and Direct must feed it through
  typed metadata instead of MSL text), `moot` (only the legacy route needs it).

## What to port, and in which order

The remaining applicable policies are implemented in the typed generator (2026-12-02):
`first_store` now removes proved preamble resets and reports their buffer, word and value;
`uniform_tests` reads a repeated game-uniform equality test through a volatile pointer at each
comparison; and vertex padding takes a set of locations instead of a 32-bit mask. Gather
components can select among Metal's four literal-component calls. The new fixtures in
`test_dmsh_metal_codegen.py` exercise decoded guest programs, reflection, rejected reset
shapes, and Mac/iOS compilation of high-location padding.

Rechecking the code also closed stale findings: Direct already lowers FP64 in
`Translation/Optimizations/Optimizer.cs` before code generation; `IsViewportUniform` already
accepts fixed UBO words; and a 2D-array gather already uses the 2D shape with its array flag.
The legacy depth-snap pass accepts neither helper-returned texture values nor shadow samples,
so those are not missing ports. A 3D gather is unsupported by Metal's texture API and by the
legacy gather wrapper too; it remains a translation refusal, not a silently missing rewrite.

Still open: `raw_noinline` needs the Ocarina of Time cold-compile measurement before a
policy change; the original Switch Sports Resort material shader needs real compile-time
validation of the volatile comparisons; and game-level validation of first-store recognition
still needs Splatoon Raiders and Mario Kart World. The audit does not count unperformed game
measurements as passed.

Geometry landed on the Direct route on 2026-12-02 (chain `f2b7da52ba18`): a `gs` job now emits
its five input-topology compute kernels and their raster reader from the typed generator, with no
SPIR-V and no MSL text rewrite, and the host replays those products through the unchanged replay
ABI. `flatten_sets`, `topology_pointer`, `capture_input` and `reader` are the generator's own
(`BufferBinding`, the set-2 `trb_data` table read, `QueryGeometryInputFixed` and
`GenerateVertexPassthroughForCompute`), and the reader's layer and viewport outputs are typed
(entries 44 and A3). Still open with it: the slice-writer fold with its layer entry points
(entry 32), the lean passthrough kernel and the mesh composition behind it (entries 44, 45), and
game validation on a title that ships geometry shaders; hull/domain policies stay gated on
tessellation.

Nothing is open in `dmsh_atomic` (1), `float_add_msl` (6) or `dmsh_metalwa` (19): the reflection
now refuses a 64-bit image atomic whose image slot carries another view, the float atomic add is
the generator's own (`FindFloatAtomicAdds` and `FloatAtomicAdd`, `MetalGenerator.cs`), which also
drops that loop's containment site, and both Metal compiler workarounds are emitted by the
generator, KK3's ballot form behind the same `dm_mwa3_fc` the host already knows (entry 19).

The signed min/max reduction of entry 6 is folded too (`dm_storage_min_s32`,
`docs/reference/shaders.md#a-signed-min-or-max-on-a-storage-word-was-a-compare-and-swap-loop`).
The compare-and-swap loops still left on the Direct route are the ones Metal cannot say: the
`F16x2` pair add, a threadgroup float and a swap behind a call. MSL's atomic types are
`atomic_int`, `atomic_uint`, `atomic_ulong`, `atomic_float` and `atomic_bool` - no half, and no
`fetch_add` for a threadgroup float - so those three stay loops and nothing is open on them.

`done` rows still need the fixture, not the code: the legacy suite for each (the test named in
its section) should be pointed at a Direct build of the same program, so a later generator
change cannot silently drop the behaviour. `moot` rows are gated on the stage they belong to
(tessellation, mesh compose, ray tracing) and need nothing until that stage lands; geometry is no
longer one of them.

## A. Rewrites of the SPIR-V, before SPIRV-Cross

| Policy | Where | Trigger | Why | Direct | Verdict |
|---|---|---|---|---|---|
| One-lane subgroups in vertex and domain shaders | `dmsh_build.py:778` `spv_single_lane`, called for `stage in ('vs','ds')` at `dmsh_build.py:927,937` | SPIR-V binary: `OpGroupNonUniform*` (a fixed list), `OpGroupNonUniformBallot`/`OpSubgroupBallotKHR`, and the subgroup builtins (`SubgroupSize`, `SubgroupLocalInvocationId`, the five Eq/Ge/Gt/Le/Lt mask vectors), including a mask component read through an access chain | Metal has no simd functions in a vertex function and SPIRV-Cross emulates only `OpGroupNotUnUniformElect`. A subgroup of one lane is exact for these: the ballot is the lane's own bit, a shuffle returns the lane's own value, all/any are the predicate, the lane id is 0 and the size 1. Monster Hunter Rise's vertex shaders (about 4%) scalarize uniform loads exactly this way | The generator answers the same builtins and operations in IR: `Instruction.Ballot` is the predicate itself in a vertex stage (`MetalGenerator.cs:2015`), `SubgroupLaneId` is `0u` and the mask vectors are constants (`MetalGenerator.cs:2180-2186`) | done for the vertex stage; `port` for a domain shader, which Direct refuses today (`Program.cs:356`). Check the mask-component-through-a-pointer form (Xenoblade 3's prefix ballot) and the operations `spv_single_lane` refuses (`dmsh_build.py:786`), which Direct answers with real simd calls |
| Auxiliary descriptor sets folded into set 0 | `dmsh_geometry.py:152` `flatten_sets`, called on the geometry kernel's and the reader's `.spv` at `dmsh_build.py:919,951` | SPIR-V binary: `OpDecorate ... DescriptorSet` 1 or 2 on a variable that also has a `Binding`; the binding moves to `+10000` / `+11000` and the set to 0 | The replay ABI gives one descriptor set; sets 1 and 2 are the geometry path's topology table and its stage-in/out records | `BufferBinding` (`CodeGen/Metal/MetalGenerator.cs:3747`) applies the same `+10000` / `+11000` ranges while naming the resource, recording a storage write and ordering the `resources` struct, and refuses a collision between two names in one slot; nothing scans or rewrites SPIR-V. The typed `arguments` carry the same numbers, and `dmsh_reflect.reflect(key, 'gs', '', res)` reports them as the replay ABI's geometry slots 0..4 | done; `test_dmsh_geometry_direct.py` checks all five topology variants and the reader |
| Signed integer arithmetic on unsigned bit patterns | `dmsh_wrap.py:15` `wrap_signed_integers`, called from `cross_msl` only under `SOURCE_ONLY` (`dmsh_build.py:905`) | SPIR-V binary: `IAdd`/`ISub`/`IMul`/negate on a signed scalar or vector type, rewritten to the unsigned type and bitcast back | Metal's runtime compiler takes no `-fwrapv`, so a signed overflow can be treated as poisoned; the shift count keeps its original type | Direct emits unsigned-bit arithmetic itself: `UnsignedBinary` (`MetalGenerator.cs:3102`) for the arithmetic and unsigned types in the emitter, checked on the M1 through the runtime compiler by `test_dmsh_metal_codegen.py` `test_runtime_integer_arithmetic_wraps_without_offline_flags` | done |

### Adjacent, and not a byte rewrite

Two things sit in the same place in the pipeline but change no bytes; the source audit calls
them out because a Direct port must answer them in typed IR instead.

| Item | Where | What it does | Direct | Verdict |
|---|---|---|---|---|
| Vertex visibility-counter lowering | `dmsh_xlate/Program.cs:394` `VertexCounterLowering.Apply`, only for the SPIR-V backend (the `else` of `Program.cs:392`) | One hash-pinned Tears of the Kingdom 1.4.3 vertex shader: its `OpGroupNonUniformBallot` of a constant true and its lane id become singletons, so each passing vertex contributes one atomic add | Not applied at all: the guard is `target == TargetLanguage.Spirv`. The generator's own one-lane vertex answers (`MetalGenerator.cs:2015,2094`) do the same job for the same program | `moot`, and do not copy the hash patch: the fixture proves the lowering, not the draw |
| FP64 detection and retranslation | `Program.cs:373-377`; `Translation/Optimizations/Optimizer.cs` | Legacy scans SPIR-V and retranslates with DoubleToFloat | Direct sets `hostSupportsShaderFloat64` false in the optimizer and runs DoubleToFloat on the IR before emission, including when debug mode is on | done; `test_double_reciprocal_lowers_before_direct_metal_emission` checks the resulting value on the GPU |
| Texture and image type retranslation | `Program.cs:364-371` | A handle whose type was guessed re-runs the translation with the types the shader's own instructions imply | The same code runs for both backends (it is not SPIR-V-specific) | done |
| Geometry vertex passthrough | `Program.cs:383` `GenerateVertexPassthroughForCompute` | A second translation of the geometry kernel as a vertex function (the reader) | A `gs` job translates the reader in the same run and writes `<key>.reader.metal` with its own typed `<key>.reader.res.json` (`Program.cs:379-412`); `geometry_finish_direct` (`dmsh_build.py:844`) publishes it as `<key>_bgv` with a `vs` reflection, its depth entries and, when the kernel writes them, the layer / viewport outputs and the transform-feedback entry | done |
| Tessellation patch decorations | `dmsh_tess.py:190` `spirv_io` reads the `.spv` a hull or domain shader was translated to | `{variable id: storage / location / patch / builtin}`, feeding the MSL rewrite below | Nothing: hull and domain are refused | `moot` until tessellation is ported |

## B. Rewrites of the MSL, before the Metal compiler

`finish` runs these on every shader, in this order (`dm/gfx/tools/dmsh_build.py:941-973`;
`test_dmsh_ampere_orin.py` `chain_rewrites` derives the same list from the source, which is how
the row order below was checked):
`dmsh_atomic.check_msl`, `precise`, `bit0_mask`, `select_guards`, `mul_extended`,
`float_add_msl`, `gather_offsets`, `hmma_msl`, `shared_store_msl`, `dmsh_reflect.pool_arrays`,
`dmsh_wide.wide_loads`, `dmsh_wide.constant_reads`, `tg_fence`, `border_emu`, `frag_z_snap` (pixel), `uniform_tests`,
`blend_zero` (pixel).
Stage-only and later ones follow the same table.

### Index

| # | Policy | Where | Runs on | Direct | Verdict |
|---|---|---|---|---|---|
| 1 | `dmsh_atomic.check_msl` (guard + `wide_atomics`) | `dmsh_atomic.py:78,46` | every stage | typed | done |
| 2 | `precise` | `dmsh_rewrite.py:14` | every stage | done | done |
| 3 | `bit0_mask` | `dmsh_rewrite.py:52` | every stage | in the generator | done |
| 4 | `select_guards` | `dmsh_rewrite.py:221` | every stage | done | done |
| 5 | `mul_extended` | `dmsh_rewrite.py:154` | every stage | done | done |
| 6 | `float_add_msl` | `dmsh_rewrite.py:131` | every stage | done in the generator, with the signed min/max reduction | done; the `F16x2` pair add and a threadgroup float stay loops, which Metal has no atomic for |
| 7 | `gather_offsets` | `dmsh_rewrite.py:805` | every stage | typed gathers, array and component selection | done; 3D remains refused |
| 8 | `hmma_msl` | `dmsh_rewrite.py:545` | compute and mesh | done | done |
| 9 | `shared_store_msl` | `dmsh_rewrite.py:669` | every stage | done | done |
| 10 | `dmsh_reflect.pool_arrays` | `dmsh_reflect.py:423` | every stage | done | done |
| 11 | `dmsh_wide.wide_loads` | `dmsh_wide.py:57` | every stage | done | done |
| 12 | `dmsh_wide.constant_reads` | `dmsh_wide.py:132` | every stage | `const device` | done |
| 13 | `tg_fence` | `dmsh_rewrite.py:80` | every stage | done | done |
| 14 | `border_emu` | `dmsh_rewrite.py:862` | every stage | done | done |
| 15 | `uniform_tests` | `dmsh_rewrite.py:254` | every stage | volatile reads at repeated typed comparisons | done; original-shader timing open |
| 16 | `per_vertex` | `dmsh_rewrite.py:20` | pixel | done | done |
| 17 | `frag_z_snap` | `dmsh_rewrite.py:904` | pixel | same scalar non-shadow scope proof | done |
| 18 | `blend_zero` | `dmsh_rewrite.py:1008` | pixel | done | done |
| 19 | `dmsh_metalwa` KK3, KK9 | `dmsh_metalwa.py:183` | not `vs` / `ds` | KK3 and KK9 in the generator | done |
| 20 | `dmsh_tess.hull`, `domain` | `dmsh_tess.py:257,323` | hull, domain | refused | `moot` |
| 21 | `dmsh_meshstage.to_stage` | `dmsh_meshstage.py:228` | task / mesh | `direct_stage` | done, check |
| 22 | `first_store` | `dmsh_rewrite.py:610` | compute | typed preamble proof and metadata | done; game validation open |
| 23 | `tg_spill` | `dmsh_rewrite.py:723` | compute | done | done |
| 24 | `compute_loops` | `dmsh_rewrite.py:371` | compute | done | done |
| 25 | `max_threads` | `dmsh_rewrite.py:706` | compute | done | done |
| 26 | `raw_noinline` | `dmsh_rewrite.py:788` | any shader with a raw lookup, plus the composed mesh library | absent | measure, then `port` |
| 27 | `mesh_subgroup_noinline` | `dmsh_rewrite.py:800` | mesh | done, differently | done |
| 28 | `dmsh_entry.vs_init` | `dmsh_entry.py:52` | vertex | done | done |
| 29 | `dmsh_entry.int_inputs` (a second translation) | `dmsh_entry.py:25`, `dmsh_build.py:932` | vertex | done | done |
| 30 | `dmsh_entry.vs_base_instance` | `dmsh_entry.py:65` | vertex | done | done |
| 31 | `dmsh_entry.vs_layer` and `drop_point_size` | `dmsh_entry.py:93,78` | vertex | done | done |
| 32 | `dmsh_entry.vs_layer_entry` (`main0_l`, `main0_lz`) | `dmsh_entry.py:113` | vertex of a slice-writing pair | the reader's layer output is typed; the fold's own layer entries are absent | `port` (geometry itself is entry 44) |
| 33 | `vs_pad` in `dmsh_build.py:734` | via the profile's pair tables | vertex | location set | done |
| 34 | `dmsh_entry.vs_viewport_mask` | `dmsh_entry.py:162` | vertex | fixed UBO words included | done |
| 35 | `dmsh_entry.vs_depth` (the two depth conventions) | `dmsh_entry.py:207` | vertex, domain, mesh | done | done |
| 36 | `dmsh_entry.vs_writes` and `vs_discard` | `dmsh_entry.py:10,16` | vertex | done | done |
| 37 | `dmsh_entry.fs_uint` (typed colour outputs) | `dmsh_entry.py:219` | pixel | done | done |
| 38 | `dmsh_entry.layer_out` | `dmsh_entry.py:104` | vertex | done through typed output | done |
| 39 | side entry points `dmsh_alpha.entry`, `dmsh_logic.entry`, `dmsh_side.entry` / `calling` / `shared_body` / `unit` / `vs_unit` | `dmsh_alpha.py:55`, `dmsh_logic.py:80`, `dmsh_side.py` | pixel, vertex | done in the generator | done, one mechanism open |
| 40 | `dmsh_vin.variant` (shadow inputs) | `dmsh_vin.py:13` | vertex | done | done |
| 41 | `dmsh_pull.variant` (pulled vertex inputs) | `dmsh_pull.py:126` | vertex | done | done |
| 42 | `dmsh_fetch.fold` (readable-tile `main0_f`) | `dmsh_fetch.py:188` | pixel, vertex | the two forms the host proves | done |
| 43 | `dmsh_side.cut` (cut entry points out of one metallib) | `dmsh_side.py:244` | vertex, pixel | still used | keep |
| 44 | `dmsh_geometry.capture`, `reader`, `topology_pointer`, `capture_input` (`lean` open) | `dmsh_geometry.py:80,39,177,199,228` | geometry | the typed generator emits the kernels and the reader | done except `lean`, which the host treats as a fast path |
| 45 | `dmsh_mesh.compose` (passthrough geometry as a mesh shader) | `dmsh_mesh.py:82` | vertex + geometry pairs | not built (`dmsh_build.py:1588`) | `port`, behind 44's `lean` |
| 46 | `dmsh_rt_compile` / `dmsh_rt_build` (the universal RT library) | `dmsh_rt_compile.py`, `dmsh_rt_build.py` | ray tracing | refused (`dmsh_build.py:1196`) | `moot` |

### 1. `dmsh_atomic.check_msl` — image atomics must be native, and 64-bit ones one call

- **Where:** `dm/gfx/tools/dmsh_atomic.py:78` (guard) and `dmsh_atomic.py:46` (`wide_atomics`);
  called first for every shader at `dmsh_build.py:941`, and in the geometry kernels and reader
  at `dmsh_build.py:858,890`.
- **Trigger:** MSL text. The guard fails the shader when SPIRV-Cross wrote its pre-3.1
  emulation (`spvImage2DAtomicCoord`, a `device atomic_uint* <image>_atomic` beside the
  texture). `wide_atomics` matches two adjacent `atomic_fetch_max/min` on a `<name>_rg32ui`
  `texture2d<uint>` of the same texel and merges them.
- **Why:** the emulation indexed a scratch buffer by the bound texture's width, so atomics on a
  block-linear image (a deswizzled Metal copy whose pool memory has another layout) went
  nowhere, and a 3D image did not compile at all. The pair is the translator's own lowering of
  Ampere `SURED.D.2D.MAX.U64` (PRAGMATA's visibility buffer, 336 compute shaders) because
  SPIRV-Cross refuses 64-bit atomics; the merge is one `atomic_max` on a `texture2d<ulong>`.
- **Direct:** the guard is meaningless (no SPIRV-Cross), and no atomic of Direct's takes a
  scratch buffer: the generator emits native texture atomics itself (`ImageAtomic`,
  `_imageAtomics`, `_wideAtomicImages`) and reflects each image's operation list into
  `res["metal"]["arguments"]`; `test_dmsh_metal_codegen.py`
  `test_wide_image_min_max_use_one_bounded_native_reduction` and
  `dm/gfx/tests/test_image_atomic_bounds.py` cover the bounded and wide forms. Measured with the
  translator on the same handle, a bound 2D `SURED.MAX` and one whose handle sits in a register
  (the image-pool form) both come out as `image.atomic_fetch_*` on the texture, so the
  emulation the guard watches for cannot come back.
  The wide form's fail-closed half needed a different place, because identity is not visible to
  the generator: the translator names an image binding by the *instruction's* format, so
  `SURED.MAX.U64` and a 32-bit `SURED` / `SUST` on one image slot become two bindings of that
  image, `texture2d<ulong, access::read_write>` and `texture2d<uint, ...>`, and the host would
  bind two views of different texel sizes for one image, the reduction landing where nothing
  reads it. `dmsh_reflect.reflect` now refuses that, keyed on the binding's handle source
  (`reg` / `off`), for the two image kinds whose binding carries it and only where one of the
  views is the `ulong` atomic - a same-slot texture view or a buffer texture stays as it was.
  The generator keeps its own rule for one binding: an ordinary access through a binding already
  taken by a wide atomic throws (`ImageAtomic` and `Image`).
- **Verdict:** done. Fixtures: `test_dmsh_reflect.py` `WideAtomicImageViews` (refused, and the
  three shapes that must stay: the atomic alone, two 32-bit views, two slots) and
  `test_dmsh_metal_codegen.py` `test_a_64_bit_image_atomic_another_instruction_reaches_is_refused`
  (the Ampere pair through the translator, refused by the reflection in both orders).

### 2. `precise` — min / max / clamp with Maxwell's NaN results

- **Where:** `dmsh_rewrite.py:14`; every shader (`dmsh_build.py:946`) and both geometry
  sources (`dmsh_build.py:858,890`).
- **Trigger:** `\bfast::(min|max|clamp)\(` — SPIRV-Cross's spelling of the translator's
  `FMin` / `FMax` / `FClamp`.
- **Why:** the result of a fast min/max with a NaN operand is the GPU's choice; Maxwell's
  `FMNMX` returns the other operand and its saturation gives 0. `precise::` (IEEE `fmin` /
  `fmax`) is right on every Apple GPU. Super Mario Galaxy 2's GX lighting takes `max(0, NaN)`
  from light directions left at zero, and Mario's fill-lit half came out white on an A20 Pro
  while an M4 Pro agreed by luck (`vk_shaders.py PRECISE`, GitHub issue 72).
- **Direct:** the generator never writes a fast form for FP32: `precise::min`, `precise::max`,
  `precise::clamp` at `MetalGenerator.cs:1994-1996`, and also `precise::divide`
  (`MetalGenerator.cs:1966`) and `precise::divide` inside `dm_mod`
  (`MetalGenerator.cs:1948,1048`), which the legacy route leaves fast.
- **Verdict:** done, and wider. Measured: `fmin`, `fmax`, `fmin_nan`, `fmax_nan` agree between
  the backends and with the recorded Orin results ([Evidence](#evidence)).

### 3. `bit0_mask` — a tested bit 0 as `-(x & 1)`, without the compare

- **Where:** `dmsh_rewrite.py:52`; every shader (`dmsh_build.py:947`), geometry included.
- **Trigger:** MSL text of SPIRV-Cross's temporaries: `int a = <expr> & 1;` plus
  `bool b = a != 0;`, both written once and used nowhere else, and a use `= b ? (-1) : 0;`.
- **Why:** the translator emits a predicate twice (the compare, and its integer form). Where
  the shader also branches on it, the AIR has two users of the compare (a sign extension and a
  branch) and Apple's GPU compiler for the M3 and later (`applegpu_g15` and up) can pick a
  bit-test jump it has no encoding for: `LLVM ERROR: Failed to encode.` in
  `llvm::MCObjectStreamer::emitInstruction`, which kills the compiler service while a pipeline
  is built. Found on PRAGMATA's pixel shader `c4ac3ca598cea32e`.
- **Direct:** `MetalGenerator.TestedBitMask` (same chain `4093151f4415`): the mask of a
  predicate that one of the function's conditions still reads is emitted from the bit it tests
  (`-(x & 1)`, `(x & 1) - 1` for the choice the other way round, and a negated condition's
  swapped values), in the `ConditionalSelect` case and where a `Bool` is cast to an integer.
  Predicate locals are followed to their one definition, so the rule works with and without
  expression propagation. A predicate with no branch keeps its choice: nothing to give it back.
- **Verdict:** done. Fixture: `test_dmsh_metal_codegen.py`
  `test_the_mask_of_a_tested_bit_0_is_taken_from_the_bit_under_its_branch` (the idiom from
  Ampere encodings, both halves, the values taken through the Mac GPU); the legacy route keeps
  `test_dmsh_bit0_mask.py` and its `applegpu-nt` check.

### 4. `select_guards` — a bounded read is a load and a `select`, not a branch

- **Where:** `dmsh_rewrite.py:221`; every shader (`dmsh_build.py:948`), geometry included.
- **Trigger:** SPIRV-Cross's `cond ? read : 0` for the translator's bounded uniform and storage
  reads (`TranslationFlags.MetalUniformBounds` / `MetalStorageBounds`), rewritten to
  `select(0, read, cond)`; it raises `ValueError` when a bounded read is left in another form,
  so the contract cannot rot.
- **Why:** SPIR-V's `OpSelect` on a scalar reads the word either way and only chooses the value;
  spirv-cross forwards the load into the conditional expression, so Metal's compiler makes a
  branch, a load inside it and a phi for every bounded read. On an M1 Pro that shape was
  miscompiled: OCTOPATH TRAVELER's tree material (`040208cd98c2ac2f`) wrote a wrong volumetric
  lightmap word and the dither faded into blue, green and white blocks (PR #2127).
- **Direct:** the generator bounds reads in IR: `dm_uniform_read` / the row read
  (`MetalGenerator.cs:1618`), `TryBoundedRead4` for four adjacent words with one bounds test
  (`MetalGenerator.cs:1680`), the `dm_storage_read` / `dm_storage_*` helpers with
  `before` / `total` (`MetalGenerator.cs:357`), and `_boundedAtomics`. There is no branch and
  no phi to fix.
- **Verdict:** done, with the contract narrowed to effects (chain `a45831fa28c2`):
  `MetalGenerator` refuses (`Unsupported("a select of a store, an atomic, a barrier or a
  call")`) a `ConditionalSelect` whose two values hold a store, an atomic, a barrier, a discard
  or a call, and (`Unsupported("a select with a vector condition")`) one whose condition is a
  vector, which MSL has no form for. A **read** is not one of those and must not be refused: the
  game's own code puts reads inside the choice, because `SEL` takes a constant-bank operand of
  its own (`Decoders/InstTable.cs` `SelC`: `SEL Rd, Ra, c[slot][off], P`) and a pixel shader
  chooses between two texture reads with a predicate. The first form of this contract (chain
  `4093151f4415`) refused reads as well, on the claim that expression propagation
  (`AstOptimizer.CanPropagateExpression`) keeps them out of a choice and so the message never
  fires; propagation was never what put them there - it refuses to move a read either - and the
  message fired for 772 of the 1,437 shaders of a sample of (measured on chain `5e61faf4fcf0`) [Tears of the
  Kingdom](../dm/games/0100F2C0115B6000/README.md), stopping that game's whole Direct library
  ([Evidence](#evidence)). Fixture: `test_dmsh_metal_codegen.py`
  `MaxwellSelectOfARead.test_a_choice_of_a_uniform_read_keeps_the_read_inside_the_choice` (that
  SEL from Maxwell encodings, the read still inside the choice, the emitted MSL compiled); the
  vector-condition half has fired on no game.

### 5. `mul_extended` — an extended product without `optnone`

- **Where:** `dmsh_rewrite.py:154`; every shader (`dmsh_build.py:950`).
- **Trigger:** SPIRV-Cross's `[[clang::optnone]] T spvMulExtended(V l, V r)` template (its
  `SPVFuncImplMulExtended`), replaced by a scalar `always_inline` helper on a 64-bit product.
- **Why:** `optnone` exists because Metal's compiler may fail on an inlined `mulhi`, but it also
  keeps every product a call that is never folded. Switch 2 shaders divide by constants through
  the high word of a product: Ocarina of Time has 348,587 such calls, all scalar `uint` by a
  literal.
- **Direct:** `Instruction.MultiplyHighS32 / MultiplyHighU32` map to a plain `mulhi(...)`
  (`MetalGenerator.cs:1961`) with no wrapper at all.
- **Verdict:** done. Measured: `imul_hi_u32` and `imul_wide_u32` agree between the backends and
  with the Orin recording ([Evidence](#evidence)).

### 6. `float_add_msl` — a float atomic add as one native atomic

- **Where:** `dmsh_rewrite.py:131` (two patterns: the plain loop and the bounded one, plus
  `FLOAT_ADD_HELPER` at `dmsh_rewrite.py:128`); every shader (`dmsh_build.py:951`).
- **Trigger:** the exact compare-and-swap loop spirv-cross writes for the translator's
  `EmitAtomicAddF32` (`Instructions/InstEmitMemory.cs:238`), on the same word for the load and
  the swap, with the sum read nowhere else; anything else stays the loop.
- **Why:** two things. Speed: `agl`'s scene analysis adds every thread's value into the same few
  words, so the loops retried for each other — Ocarina of Time's `6e28359aa3558f61` took
  0.25 ms a frame and `1bba09ec4bc8ff67` 0.40 ms on a MacBook Air M4, under 0.13 ms each as one
  `atomic_fetch_add` (PR #1930). And a compiler defect: an inline `atomic_fetch_add_explicit` on
  a dispatch-uniform `device atomic_float*` hoists `@llvm.agx3.disable.smashing.float` into
  `agc.main.constant_program`, where GlobalISel aborts `MTLCompilerService` with "cannot select"
  on M5 / M5 Pro and the iPhone 17 parts (AIR-NT 32023.922, GitHub issue #2825) — hence the
  `noinline` leaf helper.
- **Direct:** done in the generator since 2026-11-30. `FindFloatAtomicAdds` / `FloatAddLoop`
  (`MetalGenerator.cs`) match the loop where the generator sees it, in the structured IR rather
  than in text: a `do {} while` whose statements are a `Load`, an `AtomicCompareAndSwap` whose
  expected word is what the `Load` read and whose replacement is an `Add | FP32` of it, and the
  `CompareNotEqual` of the swap's result against the word (the sum and the compare are usually
  copy-propagated into their users, so the three steps are matched by what they do, not by where
  they stand). The same address operands are required on both sides. `FloatAtomicAdd` emits the
  one call - `(guard ? dm_atomic_add_f32((device atomic_float*)&words[off], value) : 0u)`, the
  guard being the `StorageBounds` one `StorageAtomic` uses, and the helper (also `noinline`, for
  the same AGX3 reason) is emitted only for a shader that folded. What comes with it: the loop is
  no longer a loop site, so its `dm_lg` containment counter, the `DmLoopState` argument and its
  reflection entry go too, and the retry flag the loop leaves behind is written `false`, as the
  rewrite does. Fixture: `test_dmsh_metal_codegen.py`
  `test_a_float_add_to_storage_is_one_native_atomic` (shape, the helper, no compare-and-swap,
  compiled) and `test_a_float_add_to_storage_sums_on_gpu` (1,024 threads on this Mac's GPU, the
  same word through Direct's atomic and the translator's loop through spirv-cross).
- **Same family, same fold:** a signed `ATOMG`/`ATOMS` min or max (`AtomicMinS32` / `AtomicMaxS32`)
  was not an inline storage operation outside SPIR-V, so `GlobalToStorage` wrote it as a
  compare-and-swap reduction loop; `StorageAtomic` now answers the pair with Metal's
  `atomic_fetch_min` / `atomic_fetch_max` on a `device atomic_int` (`dm_storage_min_s32` /
  `dm_storage_max_s32` behind the same bounds guard), and the gate lets them through for the Metal
  target. Tears of the Kingdom's `c7830fac6bbcb5b7` is that loop, 1 of its 28,669 shaders.
- **Verdict:** done for `GlobalMemory` and `StorageBuffer`; nothing open on the rest. What stays
  a loop is what Metal has no atomic for. The `F16x2` form of `InstEmitMemory.cs:256` (Donkey Kong
  Bananza's muck normal pass) adds each half of a whole word: MSL's atomic types are `atomic_int`,
  `atomic_uint`, `atomic_ulong`, `atomic_float` and `atomic_bool`, there is no `atomic_half` in
  toolchain 32023.922 at MSL 3.1 or 4.0, and `atomic_fetch_add_explicit` takes a `_atomic<float>`
  only in `device` - a threadgroup float gets no overload at all. A pair of half atomics would not
  be the same operation either: Horizon's is one reduction of the word. So the `F16x2` add and a
  threadgroup float keep the loop, which on both routes is Metal's own
  `atomic_compare_exchange_weak_explicit`: `test_a_half_pair_add_keeps_its_swap_loop` pins the
  shape and `test_a_half_pair_add_sums_on_gpu_like_legacy` the sums, 1,024 threads on one word
  through Direct and through spirv-cross. The memory-pool form (`RED.F32` without `.E`, whose
  address comes from a helper) keeps the loop as well: the swap is behind a `Call` there.

### 7. `gather_offsets` — four gathers instead of a loop over the offsets

- **Where:** `dmsh_rewrite.py:805` with `gather_quad` (`dmsh_rewrite.py:767`); every shader
  (`dmsh_build.py:953`).
- **Trigger:** SPIRV-Cross's wrapper for `textureGatherOffsets`, a loop over the four offsets;
  the pass maps an offset set to one 2x2 footprint per corner plus a swizzle (`dm_gather4`).
- **Why:** the wrapper's loop costs a runtime loop and hides the four independent gathers; the
  offsets also wrap wide on Metal, which the reference entry
  [Runtime per-texel gathers wrap wide offsets on Metal](reference/shaders.md) records.
- **Direct:** the generator emits each gather itself, including `TextureFlags.Offsets`' four
  footprints. Array textures already work: `SamplerType.Mask` gives the 2D shape, and the array
  flag supplies the layer. Dynamic components select among four calls whose Metal component is
  literal. A 3D gather remains refused: neither Metal nor the legacy wrapper supplies that API.
- **Verdict:** done for legacy's supported shapes. Runtime-offset decoded fixtures are in
  `test_dmsh_ampere_mem.py` `GatherOffsets`; Direct compilation is covered by the codegen suite.

### 8. `hmma_msl` — Ampere HMMA through `simdgroup_matrix`

- **Where:** `dmsh_rewrite.py:545` with `hmma_bslots` (`dmsh_rewrite.py:504`); compute and mesh
  (`dmsh_build.py:955`).
- **Trigger:** the translator's `HMMA_BODY` helper (`Translation/HelperFunctionManager.cs`) as
  spirv-cross writes it: it rewrites the scalar 4x4 sequences into
  `simdgroup_load` / `simdgroup_multiply_accumulate`, and `hmma_bslots` decides which calls keep
  their B matrix in a scratch slot and which take it back, following copies between variables.
- **Why:** the scalar form is dozens of FMAs per HMMA. Ocarina of Time's M1 upscaler replay
  records what the rewrite is worth; the rounding of the half accumulator (round to half after
  each eight products, not after all sixteen) is what makes the result match
  ([reference](reference/shaders.md)).
- **Direct:** the generator lowers the matrix chain itself: `NativeHmma` / `EmitHmmaBody`
  (`MetalGenerator.cs:117,161`) with `simdgroup_half8x8` matrices staged in threadgroup scratch,
  the accumulator / A-reuse / zero-C flags, and the half rounding after each block in
  `HelperFunctionManager.GenerateHmma16816F16`. `test_dmsh_metal_codegen.py` runs the decoded
  two-HMMA chain and the rounding case on the GPU.
- **Verdict:** done. Measured: `hmma_16816_f16` agrees between the backends on all 4,096 lanes.
  Open in both: `hmma_16816_f32` still differs from the Orin accumulator by about 1 ULP.

### 9. `shared_store_msl` — narrow shared stores as byte stores

- **Where:** `dmsh_rewrite.py:669`, with `SHARED_ALIAS`; every shader (`dmsh_build.py:957`).
- **Trigger:** the translator's `dmsh_shared_store8_* / _16_*` helpers, a compare-and-swap loop
  because SPIR-V has no narrower store into a `uint` array; replaced by one store through a
  `uchar` / `may_alias ushort` pointer.
- **Why:** the console's store is not atomic, and two lanes writing neighbouring bytes simply
  leave one value. In the loop, 32 lanes of a mesh shader writing neighbouring bytes contended
  four to a word and retried: Ocarina of Time's foliage mesh shaders took 8.3-8.6 ms of GPU a
  frame on an M3 Pro.
- **Direct:** the generator emits the narrow store directly from the IR:
  `Instruction.Store` with `StorageKind.SharedMemory8 / SharedMemory16`
  (`MetalGenerator.cs:1812-1821`), and `SharedSpace` (`MetalGenerator.cs:2405`) keeps the store
  correct when the array spilled to device.
- **Verdict:** done. Keep `test_dmsh_shared_store.py`'s neighbouring-byte case as a Direct GPU
  case (`test_dmsh_metal_codegen.py` `test_stage_subword_stores_preserve_neighbouring_bytes`
  already covers the stage-memory form).

### 10. `dmsh_reflect.pool_arrays` — untraced texture handles as host-maintained pools

- **Where:** `dmsh_reflect.py:423`; every shader (`dmsh_build.py:959`), and the geometry
  kernels / reader (`dmsh_build.py:860,892`).
- **Trigger:** MSL text: `array<element, N> <stage>_<t|s>_cb0_40000000 [[id(…)]]` members of
  `struct spvDescriptorSetBuffer0` with `N >= 2^12` (the translator's
  `QueryTextureArrayLengthFromPool`), plus the reads of those arrays.
- **Why:** the array is sized to the whole handle ID range (2^20 textures, 2^12 samplers), which
  Metal's argument encoder walks element by element (57 ms and 66 MB per encoder, 9.7 GB in Mario
  Party Superstars' prewarm). The pass turns each into a pointer to a `spvPool_<name>` struct the
  replay keeps (`uint n; ulong seen; array<element,1> e;`), reads it as `(&e[0])[min(index, n)]`
  and sets the ID's bit at `seen` with `dm_pool_mark`, because which handles a shader reads is
  known only here: the host then makes those textures instead of all of them. Handles the game
  keeps in its own uniform buffer take the same form through the host's handle table
  (`htab_gpu`), unmarked (Fire Emblem Fortune's Weave's lighting pass took 197 ms a frame marked,
  PR #1738). Argument ids are renumbered in member order to match the host's layout.
- **Direct:** the generator emits the pool types itself: `DmHandleTable_<name>` with the same
  one-element array and `seen` (`MetalGenerator.cs:487`), the marking helper `dm_pool_mark` under
  the `dm_pool_mark_off` function constant (`MetalGenerator.cs:471-477`, applied only to
  `kind == "texture"` at `MetalGenerator.cs:2607`), and each argument's `pool_kind` /
  `table_element` in the typed reflection, which `dmsh_reflect.reflect` maps to the replay ABI
  without parsing text. `dmsh_reflect.direct_tile_fetch` (`dmsh_reflect.py:507`) takes the same
  metadata for the tile reads.
- **Verdict:** done. What Direct must keep is the fail-closed half: `pool_arrays` raises
  `ValueError` for a use it does not cover (a callable pool array, a table of images), and Direct
  must refuse rather than bind an unmarked pool - `test_dmsh_metal_codegen.py`
  `test_uniform_handle_table_maps_to_replay_without_msl` and
  `test_fragment_pool_marks_preserve_early_depth_only_without_guest_side_effects` are the
  fixtures.

### 11. `dmsh_wide.wide_loads` — words the translator split, read whole again

- **Where:** `dmsh_wide.py:57`; every shader (`dmsh_build.py:961`).
- **Trigger:** MSL lines: an `int x = v + k;` then `uint i = uint(int(uint(x) >> uint(2)));` then
  a read of `(<buf>)._m0[int(i)]`, consecutive offsets from one base, in a straight-line block
  that writes nothing; the words become one `packed_uint2/3/4` read. Bounded runs
  (`MetalStorageBounds`) are read whole when the whole run is inside the binding, and word by
  word otherwise.
- **Why:** Ampere reads 64 or 128 bits at a time (`LDG.E.64 / .128`); the translator splits each
  into 32-bit `LoadGlobal`s and spirv-cross gives every word its own shifted index, which Metal's
  front end cannot see through. Splatoon Raiders' material shader (`Hoian_UBER`) reads 80 bytes a
  light in a loop: the opening dialogue scene's lit pass took 70 ms on an M1, 16 ms with the
  words read whole.
- **Direct:** the shapes come from the IR, so no re-fusion is needed: a wide raw read is
  `dm_raw_load<width>` with a `uint<width>` aligned to 4 (`MetalGenerator.cs:372-385`,
  `_rawVectorWidths`), and `TryBoundedRead4` (`MetalGenerator.cs:1680`) reads four adjacent
  bounded storage words with one bounds test - `test_dmsh_metal_codegen.py`
  `test_raw_vector_load_preserves_word_alignment` and
  `test_bounded_four_word_load_shares_bounds_without_a_branch` (the latter compares the Direct
  and legacy GPU result), and `test_dmsh_metal_codegen.py`
  `test_private_wide_load_preserves_guest_width_and_lane_order` for thread-private width. Since
  2026-12-02 the address also carries what GlobalToStorage's coalesced helpers give it - a byte
  offset, and for a sub-word group the word mask that brings two reads onto one word
  (`RawOffsetAddress`) - which Direct had refused outright, costing Ocarina of Time its whole
  library ([the reference entry](reference/shaders.md#a-coalesced-raw-read-reached-the-direct-route-as-an-unknown-access));
  `test_coalesced_raw_reads_fold_their_offset_and_mask_like_the_legacy_route` compares both routes'
  arithmetic for the B128, B64 and masked B16 groups.
- **Verdict:** done.

### 12. `dmsh_wide.constant_reads` — read-only storage buffers as `const device`

- **Where:** `dmsh_wide.py:132`; every shader (`dmsh_build.py:966`), driven by the profile key
  `storage_constant_mode` through `dmsh_chain.storage_constant_mode()`, and by which NVN storage
  slots have no write flag (computed from `res["sbufs"]` at `dmsh_build.py:963`).
- **Trigger:** a `device <type>* <buf> [[id(n)]]` declaration plus every read of it: when the
  slot is read-only, has no escaping pointer or reference, and no helper takes an element by
  device reference, the declaration and the read casts become `constant`.
- **Why:** it tells the compiler the bytes cannot change under it, which lets it keep loads in
  registers. The escapes are checked because a borrowed reference would be a correctness bug.
- **Direct:** the generator answers it. `_storageWrites` records the binding of every `Store` and
  every atomic with `StorageKind.StorageBuffer`, the two ways the member can be written, and the
  member is declared `const device uint*` when its binding is not in that set. The escaping
  reference the Python pass refuses has no Direct shape: what `Storage()` returns is used only as
  `X[i]`, as `&X[i]` inside an atomic, and as a `dm_storage_read` / `dm_storage_read4` argument.
- **Verdict:** done. Counts on a Direct library, and what is still unmeasured:
  [A storage slot a Direct Metal shader never writes is declared const](reference/shaders.md#a-storage-slot-a-direct-metal-shader-never-writes-is-declared-const).

### 13. `tg_fence` — the shared-memory fence at simdgroup scope

- **Where:** `dmsh_rewrite.py:80`; every shader (`dmsh_build.py:967`).
- **Trigger:** the body of the translator's helper `dmsh_tg_fence`
  (`HelperFunctionManager.GenerateSharedFence`, `HelperFunctionManager.cs:295`), which for the
  SPIR-V target is an execution-order fence; here the body becomes
  `atomic_thread_fence(mem_threadgroup, seq_cst, thread_scope_simdgroup)`.
- **Why:** Ampere code relies on a warp's lanes running in lockstep and leaves the barrier out of
  small scans (Unreal's GPU radix sort downsweep `d032ce5090303e01` at 0x2eb0). Metal's compiler
  then moves a lane's load above its store and reads the other lane's old value: Orbitals /
  Niagara's sorted index list was wrong every frame (PR #1775). A fence is not an execution
  barrier, so it stays safe in divergent code. The fence *placement* is already an IR transform
  (`Translation/Transforms/SharedMemoryFence.cs`, shared by both targets); only the body is a
  rewrite, and the earlier text rule that fenced after every store (25,108 fences in 699 Ocarina
  of Time shaders) crashed Apple's compiler on a foliage mesh pipeline (issue #2481).
- **Direct:** done in the translator: `GenerateSharedFence` emits
  `Instruction.SubgroupMemoryBarrier` for `TargetLanguage.Metal`
  (`HelperFunctionManager.cs:299`), and the generator writes it as the simdgroup fence, with the
  device flags added when the arrays spilled (`MetalGenerator.cs:1762-1765`).
- **Verdict:** done. `test_dmsh_tg_fence.py` remains the placement fixture for the shared pass;
  add the spilled-array case as a Direct GPU case.

### 14. `border_emu` — border colours Metal has no sampler state for

- **Where:** `dmsh_rewrite.py:862`, with `BORDER_HELPERS`; every shader
  (`dmsh_build.py:968`).
- **Trigger:** a sample through the argument buffer's sampler members:
  `T.sample(S, args)` → `dm_bs(T.sample(S, args), block, bit, T, S_w, args)`, the border block
  being the `dm_border` member of the argument buffer (`dmsh_abi.h:197`).
- **Why:** Horizon gives each texture a border colour and clamp-to-border / clamp-to-edge modes
  that one Metal sampler state cannot hold per texture, so the emulation tests the coordinates
  against the texture's size and substitutes the border word.
- **Direct:** the generator emits the same shape from typed information: `_borderSamplers`
  (`MetalGenerator.cs:35`), `dm_sample_border` and `dm_border_off`, and the per-sampler border
  bit in the typed arguments (`border_bit`), so the host fills one block.
  `test_dmsh_metal_codegen.py` `test_sampler_border_uses_the_bit_emitted_by_codegen` and
  `test_bound_float_sample_emits_a_reflected_border_twin` cover it; `dm/gfx/tests/t_border`
  covers the host side.
- **Verdict:** done. Check only that integer textures stay unemulated as the legacy pass does
  (an integer texture is not filtered).

### 15. `uniform_tests` — a uniform word tested against constants, one volatile read per test

- **Where:** `dmsh_rewrite.py:254`, with `UWORD`; every shader (`dmsh_build.py:970`).
- **Trigger:** `as_type<int>((*spvDescriptorSet0.<stage>_cN)._m0[k].c) != <literal>`, for game
  slots `c3` and up only, when the same word is tested against a constant more than once; each
  such read becomes `dm_uword`, a `const volatile` load of the word.
- **Why:** the translator's structurizer leaves one test of the word per case, nested through
  fall-through flags. Apple's front end folds a chain of such blocks into a `switch` at `-O1`
  too, whose cases jump into the nested blocks past their joins, and the GPU compiler then takes
  a pixel shader with dozens of such switches for hours and tens of gigabytes: Nintendo Switch
  Sports Resort's material pixel shader `692008b305ce264f` (42 switches) ran past 10 minutes and
  13 GB where it had taken 7 s, and the Mac app's pipeline archive spent 15 hours on four
  pipelines. The driver's banks `c0`-`c2` are left alone because later passes and the host read
  them.
- **Direct:** `FindUniformTests` in `MetalRewriteFacts.cs` groups equality/inequality tests by
  fixed (binding, row, component), follows single-assignment locals, and excludes banks c0-c2.
  Each comparison of a repeatedly tested word emits a `const volatile constant uint*` read,
  even when the AST shares one SSA load. `UniformWord` still records the binding's extent and
  driver reads; indexed loads retain their existing bounds checks.
- **Verdict:** implemented. `test_repeated_uniform_comparisons_read_volatile_only_for_game_banks`
  checks repeated, single and driver-bank cases and compiles the result. Timing the original
  Sports Resort shader remains open because that game's files are unavailable here.

### 16. `per_vertex` - an attribute each vertex of the triangle holds

- **Where:** `dmsh_rewrite.py:20`; pixel shaders only (`dmsh_build.py:944`).
- **Trigger:** the translator's per-vertex declarations `float4 dm_pv<L>_<v> [[user(locn(64+3L+v))]]`
  in `struct main0_in` (its `Declarations.PerVertexLocationBase`), and the reads
  `.dm_pv<L>_<v>`; rewritten to one `vertex_value<float4> dm_pv<L> [[user(locnL)]]` and
  `.dm_pv<L>.get(vertex_index::first|second|third)`.
- **Why:** SPIR-V has no MSL form of `PerVertexKHR` for SPIRV-Cross, so the translator (Ampere
  `LDTRAM`, `InstEmitAmpereMem ALdTram`) declares three flat inputs of its own. The rewrite gives
  the MSL 4.0 form, whose weights are the same three vertices the
  `[[barycentric_coord]]` refers to, as on NVIDIA. Resident Evil 4's shaders weigh the three
  values with the barycentric coordinates themselves.
- **Direct:** done: `_perVertexInputs` and `vertex_value` in the generator
  (`MetalGenerator.cs:33,2069-2210`), rejecting the mixed ordinary / per-vertex read of one
  location as the Python pass does, with the original user location in the typed inputs for
  stage pairing.
- **Verdict:** done. GPU parity is open in both backends
  (`docs/reference/shaders.md`: an isolated M1 draw did not read back the expected values on the
  legacy control). `test_dmsh_metal_codegen.py`
  `test_fragment_ldtram_reads_all_three_vertices_at_the_linked_location` compiles the same three
  reads both ways; run it on the GPU on the Ocarina route before calling this closed.

### 17. `frag_z_snap` - a pixel shader's depth snapped to its own surface

- **Where:** `dmsh_rewrite.py:904`; pixel shaders (`dmsh_build.py:969`).
- **Trigger:** paired reads of `gl_FragCoord.z` in `main0` against a depth texture read; each
  becomes `dm_zsnap(gl_FragCoord.z, <texture value>, dm_zw)` with
  `dm_zw = fwidth(gl_FragCoord.z)`.
- **Why:** a shader that reads back the surface it is drawing and compares its own depth to it
  loses pixels where the two differ by an ulp, on an `EQUAL` draw.
- **Direct:** `FindDepthSnap` / `_depthSnap` pairs a scalar non-shadow texture result with a
  fragment-depth read only when the sample dominates it in scope and order. The derivative
  width is computed before branches.
- **Verdict:** done. The previously claimed helper/shadow gap was a source-audit error: the
  Python pass requires a local scalar expression containing `.sample(` or `.read(`; a helper
  call or `.sample_compare(` is not a match. Both routes leave those cases alone.
  `test_fragment_depth_snaps_only_against_an_available_texture_read` checks availability.

### 18. `blend_zero` - a zero blend weight makes 0 of a NaN colour

- **Where:** `dmsh_rewrite.py:1008`; pixel shaders (`dmsh_build.py:973`), before the entry points
  that share `main0`'s body.
- **Trigger:** `main0`'s float4 colour outputs: `dm_blend0(out, dm_blend)` before each
  `return out;`, `dm_blend` as the last parameter, and the helpers - all behind the
  `DMSH_BLEND_FC` function constant (`dmsh_abi.h:201`), which the host sets from the pipeline's
  blend words.
- **Why:** NVIDIA's blender turns a colour times a zero weight into 0 whatever the colour is;
  Metal keeps NaN, so a NaN colour spreading through a zero-weighted blend shows up
  (Sonic Frontiers' ROP rounding is the other measurement in the reference).
- **Direct:** done: `EmitBlendFixup` (`MetalGenerator.cs:1027`) with `dm_blend_color` and
  `dm_blend_off`, and `BlendFixup` in the typed reflection, which `finish_direct` records as the
  same `blend_zero` key the host already reads
  (`dm/gfx/nvn/nvn_mtl.m`, `nvn_refl.m`).
- **Verdict:** done, and the store rounding now has its Direct twin:
  `test_dmsh_metal_codegen.py`
  `test_the_direct_blend_guard_truncates_a_16_bit_float_target_toward_zero` runs the emitted
  `dm_blend_color` F16 class on this Mac's GPU over the power-of-two grid and the half-ULP and
  edge cases against the CPU rule of `test_dmsh_blend_zero.py` `test_f16_rule`, and shows the
  result is not nearest-even. `t_blend_zero` and `t_rop_round` keep the host side (the state word,
  the probe that decides whether the class is used at all).

### 19. `dmsh_metalwa` - two workarounds for Apple's Metal GPU compiler

`apply` (`dmsh_metalwa.py:183`) is one entry point with two independent policies, run for every
stage except `vs` and `ds` (`dmsh_build.py:985`) and also for the geometry kernels and reader
(`dmsh_build.py:858`). Vertex functions are skipped there because `spv_single_lane` has already
removed their subgroups.

- **19a. KK3 - `simd_ballot` under divergent control flow.** KosmicKrisp's bug 3
  (FB20113490): the GPU back end returns every active lane of the SIMD group, not the lanes in
  the branch (fixed in macOS 27). The pass rewrites each `spvSubgroupBallot` call as an
  always-inline `dm_mwa_ballot` using `simd_or(uint(value) << lane)`, and carries the lane id by
  value into every function that needs it, because SPIRV-Cross hands it to helpers by reference
  and Apple's back end reads that reference as one value for the whole group (its issue #2825).
  It sits behind the `dm_mwa3_fc` function constant (`DMSH_MWA_FC`) defaulting to off, because
  KK3 depends on the OS the game runs on and enabling it by default on macOS 26.7.3 / M2 Max
  corrupted Ocarina of Time while no shipped game has an established KK3 failure (issue #3405);
  `DM_NVN_METALWA=1` opts in. It fails closed: a ballot outside the functions it parses raises
  `ValueError`.
- **19b. KK9 - a ballot before the only `break` of a loop sees all lanes.** Bug 9, still
  unrepaired by Apple (reproduced on macOS 27.2.1, M4 Pro, `dEQP-VK.reconvergence.maximal.*`).
  Every loop `break` (never a `switch` break) in a function that reaches a subgroup operation,
  directly or through a callee, becomes
  `if ((ulong)simd_active_threads_mask()) break;`. Written unconditionally, no function constant.
  Done in the generator: `FindSubgroupFunctions` takes that closure over the structured IR (a body
  with a `Ballot`, `Shuffle*`, `Vote*` or `SubgroupBarrier`, plus every caller of such a function),
  and `Statement`'s `LoopBreak` emits the guarded form in those functions, not in a vertex stage,
  which answers subgroups one lane at a time and has no simd function to guard.
- **Direct:** both halves are the generator's, on the structured IR rather than on text (the text
  rules would not match Direct MSL anyway: `functions()` walks SPIRV-Cross's one-line signatures
  and column-0 braces). KK9: `FindSubgroupFunctions` takes the closure over the IR and
  `Statement`'s `LoopBreak` emits the guarded form. KK3: `MwaBallot` (`MetalGenerator.cs:1508`)
  sends a ballot's first word to `dm_mwa_ballot(value, ctx.lane)` in every stage but the vertex
  one, with one `always_inline` helper and the `dm_mwa3_fc` constant per shader
  (`MetalGenerator.cs:316-330`), and words 1..3 stay `0u`. The lane needs no plumbing: the entry
  point already takes `uint lane [[thread_index_in_simdgroup]]` into `DmContext`, by value, which
  is exactly what the legacy pass had to fight for against SPIRV-Cross's by-reference lane
  (#2825). Undefined or false, `is_function_constant_defined` folds the branch away and the emitted
  code is `simd_ballot` alone, so an unaffected OS gets the code it had.
- **Verdict:** 19 done. Direct's fixtures are `test_dmsh_metal_codegen.py`'s
  `test_a_direct_ballot_holds_both_forms_behind_the_function_constant` (helper, constant, call and
  lane parameter), `test_a_vertex_ballot_stays_one_lane` (no simd call at all there) and
  `test_both_ballot_forms_answer_the_lanes_that_voted` (the emitted helper run over a SIMD group of
  32 lanes with the constant undefined and with the rewrite forced);
  `test_a_loop_break_after_a_ballot_waits_for_the_lanes_the_branch_left` is KK9's, and
  `test_dmsh_metalwa.py`'s shapes and `test_dmsh_subgroup.py` / `t_subgroup` stay the legacy ones.

### 20. `dmsh_tess.hull` and `dmsh_tess.domain` - tessellation as a kernel and a vertex function

- **Where:** `dmsh_tess.py:257` and `dmsh_tess.py:323`; hull and domain shaders
  (`dmsh_build.py:980`).
- **Trigger:** SPIRV-Cross's tessellation-control kernel and post-tessellation vertex function,
  rewritten to a plain compute kernel and a plain vertex function on the host's expansion grid,
  with `spirv_io` (`dmsh_tess.py:190`) reading the patch / location / builtin decorations from the
  `.spv` to know which inputs are which.
- **Why:** Metal has no tessellation-control stage in the form Horizon uses, and the host replays
  a patch draw as capture kernel -> expansion kernel -> domain vertex function
  (`dm/gfx/nvn/nvn_tess.inc`).
- **Direct:** refused (`Program.cs:356`, "Direct Metal does not support stage 'hs' with this
  geometry or ray-tracing configuration"; `test_dmsh_metal_codegen.py`
  `test_unsupported_stage_has_no_fallback` checks that no legacy output is substituted. Geometry,
  refused by that same check until 2026-12-02, is entry 44).
- **Verdict:** `moot` while tessellation stays on the legacy route. When it is ported, do it on
  typed stage inputs, not by rewriting kernel text: the patch / location / builtin map must come
  from the IR, and Mario Golf (tessellation feeding geometry) is the coverage named in
  [the requirements](shader_work_requirements.md).

### 21. `dmsh_meshstage.to_stage` / `direct_stage` - the task / mesh wrapper

- **Where:** `dmsh_meshstage.py:228` (legacy) and `dmsh_meshstage.py:207` (Direct), called at
  `dmsh_build.py:991` and `dmsh_build.py:1100`.
- **Trigger:** the translated kernel as `main0`, wrapped into the object function (kind `ts`) or
  the mesh functions `main0` / `main0_z` (kind `ms`), with the stage-memory slice at `dm_mem`,
  the payload handoff, and outputs widened and padded to what the paired pixel shaders' SPH
  input maps read (`pixel_reads`, `dmsh_meshstage.py:168`).
- **Why:** Metal links no pixel input the mesh stage does not write, and an unwritten component
  reads (0,0,0,1) on the hardware. Ocarina of Time's foliage meshes needed the padding.
- **Direct:** the same Python wrapper runs, fed by the translator's typed `mesh_body` (which
  parameters the body actually uses) and by typed `partner_reads(..., typed=True)` instead of
  parsing the pixel shaders' MSL (`dmsh_build.py:1002`, `_stage(..., direct=True)`); the stage
  scratch size comes from `metal_mesh_scratch` (`dmsh_build.py:599`).
- **Verdict:** done as a mechanism. What is open is the pair of features the wrapper carries, not
  the rewriting: per-primitive outputs, taskless dispatch and payload spill must each be checked
  on the Ocarina foliage route, since the legacy wrapper and the Direct one now read different
  inputs and can disagree silently.

### 22. `first_store` - the first invocation's constant store, hoisted to the host

- **Where:** `dmsh_rewrite.py:610`; compute shaders with a 1-deep local size
  (`dmsh_build.py:994`). It removes the reset stores and records metadata: `first_store` in the
  reflection names the buffer register, word and value.
- **Trigger:** a store of a constant that only the invocation at index 0 of a 1D or 2D workgroup
  performs, either plain or guarded by the storage-bounds test.
- **Why:** the reset must finish before other workgroups append to the same counter; the host
  orders it before dispatch. The rest of the kernel still runs for every invocation.
- **Direct:** `FindFirstStores` in `MetalRewriteFacts.cs` interprets the structured preamble's
  integer expressions and singleton conditions. It handles flat and row-shaped local sizes,
  tracks constants held across split guarded blocks, stops hoisting at resource reads, calls
  and barriers, and rejects partial reset lists or more than the host's four stores. The
  flat-dispatch assumption matches the legacy policy. Only canonical NVN storage-register
  descriptors qualify: the host's reset ABI cannot address uniform/push-block pointers. A
  preceding atomic read also closes the proof. Bounds stay the generator's own store
  guards; the host applies the reflected reset before dispatch as on the legacy route.
  `MetalFirstStore` reports buffer identity, word and value; `finish_direct` resolves the buffer
  to its replay storage register and emits the existing `first_store` JSON key.
- **Verdict:** implemented. `test_first_invocation_stores_are_removed_and_reflected_together`
  checks singleton/four-store cases and rejects lane-only, wrong-local-size and five-store
  cases. Recognition on the original Splatoon Raiders and Mario Kart World programs remains
  open until those game files are available.

### 23. `tg_spill` - shared memory past Metal's 32 KB

- **Where:** `dmsh_rewrite.py:723`; compute (`dmsh_build.py:995`).
- **Trigger:** a threadgroup array whose bytes take the kernel past Apple's
  `maxThreadgroupMemoryLength`; the array moves to a device slice (`tg_spill` in the reflection
  names the size, and the host binds the scratch buffer), with the fence scope widened.
- **Direct:** done: `_spillShared` / `SharedSpace` (`MetalGenerator.cs:2405`) and
  `ThreadgroupSpillBytes` in the reflection, which `finish_direct` records as the same `tg_spill`
  key. `test_dmsh_metal_codegen.py`
  `test_compute_threadgroup_spill_keeps_full_grid_slices` reads back slices written by two
  workgroups on the GPU.
- **Verdict:** done. `test_dmsh_tg_spill.py`'s 32 KiB boundary cases stay the reference.

### 24. `compute_loops` - loop containment in compute shaders

- **Where:** `dmsh_rewrite.py:371`; compute (`dmsh_build.py:998`). Rewrites the source and
  records `loop_sites`.
- **Trigger:** loops in the entry function and the helpers it can reach, carrying the submission's
  abort word and the kernel's hit record through callers; skipped when a function-wide bound
  proves fewer than 1,024 successful loop-condition checks.
- **Why:** a runaway Ampere compute shader hangs the GPU; the containment lets the host abort the
  submission and report the site. The legacy pass reads SPIRV-Cross's function text to find the
  loops and the sites.
- **Direct:** done on the IR: `FindLoopSites` / `_loopSites` / `_barrierFunctions` /
  `_loopBudgetFunctions` (`MetalGenerator.cs:1232-1275`), the `dm_loop` / `dm_lg_*` state, and
  `loop_sites` in the reflection with the site number and function name
  (`dm/gfx/nvn/nvn_rec.h` reads the same key). Verified in the Direct MSL of the `RED.F32` probe:
  `while ((v1) && dm_lg_go(dm_lg, *ctx.loop, 1u))`. `test_dmsh_metal_codegen.py`
  `test_compute_helper_loop_emits_host_containment_state` and
  `test_compute_counted_loop_below_abort_poll_needs_no_watchdog` are the Direct cases.
- **Verdict:** done. The two open halves: the site name differs in kind (Direct names
  `dm_func<N>`, the legacy pass names the shader's own function), and native task / mesh bodies
  are unguarded in both - keep that in the note until it is settled.

### 25. `max_threads` - the local size as the kernel's thread limit

- **Where:** `dmsh_rewrite.py:706`; compute (`dmsh_build.py:1000`).
- **Trigger:** a local size above 384 and at most 1,024 gets
  `[[max_total_threads_per_threadgroup(n)]]` before `kernel void main0(`.
- **Why:** on GPUs without Dynamic Caching (M1 / M2 and their iPhone contemporaries) a pipeline's
  `maxTotalThreadsPerThreadgroup` falls with the registers the kernel takes, and the GPU compiler
  chooses registers without knowing the size the host will dispatch: Ocarina of Time's froxel
  light injection `9ed48d1011f1b48b` (8x8x8) took 128 registers, its 128x72x96 volumes stayed
  zero on M2s and the forest haze was gone (issue #2425).
- **Direct:** the generator names the size from the IR, and since chain `9feb19cefc7b` with the
  same floor: `[[max_total_threads_per_threadgroup(threads)]]` only for
  `384 < threads <= 1024` (`AlwaysFitsThreads` / `MaxThreadgroupThreads`, `MetalGenerator.cs`).
  It used to name the size on every compute kernel, which recodes every kernel that already fits:
  measured on this M1 (`applegpu_g13s`, Metal toolchain 32023.922) over all 257 compute kernels of
  [Tears of the Kingdom](../dm/games/0100F2C0115B6000/README.md), whose local sizes are 1, 32, 64
  and 256. Without the attribute their pipelines allow 384 to 1,024 threads a threadgroup, every
  one over its own size (89 kernels at 1,024, 19 in the 384 class), so no dispatch of this game is
  ever refused, and every one of its kernels was changing code for nothing.
- **Verdict:** `done`, with the floor. `test_dmsh_max_threads.py`'s threshold cases (384, 1,024, a
  missing size) are the contract and `test_dmsh_metal_codegen.py`
  `test_the_threadgroup_size_is_named_only_where_a_pipeline_can_refuse_it` the Direct case.
  Rebuilt over those 257 kernels on the new chain, each loses exactly that line and its reflection
  changes only in its chain fields. Whether the attribute would help or hurt a small kernel's time
  is unmeasured: it is off the route either way, as the legacy pass left it.

### 26. `raw_noinline` - one copy of the raw-lookup search

- **Where:** `dmsh_rewrite.py:788`; any shader whose MSL holds `dmsh_raw_find`
  (`dmsh_build.py:1002`), and the composed passthrough-mesh library at `dmsh_build.py:1502`,
  where it reverses the choice for mesh.
- **Trigger:** `static inline __attribute__((always_inline))` on the translator's
  `dmsh_raw_find` -> `static __attribute__((noinline))`; only the search, not the access helper
  around it.
- **Why:** SPIRV-Cross writes every helper `always_inline` (it ignores SPIR-V's `DontInline`), so
  Metal's compiler built a copy of the binary search at every access: Ocarina of Time's foliage
  mesh shader `3439aaa071d868ae` makes 141, and its task / mesh pipeline took 1.9 s to compile
  cold on an M2 Air (25 s for the route's 54 at the first start), with the GPU waiting at the
  first draw. Keeping the whole access helper apart cost 2.5 ms of a 15 ms frame on an M4 Pro, so
  only the search moves out of line.
- **Direct:** nothing decides it. The generator emits helper functions as `dm_func<N>` with no
  inline attribute at all, and adds `__attribute__((noinline))` only to functions that read
  subgroup values in a mesh stage (`MetalGenerator.cs:1192`). The raw lookup's words are passed
  to `dm_raw_load<width>` as `thread uint*` (`MetalGenerator.cs:376`), which keeps the search in
  the caller. So the front end decides whether the search is duplicated; `GlobalToStorage.cs:1091`
  already describes the intent ("noinline outside mesh stages") that nothing enforces for this
  target.
- **Verdict:** measure, then `port` only if the duplication shows up. The measurement is a
  cold-compile timing of Ocarina of Time's foliage task / mesh pair through both backends
  (`test_dmsh_ampere_orin.py`'s harness cannot reach it; use the game's route or a saved shader).
  If Direct's compile time is the same, mark this `done by construction` and say so here.

### 27. `mesh_subgroup_noinline` - subgroup inputs out of line in mesh code

- **Where:** `dmsh_rewrite.py:800`; the mesh case at `dmsh_build.py:1004`.
- **Trigger:** helpers whose parameters mention `gl_Subgroup*`: drop their `always_inline`, and
  change `thread uint& gl_SubgroupInvocationID` parameters to by-value.
- **Why:** two Apple mesh defects at the macOS 26.6 minimum (issue #2825): a SIGBUS in the mesh
  backend when these helpers are inlined, and once out of line the back end reading a passed-by-
  reference subgroup builtin as one value for the whole SIMD group - Ocarina of Time's scan
  helpers then gave every lane the same exclusive prefix sum, its mesh shaders wrote out of their
  groups, and the GPU hung or faulted after loading a save.
- **Direct:** handled differently, on the IR: `_subgroupFunctions` marks such functions
  `__attribute__((noinline))` when `_meshStage` (`MetalGenerator.cs:2047,1969`), and the shuffle
  data word is passed as `thread const T&` rather than a mutable reference
  (`MetalGenerator.cs:1184-1190`). `test_dmsh_metal_codegen.py`
  `test_subgroup_helpers_are_out_of_line_only_for_mesh` and
  `test_mesh_shuffle_passes_only_the_data_word_by_reference` are the Direct cases, and
  `test_dmsh_metal_codegen.py` / `test_dmsh_meshstage.py` cover the mesh shuffle values.
- **Verdict:** done, with a different rule (by-value for the lane id, `thread const&` for the
  shuffled word). Keep the Ocarina save-load reproduction in the game note as the GPU check for
  both.

### 28. `dmsh_entry.vs_init` - vertex outputs start as (0,0,0,1)

- **Where:** `dmsh_entry.py:52`, at `dmsh_build.py:1007`.
- **Trigger:** the `main0_out out;` of the translated vertex function: every output is set to
  (0,0,0,1) before the body runs.
- **Why:** that is what an unwritten component reads on the hardware, and a pixel shader paired
  with a vertex shader that never writes an attribute would otherwise read Metal's uninitialised
  value. (Ryujinx initializes the components the next stage reads when it links stages; the
  offline route must do it itself.)
- **Direct:** the context is built with `stageOut = {}` and every `user(locn…)` member gets
  `.w = 1.0f` before the body (`MetalGenerator.cs:666,871-879`).
- **Verdict:** done.

### 29. `dmsh_entry.int_inputs` - inputs only used as integers, retranslated as `uint`

- **Where:** `dmsh_entry.py:25`; the second pass at `dmsh_build.py:932-940` (re-run the
  translator with `j['attr']` updated, then `spv_single_lane` and SPIRV-Cross again).
- **Trigger:** MSL text: a declared float input whose every use is an `as_type<int/uint>` bit
  cast or a plain copy.
- **Why:** Maxwell does no type conversion when reading vertex attribute registers, so bone
  indices in `R8UI` / `RG8UI` reach the shader as their bit pattern; a float declaration makes the
  compiler convert them.
- **Direct:** one pass, on the IR: `VertexInputTypes.InferIntegerInputs` runs before the
  structured program is built (`TranslatorContext.cs:392-394`) and the generator declares the
  typed inputs from it. No retranslation, and no dependence on the MSL shape.
- **Verdict:** done, and strictly better. Keep the profile's `shader_facts_manual.tsv` integer
  rows as the override path (Link's Awakening's case in `dm/games/README.md`).

### 30. `dmsh_entry.vs_base_instance` - the base instance from Metal, not from the driver word

- **Where:** `dmsh_entry.py:65`, at `dmsh_build.py:1007`.
- **Trigger:** the translated read of `c0 + 0x644` (GLSLC adds it to Maxwell's instance ID where
  the shader wants the absolute instance): replaced by a `[[base_instance]]` parameter.
- **Why:** the host writes that word from the draw command, but an indirect draw's base instance
  is not known then, so the word would be wrong for indirect paths.
- **Direct:** `UniformWord` recognizes the fixed offset and answers `ctx.base_instance`
  (`MetalGenerator.cs:3005-3010`), adding the builtin to the entry (`MetalGenerator.cs:3008`).
  `test_dmsh_metal_codegen.py` `test_vertex_base_instance_replaces_only_the_fixed_driver_word` is
  the Direct case.
- **Verdict:** done. Note the coupling the legacy route has and Direct does not:
  `uniform_tests` deliberately leaves `c0`-`c2` alone because `vs_base_instance` looks for those
  reads in the text; in Direct both decisions come from the IR, so that coupling is gone.

### 31. `dmsh_entry.vs_layer` and `drop_point_size` - a layer output excludes the point size

- **Where:** `dmsh_entry.py:93` and `dmsh_entry.py:78`, at `dmsh_build.py:1007`.
- **Trigger:** a vertex output `render_target_array_index`: the point-size output is removed (a
  Metal vertex function writing the layer needs an input primitive class, and one writing a point
  size does not have one); a body that takes the point size by reference gets a local float.
- **Why:** the translator writes `gl_PointSize = 1.0` in every vertex shader.
- **Direct:** `vertexLayer` is derived from the stage's own output set
  (`MetalGenerator.cs:109-114`), the point-size store becomes a private float
  (`MetalGenerator.cs:2160-2162,992`), and the raster interface excludes it.
  `test_dmsh_metal_codegen.py` `test_vertex_layer_excludes_point_size_from_raster_interface`.
- **Verdict:** done.

### 32. `dmsh_entry.vs_layer_entry` - layer entry points for a slice-writing pair

- **Where:** `dmsh_entry.py:113`, at `dmsh_build.py:1024`; paired with `gs_slice`
  (`dmsh_build.py:746`), which reads the geometry shader's SPIR-V as GLSL.
- **Trigger:** a vertex shader that writes integer bits taken from the instance index into an
  output component: `main0_l` and `main0_lz` take that component as the layer.
- **Why:** Unreal Engine 4.18's `WriteToSliceMainVS` + `FWriteToSliceGS` build one slice of a
  volume texture per instance (DRAGON QUEST XI S's 32x32x32 colour-grading LUT; without it the
  screen came out flat blue). Metal has no geometry stage, so the host drops such a shader and
  draws with these entry points.
- **Direct:** the reader half landed with geometry: a Direct geometry reader that writes the
  layer declares `[[render_target_array_index]]` in its typed outputs and `geometry_finish_direct`
  records `layer_out` from it (`dmsh_build.py:885`, entry 44). What is still absent is the pair's
  other half: there is no `entry_layer` in the typed reflection of an ordinary vertex shader, and
  the classification (`gs_slice`) reads SPIRV-Cross's GLSL, which Direct never produces.
- **Verdict:** `port`: classify the pair from the IR, and emit the layer entries with the rest of
  the entries. `test_dmsh_geometry.py`'s slice cases are the fixture. Until then a slice-writing
  pair on the Direct route takes entry 44's compute kernel, which is slower but draws it.

### 33. `vs_pad` in `dmsh_build.py:734` - outputs the paired pixel shader reads

- **Where:** `dmsh_build.py:734` with `partner_inputs` (`dmsh_build.py:692`); vertex shaders with
  pairs (`dmsh_build.py:1009`).
- **Trigger:** the finished MSL of each paired pixel shader: every `[[user(locnN)]]` it declares
  that this vertex shader does not write gets an output of (0,0,0,1).
- **Why:** Metal will not link a pixel input no stage wrote, and the hardware would have given the
  pixel shader (0,0,0,1).
- **Direct:** `build_job` collects the partners' typed input locations into a sorted set;
  `QueryMetalRequiredVaryings` passes the locations to the generator without truncating them.
  Standalone jobs using the previous 32-bit mask remain accepted.
- **Verdict:** done. `test_paired_vertex_locations_keep_high_locations_and_old_mask_jobs`
  checks locations 0, 31, 32 and 47, reflection, old masks, and Mac/iOS compilation.

### 34. `dmsh_entry.vs_viewport_mask` - `ViewportMaskNV` without a Metal mask output

- **Where:** `dmsh_entry.py:162`, at `dmsh_build.py:1013`; the unculled variant feeds capture,
  feedback and a folded geometry stage.
- **Trigger:** a vertex shader storing to `gl_ViewportMask`: the mask's bit 0 selects the host's
  viewport; the proof that the store is draw-uniform (`_viewport_uniform`, `dmsh_entry.py:140`)
  includes fixed UBO words.
- **Why:** Metal has no viewport-mask output; the final VTG stage's bit 0 is what Horizon means
  (`NV_viewport_array2`, 11.4).
- **Direct:** `IsViewportUniform` already accepts a fixed constant-buffer word with a valid
  row/lane, directly or through one-definition locals; the store must still be unconditional
  and precede every return. Unprovable masks fail translation instead of losing culling.
- **Verdict:** done. `test_vertex_viewport_mask_accepts_only_unconditional_uniform_stores`
  includes a c3 fixed-word mask and rejects varying, predicated and multiple stores; it also
  compiles raster and unculled entries for Mac and iOS. The earlier verdict was stale.

### 35. `dmsh_entry.vs_depth` - the two depth conventions

- **Where:** `dmsh_entry.py:207`, at `dmsh_build.py:1017,1028`; also the mesh wrapper's `main0_z`
  (`dmsh_meshstage.py:228`).
- **Trigger:** the vertex body is copied to `main0`, which maps NVN's near = 0 z to the GL
  convention's `z' = z/2 + w/2` before every `return out`; `main0_z` keeps the translator's z.
- **Why:** Metal's depth range is [0,1] on Apple GPUs but the game's z follows the convention the
  pipeline was built with; the host picks the entry point per pipeline.
- **Direct:** the generator emits both (`EntryZeroDepth` / `main0_z`, `MetalGenerator.cs:933`) and
  the pixel-side counterpart through the job's `metal_output_remap`
  (`dmsh_build.py:1310-1313`).
- **Verdict:** done. What to check per entry variant, not once: the pulled (`main0_z_p`) and
  shadow (`main0_z_v`) entries exist (`MetalGenerator.cs:955,958`), and the typed / alpha / early
  entries were measured against their depth choice - the legacy route had a separate
  "pool early depth" variant, which Direct answers with `main0_early` and `entry_early`.

### 36. `dmsh_entry.vs_writes` and `vs_discard` - a vertex entry with rasterization off

- **Where:** `dmsh_entry.py:10` and `dmsh_entry.py:16`, at `dmsh_build.py:1020-1021`.
- **Trigger:** storage-buffer writes or image stores in a vertex shader → `main0_discard`, a void
  entry that keeps every side effect and early return and writes no outputs.
- **Why:** Metal requires a void vertex entry when rasterization is disabled, and the work is real:
  Xenoblade Chronicles 3's vertex-only skinning, Metroid Prime Remastered's volumetric fog image
  stores (`1cbc19f806a08166`).
- **Direct:** `_writesDevice` (set by every device store and atomic) and `EntryDiscard`
  (`MetalGenerator.cs:939`); `test_dmsh_metal_codegen.py`
  `test_vertex_discard_preserves_storage_writes`.
- **Verdict:** done.

### 37. `dmsh_entry.fs_uint` - the typed-output entry point for every pixel shader

- **Where:** `dmsh_entry.py:219`, at `dmsh_build.py:1029`, with `typed_ops`
  (`dmsh_build.py:1069`).
- **Trigger:** `main0`'s float4 colour outputs: `main0_u` bitcasts them to unsigned or signed
  under function constants, and runs the alpha test (`DMSH_TYPED_ALPHA_FC`) and dual-source
  variants.
- **Why:** Maxwell writes an output register's bits and the target's format, not the shader, says
  what they are; with no PC version the translator declares every colour output float, so a
  pipeline whose attachment takes another class needs the typed entry.
- **Direct:** done in the generator: `EntryTyped` with the dual and logic flags
  (`MetalGenerator.cs:938`) and the typed colour interface
  (`EmitTypedFragmentInterface`, `MetalGenerator.cs:1091`). `finish_direct` records
  `entry_u`, `entry_u_side`, `entry_u_alpha`, `entry_u_dual`, `entry_u_logic`
  (`dmsh_build.py:1183-1185`).
- **Verdict:** done. `test_dmsh_metal_codegen.py`
  `test_fragment_emits_typed_color_entry_with_bitcasts` and `test_dmsh_typed.py` are the pair of
  fixtures; keep the alpha-under-function-constant case from `test_dmsh_alpha.py` on both.

### 38. `dmsh_entry.layer_out` - "this vertex shader writes the layer"

- **Where:** `dmsh_entry.py:104`, reported at `dmsh_build.py:1066`; the host and
  `pso_offline.py` make the pass layered from it.
- **Direct:** derived from the typed outputs
  (`any(f["attribute"] == "render_target_array_index")`, `dmsh_build.py:1178`).
- **Verdict:** done.

### 39. The side entry points - `dmsh_alpha.entry`, `dmsh_logic.entry`, `dmsh_side.entry` / `calling` / `shared_body` / `unit` / `vs_unit`

- **Where:** `dmsh_alpha.py:55` (Horizon's fixed-function alpha test, which Metal has no form of:
  `main0_a` runs the body, then tests colour 0's alpha against the function and reference at
  `DMSH_ALPHA_BUFFER`), `dmsh_logic.py:80` (the raster logic operation on the colour outputs),
  `dmsh_side.py:105,148` (`unit` / `vs_unit`: the base body once as a static function with thin
  entry points around it, because compiling each variant as its own library was 57% of Pokopia's
  366,805 compiles, and `shared_body` at `dmsh_side.py:90`), `dmsh_side.py:101` (`calling`, the
  `[[early_fragment_tests]]` twin).
- **Why:** one pipeline serves every alpha function and every reference, and a reference that
  changes each draw (a dissolve) keeps it; the shared body keeps Metal's per-entry-point module
  cost down (34-36% of three compiles, over 125 shaders of six games).
- **Direct:** the generator emits the variants itself: `main0_a`
  (`MetalGenerator.cs:937`), the typed entry's logic and dual function constants
  (`MetalGenerator.cs:938`), `main0_early` (`MetalGenerator.cs:759,934`), and one source per
  shader holding every entry, which `dmsh_build.py:1136` compiles with `compile_split` and cuts
  into the separate libraries. So the Python text synthesis is not needed.
- **Verdict:** done for the entries; one mechanism is open and worth a decision. The legacy route
  has a fallback: if the combined source fails to compile, it drops the optional entries (layer,
  typed output, pool early depth), recompiles the plain source and records `entries_lost`
  (`dmsh_build.py:1050-1055`). `finish_direct` has none: one entry that Metal refuses loses the
  whole shader (`test_dmsh_metal_codegen.py` `test_unsupported_stage_has_no_fallback` shows this
  is deliberate for stages). Decide whether Direct should also be able to lose an optional entry
  and record it, or keep failing closed.

### 40. `dmsh_vin.variant` - shadow inputs for attributes of another class

- **Where:** `dmsh_vin.py:13`, used by `vs_libraries` at `dmsh_build.py:412` to build the
  `<key>_bv` library.
- **Trigger:** MSL text: every integer input is also declared as a `float4` and as the integer of
  the other signedness at attribute indices 16-30, and the three are ORed into the input the body
  reads.
- **Why:** Maxwell's fetch puts a converted float32 bit pattern in the register for a float-class
  format (half, unorm / snorm, 10:10:10:2, 11:11:10) and widens an 8 / 16-bit integer by the
  format's own sign; Metal reads a format only into an input of its own class, so the host used to
  convert those attributes on the CPU every draw (about a quarter of Age of Calamity's replay
  thread in battle). The host sends each attribute to the index of its format's class
  (`dm/gfx/nvn/nvn_mtl.m vin_ct`).
- **Direct:** the generator emits `main0_v` / `main0_z_v` with the shadow inputs from the IR
  (`MetalGenerator.cs:960-961`, `metal["vertex_shadows"]` in the reflection, consumed at
  `dmsh_build.py:1115-1116,1160`).
- **Verdict:** done. `test_dmsh_metal_codegen.py`
  `test_vertex_pulling_and_shadow_share_the_typed_body` covers the pair; keep
  `test_dmsh_vin.py`'s mixed-format cases as the host-side contract.

### 41. `dmsh_pull.variant` - pulled vertex inputs

- **Where:** `dmsh_pull.py:126`, used at `dmsh_build.py:410` for the `<key>_bp` library
  (`dmsh_pull.metal` is the reader).
- **Trigger:** a vertex shader whose attribute reads can go through a host-side fetch of the
  attribute buffer instead of Metal's per-attribute bindings (`main0_p`, at `dmsh_pull.SLOT`).
- **Why:** a pipeline that changes its attribute layout per draw otherwise rebuilds its Metal
  pipeline; the pulled entry keeps one.
- **Direct:** the generator emits `main0_p` / `main0_z_p` and reflects `vertex_pull`
  (`MetalGenerator.cs:955-956,524`); `dmsh_build.py:1113-1114` keeps only the slot constant from
  `dmsh_pull.py`.
- **Verdict:** done. `test_dmsh_pull.py` and `test_dmsh_vsunit.py` stay the host-side fixtures.

### 42. `dmsh_fetch.fold` - the readable-tile version `main0_f`

- **Where:** `dmsh_fetch.py:188`, used by `ps_libraries` at `dmsh_build.py:455` for `<key>_bf`.
- **Trigger:** a pixel shader that samples the attachment at its own pixel: a variant that reads
  the Metal tile instead of the attachment, with the sample coordinate replaced by the same-pixel
  address.
- **Why:** a draw that samples the attachment of its own pass otherwise forces a pass end and a
  full-size copy (`dm/gfx/nvn/nvn_mtl.m fb_tile_plan`; Breath of the Wild's post chain).
- **Direct:** the generator emits `main0_f` with its own tile reads (`_tileReads`,
  `dm_safe_coord`, `dm_buffer_image_load`, `MetalGenerator.cs`) and
  `dmsh_reflect.direct_tile_fetch` (`dmsh_reflect.py:508`) turns the typed reads into the host's
  fetch plan (`dmsh_build.py:1111,1186`). One coordinate form is recognized: `TileCoordinate`
  (`MetalGenerator.cs:2780`) matches a coordinate that is this pixel's position (`gl_FragCoord.x`
  / `.y`, over the support buffer's render scale) times one word of a game uniform `fp_cN`, which
  is the host's pixel-position sample (`fc_fpos`, `fpos_proof`). `TileProjective` adds the other
  form the host proves (`MetalGenerator.cs`, chain `c9af2799eea0`): `X[axis] / X.w` as a quotient
  or as a product with `1 / X.w`, both axes at the same interpolated output, refused when that
  input is not interpolated with the `w` it divides by (`ImapTypes[locn]`). The vertex side of the
  proof is `ScreenLocations`, on the same IR and in the shape of the far-plane proof: the entry's
  last top-level store of the output's x, y and w is `(P.x + P.w) * 0.5`, `(P.w - P.y) * 0.5` and
  `P.w` of what it stores into clip position, read through locals written once at the top level,
  with no store of position or of that component in a branch or a callee; it is reported as
  `raster.screen`, which `nvn_refl.m` already reads into `scr_locn`. `MetalTileSample` carries
  `locn` where it carried `X` / `Y`, and `direct_tile_fetch` writes the fold's `proj` rows, so the
  host is unchanged. The substitution itself stays form-free
  (`ctx.tile->fx[i] >= 0 ? ctx.tile->colors[…]`). The fold's third form, a sample at a plain
  interpolated output, is not emitted: `fb_tile_plan` proves no such read since the
  interpolated-output tile-addressing proof went with the tile memory mode (2026-11-15).
- **Verdict:** done for the two forms the host proves, and this was the row with a measured loss:
  over 2,210 of [Tears of the Kingdom](../dm/games/0100F2C0115B6000/README.md)'s pixel shaders
  built both ways, the fold found a rewriteable sample in 1,430 (424 at interpolated outputs and
  projectively, 67 projectively only, 11 at this pixel's position, 928 at an interpolated output
  only) and the generator in 11 - the same 11 - with the game's first shrine at about 15 fps from
  about 284 snapshots a frame (#737). Its library of chain `c9af2799eea0` carries a tile read in 3,467
  of its 28,669 shaders where chain `a45831fa28c2` had 66 (`_bf` 66 → 3,256, `raster.screen` on
  2,388 of its 14,766 vertex shaders, locations 0-7), with 25,257 of its MSL sources byte-identical
  to that library's and the 3,412 that differ changed only by their tile read. The remaining
  coverage gap is the plain-interpolated-output samples, 928 of that slice, one of them
  `9a5e3335514e4cbb`, named in #737 and still snapshotted - the host answers those with a snapshot
  either way.

### 43. `dmsh_side.cut` - entry points out of one metallib

- **Where:** `dmsh_side.py:244`, called at `dmsh_build.py:421,461` and, for Direct,
  `dmsh_build.py:1136`.
- **What it does:** binary, not text: it cuts the entry points of one compiled unit into the
  separate `.metallib` products the host loads per variant.
- **Verdict:** keep. Direct uses it unchanged, with `compile_split` (one source, several
  products). The MSL-keyed Metal cache beside it (`dmsh_mtlcache.py`) is likewise unchanged.

### 44. `dmsh_geometry` - geometry shaders as compute kernels

- **Where:** `dmsh_geometry.py:39` (`reader`), `:80` (`capture`), `:177` (`topology_pointer`),
  `:199` (`capture_input`), `:216` (`passthrough`), `:228` (`lean`), driven by `geometry_finish`
  (`dmsh_build.py:905-975`) for all five input topologies, and by `geometry_finish_direct`
  (`dmsh_build.py:844-903`) on the Direct route.
- **Why:** Metal has no geometry stage. The kernel writes 144-word capture records, the host
  replays the primitives, and a passthrough geometry shader instead becomes a lean kernel (one
  mask word per output vertex) or a mesh library (entry 45).
- **Direct:** the same product, built without SPIR-V or MSL text (`geometry_finish_direct`,
  `dmsh_build.py:844`). The job runs five times, once per input topology, and each run also
  translates the raster reader; the builder publishes `<key>_bg0..4`, `<key>_bgv` and `<key>_b`,
  compiling every product in a temporary directory before any of them becomes visible, and it
  refuses a job that wrote a `.spv`, left a geometry binding unresolved, or asked for transform
  feedback without a feedback entry. What the Python passes used to do is the generator's own:
  `flatten_sets` is `BufferBinding` (entry A3), `topology_pointer` is a set-2 `trb_data` sample
  lowered to a typed buffer read (`MetalGenerator.cs:3147`), `capture_input` is
  `QueryGeometryInputFixed` (`Program.cs:196`) reading the fixed 144-word records, `reader` is
  `GenerateVertexPassthroughForCompute`, and the viewport-zero mask, the layer and the viewport
  index come from the typed outputs. The `geometry` layout still comes from the shader header
  (`dmsh_geometry.output_layout`) and the record stride from the translator's output reservations,
  so the host ABI is byte for byte the one `t_geometry.m` already checks.
- **Verdict:** done except `lean`: the Direct route emits no `_bl*` product, so `geo_lean_pick`
  (`nvn_mtl.m` / `nvn_geometry.inc:362`) declines and a passthrough draw takes the full kernel -
  correct, and the thing that gates entry 45's mesh composition. Fixtures:
  `dm/gfx/tests/test_dmsh_geometry_direct.py` translates all five topologies and their readers
  with no `.spv` written, checks the distinct typed auxiliary bindings and their reflection to
  geometry slots 0..4, the viewport-mask and transform-feedback readers, Mac and iOS compilation,
  and that the builder publishes every product or none; `geometry_direct/gpu.m` runs the kernel
  and the reader on the GPU (capture records, restart indices, both depth entries, viewport-mask
  visibility, feedback order); and `DirectComputeSplitPrimitiveId` runs the legacy primitive-id
  fixture through `t_geometry_primitive_id`, 40 GPU cases of production splitting and feedback over
  Direct products. Game validation is open: no game library was rebuilt for this.
  `docs/geometry-metal-research.md` is the Metal-side study already in the repo.

### 45. `dmsh_mesh.compose` - a passthrough geometry pair drawn as a mesh shader

- **Where:** `dmsh_mesh.py:82`, at `dmsh_build.py:1500`, plus `raw_noinline` on the result
  (`dmsh_build.py:1502`).
- **Trigger:** the finished MSL of a vertex shader and the lean kernel of its passthrough geometry
  shader, composed into an object / mesh function pair; guarded by `geo_pairs.tsv`, the pipeline
  records' `G` rows and the profile's `geo_mesh.tsv`.
- **Why:** the cheapest faithful replay of `GpPassthrough` geometry (Donkey Kong Bananza's
  388-byte vertex record is the size case); the host draws the pair as a mesh draw and falls back
  to the compute path without one.
- **Direct:** not built: `_mesh = []` when `metal_direct` (`dmsh_build.py:1588`). Entry 44 landed
  underneath it, so a Direct profile now draws such a pair through the full compute kernel rather
  than not at all; the cheap mesh draw is still missing.
- **Verdict:** `port`, behind entry 44 rather than independently: `compose` takes the vertex library
  source and the lean kernel source as text (`dmsh_mesh.py:82`), and today both of those texts are
  spirv-cross shaped (`spvDescriptorSet0.vertex_output`, `trb_data[`). The Direct form is the Direct
  vertex library (which a Direct profile already builds) plus a Direct lean kernel and its capture reads
  taken from typed metadata; with 44 landed the Direct route has the compute path, so what is missing
  here is only the composition and the lean kernel it composes.

### 46. `dmsh_rt_compile` / `dmsh_rt_build` - the universal ray-tracing library

- **Where:** `dmsh_rt_compile.py`, `dmsh_rt_build.py`, `dmsh_rt.py`; `rt_finish` and the RT job
  keys (`dmsh_build.py:1196,1451-1484`).
- **Why:** one ordered, atomically published catalog of every RT module, compiled once through the
  normal target cache, with the dispatch and continuation contract and the scene / descriptor
  bindings the host already has.
- **Direct:** refused: `metal_direct` stops with a red line on a profile with RT keys
  (`dmsh_build.py:1196`), and the RT translation always goes through SPIR-V
  (`Program.cs:271-273`).
- **Verdict:** `moot` behind that gate. The requirements document's item 7 (restore ray tracing
  as one typed direct product) is the plan; the gate must stay until that product is complete.

## C. Reads of the MSL that feed the host

These change no shader, but they answer the host's questions by reading the recompiler's text, so
Direct must answer them from `res["metal"]` instead. They are in the audit because a missing one
silently costs the host an optimisation rather than failing the build.

| Analysis | Where | Host use | Direct | Verdict |
|---|---|---|---|---|
| `dmsh_reflect.raster_facts` (vertex `pos_attr`, `pos_w`, `uv_from_attr`, `uv_affine`), `far_plane`, `dmsh_fetch.screen_varyings` | `dmsh_reflect.py:56,40`, `dmsh_fetch.py:178`, at `dmsh_build.py:1076` | far-plane depth clamping (`nvn_refl.m:211`), the clip → screen varying proof of a projective sample's tile read (`nvn_mtl.m scr_proof`, `fb_tile_plan`), and, until 2026-11-15, the full-coverage first-draw load elision and the interpolated-output tile-addressing proof (`first_draw_covers`, removed with the tile memory mode) | `far_plane` is the generator's own since: `StoresOneValueInPositionDepthAndW` (`MetalGenerator.cs`) proves on the structured AST that the last stores of position z and w are one value - one constant word other than zero, one local written once, or the same fixed uniform word - in a program that cannot branch or return early, and `finish_direct` reports it as `raster.far`. Measured on [Tears of the Kingdom](../dm/games/0100F2C0115B6000/README.md): 47 of its 14,766 Direct vertex shaders. The pixel-side facts are typed (entry, discard, `sample_mask`, the colour classes, `omap` read from the SPH as ever). Since chain `c9af2799eea0` `ScreenLocations` proves the same fact on the structured IR and `finish_direct` reports it as `raster.screen`, which gives the projective tile read of entry 42 its `scr_locn`. `pos_attr`, `pos_w`, `uv_from_attr` and `uv_affine` answer the proofs that were removed: `nvn_refl.m` still parses them into fields nothing reads, and a legacy build of a 1,000-vertex-shader sample of this game proved `pos_attr` for none of them | done for the live facts (`far` on 47 and `screen` on 2,388 of its 14,766 Direct vertex shaders). The other four need no port; their host fields are dead and go with the next pass over `nvn_refl.h` |
| `dmsh_reflect.pool_early_variant` (`'standard'` / `'read_only'`) | `dmsh_reflect.py:408`, used at `dmsh_build.py:1030`, reported as `entry_early` and `early_read_only` (`dmsh_build.py:1079-1081`) | the host picks the `[[early_fragment_tests]]` entry per draw state and keys the PSO cache on it (`nvn_mtl.m:9135-9140,14090-14102`) | `poolEarly` is the generator's own (`MetalGenerator.cs`): a fragment shader that reads the texture pool, holds no guest device write (storage store, image store or atomic) and outputs no depth or coverage gets `main0_early`, reported as `entry_early`. A shader that may discard now takes the entry too, and the generator marks it: `EarlyReadOnly`, reported as `early_read_only`, which is the host's gate for a read-only depth compare (`nvn_mtl.m:14090-14093`). The typed proof is narrower than the legacy text match in one way and wider in another - it also refuses a shader whose stage outputs coverage, and it allows a device pointer the shader never writes, which the legacy `\bdevice\b` test refused | done, since 2026-11-30: `test_dmsh_metal_codegen.py` `test_fragment_pool_marks_preserve_early_depth_only_without_guest_side_effects` (both forms, one decoded pixel shader, with the guest-side-effect cases still refused) and `test_the_direct_build_carries_the_read_only_flag_with_the_early_entry`; `t_feedback.m` and `test_pso_offline.py` keep the host gates and the prewarm of both entries; see [the texture-pool entry](reference/shaders.md) for why the host needs the test at all |
| `dmsh_reflect.reflect` (bindings, kinds, registers), `attributes`, `drv_reads`, `index_range`, `unfillable`, `gptr_sites`, the handle-name decoders | `dmsh_reflect.py:523,22,712,674,729,653,106-176` | the whole replay ABI: which argument is which NVN resource, which driver-segment words the shader reads, the raw memory-pool sites | `reflect` is called with an empty source for Direct (`dmsh_build.py:1104`) and reads `res["metal"]["arguments"]` (binding, `msl_name`, `atomic`, `table_element`, `pool_kind`, `texture_depth`, `border_bit`); driver reads come from `driver_reads`, with `unfillable(..., nvn2=…)` | done. Keep `test_dmsh_reflect.py`'s cases on the typed path, and keep the unresolved-binding refusal (`dmsh_build.py:1105-1108`) |
| `first_store`'s metadata | see entry 22 | a pre-dispatch write instead of an invocation | `MetalFirstStore` → `finish_direct` → existing host key | done; original-game validation open |
| The `c1_full.tsv` and `cb_extent.tsv` writers | `c1_guard.py:23` (`\b[a-z]+_c1\)\._m0\[index\]`) and `cb_extent.py:48,71-75` (`(*spvDescriptorSet0.<name>)._m0[…]`), run by `dmsh_build.py:1573` after every full build | how the host sizes each shader's c1 span (`nvn_mtl.m c1_store`) and how much of a uniform binding it copies (`cb_ext`, `ubp_get`), plus which storage slots the shader never writes (`sbw_note`): Breath of the Wild's 64 KiB block updated 221 times a frame is copied 544 bytes because of this table | the two read shapes are never parsed. Both answers come from the reflection: `cb_extent.py` takes the uniform extents and the unwritten storage slots from `metal.fixed_uniform_bytes` and the binding list's `reg` / `rw`, and `c1_guard.py` proves the c1 span the same way (`proven_direct`: the binding's extent against `c1_span`, the c1 data rounded up to 256 bytes plus the host's 256-byte zero gap), keeping the guard for a binding whose extent is `-1` (an index the generator cannot pin to a constant) or missing, or past the span | done, since 2026-11-30: `test_table_scans.py` `test_direct_c1_is_packed_when_codegen_bounds_its_reads`; measured on [Tears of the Kingdom](../dm/games/0100F2C0115B6000/README.md), where the Direct build had guarded 16,824 of its 28,669 shaders (each an exclusive 64 KiB: 1,103 MB) and now guards 89 (the whole library packs into 8.6 MB) |

## Evidence

What backs the Direct column above. Reproduce with the pinned tools
(`dm/gfx/tools/dmsh_xlate_bin/dmsh_xlate`, `dm/gfx/tools/spirv_cross_bin/spirv-cross`, the chain's
`metal` in `dmsh_chain.lock`).

- **2026-12-02, geometry on the Direct route, chain `f2b7da52ba18`.** Decoded Maxwell geometry
  programs (a general kernel over a 144-word input map, and passthrough kernels carrying a viewport
  mask or a viewport index, with 1 and 3 invocations and transform feedback) translate as `gs` jobs
  for all five input topologies, each with its raster reader: 30 kernel sources and 6 readers, every
  one with no `.spv` beside it, all compiling with the pinned `metal` for `macosx` and `iphoneos`.
  Their auxiliary buffers keep the replay ABI's numbers (set 1 at `+10000`, set 2 at `+11000`,
  distinct per variant, the capture records read through a `const volatile device uint*`), and
  `dmsh_reflect` reports them as geometry slots 0..4 for the kernels and slot 1 for the reader. On
  the GPU (`geometry_direct/gpu.m`, debug layer on) one kernel writes the three capture records and
  the restart indices of a triangle draw, the reader draws them through both depth entries, the
  mask selects visibility for the six masks a guest can write, and the feedback entry re-emits the
  compacted order; `t_geometry_primitive_id` replays Direct products through the host's own
  splitting, index and feedback path: 40 GPU cases. The builder publishes all six variants plus
  `_b`, keeps the Mac sources on an iOS-only run, reports a cache as incomplete when one `_bg*` is
  missing, and publishes nothing when one variant fails to compile. What this does not cover: a
  game library rebuilt with geometry on the Direct route, and the lean passthrough kernel and mesh
  composition (entries 44, 45), which stay open.

- **2026-12-02, coalesced raw reads on the Direct route, chain `c6bf03956cca`.** [Ocarina of
  Time](../dm/games/0400486024DEC000/README.md) v131072 stopped a `--seen-shaders` Mac library at
  `direct Metal built 13917/14856 shaders; no library published`: 863 keys refused with
  `Load (GlobalMemoryVector)` or `mapped global memory access shape`, and five vertex shaders
  failed as `missing direct Metal reflection for paired pixel shader` because their pair was one of
  them. With `RawOffsetAddress` all 863 translate, and a Direct survey of the whole 42,847-shader
  package refuses nothing (the 6,661 keys of a first survey that raced on one job file were
  re-run one batch per directory: all ok). The 7,279 playtested keys compile with the chain's
  Mac library step itself (`own_compilers.py` over those keys, `DMSH_TARGETS=mac`) builds
  `shaders 14856: ok 14856`, nothing lost. The geometry fixtures of the row above were
  re-run on this chain: `test_dmsh_geometry_direct.py` and `test_dmsh_geometry.py` with
  `DMSH_TEST_GPU=1`, 40 GPU replay cases for each backend. What this does not cover: this game's
  rebuilt library and a playtest on it, which the player runs.

- **2026-12-02 follow-up, chain `4f00ce30618e`.** The remaining applicable policies were
  checked with 176 focused tests (two skipped), decoded Maxwell/Ampere fixtures, and the native translator rebuilt for arm64
  and x86_64. `test_dmsh_metal_codegen.py` now covers first-store removal and metadata,
  shifted and row-shaped singleton proofs, split-block constants, the four-store host limit,
  barriers and atomic reads, pointer kinds the host reset ABI cannot address, and unconstrained
  workgroup coordinates. It also checks repeated/single/driver-bank uniform tests,
  high-location padding with Mac/iOS compilation, and runtime gather offsets on plain, array
  and shadow textures. `test_dmsh_pairs.py` checks the builder's high-location job data.
  `DMSH_TEST_GPU=1 python3 -m unittest dm.gfx.tests.test_dmsh_ast_optimizer` passes all five
  tests, including all four dynamic gather components with and without four offsets on the
  GPU. The final host build, pinned-tool check, 35 documentation/chain checks and ABI agreement
  checks pass. The broad graphics run has one failure on this M1: `t_vk_cmds`' scaled
  depth-only blit does not preserve destination stencil. It repeats in isolation; that test
  compiles its own Metal and bypasses this translator. All 19 check targets after it pass,
  including the five IR/GPU tests and two native-function tests. FP64 and viewport-mask
  fixtures remain on the existing implementations. These are synthetic checks: they do not establish original-game recognition, Sports Resort compile
  times, Ocarina of Time raw-lookup timing, or a full shader-library/game regression pass.
  `regress.py check` could not start without `REGRESS_ROOT` / `REGRESS_GAMES`; game library
  rebuilds and five-game runtime validation remain open.

- **Backend differential, whole fixture set.** `AMPERE_ORIN_BACKEND_REPORT=… AMPERE_ORIN_ONLY=…
  python3 dm/gfx/tests/test_dmsh_ampere_orin.py BackendDifferential` with
  `DMSH_TEST_XLATE` set: 261 programs (the 193 recorded Orin ops plus the derived half-FMA
  variants) through both backends on the same Apple GPU, compared with each other and with the
  recorded Ampere results. Result: 261 programs compared, no backend disagreement except in
  packed-half arithmetic, and no program produced GPU output on one backend and not the other.
  20 programs are refused by the translator in both backends, with the same decoder message on
  each side (the Ampere gaps listed in that test's `KNOWN`: `mufu_tanh`, `fdiv_rn`, `frcp_rn`,
  `fsqrt_rn`, `f2i_s64`, the `i2i` / `iadd_sat` / `isub_sat` / `prmt` forms, the BF16 and TF32
  half and matrix forms, `dadd` and `dmul`).
- **The one precision divergence, measured.** Eight programs disagree, all of them packed-half
  `HFMA2`: `hfma2_single_round` (70 of 9,140 lanes, 1 ULP) and the six derived `hfma2_ftz` /
  `hfma2_relu` / `hfma2_alu_*` variants (2 lanes each, 1 ULP), plus `hfma2_alu_unpack` (one lane,
  8,192 ULP). 83 differing lanes across those eight programs, and on every one of them the Direct result
  equals the recorded Orin result while the legacy result is the one that is off. So the Direct
  native-half lowering is the accurate one and the legacy SPIR-V FP32 path is the deviation -
  carry precision policy forward as Direct has it, and keep the GPU FMA check
  ([requirements](shader_work_requirements.md)).
- **Rewrite-by-rewrite probes.** The same Ampere instruction sequence translated twice:
  `RED.E.F32` on a storage buffer gives the compare-and-swap loop in the legacy MSL (which
  `float_add_msl` recognises and, when applied, turns into `dm_atomic_add_f32`) and gave
  `dm_storage_cas` in a retry loop in the Direct MSL until the generator folded it (entry 6,
  chain `09d219d8e81c`: one `dm_atomic_add_f32` call, no loop site); `SIMD Ballot` / `VOTE` /
  `ACTIVEMASK` / `MATCH_ANY` / `REDUX` give plain `simd_ballot` / `simd_any` / `simd_all` /
  `simd_shuffle` in the Direct MSL. Measured there (chain `2adf08816745`), neither the KK3
  function-constant alternative nor the KK9 loop-break guard was present (entry 19); both are
  emitted now. Volatile uniform reads (entry 15) were absent at that measurement and are now emitted for repeated tests. The same probe found no `const device` storage buffer (entry 12), which the generator
  now emits.
- **Which ports the shipped Direct libraries actually reach.** Tears of the Kingdom 1.4.3, the profile that runs the backend end to end, holds 28,669 cached shaders and every one of them is Direct output (no legacy-shaped source among them). Counted over that library image by text, not by re-translating: 6,114 shaders carry storage slots, 8,206 slots with 4,896 never written through their binding (entry 12); 21 hold a `simd_*` call and none has a `break` inside a loop, so the KK9 guard (19b) changes nothing on it; 8 of them hold a `simd_ballot` (5 pixel, 3 compute) with 17 ballot calls between them, and those 8 are the only shaders that gain the KK3 helper (19a): rebuilt with the new rule each calls `dm_mwa_ballot` once per ballot with one helper and the `dm_mwa3_fc` constant, and 104 ballot-free controls (705 products, 15 s) gained neither; 1 holds a compare-and-swap float-add loop, now one native atomic add (entry 6), and 1 holds a signed-min compare-and-swap reduction, now one `dm_storage_min_s32` with no loop site (same family); 70 store one value into position z and w, and the 47 of them with no branch in the body are the far-plane draws the generator now marks (section C: rebuilt 110 of the library's own shaders with the new rule, and it marked exactly those 47, no other of the 110); 607 gather, 663 of their files on `texture2d` and the 8 on `texture2d_array` all with a zero offset; none reads a texture pool, so the pool early-depth entry of section C has no reach here: no `dm_pool_mark` in any of its 13,646 Direct pixel shaders (8,232 of which discard), and `entry_early` / `early_read_only` are absent from all of them - that row is for the pool games, [Mario Party Superstars](../dm/games/01006FE013472000/README.md) with 6,370 of them (rebuilt 695 of this library's own shaders through the Direct build on the new chain: every one of their MSL byte-identical, none taking `main0_early`); and none snaps a fragment depth (17). Refused shapes fail closed - the generator throws `Unsupported` - and no shader of this library was refused, which is why the coverage rows (7, 17, 33, 34) show nothing on it. The library also builds end to end on this route: `dmsh_build.py` over all 28,669 of its shaders gives `ok 28,669`, nothing lost, and the tables it writes are the ones the host reads (2026-11-30, chain `806bd27e6b95`). The first full run of this session's chain threw in the translator on one of them, `588e242a52f5f7aa`, which reduces a storage word with `ATOMG.E.OR`: the intrinsic name was taken as a three-letter prefix of the reduction's, and `or` is two letters ([the signed-reduction entry](reference/shaders.md#a-signed-min-or-max-on-a-storage-word-was-a-compare-and-swap-loop)); fixed the same day, so a partial rebuild is no evidence that a whole library compiles.
- **The legacy route over a sample of the same library, to size the coverage rows.** A random
  1,000 pixel shaders, a random 1,000 vertex shaders and all 257 compute shaders of [Tears of the
  Kingdom](../dm/games/0100F2C0115B6000/README.md) 1.4.3 were translated again through the legacy
  route (`metal_direct false` in a copy of the profile, `DMSH_SOURCE_ONLY=1`, chain
  `5e61faf4fcf0`: 3,467 shaders with the partners of the vertex sample, nothing lost) and compared
  key by key with the shipped Direct library of chain `806bd27e6b95`, which holds all of them.
  Readable-tile variants (entry 42): the Python fold accepts a rewriteable sample in 1,430 of the
  2,210 pixel shaders that way - 2,455 samples at an interpolated output, 571 projective, 12 at
  this pixel's position - and refuses the rest with 733 "no rewritable sample", 42 "the output
  struct is not plain color outputs (or has more than 4)" and 5 "main function signature not
  recognized". Per shader: 928 varying only, 424 varying and projective, 67 projective only, 9 at
  this pixel's position, 2 that position and projective. Of the same 2,210 keys in the shipped
  library, 11 carry a typed `tile_fetch`, and they are exactly the 11 whose legacy fold found the
  pixel-position form: Direct takes the form it knows and no other. Vertex facts (section C): the
  legacy route proves clip → screen varyings for 146 of the 1,000 vertex shaders and `far` for 2
  (47 of 14,766 in the whole library, as above), and proves `pos_attr`, `uv_from_attr` or
  `uv_affine` for none of them.
- **The same library built again with the projective tile read (entry 42), chain `c9af2799eea0`.**
  `dmsh_build.py` over all 28,669 shaders: `ok 28,669`, none lost, a tile read carried by 3,467
  shaders where chain `a45831fa28c2` had 66, `<key>_bf` 66 → 3,256, `raster.screen` proved on
  2,388 of the 14,766 vertex shaders at locations 0-7. The same library's library-wide check that
  this is only what it says: comparing every `_b.metal` by digest over the two images leaves 25,257
  byte-identical, and each of the 3,412 that differ gained a tile read (3,401 gained their first,
  11 of the 66 gained another); no source changed for any other reason, so no A/B run of the
  picture was made. Of the three decal shaders of #737, `7d1b1cac266f08f2` and `5733c5bf03d78005`
  take tile reads again and `9a5e3335514e4cbb` does not: its samples are at plain interpolated
  outputs (`float2(v8, v9)`), the form the host proves nothing about.
- **A Switch 1 shader package through the Direct route, which is what found entry 4's contract
  firing.** `dmsh_dryrun.py <pkg> metal <out> 150` over this game's packages takes 1,438 distinct
  shaders, and its NVN1 job branch keys them as `shader_split.py` does: 28,669 keys, exactly the
  profile's `shader_map.tsv`, none extra and none missing. On chain `5e61faf4fcf0`, which carries
  that contract since `4093151f4415`, the survey refused 772 of them - 364 pixel, 236 vertex, 172 compute - every one with `a select of a memory
  access or a call`, the entry 4 contract, and `dmsh_build.py` over the whole library stopped
  publishing for the same reason; the chain before it (`806bd27e6b95`) emits the shape as an
  ordinary choice, e.g. `1dc04ea73aee8414`: `v686 = ((v685 == 0) ? 0.0f : as_type<float>(ctx
  .resources->cp_c1[0].y));`. On chain `a45831fa28c2` the same survey builds 1,437 of the 1,438,
  the one left out the split VertexA / VertexB record the survey reports instead of merging
  itself. So a survey of this kind is worth running whole-library over a game's packages before
  and after a chain change: it found this in minutes, while the library build had to reach the
  end of its translation to say the same thing.
- **The compute side of the host-facing rows, read from the library itself.** Every one of the 257
  compute shaders of the shipped library has a local size whose third dimension is 1, so
  `first_store`'s gate (entry 22) would hold for all of them, and none of their MSL holds the
  shift-of-group-id form of the first-invocation test that pass matches: the row has no reach on
  this game, which is why it stays measured where it was found (Splatoon Raiders' `Hoian_Proc`,
  Mario Kart World's scenery lists). None of them tests a game uniform word against a constant,
  the shape of `uniform_tests` (15), so that blow-up stays unmeasured on Direct rather than ruled
  out.
- **Entry 25, on the game's own kernels.** Every one of the 257 compute kernels of the shipped
  library names its local size: 10 of 1 thread, 204 of 32, 26 of 64 and 17 of 256, all at or under
  the 384-thread floor. Compiled on this M1, the same 257 sources without the attribute get
  pipelines allowing 384 to 1,024 threads a threadgroup (89 at 1,024, 19 in the 384 class), every
  one over its own size: the correctness case never happens here, and the attribute only recodes
  them. Retranslated on chain `9feb19cefc7b`, which puts the floor in the generator, all 257 lose
  that line and nothing else in their MSL; their reflection differs only in its chain fields.
- **Half (FP16).** The shipped-library census is in [Tears of the Kingdom's note](../dm/games/0100F2C0115B6000/README.md#files-and-shaders): pulled vertex formats, packed arithmetic and quantized render targets are separate uses. Direct now lowers eligible Maxwell packed add/multiply/FMA to native half, as it already does for Ampere; explicit FP32 operands/results retain FP32 arithmetic. The [half-rounding entry](reference/shaders.md#hfma2-single-rounding-to-half) records the exact-oracle and GPU checks. No Python rewrite is involved, and there is still no Maxwell hardware recording of these programs.
- **Direct's own suite.** `DMSH_TEST_XLATE=dm/gfx/tools/dmsh_xlate_bin/dmsh_xlate
  PYTHONPATH=dm/ios/tools:. python3 -m unittest dm.gfx.tests.test_dmsh_metal_codegen`: 61 tests,
  all pass in about two minutes. Two things the command above carries: the file has no `__main__`
  block, so it only runs through `unittest`, and one test
  (`test_fragment_ldtram_reads_all_three_vertices_at_the_linked_location`) imports `ios_metal`,
  which needs `dm/ios/tools` on the path.
- **The legacy rewrite suites are green on this branch**, so every row's left-hand side is
  current: `dm/tools/tests/test_shader_rewrites.py` (26 tests) and the twenty
  `dm/gfx/tests/test_dmsh_{bit0_mask,blend_zero,border,compute_loops,extended_multiply,first_store,
  float_add,gather_offsets,hmma,max_threads,metalwa,per_vertex,raw_noinline,shared_store,tg_fence,
  tg_spill,uniform_tests,wide,wrapv,zsnap}.py` (175 tests together, 17 of them skipped because
  they want `DMSH_TEST_METAL=1` to compile with `metal-tt` or run on the GPU).
- **Whole-package Direct coverage, Ocarina of Time (Switch 2).** `dmsh_dryrun.py <pkg> metal <out>`
  over the game's shader packages: 42,847 distinct shaders (deduplicated by control section and code
  area; the control section alone gives 16,609), of which 22,352 pixel, 15,850 vertex, 4,125
  compute, 500 mesh and 20 task. Every one of them built a Direct Metal job and every one produced
  MSL: no stage refused and no Ampere instruction was refused by the translator, with default
  queries. The Mac compiler refused three compute shaders, all for bracket nesting past 256: their
  Direct sources need `-fbracket-depth` 262, 257 and 257, which
  the chain's own `-fbracket-depth=1024` already passes ([Bracket nesting past the front end's 256](reference/shaders.md#bracket-nesting-past-the-front-ends-256)) -
  so 42,847 of 42,847. Of those three, the 262-deep `max` chain is Direct-only (the same job through
  SPIR-V and spirv-cross nests 4 on its deepest line, so it stays under the default), and the two
  `if` ladders need 257 on both routes, so only the first is caused by going Direct. Chain
  `89a073f65854` cuts both shapes before either backend sees them (`IntegerChainBalance`,
  `IfLadderFlattening`), and the same three sources then bisect to 15, 40 and 40: no flag needed;
  over 2,687 shaders of this package those are the only three sources whose MSL changed at all. The same survey with `spirv` (the chain's legacy route, same translator and
  spirv-cross) also builds all 42,847, so on this game the two routes reach exactly the same set of
  shaders: Direct refuses nothing the legacy route builds. The same count comes out of a full `dmsh_build.py` run on the Direct profile,
  which also pairs the shaders and answers the queries ([the game's note](../dm/games/0400486024DEC000/README.md)).
  What the package does not hold is the stages Direct refuses: the control sections' stage byte
  (offset +0x56) reads 0 for the 15,850 vertex, 1 for the 22,352 pixel, 5 for the 4,125 compute, 6
  for the 20 task and 7 for the 500 mesh records, with no 2, 3, 4 or 8 (hull, domain, geometry,
  ray tracing), so those `moot` rows stay unmeasured on this game. The stage byte agrees with each
  record's package name for all 42,847.
- **Not measured yet, and what would settle it:** the `uniform_tests` compiler blow-up on
  `692008b305ce264f` (entry 15), the `raw_noinline` compile-time question on Ocarina of Time's
  foliage mesh pair (entry 26), the `max_threads` small-kernel codegen difference on an M1 / M2
  (entry 25), and the per-vertex-input GPU readback (entry 16). All four need a game build, so
  they are open rather than settled here.

## Not rewrites, listed so they are not mistaken for them

- `dmsh_side.cut` and `dmsh_mtlcache.py`: metallib surgery and the MSL-keyed compile cache; both
  stay as they are (entry 43).
- `dmsh_pch.py`: the precompiled Metal header per target, made once per build
  (`dmsh_build.py:1412-1413`); no per-shader text.
- `dmsh_chain.py`, `dmsh_abi.py`, `dmsh_facts.py`, `c1_guard.py`, `cb_extent.py`: versions, the
  ABI constants, the answer tables and the uniform-extent tables.
- `dmsh_ampere.py`: what the build reads of an NVN2 control section; the Ampere code itself is
  decoded by the translator (`arch=sm86`). No shader text.
- `dmsh_live.py` (the NVN runtime compiler the Mac host drives): no rewrite of its own - it
  copies the profile's `game.tsv` and runs `dmsh_build.py`, so a `metal_direct` profile
  translates live shaders through Direct too. Worth watching for two reasons: it writes an empty
  `shader_pairs.tsv`, so a live shader gets no `vs_pad` mask and no `_bp` / `_bf` side library
  (entries 33, 41, 42), and it accepts only NVN1 vertex and pixel shaders.
- `dmsh_dryrun.py`: a coverage survey of a whole Switch shader package, and not in the chain. It
  runs the chain's two routes and nothing else: `spirv` for the legacy one (the in-repo translator
  with its SPIR-V backend, then the in-repo `spirv-cross` with `dmsh_build.py`'s flags) and `metal`
  for the Direct one (the same translator with `backend=metal`, no SPIR-V and no `spirv-cross`
  anywhere), both compiled with the chain's Mac flags. An earlier form of the `spirv` route ran the
  upstream Ryujinx ShaderTools executable instead, which is not the chain and needs a build of its
  own, so a failure there is not a failure of this chain. Both routes build each job the way
  `dmsh_build.py` `job_for` does for an NVN2 package - the stage, code area, `c1` segment and
  compute `c[0]` layout read from the control section (`dmsh_ampere.py`), early fragment tests from
  control `+0x5b`, and a task / mesh stage sent as compute with its stage memory - and for an NVN1
  (Switch 1) package from the NVN driver's own fields: the 0x30 code header, `c1` between control
  `+0x700` and `+0x704`, the compute code header (magic `0x12345679`, instructions at `+0x100`), the
  pixel shader's early-fragment flag at `+0x718` (exempting one whose SPH writes depth), and the
  domain's tessellation mode at `+0x738` (`dmsh_tess.py`). Two NVN1 records are reported instead of
  translated, because `job_for` rewrites them and the survey runs no rewrite: a split Maxwell vertex
  program (`VertexA` / `VertexB` at control `+0x748`, which `vertex_ab` merges) and a vertex shader
  declaring transform-feedback streams (`+0x6dc`), whose capture entry point no survey builds. So the
  survey is
  the build without the rewrites. What
  it does not do is answer the queries (no `shader_facts.tsv`), pair vertex and pixel shaders, or
  run a rewrite: so a compile failure there is not by itself a Direct gap, and a pass is not a
  semantic check. A shader it takes is keyed as `shader_split.py` and the host key it (an NVN1
  section's own length from `+0x20`, with the profile's `shader_key_skip` range zeroed), so a key of
  its `dryrun.json` is a key of the profile's tables: over [Tears of the
  Kingdom](../dm/games/0100F2C0115B6000/README.md) it reproduces that game's 28,669 keys exactly.
  It also refuses a record whose control stage byte (control `+0x56`) says a ray-tracing stage, as
  `job_for` raises for one. `dm/gfx/tests/test_dmsh_dryrun.py` builds a synthetic NVN2 package and a
  synthetic NVN1 one and checks both routes' job fields, the keys, and that a control section lying
  about its code area, naming a ray-tracing stage record or holding a split vertex program is
  reported instead of translated.
- The shader translator's own IR transforms (`Translation/Transforms/…`, e.g. `SharedMemoryFence`,
  `GlobalToStorage`, `TensorPass`) are shared by both backends and are where the entry audit says
  a fix belongs.
