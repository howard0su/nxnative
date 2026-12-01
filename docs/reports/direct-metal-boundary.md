# Direct Metal: where our work ends and Metal's compiler begins

What this audits is the Direct Metal route (`metal_direct`, the default of every profile):
Maxwell / Ampere machine code → the Ryujinx fork's IR → `MetalGenerator.cs` writing MSL
directly → `metal` / `metal-tt` → `.metallib` and `.mtl4a`. The SPIRV-Cross route and the
`dmsh_rewrite.py` text rewrites are out of scope; what each Python rewrite needs in the new
backend is in
[Direct Metal: every Python shader rewrite, one by one](../shader_rewrite_audit.md).

The pass-removal recommendations below are hypotheses until an A/B measurement supports
both correctness and usefulness. The bracket-pass experiment in [section 6](#6-measured-bracket-pass-evaluation)
tests three of them; the other proposed removals remain unmeasured.

Three rulers decide every item:

1. **Information asymmetry**: can the compiler still see the semantics the optimization needs?
   Gone by the time it is MSL → ours. Still visible → the compiler's.
2. **Conservatism**: what the compiler will not do to stay strictly correct, and we will do
   because we know the game's semantics → ours.
3. **Scope**: across shaders, across variants, or outside the compile → ours; inside one
   shader's compile → the compiler's.

Inlining, loop unrolling, DCE / ADCE, algebraic simplification, strength reduction, FMA
contraction, register allocation and instruction scheduling, SSA / CFG local optimization and
vectorization belong to Metal's compiler (the front end at `-O1`, the applegpu back end). We do
not implement a second set of those.

## 1. What the route is today

### IR

No IR of our own, and no SPIR-V. Two levels, both in
`dm/third_party/ryujinx/src/Ryujinx.Graphics.Shader/`:

- `IntermediateRepresentation/`: three-address `Operation`s per basic block plus `PhiNode`, in
  SSA form (`Translation/Ssa.cs`); Maxwell and Ampere (`arch=sm86`) decode into it.
- `StructuredIr/`: a typed AST (`AstBlock` / `AstOperation` / `AstOperand`);
  `StructuredIr/ShaderProperties.cs` carries bindings, uniform bounds and buffer-texture
  offsets as typed facts.

Direct Metal writes MSL text from the structured AST
(`CodeGen/Metal/MetalGenerator.cs`, 3,766 lines): no SPIR-V, no SPIRV-Cross, no
`dmsh_rewrite.py`. The build forks at `dm/gfx/tools/dmsh_build.py:916`: with `METAL_DIRECT` it
runs `finish_direct` (`dm/gfx/tools/dmsh_build.py:1085`), which takes only the translator's
`.metal` text and its typed `res["metal"]` metadata.

### The passes the Direct route actually runs

Order, from `Translation/TranslatorContext.cs`:

- `Translation/Optimizations/Optimizer.cs:10` `Optimizer.RunPass`: `XmadOptimizer`, then the
  loop of `ConstantFolding` / `Simplification` / copy propagation / `IsUnused` removal /
  `BranchElimination`, then `GlobalToStorage`, `DoubleToFloat`, `BindlessToArray` /
  `BindlessElimination`, and `DirectCbeWrites` (a hull shader's stores into the stage's
  circular buffer become its outputs).
- `Translation/Transforms/TransformPasses.cs`: `TensorPass` (HMMA / LDSM), `TexturePass`,
  `SharedMemoryFence`, `SharedStoreSmallIntCas`, `SharedAtomicSignedCas`, `ShufflePass`,
  `IntegerChainBalance`, `VertexToCompute`, `GeometryToCompute`, `ForcePreciseEnable`,
  `VectorComponentSelect`, `DrawParametersReplace`.
- `Translation/TranslatorContext.cs:361` → `Optimizer.EliminateCommonExpressions`
  (the dominance-scoped CSE we added, `Translation/Optimizations/Optimizer.cs:157`).
- `StructuredIr/StructuredProgram.cs:74-83`: `GotoElimination` → `LoopExitCohort` →
  `AstOptimizer.Optimize(inlineLocalMetalExpressions: true)`; ladder flattening was removed after the experiment in section 6.
- `MetalGenerator.cs`'s own matches and lowerings: `FindFloatAtomicAdds`, `TestedBitMask`,
  `poolEarly` / `EarlyReadOnly`, `ScreenLocations`, `TileProjective`, `GetFPComparison`,
  `[[max_total_threads_per_threadgroup]]`.

### Emission

One offline compile; nothing is compiled from source at run time:

- Mac: `dm/gfx/tools/dmsh_chain.py:61` (`xcrun -sdk macosx metal -c -O1
  -fpreserve-invariance -fwrapv -fmetal-math-mode=relaxed`).
- iOS: `dm/ios/tools/ios_metal.py:12` (the same `-O1`, `-fwrapv`, `-fpreserve-invariance`).
- Both add `-fbracket-depth=1024` (`dm/gfx/tools/dmsh_build.py:76`).
- One compile's MSL is cut by `dmsh_side.cut` into five libraries: `_b`, `_bx`, `_bf`, `_bp`,
  `_bv` (`dm/gfx/tools/dmsh_side.py`).
- `dm/gfx/tools/pso_offline.py` has `metal-tt` precompile the pipeline bases into one `.mtl4a`
  archive per GPU architecture (`--prebake`, called by the NSP script).
- At run time only `MTLFunctionConstantValues` specialization and `MTL4Compiler` base
  specialization happen (`dm/gfx/nvn/nvn_mtl.m:8898` `fn_spec`,
  `dm/gfx/nvn/nvn_mtl.m:8878` `fn4_note`), warmed from `pso_manifest.tsv` / `pso_user.tsv`
  (docs/development.md, "The prepare step").
- The only path that still runs the whole chain during play is `dm/gfx/tools/dmsh_live.py`
  (an NVN1 stage the Mac host submits).

### Variant keys

Three levels, already designed as "what changes the MSL's semantics is keyed, the rest is
dynamic state":

- The shader key: `sha256(control[:0x880] + code)[:16]`, a content hash, independent of any
  pipeline state.
- The pipeline key: `pso_skey` (`dm/gfx/nvn/nvn_pso_skey.h`). A Metal 4 base leaves its colour
  state unspecialized, so one base specializes into many pipelines; unused colour state is
  normalized away.
- The variants inside one compile: entry points plus function constants —
  `dm_fx{i}` / `dm_fb{k}` / `dm_om{j}_{k}` (the tile read,
  `CodeGen/Metal/MetalGenerator.cs:626`), `dm_uint{n}` / `dm_sint{n}` (typed outputs),
  `dm_alpha_on` / `dm_logic_on` / `dm_dual_on`, `dm_blend_off` / `dm_border_off` /
  `dm_pool_mark_off` / `dm_mwa3_fc`. The alpha, logic and typed entries live in `_bx`, which the
  host loads on first need.

## 2. Item by item

| Item | Today | The three rulers | Keep / cut / add | Evidence |
|---|---|---|---|---|
| A1 goto / state machine → structured if / for | Done: `StructuredIr/GotoElimination.cs`, `StructuredIr/LoopExitCohort.cs` (which functions take subgroup operations, callees included) | Asymmetry and scope both hold | Keep | docs/reference/shaders.md, the shared structured-control-flow lowering entry |
| A2 type and signedness noise | Done: unsigned-bit arithmetic (`UnsignedBinary`), typed vertex inputs (`CodeGen/Metal/VertexInputTypes.cs`), typed outputs through function constants, precise / fast min-max-clamp split | Asymmetry | Keep | audit entries 2, 3, 37 |
| A2 propagating single-use temporaries | Done: `inlineLocalMetalExpressions` in `StructuredIr/AstOptimizer.cs` | Asymmetry does not hold (LLVM does this) | A/B before removing; affects source form, not a demonstrated game speedup | [Measured bracket experiment](#6-measured-bracket-pass-evaluation): debug mode matters; disabling the extension with debug=false retains classic single-use propagation |
| A2 rebalancing long integer min/max chains | Done: `IntegerChainBalance` (chain of 32 or more) | Algebraic reassociation is the compiler's; the front end's 256-bracket limit is ours | Existing depth flag covers the tested shapes; assess runtime separately | [Measured bracket experiment](#6-measured-bracket-pass-evaluation): 257 and 600 inputs compile with this pass off at depth 1024 |
| A2 flattening a ladder of 32+ tail-nested ifs | Removed in chain `c7c740c23524` | The existing depth flag covers the tested shapes | Keep the depth flag and deep-ladder regressions | [Measured bracket experiment](#6-measured-bracket-pass-evaluation): 257 and 600 levels compile with this pass off at depth 1024 |
| A2 CSE | Done: `Optimizer.EliminateCommonExpressions` | Overlaps compiler GVN; load aliasing and source-form effects need separate evidence | Measure ALU-only and load-only removal independently before deciding | `Translation/Optimizations/Optimizer.cs:204-237` (the key covers add, sub, mul, div, fma, compares, bit ops) |
| A3 deswizzle / block-linear address math | Done, better than I expected: the tile read's coordinates become function constants (folded at specialize time); the fixed uniform read extent is pinned at compile time (`fixed_uniform_bytes`); `TensorPass` hoists HMMA's A / LDSM out of the loop and keeps it in registers | All three hold | Keep | `CodeGen/Metal/MetalGenerator.cs:626`; docs/reference/shaders.md, the Ampere tensor entry (26.9 → 15.4 → 11.0 ms) |
| A4 trimming host-support overhead (lane checks, NaN guards, watchdog counters) | Done: the lane check goes when the IR proves one lane, the declared row cap when the host's cap is tighter, the watchdog state when a function-wide bound proves fewer than 1,024 checks | Asymmetry: NVN semantics the compiler cannot see | Keep | docs/reference/shaders.md, the "small shaders can emit redundant lane bounds" entry |
| A4 a CAS loop → one native atomic | Done: `FindFloatAtomicAdds`, which also removes the loop site, the `dm_lg` counter and the `DmLoopState` argument | Holds | Keep; finish the `F16x2` and threadgroup forms | docs/reference/shaders.md, the float atomic add entry |
| B float → half as a semantic downgrade | **Not done** for FP32 instructions. Native Maxwell and Ampere packed-half add/multiply/FMA already emit `half` arithmetic when all operands and the result are half-typed | Conservatism holds for a downgrade; preserving an encoded half operation is ISA correctness | Any future FP32 downgrade needs golden-frame proof and an opt-in; native half instructions need no profile rule | [Half rounding and coverage](../reference/shaders.md#hfma2-single-rounding-to-half) |
| B fast reciprocal, approximated trig, lookups | Not done, but the decision was **handed to the compiler**: `-fmetal-math-mode=relaxed`, and `reduced=true` marks `NoContraction` only where a result must be exact | Conservatism holds, benefit unmeasured | Measure the MUFU hot spots before deciding | `dm/gfx/tools/dmsh_build.py:619`: relaxed precision is on by default, "whole frame −26% on the second Mac" |
| B short branches → select | Done: a bounded read is a load plus a select (the Direct form of audit entry 4) | Holds (SimplifyCFG turned it back into a branch) | Keep | docs/shader_rewrite_audit.md |
| B keeping uniform branches as branches | Done: `uniform_tests` keeps one volatile read per test so the front end cannot fold the chain into giant switches (42 switches cost hours and tens of gigabytes) | Holds | Keep; its Direct exposure is still unmeasured | audit entry 15, second port item |
| C1 state → function constants | Done, and it is the main design: every pixel shader gets `main0_u`; alpha and logic share the one compile | Scope holds | Keep | `dm/gfx/tools/dmsh_side.py` header: one compile costs 34-36 % of what three costed; separate alpha / logic libraries were 57 % of Pokopia's 366,805 compiles |
| C1 deduplication across keys | **Not done**: `dm/gfx/tools/dmsh_mtlcache.py` deduplicates the *compile* by MSL text; every key still ships its own library, and `dm/tools/shader_lib.py`'s image does not dedup by content | Scope holds | Add (measure the duplicate rate first) | neither header has any content dedup; [Tears of the Kingdom](../../dm/games/0100F2C0115B6000/README.md), 28,669 keys |
| C1 the two depth-convention entries `main0` / `main0_z` | Done as two entry points, the host picking by depth mode | Open: the difference is one line on position, which could be a function constant | Confirm; folding them may also remove `pso_offline.py`'s "metal-tt specializes only a library's first function" workaround | `dm/gfx/tools/dmsh_xlate/Program.cs` header; docs/reference/shaders.md, the metal-tt second-function entry |
| C2 Binary Archive / precompiled | Done: `.mtl4a` per architecture, `--prebake`, `pso_manifest` / `pso_user` prewarm, Metal 4 base specialization | Scope holds | Keep; clear what `rest_pairs.tsv` still leaves to the device | `dm/gfx/tools/pso_offline.py`, docs/development.md |
| C3 hot / cold optimization tiers | **Not done**: one `-O1` for every shader on both targets | Scope holds: the level is a cross-shader decision | Add; the top compile-time experiment | `dm/gfx/tools/dmsh_chain.py:51-53`: the only number is `-O2` taking one shader from 25 min / 17.3 MB to 31 s / 1.3 MB, with "ordinary shaders come out within a few percent either way" |
| C4 run-time compilation | Done (`dmsh_live.py`), but Mac only, NVN1 vertex and pixel only, and it writes an empty `shader_pairs.tsv`: no `vs_pad`, no side library | Scope holds | Prewarm and pair them, or confirm no game still uses it | the audit's "Not rewrites, listed so they are not mistaken for them" |
| D `always_inline` / `noinline` | Done, and used as intent: the shared body of the entry points is `always_inline` (every GPU output compared bit-identical); `noinline` only for the two proven compiler defects | Intent holds | Keep | `dm/gfx/tools/dmsh_side.py:79-80`; `CodeGen/Metal/MetalGenerator.cs:404,1255`. Marking the body `noinline` changed the captured words of 24 of 52 shaders |
| D `-ffast-math` | Deliberately not used; only `-fmetal-math-mode=relaxed` | The conservative judgement is right: fast mode folds away the explicit NaN selects | Keep as it is | the comment block above `dmsh_chain.py`'s `mac_metal` |
| D loop trip counts as specialization constants | Partly: the tile-read table is function constants; loop counts are not | Benefit unproven | Low priority; do not do it yet | — |

## 3. Where we are doing the compiler's job

1. **The pure-ALU half of `Optimizer.EliminateCommonExpressions`** overlaps compiler
   GVN / CSE. That overlap is a reason to measure removal, not proof it is redundant:
   changing IR sharing can also change the generated source and later translator matches.
   The fragment-input and read-only support-buffer cases require their own A/B too; the
   audit has not established that Metal cannot eliminate those loads.
2. **Propagation and chain balancing are related; ladder flattening is independent.**
   In the shipped `debug=true` mode, disabling `inlineLocalMetalExpressions` disables
   expression propagation and removes the deep expression. With `debug=false`, classic
   single-use propagation remains and still creates it. The nested control-flow ladder
   survives with all expression propagation disabled. The existing depth flag compiles
   both tested shapes without either bracket pass. See [the experiment](#6-measured-bracket-pass-evaluation)
   for source depths, compile costs, GPU readback and timing limits.
3. **`RunOptimizationPasses` (constant folding, copy propagation, `IsUnused`)** overlaps LLVM,
   but it is load-bearing for metadata, not for speed: `MetalUniformBounds`' fixed read extents,
   `DirectCbeWrites`, `GlobalToStorage` and `Bindless*` can only name a binding and its extent
   once the address is a constant, and `c1_full.tsv` / `cb_extent.tsv` come from that. Keep it —
   and keep it justified as binding resolution, not as an optimization; do not add folding rules
   for speed.
4. **What is clearly not ours**: the fork has no hand unrolling, no vectorization or scalar
   packing, and no register allocation or scheduling
   (`grep -riE "unroll|vectori|strength"` hits only the bracket-limit comments). The ndve entry
   in docs/reference/shaders.md is the counter-example: three layouts aimed at the register file
   were built and measured, all worse.
5. The only register-flavoured action is `[[max_total_threads_per_threadgroup]]`
   (measured, `CodeGen/Metal/MetalGenerator.cs:780`), which is an attribute, not a decision.

## 4. The gaps worth filling, in priority order

1. **Deduplication across keys.** Measure first: sha256 every `<key>_b.metallib` in `b-<V>/` and
   count repeats. No chain change needed. If repeats matter, dedup in `dm/tools/shader_lib.py`'s
   image with a reflection alias, not by changing the key. While there, check whether
   `main0` / `main0_z` can become one entry plus a function constant.
2. **Precision and approximation.** Encoded packed-half arithmetic has a native path; reducing
   the precision of FP32 instructions remains separate work. That downgrade must be opt-in (a profile
   row plus a function constant), start with colour and post-processing, never position (the
   cross-shader agreement `-fpreserve-invariance` promises depends on it), and carry `h`
   suffixes so constants are not promoted. Where it lands: the `AggregateType` dispatch in
   `CodeGen/Metal/MetalGenerator.cs`, and `Instructions/InstEmitConversion.cs:146`. Golden frame
   decides; without it, do not.
3. **Denoising by removal.** Switch each item of section 3 off one at a time and A/B it; where the
   native code does not change or gets better, delete the pass and keep the backend simple. Also
   close the two known Direct coverage gaps: `vs_pad` (`finish_direct` writes `'vs_pad': []`) and
   `uniform_tests`. Those are correctness and compile time, not performance.
4. **Compile tiers.** Give `-O1` a comparison. The hot set already exists: the row order of
   `pso_manifest.tsv` is first-use order, and `pso_user.tsv` records what had to be built in
   play; the cold set is the other tens of thousands of keys. Compare offline first (compile
   time, `.metallib` bytes, `.mtl4a` size, prepare and prebuild), then measure GPU time on the
   hot passes.
5. **Hand-written IR optimization: do not.** Nothing beyond the semantic items listed above.

## 5. How to prove each one

Existing tools for game measurements; the synthetic bracket harness below isolates pass effects:

- **A/B**: `DM_AB=<frames>` alternates any switch that takes `ab`
  (docs/env_switches.tsv); `python3 dm/tools/gpuprof.py log --ab` reports each phase's median
  and the difference. For anything selectable per shader, follow the existing pattern:
  `dm_pool_mark_off` behind `DMSH_POOL_MARK_FC`, switched by `DM_NVN_POOL_MARK_SKIP`
  (`dm/gfx/nvn/nvn_mtl.m`).
- **Compiler statistics**: `scripts/compare_agx.py` (a `.mtl4a` from `metal-tt`, then an applegpu
  decoder counting AGX mnemonics and bytes, `scripts/compare_agx.py:116`). Read its own
  disclaimer (`scripts/compare_agx.py:576`): mnemonic counts and MSL signals establish neither
  attribution, spills, nor runtime cost; they answer only "did the native code change at all".
  Registers and occupancy come from `DM_GPU_CAPTURE=<frame>`, whose `.gputrace` opens in Xcode's
  shader profiler (docs/agents/05-debugging.md, "A frame for Xcode's Metal debugger").
- **Golden frame**: `scripts/regress.py check --games` and its capture replay
  (`DM_NVN_CAPTURE` + `dm/gfx/tests/nvn_replay.m`), whose log line is
  `replay N: <pixels> pixels differ from the live frame (largest byte difference …)`, with the
  tolerance at `scripts/regress.py:103`. A precision experiment also records the largest byte
  difference and the affected area, and runs on both an M4 Pro and an A20 Pro: the fast and
  precise min / max differ between those GPUs.

| Proposal | The A/B | What settles it |
|---|---|---|
| Delete the ALU half of the CSE | One chain version each; `compare_agx.py` over the same pipelines: AGX instruction counts and `.metallib` bytes | Native bytes identify changed code; correctness and repeated GPU/game measurements decide removal |
| Turn off `inlineLocalMetalExpressions`, then each bracket pass | As above, plus MSL lines, bracket depth and `metal` compile time | Compile reach, exact readback and repeated GPU/game measurements decide whether the pass earns its cost |
| Precision downgrade | Build a half library offline → capture replay's pixel difference plus `DM_NVN_TEXDUMP` → `DM_AB` for On-GPU time | Pixels over the tolerance: rejected. No GPU gain: rejected |
| `-O2` / `-Os` tiers | Offline first (compile time, `.metallib` and `.mtl4a` bytes, `prepare_s` and `prebuild`, all read by `regress.py`), then GPU A/B on the hot passes | Only enters the chain with a byte or time win and no GPU regression |
| Loop containment (`dm_lg`) and `uniform_tests` overhead | One `ab` switch measured on a real hot pass; docs/reference/shaders.md says "Isolated containment overhead is unmeasured" | Prefer exactly these: no compiler statistic moves, the frame time does |

## 6. Measured bracket-pass evaluation

Historical A/B, 2026-12-01, before removal: no measured speed benefit justified the three
then-enabled passes on the synthetic shapes. The two bracket passes do keep source inside Metal's default parser
limit, but the chain already raises that limit and every tested variant compiles with
that flag. Ladder flattening costs more AIR and trends slower here. The user subsequently requested removal of ladder flattening; that pass and its
dedicated A/B switches/assertions are now removed. Integer-chain balancing and propagation
remain. The flag is still exactly `-fbracket-depth=1024` on Mac and iOS. Game measurements
remain necessary before claiming a game speedup.

### Method and controls

The pre-removal version of [the harness](../../dm/gfx/tests/test_dmsh_bracket_passes.py) copied the shader library to
a temporary directory and patches switches into that copy. During that A/B, the shipped translator,
chain header and game libraries were untouched. It starts from synthetic SSA IR; decoding,
earlier optimization passes, real shader bindings and game frame scheduling are outside
this experiment. Two shapes isolate the passes: signed integer max reductions and an
unrolled early-exit ladder. Controls have 8, 31, 32, 33, 257 and 600 inputs/levels. The chain
threshold is **32 operations, hence 33 inputs**; the ladder threshold is 32 levels.

The main matrix uses the chain's default `debug=true`; `classic-*` controls also translate
257-element shapes with `debug=false`. Eleven switch combinations include all eight
combinations of `inline`, `chain`, `ladder`, plus controls disabling all AST propagation.
Identical MSL shares one compile measurement. Compile times are serial, best of three,
with the chain's Mac flags and depth 1024; AIR size is an intermediate artifact, not final
AGX code size. Default parser-limit acceptance is checked separately.

Hardware: Apple M1, macOS 26.7.3, Xcode 27.2, Metal 32023.922, .NET 10.0.404. GPU execution
covers the two 257-element shapes in `debug=true`, both `-O1` and `-O2`, and all eleven
switch combinations. Each dispatch has 1,024 invocations in groups of 32. Invocations
share only read-only inputs and write disjoint output slices. Every word, including
untouched inputs and output guards, matches the CPU reference after every sample.
Successive dispatches have a buffer barrier. The checks include signed extrema and ladder
limits 0, 1, 31, 32, 128, 256 and 257. The 600-element shapes are compile/depth checks only.

An initial experiment launched each timing case in a separate process; identical-source
controls varied enough to invalidate small claimed wins. The final runner loads all 22
pipelines for a shape before timing, warms each three times, then rotates and reverses
pipeline order across 31 samples. Each sample has 20 dispatches. Times below include
command-buffer and barrier cost divided by dispatch count; they are synthetic dispatch
measurements, not isolated ALU costs or game frame times. `-O2` is a GPU control here;
its offline compile cost and game coverage have not been evaluated.

### Results

All four test methods passed in 47.6 seconds, including exact GPU readback. The separate
Mac/iOS bracket-depth checks passed all three tests. Full tables:
[compile/depth results](direct-metal-brackets-compile.tsv) and
[GPU results](direct-metal-brackets-gpu.tsv).

| Shape | Passes disabled | MSL lines | Bracket depth | AIR bytes | Compile s | GPU -O1 µs | GPU -O2 µs |
|---|---|---:|---:|---:|---:|---:|---:|
| chain257 | none | 536 | 12 | 10,704 | 0.065 | 5.444 | 5.456 |
| chain257 | chain | 536 | 259 | 10,704 | 0.063 | 5.358 | 5.375 |
| chain257 | inline | 1056 | 4 | 10,720 | 0.067 | 5.483 | 5.492 |
| chain257 | inline, chain | 1056 | 4 | 10,544 | 0.068 | 5.385 | 5.335 |
| ladder257 | none | 1850 | 14 | 24,576 | 0.087 | 36.054 | 35.842 |
| ladder257 | ladder | 2082 | 262 | 18,608 | 0.082 | 34.550 | 34.550 |
| ladder257 | inline | 2868 | 13 | 24,624 | 0.090 | 36.121 | 35.692 |
| ladder257 | inline, chain, ladder | 2604 | 261 | 18,608 | 0.088 | 35.135 | 35.156 |

The deepest disabled shapes also pass with the shipped depth flag: chain600 reaches
602 brackets and ladder600 reaches 605; neither passes at the default limit. The then-enabled
passes reduced those depths to 13 and 47. This establishes coverage through these shapes,
not an unlimited bound or coverage of every shape a real game can generate.

### What each pass earns

- **Expression propagation:** reduces source statements substantially, but no GPU win is
  established here. In the shipped debug mode, switching off the Metal extension disables
  AST expression propagation altogether. In `debug=false`, classic propagation remains:
  disabling the extension and chain balancing still leaves the 259-deep max expression.
  The earlier blanket claim that switching off the extension never changes nesting came
  from a fixture using the wrong debug mode. Retain the distinction in any removal trial.
- **IntegerChainBalance:** genuinely fixes default parser-depth acceptance, but earns no
  compile-reach advantage with the existing depth flag on these fixtures. For chain257,
  disabling it leaves the same AIR byte count and changes the GPU median by less than
  0.1 µs, within identical-source control variation. At 600 inputs AIR size is also unchanged.
  There is no demonstrated performance reason to keep it on this evidence alone.
- **IfLadderFlattening:** fixes default parser-depth acceptance independently of propagation.
  With the depth flag, disabling it reduces ladder257 AIR by 5,968 bytes (24.3%) and its
  measured `-O1` median from 36.054 to 34.550 µs (4.2%). The direction is similar at `-O2`,
  but identical-source controls also vary there, so this is not a robust optimization-level
  conclusion. At 600 levels, flattening compiles faster in this run (0.144 versus 0.169 s)
  while increasing AIR from 40,640 to 54,128 bytes. It has a real source-depth benefit and
  a mixed cost; it is the first removal candidate to test on games.

The historical A/B above is preserved as the rationale for removing ladder flattening.
The active fixture now has six settings for the two retained passes and full propagation
controls; it always leaves ladders nested, checks that the 257- and 600-level ladders compile
with the raised limit, and checks their exact GPU outputs including exit boundaries. The
old ladder switch, flattening-threshold checks and default-limit acceptance checks for
flattened ladders are gone. Real shader compile reach and gameplay validation of the
production removal are recorded separately below; synthetic timing is no game speedup claim. Shared-use chains, non-max integer
operators, floating-point exclusions, divergent lanes and iOS
execution remain outside the semantic coverage of this fixture. Pure-ALU CSE has not yet
been A/B tested; theoretical overlap with Metal's optimizer is not a measured result.

Run the current post-removal regressions from the repository root (this no longer regenerates
the historical ladder-on rows in the archived tables; output paths are optional):

```sh
DMSH_TEST_GPU=1 DMSH_BRACKET_REPORT=/tmp/bracket-eval.tsv python3 dm/gfx/tests/test_dmsh_bracket_passes.py
python3 -m unittest dm.tools.tests.test_shader_pch.BracketDepth
```

Scoped ruff and pyright checks pass. The repository-wide Python lint ratchet reports 43
new-to-baseline findings outside these evaluation files; that check does not pass. Production
removal validation is recorded below; the unrelated prior TOTK regression report does not
validate this change.

### Production removal validation

Removed the `IfLadderFlattening` implementation and its invocation after `LoopExitCohort`.
Rebuilt the universal native translator, updated its lock and regenerated chain
`c7c740c23524`. Tool-lock verification passes. The depth test now asserts the literal
`-fbracket-depth=1024` for Mac, iOS and dryrun, rather than only asserting the two platform
settings agree. No other optimization pass was removed.

The retained bracket/GPU fixture passes all four tests after removing ladder-on switches
and flattening-specific assertions. AST optimizer/call/memory-order GPU checks pass all
five tests; shader-chain and bracket-depth checks pass 31 tests; documentation checks pass
seven tests. The rebuilt native translator passes the code-generation GPU coverage too:
69 of 70 tests passed in the full module run, and the remaining LDTRAM test passed when
rerun with `dm/ios/tools` on `PYTHONPATH` (the first invocation could not import `ios_metal`).
Scoped ruff and pyright pass. The full Python lint ratchet still reports the
same 43 findings outside these changed files, so it remains a failing repository-wide check.

Regression selection: Tears of the Kingdom (`0100F2C0115B6000`) is the only discoverable
local Mac build. It covers this NVN translator's vertex, pixel and compute stages. Impact
analysis of the candidate snapshot marks all NVN shader libraries as broadly reached;
other games, including Ocarina of Time's known deep ladders, are unchecked here.

Ran the full `scripts/regress.py check --baseline HEAD --games 0100F2C0115B6000` against
`e676aae4`. All 28,669 shaders rebuild with no MSL/reflection/variant changes and no new
interface failures; both hosts rebuild. The check returns **ERROR**, because the route's
`<id>_build/run/save` is missing and it stops before smoke/gameplay runs. This is not a
successful full regression or a game timing result. Detailed game findings and report
location are in the [game note](../../dm/games/0100F2C0115B6000/README.md#files-and-shaders).

## 7. Still to confirm

- Whether `main0` / `main0_z` can be one entry with a function constant, and what that does to
  `dm/gfx/tools/pso_offline.py`'s first-function-only workaround.
- The duplicate rate of `.metallib` bytes across keys: never measured, only MSL-text-level
  compile dedup exists.
- `uniform_tests`' real exposure on Direct (the audit calls the shape shared, the exposure not
  measured).
- Which games still reach `dmsh_live.py`'s run-time compile, and what its missing `vs_pad` and
  side libraries cost them.
- Whether `[[max_total_threads_per_threadgroup]]` changes any code at or below 384 threads
  (the current note says it only affects kernels that already fit).
