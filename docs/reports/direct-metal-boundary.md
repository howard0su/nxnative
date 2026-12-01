# Direct Metal: where our work ends and Metal's compiler begins

This audit follows the current Direct Metal route (`metal_direct`, the default when a
profile omits that key): Maxwell/Ampere instructions → the Ryujinx fork's IR → typed
structured IR → MSL → Metal libraries and pipeline archives. Reviewed on 2026-12-01 at
`d0e2a0da`, shader chain `c7c740c23524`; the later runtime-source host fix below is based on `0a3bb6f1`. The legacy SPIRV-Cross route is mentioned only
where it explains an existing measurement or a mistaken comparison; its rewrite inventory
is [documented separately](../shader_rewrite_audit.md).

Source inspection establishes what a pass does and where it runs. A synthetic experiment
establishes behavior for its inputs. Neither alone establishes game performance or makes
a pass safe to remove. The historical bracket experiment is in [section 6](#6-measured-bracket-pass-evaluation);
additional checks from this review are in [section 7](#7-additional-validation).

Three questions guide the audit:

1. Does lowering discard guest semantics or binding information that the later compiler needs?
2. Does the proposed transformation preserve guest behavior, or deliberately approximate it?
3. Is the work local to a shader, or does it require pipeline, cross-shader or runtime state?

These questions suggest where a change belongs. They do not prove that an IR optimization
is redundant simply because Metal also has constant folding, CSE, inlining or scheduling.
Such a pass can affect later translator matches, code size and compiler cost. Removal
needs an A/B comparison with correctness checks. Register allocation and instruction
scheduling remain the backend's decisions; source-level changes cannot claim an occupancy
or spill improvement without corresponding evidence.

## 1. What the route is today

### IR and pass order

The route uses the fork's `IntermediateRepresentation/` operations/basic blocks and
`StructuredIr/` AST. It has no separate nxnative IR or SPIR-V intermediate on the Direct
path; the fork does contain nxnative-specific operations, passes and typed metadata.

The order in [TranslatorContext.cs](../../dm/third_party/ryujinx/src/Ryujinx.Graphics.Shader/Translation/TranslatorContext.cs)
and its callees is:

1. Build the CFG, dominance information and SSA. The ray-tracing path has additional
   processing and does not take every ordinary-shader step below.
2. `Optimizer.RunPass`: `XmadOptimizer`, iterative folding/simplification/copy propagation/
   dead-operation and branch elimination; conditional `DirectCbeWrites` processing;
   `GlobalToStorage`; bindless resolution, fragment-coordinate matches and `DoubleToFloat`
   where applicable; then another optimization loop. This is interleaved processing,
   rather than one independent run of each item in a flat list.
3. [TransformPasses.cs](../../dm/third_party/ryujinx/src/Ryujinx.Graphics.Shader/Translation/Transforms/TransformPasses.cs):
   `TensorPass.Prepare`, `DrawParametersReplace`, `ForcePreciseEnable`,
   `VectorComponentSelect`, `TexturePass`, `SharedStoreSmallIntCas`, `SharedAtomicSignedCas`,
   `ShufflePass`, `TensorPass`, `IntegerChainBalance`, `VertexToCompute`, `GeometryToCompute`.
4. Late dominance-scoped `Optimizer.EliminateCommonExpressions` for non-ray-tracing
   functions. `SharedMemoryFence.RunPass` runs after these per-function passes, once all
   functions are available. It is not an earlier entry in the transform list.
5. Resource array-type unification and Direct vertex-input type inference, then
   `StructuredProgram.MakeStructuredProgram`:
   `GotoElimination` → `LoopExitCohort` → `AstOptimizer.Optimize`. The Metal expression
   propagation option is enabled here; its effective behavior also depends on debug mode.
6. [MetalGenerator.cs](../../dm/third_party/ryujinx/src/Ryujinx.Graphics.Shader/CodeGen/Metal/MetalGenerator.cs)
   emits MSL and typed reflection, including its atomic-loop matches, bounds/loop-budget
   proofs, typed outputs and tile-read variants. Some of these are analyses or emission
   choices, rather than standalone optimization passes.

`IfLadderFlattening` was removed in chain `c7c740c23524`. The source keeps ladders nested
and compiles with `-fbracket-depth=1024`.

### Offline compilation and runtime exceptions

[finish_direct](../../dm/gfx/tools/dmsh_build.py) consumes the translator's MSL and typed
reflection, without SPIRV-Cross or the legacy `dmsh_rewrite.py` pipeline. Native task/mesh
stages still have Python MSL composition through `dmsh_meshstage.direct_stage`; “no legacy
rewrites” does not mean that no Python code touches any Direct MSL.

The standard offline commands use `-O1`, `-fpreserve-invariance`, `-fwrapv` and relaxed math
mode on both targets, with each platform's deployment target. Both offline library compile paths
add exactly `-fbracket-depth=1024`. The optional Mac source-cache loader now sets the same
limit through a guarded runtime hook (see section 7); other source-based helpers have
separate compile options. See [dmsh_chain.py](../../dm/gfx/tools/dmsh_chain.py) and
[ios_metal.py](../../dm/ios/tools/ios_metal.py). `-Os` and `-O2` are accepted by the current
compiler, but are experiments, not production tiers.

A shader's source unit is compiled per requested target. When needed,
`dmsh_side.cut` splits that compiled library into base `_b` and selected side libraries:
`_bx` for alpha/typed output, `_bf` for tile read, `_bp` for pulling and `_bv` for shadow
inputs. These are conditional products, not five libraries emitted for every shader.
`pso_offline.py` separately compiles eligible pipeline bases with `metal-tt`.

Runtime work is broader than function-constant and Metal 4 base specialization:

- The host loads archives where available, specializes functions and bases, and creates
  complete pipelines for paths or states those archives/bases do not cover.
- The Mac's [dmsh_live.py](../../dm/gfx/tools/dmsh_live.py) can translate submitted NVN1
  vertex/pixel stages using the offline chain. It accepts a cache hit as well as a build.
  With `DM_NVN_RUNTIME_SOURCE=1`, it requests `.runtime.metal` and the host compiles that
  source using `newLibraryWithSource`.
- Diagnostic overrides compile MSL from source, and `host_msl.m` has a source fallback
  when an embedded host library is unavailable or rejected.

Thus “nothing compiles from source at runtime” is false. These exceptions do not imply
that every packaged game shader is translated during play. Actual exposure requires logs
or a run of the relevant game and configuration.

### Keys, paired interfaces and payload sharing

- Shader identity is `sha256(key_ctl(control) + code)[:16]`, not universally a fixed
  `control[:0x880]`. `shader_split.key_ctl` handles NVN1 control length/profile masking and
  the shorter normalized NVN2 control header. Translation-cache keys additionally include
  profile/rule/pair dependencies; Metal compile-cache keys include source and compiler identity.
- The runtime PSO key is `pso_skey`. Metal 4 base pipelines leave selected state open for
  specialization; key normalization removes state only where the host proves it irrelevant.
- MSL entry points and function constants encode shader variants: depth convention,
  tile input/output mappings, alpha, logic, typed outputs, blend/border/pool controls and
  compiler workarounds. The exact entries depend on stage and shader features.
- Direct vertex padding exists. `build_job` unions paired pixel inputs into
  `metal_required_varyings`; the accessor passes the mask to the generator, which adds
  missing outputs and initializes their default `(0,0,0,1)` value. An empty legacy `vs_pad`
  reflection field does **not** show a Direct coverage gap.
- Cross-key payload sharing already exists. The content-addressed shader cache supplies
  blob IDs to `publish_library`; `shader_lib.write(..., share=...)` gives aliases the same
  image `(offset,size)` range. `subset` preserves existing shared ranges. This does not
  promise that two differently named but semantically equivalent libraries have identical
  bytes, or that every host function/pipeline object is deduplicated.

## 2. Item by item

“Keep” below means that the implementation carries an identified semantic or integration
responsibility. It is not a claim that every emitted operation is optimal.

| Item | Verified state | Assessment and remaining evidence |
|---|---|---|
| Goto/state-machine structuring and subgroup-aware loops | `GotoElimination`, `LoopExitCohort`; used before MSL generation | Keep correctness coverage; later LLVM passes do not replace the guest-CFG conversion contract |
| Types and signedness | Unsigned-bit integer arithmetic, typed inputs/outputs, guest FP corrections | Preserve ISA behavior; these are more than cosmetic type cleanup |
| Single-use expression propagation | `inlineLocalMetalExpressions`; debug=true and debug=false differ | Source reduction is measured; a game GPU benefit is not established by the bracket fixture |
| Integer chain balancing | Regroups eligible single-use integer chains of at least 32 operations | Existing depth flag covers the tested unbalanced forms; no demonstrated runtime benefit in that fixture |
| Ladder flattening | Removed in chain `c7c740c23524` | Retain depth flag and deep-ladder compile/output regressions; no game speedup claim |
| Late CSE | Pure ALU keys plus fragment input/read-only support-buffer loads | The integer fixture in section 7 is redundant after Metal optimization; FP/load/cross-block and game cases remain open |
| Address/layout and binding facts | Typed binding resolution, fixed uniform extents, tile-read specialization, tensor lowering | Keep semantic facts; the tile function constants are not a general block-linear-deswizzle optimization |
| Bounds and loop-budget reduction | Removes checks only when translator/host bounds prove them unnecessary | Keep proofs and failure-path tests; isolated overhead is not measured by merely counting MSL checks |
| CAS loop to native float atomic | `FindFloatAtomicAdds` recognizes supported FP32 storage/global loops | Correctness/performance lowering with an existing fixture; packed-half, threadgroup and some pool forms remain loops |
| Encoded packed-half arithmetic | Eligible Maxwell/Ampere half instructions emit native half arithmetic | Preserve ISA rounding. This is separate from changing an FP32 guest instruction to FP16 |
| Additional FP32 approximation | No general opt-in FP32-to-half downgrade | Reduced-precision/contraction policy and relaxed math already exist; MUFU/transcendental lowering is implemented, not an entirely missing feature |
| Bounded reads/selects | Direct has typed lowering for the semantic forms covered by the legacy rewrites | Validate representative memory ordering/bounds cases; a legacy text rewrite is not proof of the Direct implementation |
| Repeated uniform equality tests | Legacy `uniform_tests` inserts volatile reads; `finish_direct` does not call it | Direct's susceptibility to the same switch/compile-time problem still needs a representative Direct fixture; it is not an implemented Direct optimization |
| State as function constants | Typed/alpha/logic, tile mappings and other conditional variants exist | Keep. The historical 34–36% compile-cost measurement is for the shared-unit work documented in `dmsh_side.py`, not a new whole-Direct benchmark |
| Cross-key library deduplication | Already implemented through cache blobs and image sharing | The local image census confirms it; remove the proposal to implement it from scratch |
| `main0` / `main0_z` | Two depth-convention entries; host selects by depth mode | A function-constant replacement is an untested design proposal, not a confirmed saving or automatic fix for the first-function archive workaround |
| Offline archives/prewarm | `.mtl4a` bases, manifests/user lists, runtime fallback | Keep; `rest_pairs.tsv` and logs identify uncovered paths. Not all pipelines are precompiled |
| Compile tiers | Production uses one `-O1`; section 7 probes six real sources at `-O1/-O2/-Os` | No tier adopted. Need pipeline/native/GPU and compile-cost evidence on the shaders that matter |
| Runtime compilation | Mac NVN1 vertex/pixel path; optional runtime source; diagnostics/fallbacks | Live jobs have empty pair lists, so no paired-interface padding; generated side artifacts are copied, not categorically absent |
| Inlining attributes | Direct stage body is normally `inline`; tile-read bodies and native HMMA have explicit `always_inline`; subgroup helpers and FP32 atomic workaround use `noinline` | Do not apply legacy `dmsh_side.vs_unit`'s “always-inline vertex wrappers” or its 24/52 capture measurement to all Direct bodies |
| Math flags | Relaxed math plus invariance/wrap behavior, not a production `-ffast-math` flag | Preserve explicit NaN/infinity semantics; flag changes need targeted special-value and game checks |
| Threadgroup-size attribute | Emitted where local size exceeds the current 384-thread floor | Tested pipeline-legality rule. It is not an allocator/occupancy measurement |

## 3. What overlap with Metal's optimizer establishes

Late CSE, propagation and algebraic reassociation overlap familiar compiler optimizations.
Overlap is a reason to run an experiment, not evidence that a specific compiler invocation
recovers the same result. Section 7's deliberately repeated integer arithmetic does converge
to the same optimized LLVM functions and byte-identical libraries without our ALU CSE.
That result is narrower than “all ALU CSE is useless.”

Earlier folding and simplification also support `GlobalToStorage`, bindless resolution,
`DirectCbeWrites` and compile-time extents. They may additionally affect runtime code or
compile cost; this audit has not proved that their only value is metadata. Removing them
without preserving their consumers' inputs would not isolate their optimization value.

The fork also contains tensor-specific layout/operation transformations, component-select
lowering and other instruction-oriented logic. A keyword search cannot establish that it
has “no vectorization or scalar packing.” No independent register allocator or instruction
scheduler was identified in this route; register pressure still needs native profiling.

## 4. Remaining experiments, in priority order

1. **CSE on real affected shaders.** Use separate temporary translator copies for ALU-only,
   load-only and complete CSE disablement; compare source/reflection, compile reach,
   specialized native pipelines and GPU output/time. Include dominance boundaries and
   FP special values. Keep production unchanged until those checks justify a removal.
2. **Direct uniform-test exposure.** Reproduce the problematic repeated-uniform-compare
   shape through Direct and inspect optimized IR/pipeline compile cost. The existing
   legacy test confirms that rewrite's purpose, not Direct's exposure or a port's benefit.
3. **Compile tiers.** Size quantiles and first-use order are selection hints, not hotness
   measurements. Manifest order records first use, not execution frequency or GPU cost.
   Profile real workloads before assigning hot/cold tiers; retain the known `-O1`
   protection against pathological `-O2` control flow.
4. **Depth entry consolidation.** Prototype one entry plus a depth-mode constant only if
   it preserves positions/invariance, archive lookup, function constants and runtime keying.
   Measure archive/library size and specialization cost; do not assume the workaround vanishes.
5. **Precision/approximation.** Native half ISA lowering stays distinct from a deliberate
   FP32 semantic downgrade. Any new approximation needs an explicit supported contract,
   appropriate opt-in, special-value tests and golden-frame/game GPU measurements. No
   FP32 downgrade is implemented or proposed as a production change in this review.

Cross-key image deduplication and ordinary Direct paired-output padding are already
implemented. They are not work items to add based on the old report.

## 5. How to interpret the evidence

- **Source/reflection:** establishes emitted shapes and binding/interface changes. Shorter
  source alone establishes no native/GPU improvement.
- **AIR / optimized LLVM:** shows front-end changes. AIR/metallib file size is not a native
  instruction count, spill count or occupancy metric. Identical complete library bytes are
  stronger equivalence evidence for that build, but do not validate untested guest inputs.
- **Native pipelines:** `scripts/compare_agx.py` can compare archive code; its decoder and
  architecture must match. It does not derive register pressure or runtime cost from mnemonic counts.
- **GPU timing:** alternate matched variants with warmups and identical-source controls.
  Command-buffer timing includes dispatch/barrier overhead. Use game pass/frame measurements
  to establish a game gain; a synthetic dispatch median is not a frame-time prediction.
- **Regression/replay:** use `scripts/regress.py check` for games and capture replay for the
  replay layer. Compare changed screenshots and precision-sensitive behavior directly.
  A missing save, missing capture, unsupported GPU or skipped test is unknown coverage.
- **Compiler policy:** the recorded Odyssey example is **25 minutes / 17.3 MB at -O2** versus
  **31 seconds / 1.3 MB at -O1**, as stated in `dmsh_chain.py`. The old report reversed that
  direction. It does not justify a blanket switch to `-O2` or prove behavior on other shaders.

## 6. Measured bracket-pass evaluation

Historical A/B, 2026-12-01, before removal: no measured speed benefit justified the three
then-enabled passes on the synthetic shapes. The two bracket passes do keep source inside Metal's default parser
limit, but the chain already raises that limit and every tested variant compiles with
that flag. Ladder flattening costs more AIR and trends slower here. Ladder flattening and its dedicated A/B switches/assertions were subsequently removed. Integer-chain balancing and propagation
remain. The flag is still exactly `-fbracket-depth=1024` on Mac and iOS. Game measurements
remain necessary before claiming a game speedup.

### Method and controls

The pre-removal version of [the harness](../../dm/gfx/tests/test_dmsh_bracket_passes.py) copied the shader library to
a temporary directory and patched switches into that copy. During that A/B, the shipped translator,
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
  a mixed cost in that historical experiment; game timing after its removal remains open.

The historical A/B above is preserved as the rationale for removing ladder flattening.
The active fixture now has six settings for the two retained passes and full propagation
controls; it always leaves ladders nested, checks that the 257- and 600-level ladders compile
with the raised limit, and checks their exact GPU outputs including exit boundaries. The
old ladder switch, flattening-threshold checks and default-limit acceptance checks for
flattened ladders are gone. Real shader compile reach and gameplay validation of the
production removal are recorded separately below; synthetic timing is no game speedup claim. Shared-use chains, non-max integer
operators, floating-point exclusions, divergent lanes and iOS
execution remain outside the semantic coverage of this fixture. This bracket experiment
did not test pure-ALU CSE; a separate integer CSE check is now recorded in section 7.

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

## 7. Additional validation

The initial review changed documentation and added aggregate validation data; its
experiments used temporary source copies and separate outputs. The subsequent runtime-source
fix changes the Mac host compile options as documented below. The translator, offline
shader flags and shader chain remain unchanged. Raw generators,
selected game sources and binary artifacts are under the game's NSP work folder;
[the JSON results](direct-metal-validation.json) contain safe counts, hashes, sizes and times.
Hardware/tool versions match section 6.

### Image sharing and compile levels

The complete local TOTK image was checked by hashing every distinct metallib range and
comparing content groups with index ranges. Every identical-payload group already shares
one range. The claim that image deduplication was missing is therefore false both in
source and in this image. Scope and measurements are recorded once in the
[game note](../../dm/games/0100F2C0115B6000/README.md#direct-metal-compiler-boundary-audit).

Six real sources, P50/P90 by source size per stage, also completed a balanced three-round
`-O1/-O2/-Os` compile/link probe. O2/Os gave small library-size reductions with higher
median compile/link times here. This establishes that these compiler modes accept those
sources; it establishes no native/GPU/game performance gain. No production tier was changed.

### Pure-integer CSE control

A temporary copy of the shader library ran the real late CSE pass on a straight-line SSA
fixture. It repeats `((x + y) * (x + y)) XOR x` 32 times and stores each result plus its
output index. The inputs are dynamic uint32 words, including wrapping arithmetic; 1,024
invocations have disjoint output slices. ALU-only, load-only and complete CSE disablement
were selected only in that copy. The fixture has no eligible fragment/support-buffer
loads, so the load-only switch is an identical-source control, not a test of load CSE.

| Setting | MSL bytes | AIR bytes | Metallib bytes | GPU O1/O2 median µs |
|---|---:|---:|---:|---|
| CSE on | 4,433 | 4,800 | 4,747 | 3.252/3.262 |
| ALU CSE off | 9,108 | 4,800 | 4,747 | 3.250/3.252 |
| load CSE off (control) | 4,433 | 4,800 | 4,747 | 3.250/3.256 |
| all late CSE off | 9,108 | 4,800 | 4,747 | 3.260/3.250 |

All eight complete metallibs are byte-identical (SHA-256 recorded in the JSON); optimized
LLVM function bodies also match. Each timed sample checks every input/output/guard word
against the CPU reference: 2,099,200 words, three warmups and 31 interleaved samples per
pipeline, with 20 barrier-separated dispatches per sample. All checks passed. The roughly
3.25 µs medians include dispatch/barrier overhead and show no useful difference between
identical libraries. This confirms compiler redundancy for these repeated integer trees;
it does not cover FP arithmetic, branching/dominance boundaries, load CSE, later translator
matches or real game shaders. The production CSE pass remains enabled.

### Direct paired-output padding

A synthetic decoded vertex program that writes no user varying was translated with
`metal_required_varyings = 1 << 7`. Its typed output includes `user(locn7)`; generated
context initialization sets xyz to zero and w to one. The source compiled on both Mac
and iOS. `metal-tt` linked it to a fragment shader reading locn7 into a 27,888-byte g13g
pipeline archive. A Direct geometry-capture GPU run checked 864,001 conditions across
6,000 vertices, including the actual padded locn7 values, with zero failures. This verifies
the implemented typed padding path; it does not fill the live compiler's empty pair list
or certify every real pipeline interface.

### Runtime-source parser limit

The initial public-source-API probe used language 4.0, invariance and relaxed math. A
64-parenthesis control compiled and wrote the expected word; 300- and 600-parenthesis
sources were rejected with `bracket nesting level exceeded maximum of 256`. The original
report was correct about that baseline failure, but it did not test the runtime's
additional compiler-argument entry point.

**Fixed in the optional Mac loader:** `live_source_configure` checks for the undocumented
`setAdditionalCompilerArguments:` method, then sets `-fbracket-depth 1024` alongside the
existing language/invariance/math settings. The hook accepts cc1 argument spelling, not
the command-line driver's `-fbracket-depth=1024`; the latter returns an unknown-argument
error. A missing hook produces an explicit `MTLLibraryErrorUnsupported`, rather than a
crash or silent fallback to the smaller depth. This is a narrowly contained workaround
for a known source-API limitation. It requires no Xcode installation and performs no
shader rewriting, guard insertion, retry or change to the offline shader chain.

`make -C dm/gfx/tests GAME=0100F2C0115B6000 t_runtime_source` builds the new production-loader
regression. With Metal validation enabled, it passed **107 checks** on this M1/macOS
26.7.3: default-options rejection at 256; base and side source-cache library loads with
64/300/600/1020-parenthesis expressions and correct GPU output; 300/600-level unflattened
ladders with immediate, boundary and full traversal; source-content tags; safe handling
of an unavailable hook; rejection beyond 1024; and propagation of unrelated syntax errors.
The baseline negative probes remain in the JSON as controls; the fixed-loader result is
recorded separately. Other Metal source-based diagnostic/fallback helpers do not use this
loader and retain their own compile options.

The existing library-loader regression passed **737 checks**. The iOS 26 host source
compiled successfully (no device execution), and all eight documentation/environment
tests passed. LLVM 23.1.4 clang-tidy reported no findings in the new test and the same
41 findings across 12 file/check pairs in the candidate and unchanged HEAD. Its ratchet
still fails because the existing `nvn_mtl.m` `unix.cstring.NullArg` count is three,
against two in the stored lint baseline; this change adds no findings.

The full local regression command also rebuilt the baseline/candidate Mac hosts and
compared the existing c7c740c23524 libraries: 28,669/28,669 shaders in both revisions, no
MSL/reflection/variant changes and no interface failures. It returned **ERROR** before
smoke/gameplay because the route's `run/save` is missing. This check is not end-to-end
coverage of a game's live shader submission. Other GPUs/OS versions and future support
for the undocumented argument hook remain unvalidated. Details are in the
[reference entry](../reference/shaders.md#bracket-nesting-past-the-front-ends-256).

### Supporting checks and limits

The following checks completed without skips in the relevant suites:

- Shader-library storage/alias/host-reader tests: 31 passed.
- Shared-unit/library-splitting tests: 7 passed.
- Legacy uniform-test rewrite and Mac/iOS optimized-IR checks: 5 passed. These show the
  plain legacy fixture forming switches and the volatile rewrite preventing them; they
  do not test Direct's problematic-material exposure.
- AST optimizer, Direct graphics interfaces and memory/image GPU checks: 5 passed.
- Exact Mac/iOS/dryrun bracket-depth checks: 3 passed.
- Additional targeted geometry-capture, threadgroup-limit and runtime-compiler command
  wiring checks: 3 passed. Command wiring does not prove that a particular game uses it.

No new gameplay run or golden-frame comparison was made. The existing local TOTK smoke
route still requires a missing save; the prior full check is documented in section 6.
Other Apple GPUs, iOS execution, a real Direct uniform-test blow-up, FP/load/game CSE
removal, and compile-tier pipeline/GPU effects remain unvalidated. The default-options
parser probes above remain negative controls; only the fixed Mac live-source loader has
new depth-1024 runtime coverage. Those limits are not
silently treated as successful checks.

## 8. Still to confirm

- Whether replacing the two depth entries with one function constant is a net saving
  after archive specialization/lookup and runtime compatibility are included.
- Which real shaders change under ALU-only or load-only CSE removal, whether bindings and
  source matches stay correct, and whether their specialized GPU pipelines improve.
- Whether a representative Direct material reproduces the legacy repeated-uniform-test
  compile-time problem; no Direct `uniform_tests` port is established by this review.
- Compatibility of the guarded, undocumented runtime compiler-argument hook on other
  supported macOS versions, and nesting needs of diagnostic source compilers outside the
  live-source loader.
- Which games/configurations use live shader translation or runtime source compilation,
  and whether their missing pair information produces an observed interface problem.
- Whether optimization tiers improve complete pipeline/archive cost and measured game GPU
  time. First-use manifest order and source-size quantiles do not answer that question.
- Whether any additional precision approximation is both explicitly acceptable and useful
  on real workloads. No FP32 semantic downgrade was implemented or validated here.
