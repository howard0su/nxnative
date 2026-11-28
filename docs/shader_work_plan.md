# Direct Metal shader work plan

This plan follows the [requirements and acceptance criteria](shader_work_requirements.md).
The GPU fault, foliage flicker, and seen-set comparison have independent evidence
gates. Establish the gameplay routes first. Use the existing AGX report to guide
the compiler experiments, and schedule bulk compilation outside timing runs.

## Current priority

The performance and code quality work can proceed in parallel. Keep bulk shader
compilation outside gameplay timing runs.

1. Measure warmed gameplay on a recorded route with matched output, draw and
   dispatch counts, and shader coverage. Use pass-level GPU times to select
   performance work and report compilation hitches separately. Prioritize
   shaders that execute in the measured route.
2. Use the existing compiler evidence to start cleanup and incorporate gameplay
   measurements as they become available. Preserve guest semantics and require
   readback for lowering changes. Keep the historical GPU page-fault investigation open
   with its existing evidence and reproduction criteria.
3. Keep foliage diagnosis separate from performance. The sword-triggered grass
   disappearance passed its replay check after restoring the missing compute
   shader. Use the nearby flower replay and capture the distant-tree case at
   the affected camera distance.

## Rebase on `origin/main`

- [x] Finish validating the local compiler, test-harness, and documentation
  changes before starting the rebase. Complete the local chain build, compare
  its stamped library against the prior chain, and verify that the rebuilt
  host loads the candidate library on the recorded Ocarina of Time route.
  See the full unordered-comparison build in the
  [Ocarina of Time game note](../dm/games/0400486024DEC000/README.md).
- [x] Rebase the shader work on `origin/main`. Reconcile the FP16 rounding ABI
  first, then verify the affected lowering and GPU readback fixtures against
  that ABI.
- [ ] Make `dm_pool_mark` the first isolated Ocarina of Time GPU A/B. Use
  `DM_NVN_POOL_MARK_SKIP=ab` with the same Direct Metal host and stamped shader
  archive across phases. Repeat with the phase order inverted. Fix the save,
  input route, render scale, prewarm, cache, and mesh settings. Check the
  captured output and per-frame draw, dispatch, and pass counts before
  comparing warmed GPU times. Exclude pipeline setup and periodic discovery
  probes from the timing window. The first reversed-phase pair finished with
  different screenshots and workloads. See the pool mark phases in the
  [Ocarina of Time game note](../dm/games/0400486024DEC000/README.md).
- [x] Verify the prewarm, cache, and mesh host changes during the rebase.
- [x] Once the merged source is settled, rebuild `dmsh_xlate`, update
  `dmsh_chain.lock`, and regenerate `dmsh_chain.h` from that source. Rebuild the
  stamped shader libraries and host. Confirm that each validation run loads
  the archive for its host's chain and profile inputs. The Mac runs loaded
  chain `28a7cec35f49` with profile inputs `090ee23b4f45`.

## 0. Pin the inputs

- Record the host revision and build settings, Direct profile and chain, archive
  identity and stamp status, GPU, OS, SDK, and Metal tools. The local Mac matches
  the historical M1, macOS 26.7.3, and Xcode 27.2 setup. Check that the selected
  inputs still exist and that there is space before mounting, building, or
  capturing. Keep new saves, captures, checkpoints, and binaries in the game
  work area.
- Preserve the original save and report. Start each run from a separate save
  copy. Record the route, stop condition, shader misses, and archived outputs in
  a run manifest. Keep the historical partial archive for reproducing the launch.
  Use matching stamped archives and verify route coverage for acceptance runs.

## 1. P0 — Isolate Ocarina's first GPU page fault

- Start with the historical log and frame TSV around fence `194735`. Match any
  macOS GPU event by timestamp. Try the slot 00 launch from the requirements and
  the shorter slot 1 and 2 candidates. Record the first route that reproduces the
  same class of fault using `DM_REC`, then confirm it from a fresh save copy
  using `DM_KEYS=@<file>` and the same `DM_DETCLOCK` setting. The original playtest
  has no input recording. If no candidate reproduces the fault, record the
  routes and stop points and keep this acceptance gate open.
- Correlate the failing submission with individual draws or dispatches using
  targeted pass dumps and captures. Use `DM_RES_CHECK=1` in a separate run and
  compare bound resource ranges, residency and lifetime, and shader-computed
  addresses or output indices. Trace the bad value to its producer using the
  captured state and guest disassembly. Treat historical mesh and subgroup
  findings as leads. Track the later hang separately if it reproduces on its own.
- Build a focused regression that fails on the original code and passes with
  the root-cause fix. Replay the route repeatedly with matched baseline and
  candidate coverage and verify that the fix goes past the original failure
  point without a page fault, hang, GPU revocation, or lost draws.

## 2. P1 — Diagnose distant-tree flicker

- Record a route that holds the camera steady at the affected distance and then
  crosses the LOD boundary. Fill route shader misses first. Capture consecutive
  frames on both builds with the same save, camera, inputs, and settings. Use a
  console capture or a validated rendering path as the reference.
- Match the affected foliage draws and compare color and depth coverage, mesh
  outputs, and selected LOD across the flicker. Trace the first divergence to
  its producer. Verify the fix at the original distance and through LOD
  transitions, with intact coverage and depth. Keep separate evidence for the
  GPU fault even if some foliage keys appear in both investigations.

## 3. P1 — Finish the seen-set AGX comparison

- Start by auditing the existing local `agx-seen-59a7ec7c1c7c/` report. It lists
  15,997 comparisons and 1,337 unmatched pipelines (948 pixel, 369 mesh, 20
  task) against the 17,334 requested keys. Use the candidate's
  `requested-keys.txt` with `compare_agx.py --keys-file` for this report. Without
  that filter the tool inventories the full 42,847-key map.
- Verify the report inputs and spot-check compute, vertex/pixel, and mesh/task
  pipelines. Establish the source archives, target, SDK, pair tables, decoder,
  and script revision before reusing checkpoints. Retry unmatched keys with
  observed pipeline contexts where available, using explicit overrides when
  needed. Give every key a final outcome and preserve per-side details for
  missing libraries, compile failures, and decode failures.
- Separate decoded results from matched configurations and decoded results
  with changed configurations. Verify partner identities and library bytes
  even when partner labels match. Hold partner bytes, pipeline state, and
  compiler settings fixed when isolating a change in one stage.
- Publish JSON, TSV, and Markdown with exactly one row per requested key,
  totals reconciled by stage and outcome, instruction and byte counts, native
  byte identity, mnemonic and MSL signal deltas, and ranked leads. Report
  unresolved keys explicitly. Use matching configuration results for the
  headline totals and label changed configurations separately.

## 4. P2 — Audit guards and attribute native expansion

- Inventory all mapped shaders and record coverage gaps by stage. Start with
  small shaders and recurring checks from the AGX report. For each case,
  record the guest opcode or input contract, the proof or ABI requirement, a
  negative control, and the helper disposition. Measure actual native changes
  and require decoded GPU readback for every proposed removal.
- Read the generated MSL for shaders in the measured hot passes. Trace operands
  and control flow around repeated work, then isolate one edit with the same
  pipeline partners. Record byte-identical native controls so source cleanup
  can be evaluated separately from GPU optimizations.
- Reuse the current `FSWZADD` fixtures after checking their coverage. Exercise
  uniform selectors at all four lane positions, mixed selectors, and values
  that distinguish the guest's multiply/add behavior from a folded form,
  including NaNs and signed zero where applicable. Compare the emitted code
  against a matched native control before changing the lowering.
- Use decoded single-op fixtures with matched controls to isolate private
  wide accesses. Keep `LDL` and `STL` width in IR. Compare the current copy
  emission with valid word accesses using only proven alignment. Check lane
  order, adjacent words, overlapping scalar/wide accesses, and immediate and
  computed addresses. Repeat with only that emission changed in terrain
  kernel `63c503a42355558a`. Record native instruction and byte deltas on
  available relevant targets and distinguish offline ISA from on-device
  readback. Classify remaining expansion as necessary, avoidable, or unresolved.

## 5. P2 — Measure matched gameplay and close the work

- Use a recorded gameplay route or valid replay that exercises the changed
  lowering. Confirm output parity and matched draw and dispatch counts before
  timing. Alternate warmed baseline and candidate runs with the same save,
  route, settings, shader coverage, and GPU. Record median and tail GPU times,
  run-to-run spread, and compilation- or miss-affected frames. If the terrain
  kernel is absent from the route, find a route that dispatches it or leave
  that gameplay result open.
- Run the comparison, chain, documentation, and Metal codegen test commands
  in the requirements. Record actual GPU readback coverage and any skips.
  For chain changes regenerate `dmsh_chain.h`, rebuild and stamp the affected
  test profiles, and rebuild the hosts. Use `scripts/regress.py impact` to
  choose the five local games most likely to be affected for
  `scripts/regress.py check --games`, with a smaller set when the reach is
  narrow. Record the selection and report.
- Put Ocarina findings in the [game note](../dm/games/0400486024DEC000/README.md)
  and general fixes in the relevant [reference entry](reference/README.md).
  Regenerate the symptom index for new general findings. Close each item
  against its recorded evidence. Keep the audit open for uncovered
  correctness, native code, or gameplay performance criteria.
