# Direct Metal shader work plan

This plan follows the [requirements and acceptance criteria](shader_work_requirements.md) and
[the rewrite audit](shader_rewrite_audit.md), which lists every Python shader rewrite with its
Direct Metal status and verdict.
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
2. Audit raster behaviour and generated code in parallel with gameplay timing.
   For cross-pass correctness, compare complete draw sequences and check a
   known output independently of either backend. For lowering changes, require
   decoded GPU readback and native-code measurements with fixed partners.
3. Finish the distant-tree check across a recorded LOD change. Investigate the
   historical GPU page fault on its own reproduction route.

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

## 2. P1 — Verify the tree fix and audit cross-pass behaviour

- [ ] Record a route that crosses a verified LOD boundary. Use traced geometry
  or selected LOD to confirm the transition. Capture consecutive frames with
  the same save, camera inputs, settings, and complete route coverage. Compare
  depth and colour coverage through the transition with a verified reference.
- [ ] Add a GPU regression for paired depth and colour draws. Run both passes
  on the same captured geometry and bindings. Compare the original and fixed
  Direct pairs with both passes on Legacy, then use mixed pairs to localize a
  difference. Read back pre-pass depth and colour coverage and record the
  actual entry points and raster state. Require the original pair to fail the
  coverage check and the fixed pair to pass. Use the 43 observed candidate
  pairs from Slot 1 to select further cases with different vertex programs.
- [ ] Inspect runtime alpha-test,
  alpha-to-coverage, depth/stencil write state, and the selected entry for the
  shaders seen in Slot 1. Extend the GPU checks to alpha-to-coverage, feedback
  variants and read-only EQUAL in both backends. Measure the common opaque and
  feedback paths with the dedicated automatic early entry.
- [ ] Audit other raster contracts that a successful pipeline link cannot
  verify. Start with interpolation and provoking-vertex rules on shared
  varyings, depth exports and sample masks on fragment variants, and tests
  against a depth texture written by an earlier pass. Use a known-answer GPU
  fixture for each so agreement between the two backends also has a check.

## 3. P1 — Finish the seen-set AGX comparison

- Recover the historical 17,334-key list and both named archives, or identify
  their provenance from preserved artifacts. The game note records 16,193
  decoded keys and 1,141 unmatched pipelines in the later report. The local
  requested list and an archive are currently missing. With the original list,
  run `compare_agx.py --keys-file` for the acceptance report. Keep any progress
  on the current 42,847-key map outside those historical totals.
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
- Measure the four-word bounded storage read change on the same GPU workload,
  holding the vertex partner and fragment pipeline state fixed.
- Classify the remaining native expansion in terrain kernel `63c503a42355558a`
  after the private wide-access lowering change. For further edits, keep
  `LDL` and `STL` width in IR and reuse the decoded alignment, lane order,
  adjacency, and overlapping-access fixtures.

## 5. P2 — Measure matched gameplay and close the work

- Repeat the isolated `dm_pool_mark` GPU A/B with matched output and per-frame
  draw, dispatch, and pass counts. Alternate `DM_NVN_POOL_MARK_SKIP=ab` phase
  orders on the same host and stamped archive. Fix the save, input route,
  render scale, prewarm, cache, and mesh settings. Exclude pipeline setup and
  periodic discovery probes from the timing window.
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
