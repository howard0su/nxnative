# Direct Metal shader work: requirements and acceptance criteria

What each Python shader rewrite needs in the new backend, one policy at a time:
[the rewrite audit](shader_rewrite_audit.md).

The compiler should produce one native AGX instruction per Maxwell or Ampere
instruction where a semantically equivalent instruction exists. Preserve guest
behavior, not the shape or line count of the generated Metal. See
[the compiler design notes](shader_improvement.md) for the input contract.

1. **P0 — Fix the Ocarina GPU crash.** Reproduce from a copied save on the same
   Apple GPU and OS. Record the input route, host revision, shader chain and
   archive coverage. Start with the first GPU page fault (fence `194735` in the
   `59a7ec7c1c7c` playtest), not the later hang or the GPU access revocation.
   Identify the failing draw or dispatch, the bad address or resource, and the
   operation that produced it. Compare against a baseline with the same route
   and shader coverage; if the first fault and later hang reproduce
   independently, track them separately. **Done when:** a focused regression
   fails before the root-cause fix and passes after it, and repeated matched
   gameplay runs pass the original failure point without a page fault, hang or
   GPU revocation. A dropped draw or a timeout increase is not a fix.

2. **P1 — Fix distant-tree flicker independently.** Use the same save, camera
   and input sequence on both builds. Fill missing shader keys for that route
   before interpreting the picture. Capture consecutive frames spanning the
   flicker, then compare the affected foliage draw's depth and color coverage,
   mesh outputs and LOD selection with a reference. **Done when:** the cause is
   isolated and the fix removes the flicker at the affected distance and during
   LOD transitions, with no new missing coverage or depth artifacts. Seeing
   foliage in a failed GPU submission does not establish a common cause.

3. **P1 — Publish the seen-set AGX comparison.** Compare all 17,334 seen base
   keys between Direct chains `da875eb05c1d` and `59a7ec7c1c7c`, using the same
   GPU target, SDK and pipeline configuration per key. Report which pipeline
   partners changed; hold partners fixed for causal experiments. Deliver
   JSON, TSV and Markdown with counts and bytes, native byte identity, mnemonic
   deltas, changed Metal signals and ranked investigation leads. Report
   missing libraries, unmatched or changed pipelines and decode failures
   separately, by stage. **Done when:** every seen key has an explicit outcome,
   the totals reconcile, and the report distinguishes the seen set from the
   full 42,847-key map. A pipeline candidate is not a successful comparison.

4. **P2 — Audit guards and inline helpers, starting with small shaders.**
   Inventory all mapped shaders and record coverage gaps. For each recurring
   check, record the guest instruction or input that requires it, whether
   legality already proves it redundant, and a negative case where the check
   must stay. Classify each generated helper as removable, required for guest
   semantics or host ABI, or covering multiple operations; measure whether
   removal affects native code. In particular, test uniform-selector `FSWZADD`
   across all four lane positions, with mixed selectors as a control.
   **Done when:** every audited case has an evidence-backed disposition and
   every removal has decoded GPU readback coverage. Moving a check or deleting
   a helper name does not count as removing work.

5. **P2 — Attribute native expansion to specific lowerings.** Use decoded
   single-op fixtures with matched controls, then confirm the result in real
   shaders. For the terrain kernel, isolate private wide access emission from
   the other changes in the archive comparison. Compare the current copy
   against valid word accesses; keep IR width, and do not rely on an unproven
   packed-pointer cast. Cover alignment, lane order, adjacent words and
   overlapping scalar and wide accesses. **Done when:** the isolated change
   preserves readback, its effect on native instruction count and bytes is
   measured on the relevant targets, and any remaining expansion is classified
   as necessary, avoidable or unresolved.

6. **P2 — Measure matched gameplay performance.** Use the same save, route,
   output, host settings, shader coverage and GPU on both sides. Alternate
   warmed runs or replay a valid capture that exercises the changed lowering.
   Report draw and dispatch counts, median and tail GPU times, run-to-run
   variability, and frames affected by compilation or shader misses.
   **Done when:** matched output and workload are verified and the measured
   difference is distinguished from noise. An isolated compute benchmark,
   shader code size or a run with skipped draws does not qualify.

7. **Close only against the evidence.** Link each result to the corresponding
   game note or reference entry. State what was tested and what remains
   uncovered. GPU crash and foliage diagnosis can proceed independently;
   static AGX comparisons can proceed independently of gameplay, but do not
   run bulk compilation alongside a timing measurement. Keep the overall
   compiler audit open until the coverage, correctness, native code and
   performance criteria above are met.

## Local environment and inputs

- Reference machine: Apple M1 (`applegpu_g13g`), macOS 26.7.3 (25G342),
  Xcode 27.2 (27B52). Run commands from the repository root. Ocarina title
  `0400486024DEC000`, game build `v131072`.
- The existing local build root is `$HOME/0400486024DEC000_build`. Use
  `extract/v131072/RomFS.img`, `patched_v131072/`, `font/`, and `shader/pkg/`
  from that root. Keep game data, saves, decoder, captures and generated
  binaries outside Git. Put new run artifacts beside the game build, not in
  the repository; check free space before copying or rebuilding archives.
- The paths below identify the original playtest and report inputs. The
  original playtest directory and its save copy are currently absent from
  the local build root. Restore the inputs before reproducing that launch.
  The preserved game note records the first fault and the shader coverage.
- `final-seen-ab.TCJ42v/profile/0400486024DEC000/` is the Direct profile
  override. `final-seen-ab.TCJ42v/slot-00-direct/save/` seeded the manual
  playtest. Historical slot 1 and 2 runs under the same directory are
  candidates for a shorter repro, not confirmed replays of the latest crash.
- `manual-seen-direct-59a7ec7c1c7c/b-59a7ec7c1c7c.img` has 17,334 base
  shaders and 23,308 variants; `verification.log` records zero build failures.
  It is an unstamped partial build: the host does not consume `c1_full.tsv` or
  `cb_extent.tsv` for it. It missed 717 base keys during manual play. Use this
  archive to reproduce the original configuration, not as a clean correctness
  or performance control. For acceptance use matching, stamped archives or
  explicitly report any remaining coverage limitation.

## Reproduce and inspect the playtest

The following recreates the launch configuration from a fresh save copy. It
does **not** replay the player's movement: no input recording or matched
capture exists for the failing route. Quit when the first GPU fault occurs
or at the run's agreed time limit. Do not overwrite the original save or
restart automatically on failure.

```sh
(
set -e
game=0400486024DEC000
root="$HOME/${game}_build"
hist="$root/final-seen-ab.TCJ42v"
host="$PWD/dm/host/gen/$game/dmhost"
archive="$root/manual-seen-direct-59a7ec7c1c7c"
run=$(mktemp -d "$root/repro-59a7ec7c1c7c.XXXXXX")

make -C dm/host -j4 GAME="$game" "gen/$game/dmhost"
strings "$host" | grep -Fx 59a7ec7c1c7c
test -r "$archive/b-59a7ec7c1c7c.img"
mkdir "$run/temp"
ditto "$hist/slot-00-direct/save" "$run/save"
(
  cd "$run" &&
  env DM_ROOT="$root" DM_ROMFS="$root/extract/v131072/RomFS.img" \
    DM_SAVE="$run/save" DM_TEMP="$run/temp" DM_SAVE_SYNC=0 \
    DM_MSL_DIR="$archive" DM_NVN_SHMAP="$hist/profile/$game/shader_map.tsv" \
    DM_FONT_DIR="$root/font" DM_LANG=en-US DM_WINDOW=1 DM_AUDIO=1 \
    DM_PSO_PREBUILD=0 DM_PSO_MANIFEST=off DM_NVN_TSV_CALLS=0 \
    DM_NVN_TSV="$run/frames.tsv" "$host" "$root/patched_v131072"
) > "$run/play.log" 2>&1
)
```

Stop if the build or the chain check fails. For the historical run, read
`manual-launch-59a7ec7c1c7c/{play.log,frames.tsv}` beside the build root.
Search for `PageFault`, `game shaders of failed command buffer`, `Caused GPU
Hang Error` and `GPU access revoked` in that order. In a separate diagnostic
run add `DM_RES_CHECK=1` to look for missing residency or early release; a
quiet result does not rule out a shader-computed invalid address. Check the
matching `gpuEvent-dmhost-*.ips` in `/Library/Logs/DiagnosticReports` if
macOS produced one. For a new reproducible route, record input with `DM_REC`,
and use `DM_NVN_PASSDUMP` and `DM_NVN_CAPTURE` on specific frames, not
throughout a long run. See [debugging recipes](agents/05-debugging.md).

## Test commands and report inputs

Run these checks from the repository root. The Metal codegen suite requires
the native translator and a working Metal toolchain/device; a skipped GPU
test is not GPU readback evidence.

```sh
python3 -m unittest discover -s dm/tools/tests -p test_compare_agx.py
python3 -m unittest discover -s dm/tools/tests -p test_nsp_chain.py
python3 -m unittest discover -s dm/tools/tests -p test_docs.py
PYTHONPATH="$PWD/dm/ios/tools${PYTHONPATH:+:$PYTHONPATH}" \
  DMSH_TEST_XLATE="$PWD/dm/gfx/tools/dmsh_xlate_bin/dmsh_xlate" \
  python3 -m unittest discover -s dm/gfx/tests -p test_dmsh_metal_codegen.py
```

For static AGX, use these same local inputs. Use a fresh output directory to
preserve earlier reports. Append `--key KEY` to focus on specific shaders;
see [the design notes](shader_improvement.md) for fixed-partner overrides.
Exit 1 with a written report means some keys could not be compared.

```sh
game=0400486024DEC000
root="$HOME/${game}_build"
hist="$root/final-seen-ab.TCJ42v"
out=$(mktemp -d "$root/agx-59a7ec7c1c7c.XXXXXX")
DM_GAMES_DIR="$hist/profile" DM_GAMES_FIRST=1 \
  python3 scripts/compare_agx.py \
  "$hist/missing-delta-y752_1u8/direct-merged/b-da875eb05c1d.img" \
  "$root/manual-seen-direct-59a7ec7c1c7c/b-59a7ec7c1c7c.img" \
  --game "$game" --gpu g13g --jobs 1 --out "$out" \
  --keys-file "$root/manual-seen-direct-59a7ec7c1c7c/requested-keys.txt" \
  --decoder "$hist/largest-compute.SsphTP/isa-decoder-api/applegpu.py"
```

The existing full-map inventory run is in
`manual-seen-agx-59a7ec7c1c7c/`; the targeted failed-submission report is in
`manual-seen-agx-foliage-59a7ec7c1c7c/` (9 of 10 keys compared). Neither a
native delta nor a shader's presence in a failed submission identifies the
faulting instruction. For gameplay timing, finish compilation first and
follow the [GPU measurement and replay instructions](development.md#gpu-measurement).
