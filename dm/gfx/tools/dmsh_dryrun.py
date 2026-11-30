#!/usr/bin/env python3
# Route B whole-library dry run: every shader of the Switch shader packages → a translation route → metal compile. It answers "how many of this game's shaders does this route build, and what refuses the rest", over every stage the packages hold, not only the ones a profile's shader_map.tsv selects.
# Records pass/fail and the first error line at each stage, and summarizes the success rate and the distribution of failure reasons. The dry run uses the translator's default queries (texture types etc. are not answered truthfully) and only measures "can it be converted": it runs no rewriter and builds no library.
# Usage: dmsh_dryrun.py <Switch package dir> <route> <output dir> [limit]   Environment J=concurrency, DRYRUN_KEEP=1 keeps the work folder (its MSL is what to read for a failing shader)
#   <route> = metal: the chain's Direct Metal route - the in-repo dmsh_xlate with backend=metal, then the Mac Metal compiler. No SPIR-V and no spirv-cross anywhere.
#   <route> = spirv: the chain's other route - the same in-repo translator with its SPIR-V backend, the in-repo spirv-cross with dmsh_build.py's flags, then the same Mac compiler.
#     Both routes build each job the way dmsh_build.py job_for builds it: for an NVN2 (Switch 2) package from the Ampere fields of the control section (dmsh_ampere.py), its c1 segment and
#     compute c[0] layout, early fragment tests, and a task / mesh stage sent as compute with its stage memory; for an NVN1 (Switch 1) package from the NVN driver's fields, the 0x30 code header,
#     c1 between control +0x700 and +0x704, the compute header (magic 0x12345679, instructions at code +0x100), the pixel shader's early-fragment-test flag at +0x718 and the domain's
#     tessellation mode at +0x738. Two NVN1 cases are reported instead of surveyed: a split Maxwell vertex program (VertexA / VertexB, control +0x748), which job_for merges in vertex_ab, and a
#     vertex shader declaring transform feedback streams (+0x6dc), whose capture entry point no survey runs. So what refuses here is what that build refuses, and the two routes differ only in
#     backend: what fails on one and not the other is the translator's doing, not the survey's.
# Shaders are deduplicated and keyed as shader_split.py and the host key them (its key_ctl: an NVN2 section's first 0x48 control bytes with the shader's own id at +0x30 zeroed, an NVN1 section's
# own length from +0x20 with the profile's shader_key_skip range zeroed, then the code area), so a key of dryrun.json is a key of the profile's tables. The control section alone does not separate them (Ocarina of Time's package: 42,847 records, 16,609 distinct control sections), so the older
# control-only dedupe skipped 26,238 variants of that game; and the bytes past a section's own length are the next record's data, while the word at +0x30 differs between copies of one shader.
# [limit] keeps the first N shaders of each package: how a new route gets its first look before the whole library runs.
import os, re, sys, json, hashlib, subprocess, struct, tempfile, shutil, collections, concurrent.futures as cf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dmsh_chain import SPIRV_CROSS, MAC_METAL, CROSS_MSL, XLATE_DIR
import dmsh_ampere, dmsh_meshstage, dmsh_tess
KEY_SKIP = (0, 0)   # shader_split.py KEY_SKIP: the control range a profile's keys hash as zeros; the survey takes it when DM_GAME names a profile, and none without one
if os.environ.get('DM_GAME'):
    from dmsh_chain import load_game
    _a, _b = load_game().get('shader_key_skip', '0+0').split('+')
    KEY_SKIP = (int(_a, 0), int(_b, 0))

def ctl_key(ctl):
    """The control bytes of the key, as shader_split.py key_ctl takes them: an NVN2 section is 0x48 bytes long with +0x30 (the shader's own id, and the section length in BNSH) zeroed; an NVN1
    section's own length is at +0x20, 0x880 for every section that does not say less (Super Mario 3D World + Bowser's Fury: 2,888 sections of 0x850), with the profile's skip range zeroed"""
    if dmsh_ampere.is_nvn2(ctl): return ctl[:0x30] + bytes(4) + ctl[0x34:0x48]
    if len(ctl) < 0x24: return None
    n = struct.unpack_from('<I', ctl, 0x20)[0]
    c = ctl[:n if 0x760 <= n < 0x880 else 0x880]
    return c[:KEY_SKIP[0]] + bytes(KEY_SKIP[1]) + c[KEY_SKIP[0] + KEY_SKIP[1]:] if KEY_SKIP[1] and KEY_SKIP[0] + KEY_SKIP[1] <= len(c) else c

NOTES = collections.Counter()   # what a job left out of the survey on purpose, counted per reason
BATCH = 200   # shaders per dmsh_xlate call: the translator reports each shader of a batch, so a batch costs one process
BRACKET = ['-fbracket-depth=1024']   # dmsh_build.py METAL_DEPTH
XC = [*CROSS_MSL, '--msl-pad-fragment-output']   # dmsh_build.py XC: the legacy route's MSL, flag for flag
XLATE = os.environ.get('XLATE', os.path.join(XLATE_DIR, 'dmsh_xlate'))

def records(d):
    r = [m.start() for m in re.finditer(b'BTCDBTCD', d)]
    return [d[x:(r[k + 1] if k + 1 < len(r) else len(d))] for k, x in enumerate(r)]

def size(path): return os.path.getsize(path) if os.path.exists(path) else 0   # a shader the translator accepted but wrote nothing for is a refusal, not a crash

def first_err(s):
    for ln in s.splitlines():
        if 'error' in ln.lower() or 'exception' in ln.lower(): return re.sub(r'/[^ :]*/', '', ln.strip())[:160]
    return (s.strip().splitlines() or ['(no output)'])[-1][:160]

def nvn2_job(key, name, code, ctl, w, backend):
    """The job for one package record, as dmsh_build.py job_for makes it for an NVN2 package, for either backend (default queries, no shader_facts.tsv). Returns (job, None), else (None, why)."""
    stage = name[:2]
    if stage not in ('vs', 'hs', 'ds', 'gs', 'ps', 'cs', 'ts', 'ms'): return None, f'unknown stage {stage}'
    if not dmsh_ampere.is_nvn2(ctl): return None, 'not an NVN2 control section: this route reads Switch 2 packages only'
    if len(ctl) > 0x56 and ctl[0x56] == 8: return None, 'control +0x56 says a ray-tracing stage record: the ordinary shader path is not its path'
    if dmsh_ampere.code_len(ctl) != len(code): return None, 'control +0x44 does not match the code area length'
    c1 = dmsh_ampere.c1_segment(ctl, code)
    area, code = code, code[:dmsh_ampere.inst_len(ctl)]   # the task / mesh stage reads its SPH off the whole area, as job_for does
    extra = {'arch': 'sm86'}
    if stage == 'cs':
        push = [4 * words for words in ctl[0xa9:0xb1]]
        extra['nvn2_cs'] = [*ctl[0xb1:0xb4], struct.unpack_from('<H', ctl, 0xba)[0], push[0], *ctl[0xb4:0xb6], *push[1:]]
        local_bytes, = struct.unpack_from('<I', ctl, 0x68)
        if local_bytes: extra['compute_local_bytes'] = local_bytes
    if stage in ('ts', 'ms'):   # compute with its stage memory in shared memory, which the build then wraps as the Metal stage function (dmsh_meshstage.py)
        mesh = dmsh_meshstage.info(ctl, area)
        lay, size = dmsh_meshstage.memory(mesh)
        if dmsh_meshstage.own_shared(code[0x80:]) or size > dmsh_meshstage.METAL_MAX_SHARED:
            return None, "its own shared memory, or stage memory past Metal's limit"
        if mesh['kind'] == 'ms' and mesh['task'] and dmsh_meshstage.payload_spill(mesh): extra['stage_input_words'] = dmsh_meshstage.payload_words(mesh)
        extra.update(mesh_stage=mesh, stage_memory=lay, local=[mesh['threads'], 1, 1], shared=size)
        if backend == 'metal': extra['metal_mesh_scratch'] = dmsh_meshstage.stage_scratch(mesh, size)   # dmsh_build.py has this only in its Direct build
        code, stage = code[0x80:], 'cs'
    if stage == 'ps' and dmsh_ampere.early_fragment_tests(ctl) and len(code) >= 0x50 and not struct.unpack_from('<I', code, 19 * 4)[0] & 2:
        extra['early_fragment_tests'] = True   # control +0x5b, unless its SPH writes depth (dmsh_build.py early_fragment_tests)
    cp = os.path.join(w, key + '.bin')
    with open(cp, 'wb') as f:
        f.write(code)
    return {'key': key, 'stage': stage, 'code': cp, **({'backend': 'metal'} if backend == 'metal' else {}), 'tex': {}, 'img': {}, 'attr': {}, 'fout': {},
            'c1': c1.hex(), 'debug': True, 'reduced': True, **extra}, None

def translate(jobs, w):
    """One dmsh_xlate call over a batch of jobs (either backend): {key: first error line} for the shaders it refused."""
    spec = os.path.join(w, 'jobs.json')
    with open(spec, 'w') as f:
        f.write(json.dumps(jobs))
    r = subprocess.run([XLATE, spec, w], capture_output=True, text=True)
    return {m.group(1): m.group(2)[:200] for m in (re.match(r'\[RED\] (\w+): (.*)', ln) for ln in r.stderr.splitlines()) if m}

def nvn1_job(key, name, code, ctl, w, backend):
    """The job for one package record, as dmsh_build.py job_for makes it for an NVN1 (Switch 1) package, for either backend (default queries, no shader_facts.tsv). The control section is the NVN
    driver's own: c1 lies inside the code area between the offsets at +0x700 and +0x704, a pixel shader's early-fragment-test flag is at +0x718, transform-feedback stream strides at +0x6dc, a
    split vertex program's two parts at +0x748 and a domain shader's tessellation mode at +0x738. Returns (job, None), else (None, why)."""
    stage = name[:2]
    if stage not in ('vs', 'hs', 'ds', 'gs', 'ps', 'cs'): return None, f'unknown stage {stage}'
    if len(ctl) < 0x708: return None, f'control section is {len(ctl):#x} bytes: no c1 offsets at +0x700'
    c1o, c1t = struct.unpack_from('<2I', ctl, 0x700)
    if c1o > c1t or c1t > len(code): return None, f'control +0x700 / +0x704 put c1 at {c1o:#x}..{c1t:#x}, outside the {len(code):#x}-byte code area'
    c1 = code[c1o:c1t]
    if len(ctl) >= 0x760 and code[:4] == bytes.fromhex('78563412') and any(struct.unpack_from('<6I', ctl, 0x748)):
        return None, 'a split Maxwell vertex program (VertexA and VertexB at control +0x748): job_for merges the two (dmsh_build.py vertex_ab), the survey does not'
    if stage == 'vs' and any(struct.unpack_from('<4H', ctl, 0x6dc)):
        NOTES['declares transform feedback (control +0x6dc): the survey runs no capture entry point'] += 1
    if stage != 'cs': code = code[0x30:]   # the 0x30-byte header; the 0x50-byte SPH after it is the translator's to read (dmsh_build.py job_for)
    elif code[:4] == bytes.fromhex('79563412'):
        if len(code) < 0x100 or any(code[0x30:0x100]): return None, 'a compute code area with the 0x12345679 header and no zero padding up to the instructions at +0x100'
        code = code[0x100:]
    extra = {}
    if stage == 'ps' and len(ctl) > 0x718 and ctl[0x718] and len(code) >= 0x50 and not struct.unpack_from('<I', code, 19 * 4)[0] & 2:
        extra['early_fragment_tests'] = True   # dmsh_build.py early_fragment_tests: NVN1 holds the flag at control +0x718, and a shader whose SPH writes depth keeps the late test
    if stage == 'ds' and (tm := dmsh_tess.control_mode(ctl)): extra['tess_mode'] = tm
    cp = os.path.join(w, key + '.bin')
    with open(cp, 'wb') as f:
        f.write(code)
    return {'key': key, 'stage': stage, 'code': cp, **({'backend': 'metal'} if backend == 'metal' else {}), 'tex': {}, 'img': {}, 'attr': {}, 'fout': {},
            'c1': c1.hex(), 'debug': True, 'reduced': True, **extra}, None

def cross_msl(key_w):
    """spirv-cross on one translated shader, as dmsh_build.py runs it (its XC flags)."""
    key, w = key_w
    spv, msl = os.path.join(w, key + '.spv'), os.path.join(w, key + '.metal')
    if not size(spv): return key, 'xlate', 'the translator wrote no SPIR-V'
    r = subprocess.run([SPIRV_CROSS, *XC, spv, '--output', msl], capture_output=True, text=True)
    return (key, 'ok', '') if not r.returncode else (key, 'msl', first_err(r.stderr + r.stdout))

def compile_msl(key_w):
    key, w = key_w
    msl, air = os.path.join(w, key + '.metal'), os.path.join(w, key + '.air')
    if not os.path.exists(msl): return key, 'xlate', 'no MSL written'
    # the chain's Mac flags, plus its bracket depth (dmsh_build.py METAL_DEPTH): three of Ocarina of Time's compute shaders exceed clang's 256 without it
    r = subprocess.run([*MAC_METAL, *BRACKET, msl, '-o', air], capture_output=True, text=True)
    return (key, 'ok', '') if not r.returncode else (key, 'metal', first_err(r.stderr + r.stdout))

def main(dm_dir, route, out, limit=0):
    if route not in ('metal', 'spirv'): sys.exit(f'[RED] route must be metal (Direct) or spirv (the legacy chain), not {route}')
    CROSS = route == 'spirv'   # the route whose MSL comes from spirv-cross, so it has one more step to fail at
    os.makedirs(out, exist_ok=True)
    shaders, seen, res = [], set(), []
    for name in sorted(os.listdir(dm_dir)):
        if not name.endswith('.bin'): continue
        taken = 0
        with open(os.path.join(dm_dir, name), 'rb') as f:
            blob = f.read()
        for b in records(blob):
            ci = b.find(bytes.fromhex('34127698'), 0x38)
            if len(b) < 0x3c or ci < 0:
                # a record whose control section is not where the package puts it: report the record, do not key a fragment of it as a shader
                res.append((hashlib.sha256(b).hexdigest()[:16], name, 'job', 'no control section (magic 0x98761234) after the code area'))
                continue
            csz = struct.unpack_from('<I', b, 0x28)[0]
            code, ctl = b[0x38:ci], b[ci:ci + csz]
            ck = ctl_key(ctl)   # shader_split.py key_ctl, which the host's keys_hash does the same way: the profile's shader_seen.tsv and cb_extent.tsv rows are found by this key
            if ck is None:
                res.append((hashlib.sha256(b).hexdigest()[:16], name, 'job', f'control section is {len(ctl):#x} bytes: too short to key'))
                continue
            key = hashlib.sha256(ck + code).hexdigest()[:16]
            if key in seen: continue
            seen.add(key)
            taken += 1
            if limit and taken > limit: break
            shaders.append((key, name, code, ctl))   # the code area as the package holds it; nvn2_job strips its header the way job_for does
    names = {k: n for k, n, *_ in shaders}
    work = tempfile.mkdtemp(prefix='dryrun-', dir=out)
    job_of = {}
    for key, name, code, ctl in shaders:
        j, why = (nvn2_job if dmsh_ampere.is_nvn2(ctl) else nvn1_job)(key, name, code, ctl, work, route)
        if why: res.append((key, name, 'job', why))
        else: job_of[key] = j
    refused, keys = set(), list(job_of)
    out_ext = '.spv' if CROSS else '.metal'
    for n in range(0, len(keys), BATCH):
        chunk = keys[n:n + BATCH]
        errs = translate([job_of[k] for k in chunk], work)
        for k in chunk:
            why = errs.get(k) or ('' if size(os.path.join(work, k + out_ext)) else f'the translator wrote no {out_ext[1:]}')
            if why: res.append((k, names[k], 'xlate', why)); refused.add(k)
        print(f'  translated {min(n + BATCH, len(keys))}/{len(keys)}: refused {len(refused)}', flush=True)
    J = int(os.environ.get('J', '8'))
    steps = ([cross_msl] if CROSS else []) + [compile_msl]
    outcome = {}   # one row per shader, from the last step it reached: a shader that fails a step never reaches the next
    for step in steps:
        todo = [k for k in keys if k not in refused]
        with cf.ThreadPoolExecutor(J) as ex:
            done = 0
            futs = [ex.submit(step, (k, work)) for k in todo]
            for f in cf.as_completed(futs):
                key, lvl, err = f.result()
                outcome[key] = (lvl, err)
                if lvl != 'ok': refused.add(key)
                done += 1
                if done % (50 * J) == 0: print(f'  {step.__name__} {done}/{len(futs)}: failed {len(refused)}', flush=True)
    res += [(k, names[k], lvl, err) for k, (lvl, err) in outcome.items()]
    with open(os.path.join(out, 'dryrun.json'), 'w') as f:
        json.dump(res, f, ensure_ascii=False, indent=0)
    if os.environ.get('DRYRUN_KEEP') != '1': shutil.rmtree(work, ignore_errors=True)
    if not res: sys.exit(f'[RED] no shader record in {dm_dir}: a Switch shader package holds records that start with "BTCDBTCD"')
    levels = ('job', 'xlate', 'msl', 'metal')
    st = collections.Counter(r[2] for r in res)
    print(f'distinct shaders {len(res)}: ok {st["ok"]} ({st["ok"] / len(res):.1%})' + ''.join(f', {l} failed {st[l]}' for l in levels if st[l]))
    for why, n in NOTES.most_common(): print(f'  left out of the survey: {n} shaders {why}')
    for lvl in levels:
        c = collections.Counter(r[3] for r in res if r[2] == lvl)
        if not c: continue
        print(f'  [{lvl}] {sum(c.values())} shaders, {len(c)} reasons:')
        for e, n in c.most_common(20): print(f'    {n:5d}  {e}')
        if len(c) > 20: print(f'    ... {len(c) - 20} more')
        print(f'  [{lvl}] by package:', dict(collections.Counter(r[1] for r in res if r[2] == lvl).most_common(15)))
    every = collections.Counter((r[1].split('_')[0], r[2] == 'ok') for r in res)
    for st in sorted({k[0] for k in every}):
        print(f'  stage {st}: {every[(st, True)]} built, {every[(st, False)]} failed')
    print('one shader per reason:')
    seen_why = {}
    for k, n, l, e in res:
        if l != 'ok' and e not in seen_why: seen_why[e] = (k, n, l)
    for e, (k, n, l) in list(seen_why.items())[:40]: print(f'  [{l}] {k} ({n}): {e[:150]}')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 0)
