#!/usr/bin/env python3
"""Compare native AGX code across two NVN shader libraries using matched pipelines."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import importlib.util
from itertools import islice
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ('dm/gfx/tools', 'dm/tools', 'dm/games')]
import game
import pso_offline as pso
import shader_lib

KEY = re.compile(r'[0-9a-f]{16}')
STAGES = {'vertex': 'vertex', 'pixel': 'fragment', 'compute': 'compute', 'task': 'object', 'mesh': 'mesh'}
SOURCE_SIGNALS = {
    'private_vector_copy': rb'\b__builtin_memcpy\s*\(',
    'uniform_guard': rb'\b(?:dm_uniform_read\s*\([^{};\n]*\)|dm_valid\s*=\s*dm_(?:row|index)\s*<)',
    'storage_read': rb'\bdm_storage_read[24]?\s*\(',
    'coordinate_sanitize': rb'\b(?:dm_sample_coords\s*\(|dm_safe_coord\s*=)',
    'float_bit_classification': rb'\b(?:0x7f800000u|2139095040)\b',
    'loop_watchdog': rb'\bdm_lg_(?:go|cap)\s*\(',
}


def delta_counts(baseline, candidate):
    delta = {key: candidate.get(key, 0) - baseline.get(key, 0) for key in baseline.keys() | candidate.keys()}
    return dict(sorted(((k, v) for k, v in delta.items() if v), key=lambda item: (-abs(item[1]), item[0])))


def source_evidence(lib, filename):
    source = (lib / filename).read_bytes()
    return {'sha256': hashlib.sha256(source).hexdigest(),
            'signals': {name: n for name, pattern in SOURCE_SIGNALS.items() if (n := len(re.findall(pattern, source)))}}


def compare_source(row, old, new):
    source = f'{row["key"]}_b.metal'
    row.pop('msl', None)
    if source in old[1] and source in new[1]:
        baseline, candidate = source_evidence(old[0], source), source_evidence(new[0], source)
        row['msl'] = dict(baseline=baseline, candidate=candidate,
                          signal_delta=delta_counts(baseline['signals'], candidate['signals']))


def stage_libraries(config):
    pipelines = [p for group in config['pipeline_descriptors'].values() for p in group]
    if len(pipelines) != 1:
        raise ValueError('expected exactly one pipeline')
    entries = config['function_descriptors']
    functions = {f'fnd:{entry["label"]}': entry['library'] for entry in entries['library_function_descriptors']}
    specialized = {f'fnd:{entry["label"]}': entry['function_descriptor']
                   for entry in entries.get('specialized_function_descriptors', ())}
    return {stage: functions[specialized.get(fn, fn)].removeprefix('lib:')
            for stage in STAGES.values()
            if (fn := pipelines[0].get(f'{stage}_function_descriptor')) in functions or fn in specialized}


def check_pipeline(config, key, stages):
    if sum(entry['label'] == f'{key}_b' for entry in config['libraries']) != 1:
        raise ValueError(f'expected exactly one library labeled {key}_b')
    labels = stage_libraries(config)
    for stage in stages:
        if labels.get(stage) != f'{key}_b':
            raise ValueError(f'{stage} does not use {key}_b')


def section(data, name):
    """Return one section of the outer archive or its nested stage Mach-O."""
    data = memoryview(data)
    if data[:4] != b'\xcf\xfa\xed\xfe':
        raise ValueError('not a 64-bit little-endian Mach-O')
    try:
        count, length = struct.unpack_from('<II', data, 16)
        end = 32 + length
        if end > len(data):
            raise ValueError('truncated load commands')
        pos = 32
        for _ in range(count):
            kind, size = struct.unpack_from('<II', data, pos)
            if size < 8 or pos + size > end:
                raise ValueError('invalid load command')
            if kind == 0x19:  # LC_SEGMENT_64
                if size < 72:
                    raise ValueError('truncated segment')
                nsections = struct.unpack_from('<I', data, pos + 64)[0]
                if 72 + 80 * nsections > size:
                    raise ValueError('truncated section table')
                for i in range(nsections):
                    start = pos + 72 + 80 * i
                    if bytes(data[start:start + 16]).rstrip(b'\0') != name:
                        continue
                    n, off = struct.unpack_from('<QI', data, start + 40)
                    if not n or off + n > len(data):
                        raise ValueError(f'invalid {name.decode()} extent')
                    return data[off:off + n]
            pos += size
    except struct.error as exc:
        raise ValueError('truncated Mach-O') from exc
    raise ValueError(f'no {name.decode()} section')


def instruction_mix(code, decoder):
    pos = 0
    counts = Counter()
    while pos < len(code):
        if code[pos:pos + 4] == b'\0' * min(4, len(code) - pos) and not any(code[pos:]):
            break
        opcode = decoder.opcode_to_number(code[pos:pos + 16])
        desc = next((d for d in decoder.instruction_descriptors if d.matches(opcode)), None)
        if desc is None:
            raise ValueError(f'unknown opcode at +0x{pos:x}')
        width = desc.decode_size(opcode)
        if width < 2 or width % 2 or pos + width > len(code):
            raise ValueError(f'invalid instruction width at +0x{pos:x}: {width}')
        pos += width
        counts[desc.decode_mnem(opcode)] += 1
    if not counts:
        raise ValueError('empty native program')
    return counts


def load_decoder(path):
    spec = importlib.util.spec_from_file_location('applegpu', path)
    if spec is None or spec.loader is None:
        raise ValueError(f'expected an applegpu.py decoder: {path}')
    decoder = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(decoder)
    finally:
        sys.path.pop(0)
    if not hasattr(decoder, 'instruction_descriptors') or not callable(getattr(decoder, 'opcode_to_number', None)):
        raise ValueError(f'unsupported decoder API: {path}')
    return decoder


def inventory(path):
    lib = shader_lib.view(path)
    files = {f.name for f in lib.iterdir()}
    return lib, files


def shader_map(path):
    with path.open() as stream:
        return {r['dm_ctl_sha16']: r['stage'] for r in csv.DictReader(
            (line for line in stream if not line.startswith('#')), delimiter='\t')
            if KEY.fullmatch(r['dm_ctl_sha16'])}


def read_keys(path):
    """Base keys, one per line (a profile table's first column works); `#` lines are comments."""
    keys = []
    for line in path.read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        key = line.split('\t')[0].strip().lower()
        if not KEY.fullmatch(key):
            raise ValueError(f'{path}: expected a 16-hex-digit base key, got {line[:40]!r}')
        keys.append(key)
    if len(set(keys)) != len(keys):
        raise ValueError(f'{path}: a base key appears twice')
    return keys


def partner_suffix(label):
    """The product a pipeline partner is (`_b`, `_bp`, ...), for counting partner changes."""
    stem, _, _ = label.partition('@')
    return '_' + stem.partition('_')[2] if '_' in stem else stem


def read_pairs(profile):
    render = pso.read_pairs_files(profile.table(name) for name in ('shader_pairs.tsv', 'pso_pairs.tsv'))
    mesh_file = profile.table('mesh_pairs.tsv')
    if not mesh_file.is_file():
        return render
    triples = [tuple(row.split('\t')[:4]) for row in mesh_file.read_text().splitlines() if row.startswith('M\t')]
    return [*render, *(row for row in dict.fromkeys(triples) if len(row) == 4)]


def mesh_contexts(lib, chain, pairs, zero):
    # Reconstruct only the bases that can be compiled with the generic descriptor.
    reflections, functions = {}, {}

    def reflection(key):
        if key not in reflections:
            try: reflections[key] = json.loads((lib / f'{key}_b.json').read_bytes())
            except (OSError, ValueError): reflections[key] = {}
        row = reflections[key]
        return row if isinstance(row, dict) and row.get('chain') == chain else {}

    def host_entry(stem, entry):
        if stem not in functions:
            try: functions[stem] = pso.constants(lib / f'{stem}.metallib')
            except (OSError, ValueError): functions[stem] = {}
        entries = functions[stem]
        return entry in entries and all(c in pso.HOST_CONSTANTS for c in entries[entry])

    for pair in pairs:
        if len(pair) == 4:
            _, task, mesh, fragment = pair
        else:
            task, (mesh, fragment) = '-', pair
        if fragment == '-':
            continue  # The host provides an in-memory fragment function for depth-only draws.
        mj = reflection(mesh)
        meta = mj.get('mesh_stage')
        if not isinstance(meta, dict) or meta.get('kind') != 'ms' or meta.get('prim') or bool(meta.get('task', True)) != (task != '-'):
            continue
        me = mj.get('entry_z') if zero and mj.get('entry_z') else mj.get('entry') or 'main0'
        if task == '-':
            ol, oe, ot, payload = mesh + '_b', mj.get('entry_object'), 1, 16
        else:
            tj = reflection(task)
            tm = tj.get('mesh_stage')
            if not isinstance(tm, dict) or tm.get('kind') != 'ts':
                continue
            ol, oe, ot = task + '_b', tj.get('entry') or 'main0', int(tm.get('threads') or 0)
            raw = int(tm.get('payload') or 0)
            payload = 16 if raw > pso.abi.MESH_PAYLOAD_MAX else (raw + 15) & ~15
        fj = reflection(fragment)
        mt = int(meta.get('threads') or 0)
        if not ot or not mt or not oe or not fj or (fj.get('raster') or {}).get('primitive_id'):
            continue
        ml, fl, fe = mesh + '_b', fragment + '_b', fj.get('entry') or 'main0'
        if all(host_entry(stem, entry) for stem, entry in ((ol, oe), (ml, me), (fl, fe))):
            yield ol, oe, ml, me, fl, fe, payload, ot, mt


def contexts(lib, pairs, zero, keys):
    chain = shader_lib.name_of(lib).removeprefix('b-')
    render, _, _ = pso.plan(lib, chain, (row for row in pairs if len(row) == 2), zero)
    mesh = mesh_contexts(lib, chain, pairs, zero)
    compute, _ = pso.plan_compute(lib, chain, (f'{key}_b' for key, stage in sorted(keys.items()) if stage == 'compute'))
    result = {}

    def add(kind, pipelines, stages):
        for pipe in pipelines:
            for stage, name in zip(stages, pipe[::2]):
                key = name[:16]
                if key in keys:
                    result.setdefault((key, stage), set()).add((kind, pipe))

    add('render', render, ('vertex', 'fragment'))
    add('mesh', mesh, ('object', 'mesh', 'fragment'))
    add('compute', compute, ('compute',))
    return result


def pipeline_signature(config):
    descriptor = dict(config, libraries=[dict(label=entry['label']) for entry in config['libraries']])
    return hashlib.sha256(json.dumps(descriptor, sort_keys=True).encode()).hexdigest()


def compare_partners(baseline, candidate, baseline_base, candidate_base):
    old = set(baseline) - {baseline_base}
    new = set(candidate) - {candidate_base}
    return dict(added=sorted(new - old), removed=sorted(old - new),
                changed=sorted(label for label in old & new if baseline[label] != candidate[label]))


def native(lib, context, stages, options, decoder, work):
    kind, pipe = context
    archive = work / 'pipeline.mtl4a'
    try:
        if kind == 'explicit':
            key, filename = pipe
            config = json.loads(Path(filename).read_text())
            check_pipeline(config, key, stages)
        else:
            bases, computes, meshes = ((pipe,), (), ()) if kind == 'render' else (
                ((), (pipe,), ()) if kind == 'compute' else ((), (), (pipe,)))
            config = pso.script(lib, bases, computes, meshes=meshes)
        labels = stage_libraries(config)
        library_hashes = {}
        for entry in config['libraries']:
            label = entry['label']
            if kind == 'explicit' and label != f'{key}_b':
                partner = Path(filename).parent / entry['path']
                if not partner.is_file():
                    raise ValueError(f'missing fixed pipeline partner: {partner}')
                library_hashes[label] = hashlib.sha256(partner.read_bytes()).hexdigest()
                entry['path'] = str(partner.resolve())
                continue
            stem, sep, function = label.partition('@')
            data = (lib / f'{stem}.metallib').read_bytes()
            if sep:
                data = pso.dmsh_side.cut(data, {function})[1]
            library_hashes[label] = hashlib.sha256(data).hexdigest()
            path = work / f'{label}.metallib'
            path.write_bytes(data)
            entry['path'] = str(path)
        plan = work / 'pipeline.mtl4-json'
        plan.write_text(json.dumps(config))
        cmd = ['xcrun', '-sdk', pso.sdk(options.platform), 'metal-tt', '-arch', options.arch,
               f'-{options.platform}-version-min', options.os_min, str(plan), '-o', str(archive)]
        run = subprocess.run(cmd, capture_output=True, text=True, timeout=options.timeout,
                             env=dict(os.environ, TMPDIR=str(work)))
        if run.returncode:
            return dict(stages={stage: {'status': 'compile_failed',
                                        'error': (run.stderr or run.stdout)[-2000:]} for stage in stages})
        data = archive.read_bytes()
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
        return dict(stages={stage: {'status': 'compile_failed', 'error': str(exc)} for stage in stages})
    stages_result = {}
    for stage in stages:
        try:
            code = section(section(data, ('__' + stage).encode()), b'__text')
            mnemonics = instruction_mix(code, decoder)
            stages_result[stage] = {'status': 'ok', 'native_bytes': len(code),
                                    'instructions': sum(mnemonics.values()),
                                    'mnemonics': dict(sorted(mnemonics.items())),
                                    'native_sha256': hashlib.sha256(code).hexdigest()}
        except ValueError as exc:
            stages_result[stage] = {'status': 'decode_failed', 'error': str(exc)}
    return dict(signature=pipeline_signature(config), libraries=library_hashes, stage_libraries=labels,
                stages=stages_result)


COMPARED = ('compared', 'pipeline_config_changed')


def load_checkpoint(options, checkpoint_id):
    """Successful automatic comparisons from the same inputs, by key."""
    path = Path(options.work) / 'rows.jsonl'
    done = {}
    if options.resume and checkpoint_id and path.is_file():
        with path.open() as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if (isinstance(row, dict) and row.pop('checkpoint_id', None) == checkpoint_id
                        and row.get('status') in COMPARED and row.get('pipeline', [None])[0] != 'explicit'):
                    done[row['key']] = row
    return done


def compare(old, new, mapping, pairs, zero, options, decoder, unmapped=(), checkpoint_id=None):
    old_lib, old_files = old
    new_lib, new_files = new
    rows = []
    eligible = {}
    done = load_checkpoint(options, checkpoint_id)
    for key in sorted(unmapped):
        rows.append(dict(key=key, stage='unmapped', baseline_metallib_bytes=None, candidate_metallib_bytes=None,
                         status='absent_from_shader_map'))
    for key, stage in sorted(mapping.items()):
        if key in done and key not in options.pipelines:
            row = done[key]
            compare_source(row, old, new)
            rows.append(row)
            continue
        filename = f'{key}_b.metallib'
        a = (old_lib / filename).stat().st_size if filename in old_files else None
        b = (new_lib / filename).stat().st_size if filename in new_files else None
        row = dict(key=key, stage=stage, baseline_metallib_bytes=a, candidate_metallib_bytes=b)
        if a is None or b is None:
            row['status'] = ('missing_both' if a is None and b is None else
                             'missing_baseline' if a is None else 'missing_candidate')
        elif stage not in STAGES:
            row['status'] = 'unsupported_stage'
        else:
            eligible[key] = stage
        rows.append(row)

    if not eligible:
        return rows
    old_contexts = contexts(old_lib, pairs, zero, eligible)
    new_contexts = contexts(new_lib, pairs, zero, eligible)
    jobs = {}
    for row in rows:
        if 'status' in row:
            continue
        stage = STAGES[row['stage']]
        key = row['key'], stage
        common = old_contexts.get(key, set()) & new_contexts.get(key, set())
        if row['key'] in options.pipelines:
            common = {('explicit', (row['key'], options.pipelines[row['key']]))}
        if not common:
            in_old, in_new = key in old_contexts, key in new_contexts
            row['status'] = 'no_matched_pipeline'
            row['no_pipeline'] = ('both_without_common_context' if in_old and in_new else
                                  'candidate_pipeline_only' if in_new else
                                  'baseline_pipeline_only' if in_old else 'no_pipeline_either_side')
            continue
        context = min(common)
        row['pipeline'] = context
        row['matched_contexts'] = len(common)
        jobs.setdefault(context, {})[stage] = row

    def compile_pair(job):
        context, selected = job
        results = []
        for lib in (old_lib, new_lib):
            with tempfile.TemporaryDirectory(prefix='agx-', dir=options.work) as tmp:
                results.append(native(lib, context, selected, options, decoder, Path(tmp)))
        return selected, results

    completed = 0
    outcomes = Counter()
    started = time.monotonic()
    last_progress = started
    if jobs:
        print(f'AGX: {len(jobs)} matched pipelines queued for {len(eligible)} eligible shaders',
              file=sys.stderr, flush=True)
    checkpoint = Path(options.work) / 'rows.jsonl'
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint.open('a+b') as saved, ThreadPoolExecutor(max_workers=options.jobs) as pool:
        if jobs and saved.tell():
            saved.seek(-1, 2)
            if saved.read(1) != b'\n':
                saved.write(b'\n')
        # Submit bounded groups rather than enqueueing a future for the entire corpus.
        pending = iter(jobs.items())
        while batch := list(islice(pending, 4 * options.jobs)):
            for selected, (baseline, candidate) in pool.map(compile_pair, batch):
                for stage, row in selected.items():
                    a, b = baseline['stages'][stage], candidate['stages'][stage]
                    row.update(baseline=a, candidate=b)
                    row['baseline_pipeline_sha256'] = baseline.get('signature')
                    row['candidate_pipeline_sha256'] = candidate.get('signature')
                    if 'libraries' in baseline and 'libraries' in candidate:
                        row['baseline_library_sha256'] = baseline['libraries']
                        row['candidate_library_sha256'] = candidate['libraries']
                        row['partner_delta'] = compare_partners(baseline['libraries'], candidate['libraries'],
                                                                baseline['stage_libraries'][stage],
                                                                candidate['stage_libraries'][stage])
                    if a['status'] == b['status'] == 'ok':
                        row['delta_instructions'] = b['instructions'] - a['instructions']
                        row['delta_native_bytes'] = b['native_bytes'] - a['native_bytes']
                        row['identical_native'] = a['native_sha256'] == b['native_sha256']
                        row['mnemonic_delta'] = delta_counts(a['mnemonics'], b['mnemonics'])
                        compare_source(row, old, new)
                        row['status'] = ('compared' if baseline.get('signature') == candidate.get('signature')
                                         else 'pipeline_config_changed')
                    else:
                        row['status'] = ('compile_failed' if 'compile_failed' in (a['status'], b['status'])
                                         else 'decode_failed')
                    outcomes[row['status']] += 1
                    saved.write(json.dumps(dict(row, checkpoint_id=checkpoint_id)).encode() + b'\n')
                    saved.flush()
                completed += 1
                now = time.monotonic()
                if completed == len(jobs) or now - last_progress >= 30:
                    summary = ', '.join(f'{name}={count}' for name, count in sorted(outcomes.items()))
                    kept = f', {len(done)} rows kept from rows.jsonl' if done else ''
                    print(f'AGX: {completed}/{len(jobs)} pipelines finished in {now - started:.0f}s '
                          f'({summary}{kept})', file=sys.stderr, flush=True)
                    last_progress = now
    return rows


def write_report(path, metadata, rows):
    counts = dict(sorted(Counter(r['status'] for r in rows).items()))
    compared = sorted((r for r in rows if r['status'] == 'compared'),
                      key=lambda r: (-r['delta_instructions'], r['key']))
    changed = [r for r in rows if r['status'] == 'pipeline_config_changed']
    selection = metadata.get('selection', {})
    summary = dict(metadata, counts=counts, total=len(rows),
                   reconciles=len({r['key'] for r in rows}) == len(rows) == selection.get('requested', len(rows)),
                   increased=sum(r['delta_instructions'] > 0 for r in compared),
                   decreased=sum(r['delta_instructions'] < 0 for r in compared),
                   unchanged=sum(r['delta_instructions'] == 0 for r in compared),
                   identical_native=sum(r['identical_native'] for r in compared))
    summary['by_stage'] = {stage: dict(sorted(Counter(r['status'] for r in rows if r['stage'] == stage).items()))
                           for stage in sorted({r['stage'] for r in rows})}
    summary['net_instruction_delta'] = sum(r['delta_instructions'] for r in compared)
    summary['native_bytes'] = {side: sum(r[side]['native_bytes'] for r in compared)
                               for side in ('baseline', 'candidate')}
    summary['metallib_bytes'] = {side: sum(r[f'{side}_metallib_bytes'] or 0 for r in rows)
                                 for side in ('baseline', 'candidate')}
    summary['pipeline_config_changed'] = counts.get('pipeline_config_changed', 0)
    summary['no_matched_pipeline_by_reason'] = dict(sorted(
        Counter(r['no_pipeline'] for r in rows if r['status'] == 'no_matched_pipeline').items()))
    summary['no_matched_pipeline_by_stage_reason'] = {
        stage: dict(sorted(Counter(r['no_pipeline'] for r in rows
                                   if r['stage'] == stage and r['status'] == 'no_matched_pipeline').items()))
        for stage in sorted({r['stage'] for r in rows})}
    summary['partner_changes'] = Counter(partner_suffix(label)
                                         for r in (*compared, *changed)
                                         for change in r.get('partner_delta', {}).values() for label in change)
    recurring = Counter()
    signal_groups = {}
    for row in compared:
        if row['delta_instructions'] > 0:
            recurring.update(name for name, delta in row['mnemonic_delta'].items() if delta > 0)
        for signal in row.get('msl', {}).get('signal_delta', {}):
            group = signal_groups.setdefault(signal, dict(shaders=0, grew=0, shrank=0, net_delta=0))
            delta = row['delta_instructions']
            group['shaders'] += 1
            group['grew'] += delta > 0
            group['shrank'] += delta < 0
            group['net_delta'] += delta
    summary['added_mnemonics_by_growing_shader_count'] = recurring.most_common()
    summary['by_changed_msl_signal'] = signal_groups
    path.mkdir(parents=True, exist_ok=True)
    (path / 'report.json').write_text(json.dumps(dict(summary=summary, shaders=rows), indent=2) + '\n')
    with (path / 'report.tsv').open('w', newline='') as stream:
        fields = ['key', 'stage', 'status', 'identical_native', 'delta_instructions', 'delta_native_bytes',
                  'baseline_instructions', 'candidate_instructions', 'baseline_native_bytes', 'candidate_native_bytes',
                  'baseline_metallib_bytes', 'candidate_metallib_bytes', 'baseline_pipeline_sha256',
                  'candidate_pipeline_sha256', 'matched_contexts', 'no_pipeline', 'partner_delta']
        writer = csv.DictWriter(stream, fields, delimiter='\t', extrasaction='ignore')
        writer.writeheader()
        for row in [*compared, *changed, *(r for r in rows if r['status'] not in COMPARED)]:
            metrics = {f'{side}_{metric}': row.get(side, {}).get(metric)
                       for side in ('baseline', 'candidate') for metric in ('instructions', 'native_bytes')}
            metrics['partner_delta'] = json.dumps(row['partner_delta']) if 'partner_delta' in row else None
            writer.writerow(dict(row, **metrics))
    selection = summary.get('selection') or {}
    with (path / 'report.md').open('w') as stream:
        stream.write(f'# AGX shader comparison\n\n{len(compared)} / {len(rows)} shaders compared on '
                     f'`{summary["gpu"]}`. {summary["scope"]}.\n\n')
        if selection:
            stream.write(f'Scope: {selection.get("description", "")} Native byte identity and counts cover the '
                         f'set below; it is not the whole shader map unless the two numbers are equal.\n\n')
            stream.write('|Set|Keys|\n|---|---:|\n')
            for name, count in (('requested for this comparison', selection.get('requested', len(rows))),
                                ('of those, present in the game shader map', selection.get('in_shader_map')),
                                ('of those, absent from the game shader map', selection.get('absent_from_shader_map')),
                                ('whole game shader map', selection.get('shader_map_keys'))):
                if count is not None:
                    stream.write(f'|{name}|{count}|\n')
            stream.write('\n')
        stream.write(f'{summary["increased"]} increased, {summary["decreased"]} decreased, '
                     f'{summary["unchanged"]} unchanged instruction counts ({summary["identical_native"]} '
                     f'byte-identical native programs); net instruction delta {summary["net_instruction_delta"]:+d}, '
                     f'native code {summary["native_bytes"]["baseline"]:,} -> {summary["native_bytes"]["candidate"]:,} '
                     f'bytes on the measured set.\n\n')
        stream.write('|Coverage|Shaders|\n|---|---:|\n')
        for status, count in counts.items():
            stream.write(f'|{status}|{count}|\n')
        stream.write(f'|reconciles with the total|{"yes" if summary["reconciles"] else "no"}|\n\n')
        stream.write('Per stage (a library of one base key answers for the stages it is compiled into):\n\n')
        stages = sorted(summary['by_stage'])
        stream.write('|Stage|' + '|'.join(stages) + '|\n|---|' + '---:|' * len(stages) + '\n')
        for status in counts:
            stream.write(f'|{status}|' + '|'.join(str(summary['by_stage'][stage].get(status, 0)) for stage in stages) + '|\n')
        stream.write('\n')
        if summary['no_matched_pipeline_by_reason']:
            stream.write('Why a key had no matched pipeline, by stage (a matched pipeline is one the *same* '
                         'pipeline context names on both sides; these keys have no native comparison, and a '
                         'library of theirs may still be in both archives):\n\n')
            reasons = sorted(summary['no_matched_pipeline_by_reason'])
            stream.write('|Stage|' + '|'.join(reasons) + '|total|\n|---|' +
                         '---:|' * (len(reasons) + 1) + '\n')
            for stage in stages:
                where = summary['no_matched_pipeline_by_stage_reason'].get(stage, {})
                stream.write(f'|{stage}|' + '|'.join(str(where.get(reason, 0)) for reason in reasons) +
                             f'|{sum(where.values())}|\n')
            stream.write('|all|' + '|'.join(str(summary['no_matched_pipeline_by_reason'][reason])
                                            for reason in reasons) +
                         f'|{sum(summary["no_matched_pipeline_by_reason"].values())}|\n\n')
        if summary['pipeline_config_changed']:
            stream.write(f'{summary["pipeline_config_changed"]} rows decoded with different pipeline configurations. '
                         'The matched-configuration totals exclude these rows. `--pipeline KEY=FILE` compiles each side into one '
                         'fixed pipeline with the other libraries held byte-for-byte in place.\n\n')
        stream.write('## Where to investigate\n\n'
                     'Use recurring AGX changes to pick an instruction family. Compare the MSL signals to choose a '
                     'lowering to isolate, then inspect a decoded guest-op fixture with the rest of the pipeline fixed. '
                     'Neither mnemonic counts nor MSL signals establish guest-op attribution, spills, or runtime cost.\n\n')
        if recurring:
            stream.write('Most frequent additions among growing shaders: ' +
                         ', '.join(f'`{name}` ({n} shaders)' for name, n in recurring.most_common(10)) + '.\n\n')
        if summary['partner_changes']:
            stream.write('Partner libraries that moved (by product): ' +
                         ', '.join(f'`{name}` ({n})' for name, n in summary['partner_changes'].most_common(8)) + '.\n\n')
        if signal_groups:
            stream.write('Overlapping groups by changed MSL signal (correlation, not attribution):\n\n')
            stream.write('|Signal|Shaders|Grew|Shrank|Net ISA delta|\n|---|---:|---:|---:|---:|\n')
            for name, group in sorted(signal_groups.items(), key=lambda item: (-item[1]['shaders'], item[0])):
                stream.write(f'|`{name}`|{group["shaders"]}|{group["grew"]}|{group["shrank"]}|{group["net_delta"]:+d}|\n')
            stream.write('\n')
        for title, picked in (('Largest increases (up to 25)', (r for r in compared if r['delta_instructions'] > 0)),
                              ('Largest decreases (up to 25)', (r for r in reversed(compared)
                                                                if r['delta_instructions'] < 0))):
            stream.write(f'{title}:\n\n|Key|Stage|Baseline ISA|Candidate ISA|Delta|Top AGX changes|MSL signals|\n'
                         '|---|---|---:|---:|---:|---|---|\n')
            for row in islice(picked, 25):
                isa = ', '.join(f'`{k}` {v:+d}' for k, v in islice(row['mnemonic_delta'].items(), 5)) or 'no mix change'
                signals = ', '.join(f'`{k}` {v:+d}' for k, v in row.get('msl', {}).get('signal_delta', {}).items())
                stream.write(f'|`{row["key"]}`|{row["stage"]}|{row["baseline"]["instructions"]}|'
                             f'{row["candidate"]["instructions"]}|{row["delta_instructions"]:+d}|{isa}|'
                             f'{signals or ("no signal change" if "msl" in row else "source unavailable")}\n')
            stream.write('\n')
    print(f'{len(compared)}/{len(rows)} shaders compared: {counts}; report: {path}')
    return 0 if len(compared) == len(rows) and rows and summary['reconciles'] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path, help='baseline b-<chain> folder or .img')
    parser.add_argument('candidate', type=Path, help='candidate b-<chain> folder or .img')
    parser.add_argument('--game', required=True, help='game profile providing the shader map and pipeline pairs')
    parser.add_argument('--decoder', required=True, type=Path, help='trusted local applegpu.py with instruction descriptors')
    parser.add_argument('--out', required=True, type=Path, help='directory for JSON, TSV and Markdown reports')
    parser.add_argument('--gpu', required=True, help='Apple GPU target, e.g. g13g')
    parser.add_argument('--platform', choices=('macos', 'ios'), default='macos')
    parser.add_argument('--os-min')
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--timeout', type=int, default=600, help='seconds per metal-tt invocation')
    parser.add_argument('--key', action='append', help='restrict to a base shader key (repeatable); default: all mapped keys')
    parser.add_argument('--keys-file', type=Path, help='restrict to the base keys listed in this file (one per line, '
                                                      'or a profile table); the report separates those absent from the map')
    parser.add_argument('--resume', action='store_true',
                        help='reuse successful automatic rows in --out/rows.jsonl from the same inputs')
    parser.add_argument('--pipeline', action='append', default=[], metavar='KEY=FILE',
                        help='use a single-pipeline .mtl4-json for KEY; replace its KEY_b library and hold other libraries fixed')
    options = parser.parse_args(argv)
    if options.jobs < 1 or options.timeout < 1:
        parser.error('--jobs and --timeout must be positive')
    options.arch = pso.arch_name(options.gpu)
    options.os_min = options.os_min or pso.os_min_default(options.platform)
    try:
        profile = game.load(options.game)
        zero = profile.get('depth_mode', 'gl') == 'zero'
        whole_map = shader_map(profile.table('shader_map.tsv'))
        mapping, unmapped = dict(whole_map), ()
        if options.keys_file:
            requested = read_keys(options.keys_file)
            unmapped = tuple(k for k in requested if k not in whole_map)
            mapping = {k: whole_map[k] for k in requested if k in whole_map}
            selection = dict(description=f'the {len(requested)} base keys of {options.keys_file.name}, not the whole map; ',
                             requested=len(requested), in_shader_map=len(mapping), absent_from_shader_map=len(unmapped),
                             shader_map_keys=len(whole_map), keys_file=str(options.keys_file),
                             keys_file_sha256=hashlib.sha256(options.keys_file.read_bytes()).hexdigest())
        else:
            selection = dict(description=f'the whole game shader map ({len(whole_map)} base keys); ',
                             requested=len(whole_map), in_shader_map=len(mapping), absent_from_shader_map=0,
                             shader_map_keys=len(whole_map))
        if options.key:
            unknown = set(options.key) - mapping.keys()
            if unknown:
                raise ValueError(f'keys absent from the selected set: {", ".join(sorted(unknown))}')
            mapping = {k: mapping[k] for k in options.key}
            unmapped = ()
            selection.update(description=selection['description'] + 'narrowed to the --key list; ',
                             requested=len(mapping), in_shader_map=len(mapping), absent_from_shader_map=0)
        if not mapping:
            raise ValueError('empty shader map')
        options.pipelines = {}
        for item in options.pipeline:
            key, sep, path = item.partition('=')
            if not sep or not path or key not in mapping or key in options.pipelines:
                raise ValueError(f'invalid or duplicate pipeline override: {item}')
            options.pipelines[key] = str(Path(path).resolve())
        pairs = read_pairs(profile)
        old, new = inventory(options.baseline), inventory(options.candidate)
        for path in (options.baseline, options.candidate):
            stamp = shader_lib.read_stamp(path)
            if stamp.get('game', profile.id) != profile.id:
                raise ValueError(f'{path} belongs to {stamp["game"]}, not {profile.id}')
        decoder = load_decoder(options.decoder.resolve())
        options.out.mkdir(parents=True, exist_ok=True)
        options.work = options.out.resolve()
        sdk_build = subprocess.check_output(['xcrun', '-sdk', pso.sdk(options.platform),
                                             '--show-sdk-build-version'], text=True).strip()
        metadata = dict(game=profile.id, baseline=str(options.baseline), candidate=str(options.candidate),
                        gpu=options.arch, platform=options.platform, os_min=options.os_min, sdk_build=sdk_build,
                        metal_tt=pso.tool_version(options.platform), depth_mode='zero' if zero else 'gl',
                        decoder_sha256=hashlib.sha256(options.decoder.read_bytes()).hexdigest(),
                        selection=selection, chains=dict(baseline=shader_lib.name_of(options.baseline),
                                                         candidate=shader_lib.name_of(options.candidate)),
                        scope='one deterministic matched base pipeline context per shader; static ISA, not runtime timing')
        checkpoint = hashlib.sha256()
        for path in (options.baseline, options.candidate):
            checkpoint.update(pso.library_stamp(path))
        for path in (Path(__file__), Path(pso.__file__), Path(pso.dmsh_side.__file__),
                     Path(shader_lib.__file__), profile.table('shader_map.tsv')):
            checkpoint.update(hashlib.sha256(path.read_bytes()).digest())
        settings = {name: metadata[name] for name in ('gpu', 'platform', 'os_min', 'sdk_build', 'metal_tt',
                                                     'depth_mode', 'decoder_sha256')}
        checkpoint.update(json.dumps((settings, pairs), sort_keys=True).encode())
        rows = compare(old, new, mapping, pairs, zero, options, decoder, unmapped, checkpoint.hexdigest())
        return write_report(options.out, metadata, rows)
    except (OSError, ValueError, ImportError, subprocess.CalledProcessError) as exc:
        print(f'[RED] compare_agx: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
