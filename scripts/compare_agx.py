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


def check_pipeline(config, key, stages):
    libraries = config['libraries']
    if sum(entry['label'] == f'{key}_b' for entry in libraries) != 1:
        raise ValueError(f'expected exactly one library labeled {key}_b')
    pipelines = [p for group in config['pipeline_descriptors'].values() for p in group]
    if len(pipelines) != 1:
        raise ValueError('expected exactly one pipeline')
    entries = config['function_descriptors']
    functions = {f'fnd:{entry["label"]}': entry['library'] for entry in entries['library_function_descriptors']}
    specialized = {f'fnd:{entry["label"]}': entry['function_descriptor']
                   for entry in entries.get('specialized_function_descriptors', ())}
    for stage in stages:
        fn = pipelines[0].get(f'{stage}_function_descriptor')
        if functions.get(specialized.get(fn, fn)) != f'lib:{key}_b':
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


def contexts(lib, pairs, zero, keys):
    chain = shader_lib.name_of(lib).removeprefix('b-')
    render, _, _ = pso.plan(lib, chain, pairs, zero)
    mesh, _, _ = pso.plan_mesh(lib, chain, pairs, zero)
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
            config = pso.script(lib, bases, computes, meshes)
        for entry in config['libraries']:
            label = entry['label']
            if kind == 'explicit' and label != f'{key}_b':
                partner = Path(filename).parent / entry['path']
                if not partner.is_file():
                    raise ValueError(f'missing fixed pipeline partner: {partner}')
                entry['path'] = str(partner.resolve())
                continue
            stem, sep, function = label.partition('@')
            data = (lib / f'{stem}.metallib').read_bytes()
            if sep:
                data = pso.dmsh_side.cut(data, {function})[1]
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
            return None, {stage: {'status': 'compile_failed', 'error': (run.stderr or run.stdout)[-2000:]}
                          for stage in stages}
        data = archive.read_bytes()
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
        return None, {stage: {'status': 'compile_failed', 'error': str(exc)} for stage in stages}
    result = {}
    for stage in stages:
        try:
            code = section(section(data, ('__' + stage).encode()), b'__text')
            mnemonics = instruction_mix(code, decoder)
            result[stage] = {'status': 'ok', 'native_bytes': len(code),
                             'instructions': sum(mnemonics.values()), 'mnemonics': dict(sorted(mnemonics.items())),
                             'native_sha256': hashlib.sha256(code).hexdigest()}
        except ValueError as exc:
            result[stage] = {'status': 'decode_failed', 'error': str(exc)}
    return pipeline_signature(config), result


def compare(old, new, mapping, pairs, zero, options, decoder):
    old_lib, old_files = old
    new_lib, new_files = new
    rows = []
    eligible = {}
    for key, stage in sorted(mapping.items()):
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
            row['status'] = 'no_matched_pipeline'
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
    with ThreadPoolExecutor(max_workers=options.jobs) as pool:
        # Submit bounded groups rather than enqueueing a future for the entire corpus.
        pending = iter(jobs.items())
        while batch := list(islice(pending, 4 * options.jobs)):
            for selected, ((old_signature, baseline), (new_signature, candidate)) in pool.map(compile_pair, batch):
                for stage, row in selected.items():
                    a, b = baseline[stage], candidate[stage]
                    row.update(baseline=a, candidate=b)
                    row.update(baseline_pipeline_sha256=old_signature, candidate_pipeline_sha256=new_signature)
                    if old_signature is not None and new_signature is not None and old_signature != new_signature:
                        row['status'] = 'pipeline_config_changed'
                    elif a['status'] == b['status'] == 'ok':
                        row['delta_instructions'] = b['instructions'] - a['instructions']
                        row['mnemonic_delta'] = delta_counts(a['mnemonics'], b['mnemonics'])
                        source = f'{row["key"]}_b.metal'
                        if source in old_files and source in new_files:
                            a_source, b_source = source_evidence(old_lib, source), source_evidence(new_lib, source)
                            row['msl'] = dict(baseline=a_source, candidate=b_source,
                                              signal_delta=delta_counts(a_source['signals'], b_source['signals']))
                        row['status'] = 'compared'
                    else:
                        row['status'] = ('compile_failed' if 'compile_failed' in (a['status'], b['status'])
                                         else 'decode_failed')
                    outcomes[row['status']] += 1
                completed += 1
                now = time.monotonic()
                if completed == len(jobs) or now - last_progress >= 30:
                    summary = ', '.join(f'{name}={count}' for name, count in sorted(outcomes.items()))
                    print(f'AGX: {completed}/{len(jobs)} pipelines finished in {now - started:.0f}s ({summary})',
                          file=sys.stderr, flush=True)
                    last_progress = now
    return rows


def write_report(path, metadata, rows):
    counts = dict(sorted(Counter(r['status'] for r in rows).items()))
    compared = sorted((r for r in rows if r['status'] == 'compared'),
                      key=lambda r: (-r['delta_instructions'], r['key']))
    summary = dict(metadata, counts=counts, total=len(rows), increased=sum(r['delta_instructions'] > 0 for r in compared),
                   decreased=sum(r['delta_instructions'] < 0 for r in compared),
                   unchanged=sum(r['delta_instructions'] == 0 for r in compared),
                   identical_native=sum(r['baseline']['native_sha256'] == r['candidate']['native_sha256'] for r in compared))
    summary['by_stage'] = {stage: dict(sorted(Counter(r['status'] for r in rows if r['stage'] == stage).items()))
                           for stage in sorted({r['stage'] for r in rows})}
    summary['net_instruction_delta'] = sum(r['delta_instructions'] for r in compared)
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
        fields = ['key', 'stage', 'status', 'delta_instructions', 'baseline_instructions', 'candidate_instructions',
                  'baseline_native_bytes', 'candidate_native_bytes', 'baseline_metallib_bytes', 'candidate_metallib_bytes']
        writer = csv.DictWriter(stream, fields, delimiter='\t', extrasaction='ignore')
        writer.writeheader()
        for row in [*compared, *(r for r in rows if r['status'] != 'compared')]:
            metrics = {f'{side}_{metric}': row.get(side, {}).get(metric)
                       for side in ('baseline', 'candidate') for metric in ('instructions', 'native_bytes')}
            writer.writerow(dict(row, **metrics))
    with (path / 'report.md').open('w') as stream:
        stream.write(f'# AGX shader comparison\n\n{len(compared)} / {len(rows)} mapped shaders compared on '
                     f'`{summary["gpu"]}`. {summary["scope"]}.\n\n')
        stream.write(f'{summary["increased"]} increased, {summary["decreased"]} decreased, '
                     f'{summary["unchanged"]} unchanged counts ({summary["identical_native"]} byte-identical native programs); '
                     f'net instruction delta {summary["net_instruction_delta"]:+d} on the measured set.\n\n')
        stream.write('|Coverage|Shaders|\n|---|---:|\n')
        for status, count in counts.items():
            stream.write(f'|{status}|{count}|\n')
        stream.write('\n## Where to investigate\n\n'
                     'Use recurring AGX changes to pick an instruction family. Compare the MSL signals to choose a '
                     'lowering to isolate, then inspect a decoded guest-op fixture with the rest of the pipeline fixed. '
                     'Neither mnemonic counts nor MSL signals establish guest-op attribution, spills, or runtime cost.\n\n')
        if recurring:
            stream.write('Most frequent additions among growing shaders: ' +
                         ', '.join(f'`{name}` ({n} shaders)' for name, n in recurring.most_common(10)) + '.\n\n')
        if signal_groups:
            stream.write('Overlapping groups by changed MSL signal (correlation, not attribution):\n\n'
                         '|Signal|Shaders|Grew|Shrank|Net ISA delta|\n|---|---:|---:|---:|---:|\n')
            for name, group in sorted(signal_groups.items(), key=lambda item: (-item[1]['shaders'], item[0])):
                stream.write(f'|`{name}`|{group["shaders"]}|{group["grew"]}|{group["shrank"]}|{group["net_delta"]:+d}|\n')
            stream.write('\n')
        stream.write('Largest increases (up to 25):\n\n|Key|Stage|Baseline ISA|Candidate ISA|Delta|Top AGX changes|MSL signals|\n'
                     '|---|---|---:|---:|---:|---|---|\n')
        for row in islice((r for r in compared if r['delta_instructions'] > 0), 25):
            isa = ', '.join(f'`{k}` {v:+d}' for k, v in islice(row['mnemonic_delta'].items(), 5)) or 'no mix change'
            signals = ', '.join(f'`{k}` {v:+d}' for k, v in row.get('msl', {}).get('signal_delta', {}).items())
            stream.write(f'|`{row["key"]}`|{row["stage"]}|{row["baseline"]["instructions"]}|'
                         f'{row["candidate"]["instructions"]}|+{row["delta_instructions"]}|{isa}|'
                         f'{signals or ("no signal change" if "msl" in row else "source unavailable")}|\n')
    print(f'{len(compared)}/{len(rows)} shaders compared: {counts}; report: {path}')
    return 0 if len(compared) == len(rows) and rows else 1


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
        mapping = shader_map(profile.table('shader_map.tsv'))
        if options.key:
            unknown = set(options.key) - mapping.keys()
            if unknown:
                raise ValueError(f'keys absent from the game map: {", ".join(sorted(unknown))}')
            mapping = {k: mapping[k] for k in options.key}
        if not mapping:
            raise ValueError('empty shader map')
        options.pipelines = {}
        for item in options.pipeline:
            key, sep, path = item.partition('=')
            if not sep or not path or key not in mapping or key in options.pipelines:
                raise ValueError(f'invalid or duplicate pipeline override: {item}')
            options.pipelines[key] = str(Path(path).resolve())
        pairs = pso.read_pairs(pso.pair_text(profile.table(n) for n in
                                           ('shader_pairs.tsv', 'pso_pairs.tsv', 'mesh_pairs.tsv')))
        old, new = inventory(options.baseline), inventory(options.candidate)
        for path in (options.baseline, options.candidate):
            stamp = shader_lib.read_stamp(path)
            if stamp.get('game', profile.id) != profile.id:
                raise ValueError(f'{path} belongs to {stamp["game"]}, not {profile.id}')
        decoder = load_decoder(options.decoder.resolve())
        options.out.mkdir(parents=True, exist_ok=True)
        options.work = options.out.resolve()
        metadata = dict(game=profile.id, baseline=str(options.baseline), candidate=str(options.candidate),
                        gpu=options.arch, platform=options.platform, os_min=options.os_min,
                        metal_tt=pso.tool_version(options.platform), depth_mode='zero' if zero else 'gl',
                        decoder_sha256=hashlib.sha256(options.decoder.read_bytes()).hexdigest(),
                        scope='one deterministic matched base pipeline context per shader; static ISA, not runtime timing')
        rows = compare(old, new, mapping, pairs, zero, options, decoder)
        return write_report(options.out, metadata, rows)
    except (OSError, ValueError, ImportError) as exc:
        print(f'[RED] compare_agx: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
