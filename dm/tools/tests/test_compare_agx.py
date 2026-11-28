from contextlib import redirect_stderr
import csv
import importlib.util
import io
import json
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location('compare_agx', ROOT / 'scripts/compare_agx.py')
agx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agx)


def macho(name, payload):
    head = struct.pack('<8I', 0xfeedfacf, 0, 0, 0, 1, 152, 0, 0)
    segment = bytearray(152)
    struct.pack_into('<II', segment, 0, 0x19, len(segment))
    struct.pack_into('<I', segment, 64, 1)
    segment[72:72 + len(name)] = name
    struct.pack_into('<QI', segment, 112, len(payload), len(head) + len(segment))
    return head + segment + payload


class CompareAgx(unittest.TestCase):
    def test_native_count_checks_nested_code_and_rejects_unknown_instructions(self):
        desc = SimpleNamespace(matches=lambda word: word == 1, decode_size=lambda _: 2, decode_mnem=lambda _: 'load')
        decoder = SimpleNamespace(instruction_descriptors=[desc], opcode_to_number=lambda b: int.from_bytes(b[:2], 'little'))
        data = macho(b'__compute', macho(b'__text', b'\1\0\1\0\0\0\0\0'))
        code = agx.section(agx.section(data, b'__compute'), b'__text')
        self.assertEqual(agx.instruction_mix(code, decoder), {'load': 2})
        with self.assertRaisesRegex(ValueError, 'unknown opcode at \\+0x2'):
            agx.instruction_mix(b'\1\0\2\0', decoder)
        with self.assertRaisesRegex(ValueError, 'invalid __compute extent'):
            agx.section(data[:-1], b'__compute')

    def test_report_does_not_count_missing_incompatible_or_undecoded_shaders(self):
        keys = [f'{i:016x}' for i in range(6)]
        good, bad, mismatch, missing, absent, other = keys
        mapping = dict.fromkeys(keys, 'compute')
        mapping[other] = 'geometry'
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            a, b = path / 'a', path / 'b'
            for directory, listed in ((a, [good, bad, mismatch, missing, other]), (b, [good, bad, mismatch, other])):
                directory.mkdir()
                for key in listed:
                    (directory / f'{key}_b.metallib').write_bytes(b'library')
            (a / f'{good}_b.metal').write_text('v = words[i];')
            (b / f'{good}_b.metal').write_text('__builtin_memcpy(&v, &words[i], sizeof(v));')

            def contexts(lib, *_):
                result = {(k, 'compute'): {('compute', (k + '_b', 'main0'))} for k in (good, bad)}
                result[mismatch, 'compute'] = {('compute', (mismatch + '_b', 'main0' if lib.name == 'a' else 'main1'))}
                return result

            def native(lib, context, *args):
                def one(status, **kw):
                    libraries = {f'{good}_b': lib.name, f'{bad}_b': lib.name}
                    if lib.name == 'b':
                        libraries[f'{absent}_bp'] = 'added'
                    return dict(signature='same', libraries=libraries, stage_libraries={'compute': f'{good}_b'},
                                stages={'compute': dict(status=status, **kw)})
                if context[1][0].startswith(bad) and lib.name == 'b':
                    return one('decode_failed', error='unknown opcode')
                n = 7 if lib.name == 'a' else 10
                return one('ok', instructions=n, native_bytes=2 * n, native_sha256=str(n), mnemonics={'load': n})

            opts = SimpleNamespace(jobs=2, work=path, pipelines={}, resume=False)
            progress = io.StringIO()
            with patch.object(agx, 'contexts', contexts), patch.object(agx, 'native', native), redirect_stderr(progress):
                rows = agx.compare(agx.inventory(a), agx.inventory(b), mapping, (), False, opts, None)
            self.assertIn('2 matched pipelines queued for 3 eligible shaders', progress.getvalue())
            self.assertRegex(progress.getvalue(), r'2/2 pipelines finished.*\(compared=1, decode_failed=1\)')
            self.assertEqual([r['status'] for r in rows], [
                'compared', 'decode_failed', 'no_matched_pipeline', 'missing_candidate', 'missing_both', 'unsupported_stage'])
            self.assertEqual(agx.write_report(path, {'gpu': 'g13g', 'scope': 'test'}, rows), 1)
            report = json.loads((path / 'report.json').read_text())
            self.assertEqual(report['summary']['increased'], 1)
            self.assertEqual(report['summary']['added_mnemonics_by_growing_shader_count'], [['load', 1]])
            self.assertEqual(report['shaders'][0]['mnemonic_delta'], {'load': 3})
            self.assertEqual(report['summary']['by_changed_msl_signal']['private_vector_copy'],
                             {'shaders': 1, 'grew': 1, 'shrank': 0, 'net_delta': 3})
            self.assertTrue(report['summary']['reconciles'])
            self.assertEqual(report['summary']['native_bytes'], {'baseline': 14, 'candidate': 20})
            self.assertFalse(report['shaders'][0]['identical_native'])
            self.assertEqual(report['shaders'][0]['partner_delta'],
                             {'added': [f'{absent}_bp'], 'removed': [], 'changed': [f'{bad}_b']})
            self.assertEqual(report['summary']['partner_changes'], {'_b': 1, '_bp': 1})
            with (path / 'report.tsv').open() as stream:
                self.assertEqual(next(csv.DictReader(stream, delimiter='\t'))['delta_instructions'], '3')
            self.assertIn('1 / 6 shaders compared', (path / 'report.md').read_text())

            self.assertEqual(agx.write_report(path, {'gpu': 'g13g', 'scope': 'test'},
                                              [rows[0], dict(rows[0], key=bad)]), 0)
            summary = json.loads((path / 'report.json').read_text())['summary']
            self.assertEqual(summary['by_changed_msl_signal']['private_vector_copy']['net_delta'], 6)

            rows[0]['status'] = 'pipeline_config_changed'
            self.assertEqual(agx.write_report(path, {'gpu': 'g13g', 'scope': 'test'}, rows[:1]), 1)
            summary = json.loads((path / 'report.json').read_text())['summary']
            self.assertEqual(summary['native_bytes'], {'baseline': 0, 'candidate': 0})
            self.assertEqual(summary['pipeline_config_changed'], 1)


class Scope(unittest.TestCase):
    def test_resume_uses_only_successful_automatic_rows_from_the_current_inputs(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            common = dict(status='compared', pipeline=['compute'], checkpoint_id='current')
            rows = [
                dict(common, key='same'),
                dict(common, key='other', checkpoint_id='old'),
                dict(common, key='explicit', pipeline=['explicit']),
                dict(common, key='error', status='compile_failed'),
                dict(common, key='same', pipeline=['explicit']),
            ]
            (path / 'rows.jsonl').write_text('\n'.join(map(json.dumps, rows)) + '\n{"truncated"')
            opts = SimpleNamespace(work=path, resume=True)
            self.assertEqual(agx.load_checkpoint(opts, 'current'),
                             {'same': dict(key='same', status='compared', pipeline=['compute'])})
            self.assertEqual(agx.load_checkpoint(opts, 'new'), {})

    def test_keys_file_separates_the_seen_set_from_the_game_map(self):
        with tempfile.TemporaryDirectory() as work:
            path, seen = Path(work) / 'seen', Path(work) / 'seen.txt'
            seen.write_text('# a playtest asked for these\n00013edd86fb5b0a\n00052f99752f1d38\textra\n')
            self.assertEqual(agx.read_keys(seen), ['00013edd86fb5b0a', '00052f99752f1d38'])
            (Path(work) / 'nope.txt').write_text('not-a-key\n')
            with self.assertRaisesRegex(ValueError, 'expected a 16-hex-digit base key'):
                agx.read_keys(Path(work) / 'nope.txt')
            self.assertEqual(agx.partner_suffix('00013edd86fb5b0a_bp@main0'), '_bp')
            with patch.object(agx, 'contexts', lambda *_: {}):
                rows = agx.compare((None, set()), (None, set()), {'00013edd86fb5b0a': 'vertex'}, (), False,
                                   SimpleNamespace(jobs=1, work=path, pipelines={}, resume=True), None,
                                   unmapped=('00052f99752f1d38',))
            self.assertEqual([r['status'] for r in rows], ['absent_from_shader_map', 'missing_both'])
            self.assertEqual(agx.write_report(path, {'gpu': 'g13g', 'scope': 'test',
                                                     'selection': dict(requested=2, in_shader_map=1,
                                                                       absent_from_shader_map=1,
                                                                       shader_map_keys=42847)}, rows), 1)
            text = (path / 'report.md').read_text()
            self.assertIn('|whole game shader map|42847|', text)
            self.assertIn('absent_from_shader_map', text)


if __name__ == '__main__':
    unittest.main()
