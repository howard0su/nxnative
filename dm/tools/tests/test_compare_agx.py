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
                if context[1][0].startswith(bad) and lib.name == 'b':
                    return (), {'compute': dict(status='decode_failed', error='unknown opcode')}
                n = 7 if lib.name == 'a' else 10
                return (), {'compute': dict(status='ok', instructions=n, native_bytes=2 * n,
                                             native_sha256=str(n), mnemonics={'load': n})}

            opts = SimpleNamespace(jobs=2, work=path, pipelines={})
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
            with (path / 'report.tsv').open() as stream:
                self.assertEqual(next(csv.DictReader(stream, delimiter='\t'))['delta_instructions'], '3')
            self.assertIn('1 / 6 mapped shaders compared', (path / 'report.md').read_text())


if __name__ == '__main__':
    unittest.main()
