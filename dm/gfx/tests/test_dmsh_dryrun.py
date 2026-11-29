#!/usr/bin/env python3
"""dmsh_dryrun.py's Direct Metal route: a synthetic NVN2 shader package, so the survey's own job
building is checked without a game: the control-section fields (dmsh_ampere.py) it reads, the
deduplication, and that a record is reported rather than translated when its control section lies
about its code area or says a ray-tracing stage record. Run with DMSH_TEST_XLATE set to the
translator the chain's lock records."""
import gzip
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'tools'))
sys.path.insert(0, str(HERE))
import dmsh_dryrun

FIXTURE = HERE / 'ampere_orin'


def nvn2_cs_record(key, program, *, lie=False, stage=5):
    """One package record: 'BTCDBTCD', the key at +0x08, control length at +0x28 and code length at
    +0x2c, the header padded to 0x38, then the code area and the control section (shader_split.py).
    The control section is the NVN2 form dmsh_ampere.py reads (version 0xc9). With lie, its +0x44
    claims a code area longer than the record holds."""
    ctl = bytearray(0xd8)
    struct.pack_into('<II', ctl, 0, 0x98761234, 0xc9)
    struct.pack_into('<I', ctl, 0x38, len(program))                       # instructions, SPH included
    struct.pack_into('<I', ctl, 0x40, len(program))                       # c1 starts where the instructions end: no c1
    struct.pack_into('<I', ctl, 0x44, len(program) + (0x100 if lie else 0))   # the code area's length
    ctl[0x56] = stage                                                   # 5 compute, 8 a ray-tracing stage record
    struct.pack_into('<8I', ctl, 0xa9, 4, 4, 0, 0, 0, 0, 0, 0)            # the eight push blocks, in words
    rec = bytearray(b'BTCDBTCD' + bytes.fromhex(key) + bytes(0x28))
    struct.pack_into('<2I', rec, 0x28, len(ctl), len(program))
    return bytes(rec) + program + bytes(ctl)


class DirectRoute(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.environ.get('DMSH_TEST_XLATE'):
            raise unittest.SkipTest('set DMSH_TEST_XLATE to the offline translator')
        if not shutil.which('xcrun') or sys.platform != 'darwin':
            raise unittest.SkipTest('needs the Metal compiler')
        manifest = json.loads((FIXTURE / 'manifest.json').read_text())
        blob = gzip.decompress((FIXTURE / 'ampere_orin.u32.gz').read_bytes())
        op = next(o for o in manifest['ops'] if o['name'] == 'fadd_rn')
        cls.program = blob[op['prog'][0]:op['prog'][0] + op['prog'][1]]

    def survey(self, records, route='metal'):
        with tempfile.TemporaryDirectory() as pkg, tempfile.TemporaryDirectory() as out:
            Path(pkg, 'cs_test.bin').write_bytes(b''.join(records))
            dmsh_dryrun.main(pkg, route, out)
            return json.loads(Path(out, 'dryrun.json').read_text())

    def test_nv2_record_builds_through_direct(self):
        res = self.survey([nvn2_cs_record('11' * 8, self.program)])
        self.assertEqual([(r[2], r[1]) for r in res], [('ok', 'cs_test.bin')], res)

    def test_same_record_through_both_routes(self):
        # the survey builds the same job for either backend; only the translator's output differs
        for route in ('metal', 'spirv'):
            res = self.survey([nvn2_cs_record('77' * 8, self.program)], route)
            self.assertEqual([(r[2], r[1]) for r in res], [('ok', 'cs_test.bin')], (route, res))

    def test_same_shader_once(self):
        one, other = nvn2_cs_record('11' * 8, self.program), nvn2_cs_record('22' * 8, self.program)
        res = self.survey([one, one, nvn2_cs_record('33' * 8, self.program[:len(self.program) // 2])])
        self.assertEqual(len(res), 2, res)   # the repeated record is one shader; a shorter program is another

    def test_the_key_omits_the_shader_id_and_the_trailing_control(self):
        # The survey keys a shader as shader_split.py key_ctl and the host's keys_hash do: the first 0x48 control
        # bytes with the shader's own id at +0x30 zeroed, then the code area. Two records of one shader differ
        # exactly there - the copies of a shader in a package carry different ids at +0x30, and what lies past
        # 0x48 is the rest of the control section, which runs to 0x1970 bytes in Ocarina of Time - and are one shader.
        one = nvn2_cs_record('11' * 8, self.program)
        ctl = 0x38 + len(self.program)
        other = bytearray(one)
        struct.pack_into('<I', other, ctl + 0x30, 0xdeadbeef)
        other[ctl + 0x60] ^= 0xFF
        res = self.survey([one, bytes(other)])
        self.assertEqual([(r[2], r[1]) for r in res], [('ok', 'cs_test.bin')], res)

    def test_control_section_that_lies_about_the_code_area(self):
        res = self.survey([nvn2_cs_record('44' * 8, self.program, lie=True)])
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0][2], 'job', res)
        self.assertIn('+0x44', res[0][3], res)

    def test_ray_tracing_stage_record_refused(self):
        # dmsh_build.py job_for raises for such a record; the survey reports it instead of translating it as an ordinary shader
        res = self.survey([nvn2_cs_record('55' * 8, self.program, stage=8)])
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0][2], 'job', res)
        self.assertIn('+0x56', res[0][3], res)


if __name__ == '__main__':
    unittest.main()
