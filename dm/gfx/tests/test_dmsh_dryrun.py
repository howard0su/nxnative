#!/usr/bin/env python3
"""dmsh_dryrun.py's two job builders and its Direct Metal route: synthetic NVN2 and NVN1 shader
packages, so the survey's own job building is checked without a game: the control-section fields it reads
(dmsh_ampere.py for Switch 2, the NVN driver's offsets for Switch 1), the deduplication and the key, and that a
record is reported rather than translated when its control section lies about its code area, says a ray-tracing
stage record, or holds a split Maxwell vertex program the survey cannot merge. Run with DMSH_TEST_XLATE set to the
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


class Nvn1Job(unittest.TestCase):
    """dmsh_dryrun.py's mirror of dmsh_build.py job_for for an NVN1 (Switch 1) package: the fields of the NVN driver's
    control section it reads, the key it forms, and the records it reports instead of translating. No translator and no
    GPU needed: these check the job the survey would submit."""

    VS_MAGIC, CS_MAGIC = bytes.fromhex('78563412'), bytes.fromhex('79563412')   # the Maxwell shader type in the code header

    def job(self, name, code, ctl, backend='metal'):
        with tempfile.TemporaryDirectory() as work:
            j, why = dmsh_dryrun.nvn1_job('0' * 16, name, code, bytes(ctl), work, backend)
            if why: return None, why
            keep = ('key', 'stage', 'code', 'tex', 'img', 'attr', 'fout', 'c1', 'debug', 'reduced')
            return {'stage': j['stage'], 'c1': j['c1'], 'extra': {k: v for k, v in j.items() if k not in keep},
                    'code': Path(work, '0' * 16 + '.bin').read_bytes()}, None

    def ctl(self, *, c1o=0x100, c1t=0x200, early=0, tf=(0, 0, 0, 0), pair=(0, 0, 0, 0, 0, 0), mode=None, own=0x880):
        ctl = bytearray(0x880)
        ctl[:4] = bytes.fromhex('34127698')                    # the control magic; not an NVN2 section, which has version 0xc9 at +4
        struct.pack_into('<I', ctl, 0x20, own)                 # the section's own length, which the key takes
        struct.pack_into('<2I', ctl, 0x700, c1o, c1t)          # c1: its offset in the code area, and the area's length
        ctl[0x718] = early                                     # a pixel shader's early-fragment-test flag
        struct.pack_into('<4H', ctl, 0x6dc, *tf)               # transform-feedback stream strides
        struct.pack_into('<6I', ctl, 0x748, *pair)             # VertexA / VertexB: the SPH offset and length of each part
        if mode is not None:                                                  # a domain shader's tessellation mode: mode and spacing at +0x738 / +0x73c, vertex order at +0x744
            struct.pack_into('<2I', ctl, 0x738, *mode[:2]); struct.pack_into('<I', ctl, 0x744, mode[2])
        return ctl

    def code(self, *, magic=VS_MAGIC, head=0x30, sph=b'', body=b'\x00' * 0x80, c1=b'\x11' * 0x100):
        return magic + bytes(head - 4) + sph + body + c1

    def test_the_key_takes_the_sections_own_length(self):
        # shader_split.py key_ctl: a section keyed by its own length at +0x20 when that lies in 0x760..0x880
        # (Super Mario 3D World + Bowser's Fury has 2,888 of 0x850), by 0x880 otherwise; the bytes past it are the
        # next record's data, and the copies of one shader differ only there.
        self.assertEqual(dmsh_dryrun.ctl_key(bytes(self.ctl(own=0x850)) + bytes(0x100)), bytes(self.ctl(own=0x850))[:0x850])
        self.assertEqual(dmsh_dryrun.ctl_key(bytes(self.ctl()) + bytes(0x100)), bytes(self.ctl())[:0x880])

    def test_pixel_job_takes_c1_and_the_early_test_from_the_control_section(self):
        code = self.code(sph=bytes(0x50), c1=b'\x22' * 0x100)      # 0x30 header, the 0x50 SPH, instructions, c1 at +0x100
        j, why = self.job('ps_x.bin', code, self.ctl(early=1))
        self.assertIsNone(why, why)
        self.assertEqual(j['stage'], 'ps')
        self.assertEqual(j['c1'], '22' * 0x100)                     # code[+0x100:+0x200], not a segment of the control section
        self.assertEqual(j['code'], code[0x30:])                    # the 0x30-byte header is stripped; the SPH starts the job
        self.assertEqual(j['extra']['early_fragment_tests'], True)
        self.assertEqual(j['extra']['backend'], 'metal')

    def test_a_pixel_shader_that_writes_depth_keeps_the_late_test(self):
        sph = bytearray(0x50)
        struct.pack_into('<I', sph, 19 * 4, 2)                      # SPH word 19 bit 1: OmapDepth (dmsh_build.py early_fragment_tests)
        j, why = self.job('ps_x.bin', self.code(sph=bytes(sph), c1=b'\x22' * 0x100), self.ctl(early=1))
        self.assertIsNone(why, why)
        self.assertNotIn('early_fragment_tests', j['extra'])

    def test_compute_header_and_plain_compute(self):
        code = self.code(magic=self.CS_MAGIC, head=0x100, c1=b'\x00' * 0x100)   # header and zero padding to the instructions at +0x100
        j, why = self.job('cs_x.bin', code, self.ctl(c1o=0x180, c1t=0x280))
        self.assertIsNone(why, why)
        self.assertEqual(j['code'], code[0x100:])                   # instructions from code +0x100, not from +0x30
        plain = self.code(magic=self.VS_MAGIC, c1=b'\x33' * 0x100)    # a compute record without the 0x12345679 header: 0x30 header, instructions, c1
        j, why = self.job('cs_y.bin', plain, self.ctl(c1o=0xb0, c1t=0x1b0))
        self.assertIsNone(why, why)
        self.assertEqual(j['code'], plain)                          # no header magic: compute is not stripped (job_for)

    def test_compute_header_without_its_padding_reported(self):
        code = self.code(magic=self.CS_MAGIC, head=0x100, c1=b'\x00' * 0x100)
        code = code[:0x40] + b'\xff' + code[0x41:]      # the padding that must hold the instructions to +0x100 is not zero
        j, why = self.job('cs_x.bin', code, self.ctl(c1o=0x180, c1t=0x280))
        self.assertIsNone(j)
        self.assertIn('+0x100', why, why)

    def test_c1_outside_the_code_area_reported(self):
        j, why = self.job('ps_x.bin', self.code(sph=bytes(0x50)), self.ctl(c1t=0x9000))
        self.assertIsNone(j)
        self.assertIn('+0x700', why, why)

    def test_split_vertex_program_reported_not_translated(self):
        # dmsh_build.py vertex_ab merges VertexA and VertexB into one program; the survey runs no such rewrite, so it
        # says so instead of submitting half a shader.
        code = self.code(head=0x30, sph=bytes(0x50), body=bytes(0x100), c1=b'\x11' * 0x100)
        j, why = self.job('vs_x.bin', code, self.ctl(c1o=0x180, c1t=0x280, pair=(0x30, 0x100, 0x130, 0x100, 0, 0)))
        self.assertIsNone(j)
        self.assertIn('VertexA', why, why)

    def test_transform_feedback_recorded_as_left_out(self):
        before = sum(dmsh_dryrun.NOTES.values())
        code = self.code(sph=bytes(0x50), body=bytes(0x100), c1=b'\x11' * 0x100)
        j, why = self.job('vs_x.bin', code, self.ctl(c1o=0x180, c1t=0x280, tf=(16, 0, 0, 0)))
        self.assertIsNone(why, why)                                 # the shader itself is still surveyed; only its capture entry point is not
        self.assertEqual(sum(dmsh_dryrun.NOTES.values()) - before, 1, dict(dmsh_dryrun.NOTES))

    def test_domain_mode_from_the_control_section(self):
        # dmsh_tess.control_mode: the translator answers a fixed default without this (dmsh_build.py job_for)
        code = self.code(sph=bytes(0x50), body=bytes(0x100), c1=b'\x11' * 0x100)
        j, why = self.job('ds_x.bin', code, self.ctl(c1o=0x180, c1t=0x280, mode=(0x0004, 0x0202, 0x0901)))
        self.assertIsNone(why, why)
        self.assertEqual(j['extra']['tess_mode'], {'mode': 'triangles', 'spacing': 'equal', 'winding': 'ccw'}, j['extra'])

if __name__ == '__main__':
    unittest.main()
