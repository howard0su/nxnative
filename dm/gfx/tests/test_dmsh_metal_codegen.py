"""Direct StructuredIR-to-Metal checks using decoded Switch compute instructions."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_dmsh_ampere_alu as ampere


@unittest.skipUnless(os.environ.get('DMSH_TEST_XLATE'), 'needs offline translator')
class MetalCodeGen(unittest.TestCase):
    def translate(self, root, backend, src_offset=4, dst_offset=8, **overrides):
        # LDG.E.32 R6, [R8.64 + src_offset]; STG.E.32 [R8.64 + dst_offset], R6.
        hi, lo = ampere.HalfRed.LDG_R6
        ldg = (hi, (lo & ~(0xffffff << 40)) | src_offset << 40)
        store = (0x000fe20000000900, 0x0000000608ff7986 | dst_offset << 40)
        code = root / 'k.bin'
        code.write_bytes(b''.join(ampere.inst(*x) for x in (
            ampere.ULDC_SB0, ampere.MOV_R8_UR4, ampere.MOV_R9_UR5, ldg, ampere.waiting(store), ampere.EXIT)))
        job = dict(key=backend, backend=backend, stage='cs', arch='sm86', code=str(code),
                   tex={}, img={}, attr={}, fout={}, local=[32, 1, 1], nvn2_cs=[0, 1, 0, 0x20, 0], debug=True)
        job.update(overrides)
        jobs = root / 'jobs.json'
        jobs.write_text(json.dumps([job]))
        return subprocess.run([os.environ['DMSH_TEST_XLATE'], str(jobs), str(root)], capture_output=True, text=True)

    def test_unsupported_stage_has_no_fallback(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            result = self.translate(root, 'metal', stage='gs')
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Direct Metal only supports ordinary compute, vertex and fragment jobs', result.stderr)
            self.assertFalse((root / 'metal.spv').exists())
            self.assertFalse((root / 'metal.metal').exists())

    def test_direct_metadata_names_the_emitted_bindings(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            result = self.translate(root, 'metal')
            self.assertEqual(result.returncode, 0, result.stderr)
            res = json.loads((root / 'metal.res.json').read_text())
            metal = res['metal']
            source = (root / 'metal.metal').read_text()
            self.assertIn(f"kernel void {metal['entry']}(", source)
            self.assertIsNone(metal['entry_z'])
            self.assertEqual(metal['inputs'], [])
            self.assertEqual(metal['outputs'], [])
            storage = next(a for a in metal['arguments'] if a['msl_type'] == 'device uint*')
            self.assertEqual(storage['binding'], res['sbufs'][0]['binding'])
            for arg in metal['arguments']:
                self.assertIn(f"{arg['msl_type']} {arg['msl_name']} [[id({arg['arg_id']})]];", source)

    @unittest.skipUnless(sys.platform == 'darwin' and shutil.which('xcrun'), 'needs Metal')
    def test_bounded_copy_matches_legacy_gpu_result(self):
        import dmsh_chain
        import metal_kernel

        for src_offset, dst_offset, expected in (
                (4, 8, [7, 11, 11, 19]),
                (16, 8, [7, 11, 0, 19]),
                (4, 16, [7, 11, 13, 19])):
            with self.subTest(src=src_offset, dst=dst_offset), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                direct = self.translate(root, 'metal', src_offset, dst_offset)
                self.assertEqual(direct.returncode, 0, direct.stderr)
                self.assertFalse((root / 'metal.spv').exists())
                legacy = self.translate(root, 'spirv', src_offset, dst_offset)
                self.assertEqual(legacy.returncode, 0, legacy.stderr)
                cross = subprocess.run([dmsh_chain.SPIRV_CROSS, *dmsh_chain.CROSS_MSL, str(root / 'spirv.spv')],
                                       check=True, capture_output=True, text=True)
                for source in ((root / 'metal.metal').read_text(), cross.stdout):
                    self.assertEqual(metal_kernel.run(source, 'main0', [7, 11, 13, 19], 1, argument_buffer=True), expected)
