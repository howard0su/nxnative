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


class DirectReflection(unittest.TestCase):
    def test_uniform_handle_table_maps_to_replay_without_msl(self):
        import dmsh_reflect

        element_types = ('texture2d_array<float, access::sample>', 'sampler')
        names = ('fp_t2das_cb10_2', 'fp_t2das_cb10_2Smplr')
        arguments = [
            dict(arg_id=i, binding=20, msl_name=name, msl_type=f'constant DmHandleTable_{name}*',
                 table_element=element, atomic=False)
            for i, (name, element) in enumerate(zip(names, element_types))
        ]
        bindings = dmsh_reflect.reflect('table', 'ps', '', {'metal': {'arguments': arguments}, 'sbufs': []})
        self.assertEqual([(b['kind'], b['elem'], b['reg'], b['off']) for b in bindings],
                         [('tex_htab', element_types[0], 7, 8), ('samp_htab', element_types[1], 7, 8)])


@unittest.skipUnless(os.environ.get('DMSH_TEST_XLATE'), 'needs offline translator')
class MetalCodeGen(unittest.TestCase):
    def translate_code(self, root, backend, instructions, **overrides):
        code = root / 'k.bin'
        code.write_bytes(b''.join(ampere.inst(*x) for x in instructions))
        job = dict(key=backend, backend=backend, stage='cs', arch='sm86', code=str(code),
                   tex={}, img={}, attr={}, fout={}, local=[32, 1, 1], nvn2_cs=[0, 1, 0, 0x20, 0], debug=True)
        job.update(overrides)
        jobs = root / 'jobs.json'
        jobs.write_text(json.dumps([job]))
        return subprocess.run([os.environ['DMSH_TEST_XLATE'], str(jobs), str(root)], capture_output=True, text=True)

    def translate(self, root, backend, src_offset=4, dst_offset=8, **overrides):
        # LDG.E.32 R6, [R8.64 + src_offset]; STG.E.32 [R8.64 + dst_offset], R6.
        hi, lo = ampere.HalfRed.LDG_R6
        ldg = (hi, (lo & ~(0xffffff << 40)) | src_offset << 40)
        store = (0x000fe20000000900, 0x0000000608ff7986 | dst_offset << 40)
        return self.translate_code(root, backend, (
            ampere.ULDC_SB0, ampere.MOV_R8_UR4, ampere.MOV_R9_UR5, ldg, ampere.waiting(store), ampere.EXIT), **overrides)

    @unittest.skipUnless(sys.platform == 'darwin' and shutil.which('xcrun'), 'needs Metal')
    def test_packed_half_fma_rounds_once_on_gpu(self):
        import metal_kernel

        hi, lo = ampere.HalfRed.LDG_R6

        def load(reg, offset):
            return hi, (lo & ~((0xffffff << 40) | (0xff << 16))) | offset << 40 | reg << 16

        fma = (0x000fe20000000014, 0x0000001513067231)  # HFMA2 R6, R19, R21, R20.
        store = (0x000fe20000000900, 0x0000000608ff7986)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            result = self.translate_code(root, 'metal', (
                ampere.ULDC_SB0, ampere.MOV_R8_UR4, ampere.MOV_R9_UR5, load(19, 4), load(21, 8), load(20, 12),
                ampere.waiting(fma), ampere.waiting(store), ampere.EXIT))
            self.assertEqual(result.returncode, 0, result.stderr)
            # Low lane rounds to 0x46dd directly; rounding through FP32 would yield 0x46de.
            words = [0, 0x3c00353a, 0x40004d41, 0x42000c5f]
            self.assertEqual(metal_kernel.run((root / 'metal.metal').read_text(), 'main0', words, 1,
                                              argument_buffer=True), [0x450046dd, *words[1:]])

    def test_compute_vote_modes(self):
        for mode, builtins in enumerate((('simd_all',), ('simd_any',), ('simd_all', 'simd_any'))):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                hi, lo = ampere.Vote.VOTE
                vote = hi & ~(7 << 8) | mode << 8, lo
                result = self.translate_code(root, 'metal', (
                    ampere.s2r_tid(6), ampere.s2r_tid(9), ampere.s2r_tid(19), ampere.s2r_tid(20),
                    *(ampere.waiting(i) for i in (ampere.Vote.FSETP, vote, ampere.Vote.MOV_P0, ampere.STORE)),
                    ampere.EXIT), shared=0x1000)
                self.assertEqual(result.returncode, 0, result.stderr)
                source = (root / 'metal.metal').read_text()
                for builtin in builtins:
                    self.assertIn(f'{builtin}(', source)

    @unittest.skipUnless(sys.platform == 'darwin' and shutil.which('xcrun'), 'needs Metal')
    def test_swizzle_add_and_high_multiply_on_gpu(self):
        import metal_kernel

        hi, lo = ampere.HalfRed.LDG_R6

        def load(reg, offset):
            return hi, (lo & ~((0xffffff << 40) | (0xff << 16))) | offset << 40 | reg << 16

        store = (0x000fe20000000900, 0x0000000608ff7986)
        for opcode, words, expected in (
                ((0x000fe20000000015, 0x0000000113067822), [0, 0x40000000, 0x41200000], 0x41000000),
                ((0x000fe200000000ff, 0x0000001513067227), [0, 0xffffffff, 2], 1),
                ((0x000fe200000002ff, 0x0000001513067227), [0, 0xffffffff, 2], 0xffffffff)):
            with self.subTest(opcode=opcode), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                result = self.translate_code(root, 'metal', (
                    ampere.ULDC_SB0, ampere.MOV_R8_UR4, ampere.MOV_R9_UR5, load(19, 4), load(21, 8),
                    ampere.waiting(opcode), ampere.waiting(store), ampere.EXIT))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(metal_kernel.run((root / 'metal.metal').read_text(), 'main0', words, 1,
                                                  argument_buffer=True), [expected, *words[1:]])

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
