"""Direct StructuredIR-to-Metal checks using decoded Switch compute instructions."""
import json
import os
from pathlib import Path
import shutil
import struct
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
        code.write_bytes(overrides.pop('header', b'') + b''.join(ampere.inst(*x) for x in instructions))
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

    @unittest.skipUnless(sys.platform == 'darwin' and shutil.which('xcrun'), 'needs Metal')
    def test_hmma_half_accumulator_rounds_after_each_eight_products(self):
        import metal_kernel
        from test_dmsh_hmma import TranslatorFlags
        from test_dmsh_nvn2_buffers import ISETP_NE_P0_R5

        def mov(reg, word):
            return 0x000fc20000000fff, word << 32 | 0xff007802 | reg << 16

        hmma = (0x041ff0000000082c, TranslatorFlags.HMMA0[1])  # HMMA.16816.F16 R46, R36, R4, R44.
        exit_if_not_lane_zero = (ampere.EXIT[0], ampere.EXIT[1] & ~(0xf << 12))
        store = (0x000fe20000000900, 0x0000002e08ff7986)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            result = self.translate_code(root, 'metal', (
                ampere.ULDC_SB0, ampere.MOV_R8_UR4, ampere.MOV_R9_UR5,
                *(mov(r, 0x04000400) for r in range(36, 40)),
                *(mov(r, 0x3c003c00) for r in (4, 5, 44, 45)),
                ampere.waiting(hmma), ampere.s2r_tid(5), ampere.waiting(ISETP_NE_P0_R5),
                ampere.waiting(exit_if_not_lane_zero), ampere.waiting(store), ampere.EXIT), shared=0x1000)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            # Each block adds half an ULP to 1.0 and ties to even. Rounding just once adds a full ULP.
            self.assertEqual(metal_kernel.run((root / 'metal.metal').read_text(), 'main0', [0], 32,
                                              argument_buffer=True), [0x3c003c00])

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
    def test_stage_subword_stores_preserve_neighbouring_bytes(self):
        import metal_kernel

        # ISBEWR replaces byte 1 and halfword 1 of the same stage word.
        byte = (0x0041e8000000b000, 0x00000102ff007927)
        half = (0x0041e8000000b400, 0x00000202ff007927)
        mov = (0x000fc20000000fff, 0x00009abcff027802)  # MOV R2, 0x9abc
        for spill in (False, True):
            with self.subTest(spill=spill), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                result = self.translate_code(root, 'metal', (mov, byte, half, ampere.EXIT),
                                             stage_memory=[0, 0x10, 0x120, 0x400], shared=0x800,
                                             metal_mesh_scratch=spill)
                self.assertEqual(result.returncode, 0, result.stderr)
                source = (root / 'metal.metal').read_text()
                self.assertNotIn('atomic_compare_exchange', source)
                scratch = 'device uint* words = out + 1;' if spill else 'threadgroup uint words[512];'
                source += '''
kernel void probe(device uint* out [[buffer(0)]]) {
    ''' + scratch + '''
    words[72] = out[0];
    dm_stage_body(words);
    out[0] = words[72];
}
'''
                words = [0x12345678] + ([0] * 512 if spill else [])
                self.assertEqual(metal_kernel.run(source, 'probe', words, 1)[0], 0x9abcbc78)

    @unittest.skipUnless(sys.platform == 'darwin' and shutil.which('xcrun'), 'needs Metal')
    def test_fragment_emits_typed_color_entry_with_bitcasts(self):
        import dmsh_abi
        import dmsh_chain
        import metal_kernel
        import test_dmsh_nvn2_buffers as graphics

        header = bytearray(graphics.PS_SPH)
        struct.pack_into('<I', header, 18 * 4, 0x11)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            result = self.translate_code(root, 'metal', (
                graphics.ULDC64_C29_10, graphics.LDG_R0_UR4, ampere.EXIT),
                header=header, stage='ps', stage_bank=29)
            self.assertEqual(result.returncode, 0, result.stderr)
            metal = json.loads((root / 'metal.res.json').read_text())['metal']
            self.assertEqual(metal['entry_u'], 'main0_u')
            self.assertTrue(metal['blend_fixup'])
            self.assertEqual([x['attribute'] for x in metal['outputs']], ['color(0)', 'color(1)'])
            source = root / 'metal.metal'
            text = source.read_text()
            self.assertIn(f'dm_ui0 [[function_constant({dmsh_abi.UINT_FC})]]', text)
            self.assertIn(f'dm_si1 [[function_constant({dmsh_abi.SINT_FC + 1})]]', text)
            self.assertIn('as_type<uint4>(value.color0)', text)
            self.assertIn('as_type<int4>(value.color1)', text)
            self.assertIn(f'blend [[buffer({dmsh_abi.BLEND_BUFFER})]]', text)
            self.assertIn(f'dm_blend_off [[function_constant({dmsh_abi.BLEND_OFF_FC})]]', text)
            self.assertIn('ctx.stageOut.color1 = dm_blend_color(ctx.stageOut.color1, blend, 2u);', text)
            self.assertIn('if (dm_fp1) result.color1_fp = dm_blend_color(value.color1, blend, 2u);', text)
            self.assertIn('if (dm_si1) result.color1_si = as_type<int4>(value.color1);', text)
            compiled = subprocess.run([*dmsh_chain.MAC_METAL, str(source), '-o', str(root / 'out.air')],
                                      capture_output=True, text=True)
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            blend = text[text.index('struct DmBlendState'):text.index('constant bool dm_ui0')]
            blend = blend.replace(f'[[function_constant({dmsh_abi.BLEND_OFF_FC})]]', '= false')
            blend = blend.replace('is_function_constant_defined(dm_blend_off) && dm_blend_off', 'dm_blend_off')
            probe = '#include <metal_stdlib>\nusing namespace metal;\n' + blend + '''
constant DmBlendState state = {1u, 0u};
kernel void probe(device uint* words [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    uint4 input = uint4(words[i * 4], words[i * 4 + 1], words[i * 4 + 2], words[i * 4 + 3]);
    uint4 result = as_type<uint4>(dm_blend_color(as_type<float4>(input), state, 0u));
    for (uint j = 0; j < 4; j++) words[i * 4 + j] = result[j];
}
'''
            rgb = [0x7fc00000, 0xff800000, 0x3f000000]
            self.assertEqual(metal_kernel.run(probe, 'probe', [*rgb, 0, *rgb, 0x3f800000], 2),
                             [0, 0, rgb[2], 0, *rgb, 0x3f800000])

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
