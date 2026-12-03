"""Direct StructuredIR-to-Metal checks using decoded Switch compute instructions.
Maxwell (Switch 1) programs come from test_dmsh_maxwell_ftz.py's encoders."""
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_dmsh_ampere_alu as ampere
import test_dmsh_maxwell_ftz as maxwell


class DirectReflection(unittest.TestCase):
    def test_the_direct_build_carries_the_read_only_flag_with_the_early_entry(self):
        # The host reads early_read_only only inside the entry_early branch (nvn_mtl.m): a
        # discarding fragment's early entry is usable only under a read-only depth compare,
        # so the flag must reach the reflection together with the entry name.
        import ast

        path = Path(__file__).resolve().parents[1] / 'tools' / 'dmsh_build.py'
        text = path.read_text()
        fn = next(n for n in ast.walk(ast.parse(text)) if isinstance(n, ast.FunctionDef) and n.name == 'finish_direct')
        entry = next(d for d in ast.walk(fn) if isinstance(d, ast.Dict)
                     and any(k is not None and k.value == 'entry_early' for k in d.keys))
        self.assertIn('early_read_only', ast.get_source_segment(text, entry))

    def test_the_direct_build_carries_the_screen_varyings_of_a_vertex_shader(self):
        # The host proves the draw around them (its viewport is the whole target, its origin the upper left and no
        # geometry stage sits between): without raster.screen, from the generator's screen_locations, the projective
        # tile read of a same-pass feedback write stays unproven (nvn_mtl.m scr_proof).
        import ast

        path = Path(__file__).resolve().parents[1] / 'tools' / 'dmsh_build.py'
        text = path.read_text()
        fn = next(n for n in ast.walk(ast.parse(text)) if isinstance(n, ast.FunctionDef) and n.name == 'finish_direct')
        raster = next(d for d in ast.walk(fn) if isinstance(d, ast.Assign)
                      and any(getattr(t, 'id', '') == 'raster' for t in d.targets)
                      and any(k is not None and k.value == 'pos_attr' for k in getattr(d.value, 'keys', [])))
        source = ast.get_source_segment(text, raster)
        self.assertIn("'screen'", source)
        self.assertIn('screen_locations', source)

    def test_sampler_border_uses_the_bit_emitted_by_codegen(self):
        import dmsh_reflect

        args = [
            dict(arg_id=0, binding=4, msl_name='fp_t_tcb_8Smplr', msl_type='sampler', atomic=False),
            dict(arg_id=1, binding=4, msl_name='fp_t_tcb_8Smplr_w', msl_type='sampler', atomic=False, border_bit=2),
            dict(arg_id=2, binding=-1, msl_name='dm_border', msl_type='constant DmBorder*', atomic=False),
        ]
        bindings = dmsh_reflect.reflect('border', 'ps', '', {'metal': {'arguments': args}, 'sbufs': []})
        self.assertEqual([(b['kind'], b.get('border_bit')) for b in bindings],
                         [('samp_tex', None), ('samp_tex', 2), ('border', None)])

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
    @staticmethod
    def translate_code(root, backend, instructions, **overrides):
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

    @unittest.skipUnless(sys.platform == 'darwin' and shutil.which('clang'), 'needs Metal')
    def test_runtime_integer_arithmetic_wraps_without_offline_flags(self):
        import metal_kernel

        # R5 gets a dynamic input; R6 is (R5 * R5 + 1) + 0x7fffffff, modulo 2**32.
        hi, lo = ampere.HalfRed.LDG_R6
        read = (hi, (lo & ~(0xff << 16)) | 5 << 16)
        imad = (0x000fc200078e0a05, 0x0000000105067424)
        add = (0x000fc80007ffe0ff, 0x7fffffff06067810)
        store = (0x000fe20000000900, 0x0000000608ff7986)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            result = self.translate_code(root, 'metal', (
                ampere.ULDC_SB0, ampere.MOV_R8_UR4, ampere.MOV_R9_UR5, read, ampere.waiting(imad),
                add, ampere.waiting(store), ampere.EXIT))
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            source = (root / 'metal.metal').read_text()
            for value in (0x10001, 0x7fffffff, 0x80000000):
                with self.subTest(value=value):
                    self.assertEqual(metal_kernel.run(source, 'main0', [0, value], 1, argument_buffer=True, runtime=True),
                                     [(value * value + 0x80000000) & 0xffffffff, value])

    def test_first_invocation_stores_are_removed_and_reflected_together(self):
        import dmsh_reflect
        from test_dmsh_nvn2_buffers import ISETP_NE_P0_R5

        group_x = (0x000e260000002500, 0x7919 | 5 << 16)
        zero = (0x000fc20000000fff, 0x00067802)
        store = (0x000fe20000000900, 0x0000000608ff7986)
        guarded = (store[0], (store[1] & ~(15 << 12)) | 8 << 12)  # @!P0
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for name, input_op, local, count, hoist in (
                ('singleton', group_x, [1, 1, 1], 1, True),
                ('four', group_x, [1, 1, 1], 4, True),
                ('overflow', group_x, [1, 1, 1], 5, False),
                ('lanes', group_x, [32, 1, 1], 1, False),
                ('every_group', ampere.s2r_tid(5), [32, 1, 1], 1, False),
            ):
                with self.subTest(case=name):
                    stores = [(guarded[0], guarded[1] | (4 * n) << 40) for n in range(count)]
                    result = self.translate_code(root, 'metal', (
                        ampere.ULDC_SB0, ampere.MOV_R8_UR4, ampere.MOV_R9_UR5, input_op,
                        ampere.waiting(ISETP_NE_P0_R5), zero, *map(ampere.waiting, stores), ampere.EXIT),
                        key=name, local=local)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    res = json.loads((root / f'{name}.res.json').read_text())
                    metal = res['metal']
                    bindings = dmsh_reflect.reflect(name, 'cs', '', res)
                    if hoist:
                        [reset_binding] = [b for b in bindings if b['msl_name'] == metal['first_store'][0]['buffer']]
                        self.assertEqual((reset_binding['kind'], reset_binding['reg']), ('sbuf', 0))
                    self.assertEqual([(x['word'], x['value']) for x in metal['first_store']],
                                     [(n, 0) for n in range(count)] if hoist else [])
                    source = (root / f'{name}.metal').read_text()
                    self.assertEqual(bool(re.search(r'cp_s0\[.+\] =', source)), not hoist)

    def test_first_store_does_not_move_before_an_atomic_read(self):
        from test_dmsh_nvn2_buffers import ISETP_NE_P0_R5

        group_x = (0x000e260000002500, 0x7919 | 5 << 16)
        atomic = (0x004e680000000000, 0x0007fc0cff0c738c)  # ATOMS.ADD.U32 R12, [RZ + 0x7fc], R12.
        zero = (0x000fc20000000fff, 0x00067802)
        reset = (0x000fe20000000900, (0x0000000608ff7986 & ~(15 << 12)) | 8 << 12)
        use = (0x000fe20000000900, 0x0000040c08ff7986)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            result = self.translate_code(root, 'metal', (
                ampere.ULDC_SB0, ampere.MOV_R8_UR4, ampere.MOV_R9_UR5, group_x, atomic,
                ampere.waiting(ISETP_NE_P0_R5), zero, ampere.waiting(reset), ampere.waiting(use), ampere.EXIT),
                local=[1, 1, 1], shared=0x800)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(json.loads((root / 'metal.res.json').read_text())['metal']['first_store'], [])

    def test_flat_first_store_cannot_assume_other_group_coordinates_are_zero(self):
        from test_dmsh_nvn2_buffers import ISETP_NE_P0_R5

        group_x = (0x000e260000002500, 0x7919 | 5 << 16)
        reset = (0x000fe20000000900, (0x0000000608ff7986 & ~(15 << 12)) | 8 << 12)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for axis in (1, 2):
                group_other = (0x000e260000002500 + (axis << 8), 0x7919 | 6 << 16)
                result = self.translate_code(root, 'metal', (
                    ampere.ULDC_SB0, ampere.MOV_R8_UR4, ampere.MOV_R9_UR5, group_x, group_other,
                    ampere.waiting(ISETP_NE_P0_R5), ampere.waiting(reset), ampere.EXIT), local=[1, 1, 1])
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(json.loads((root / 'metal.res.json').read_text())['metal']['first_store'], [])

    def test_first_store_shifted_coordinates_and_split_constant(self):
        from test_dmsh_hull_cbe import iadd, isetp_ne, mov32i, s2r, stg
        from test_dmsh_storage_offset import iadd_c, shl_i, mov_c

        def predicated(op): return (op & ~(15 << 16)) | 8 << 16
        prefix = (iadd_c(2, 255, 0, 0x310, cc=True), iadd_c(3, 255, 0, 0x314, x=True),
                  s2r(5, 0x25), s2r(6, 0x21), shl_i(5, 5, 5), iadd(5, 6, 5), isetp_ne(5, 255))
        zero_store = predicated(stg(2, 255))
        held = (mov_c(9, 3, 0), predicated(mov32i(9, 1)))
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for name, body, size, expected in (
                ('shift', (zero_store,), 32, [(0, 0)]),
                ('wrong_shift', (zero_store,), 16, []),
                ('held', (*held, zero_store, predicated(stg(2, 9)) | 4 << 20), 32, [(0, 0), (1, 1)]),
                ('after_barrier', (zero_store, 0xf0a81b8000070000, zero_store | 4 << 20), 32, []),
                ('first_coordinate', (zero_store, predicated(stg(2, 6)) | 4 << 20), 32, [(0, 0), (1, 0)]),
                ('unknown_value', (mov_c(9, 3, 0), zero_store, predicated(stg(2, 9)) | 4 << 20), 32, []),
            ):
                with self.subTest(case=name):
                    result = self.translate_code(root, 'metal', (), arch='sm50', local=[size, 1, 1], key=name,
                                                 header=maxwell.code(*prefix, *body, maxwell.EXIT))
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    stores = json.loads((root / f'{name}.res.json').read_text())['metal']['first_store']
                    self.assertEqual([(x['word'], x['value']) for x in stores], expected)

    def test_first_store_keeps_pointers_the_host_reset_abi_cannot_address(self):
        from test_dmsh_hull_cbe import isetp_ne, s2r, stg
        from test_dmsh_storage_offset import iadd_c

        guarded = (stg(2, 255) & ~(15 << 16)) | 8 << 16
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for bank, offset in ((0, 0x210), (3, 0x10), (24, 0x100)):
                ops = (iadd_c(2, 255, bank, offset, cc=True), iadd_c(3, 255, bank, offset + 4, x=True),
                       s2r(5, 0x25), isetp_ne(5, 255), guarded, maxwell.EXIT)
                result = self.translate_code(root, 'metal', (), header=maxwell.code(*ops), arch='sm50', local=[1, 1, 1])
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(json.loads((root / 'metal.res.json').read_text())['metal']['first_store'], [])
                self.assertRegex((root / 'metal.metal').read_text(), r'cp_s0\[.+\] =')

    def test_first_store_row_workgroups_require_both_axes_and_group_z(self):
        from test_dmsh_hull_cbe import iadd, isetp_ne, s2r, stg
        from test_dmsh_storage_offset import iadd_c, shl_i
        from test_dmsh_control_flow import maxwell_address, maxwell_branch

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for z_test, size, hoist in ((True, [8, 8, 1], True), (False, [8, 8, 1], False),
                                        (True, [8, 4, 1], False), (True, [8, 8, 2], False)):
                ops = [iadd_c(2, 255, 0, 0x310, cc=True), iadd_c(3, 255, 0, 0x314, x=True)]
                branches = []
                for axis in range(3 if z_test else 2):
                    ops.append(s2r(5, 0x25 + axis))
                    if axis < 2:
                        ops.extend((s2r(6, 0x21 + axis), shl_i(5, 5, 3), iadd(5, 6, 5)))
                    ops.append(isetp_ne(5, 255))
                    branches.append(len(ops))
                    ops.append(0)
                ops.append(stg(2, 255))
                end = len(ops)
                ops.append(maxwell.EXIT)
                for at in branches:
                    ops[at] = maxwell_branch(0xe24, at, maxwell_address(end), pred=0)
                result = self.translate_code(root, 'metal', (), header=maxwell.code(*ops), arch='sm50', local=size)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(bool(json.loads((root / 'metal.res.json').read_text())['metal']['first_store']), hoist)

    def test_runtime_gather_offsets_compile_for_plain_array_and_shadow_textures(self):
        load0 = (0x000fe20000000f00, 0x0100000000107a02)
        load1 = (load0[0], 0x0100010000117a02)
        reference = (0x000fe20000000f00, 0x3f00000000127802)
        use = (0x020ea200001ee000, 0x00000c18030c7593)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for dim, shadow in ((1, False), (5, False), (1, True), (5, True)):
                # Non-scalarized TLD4.PTP: two coordinates (plus array layer), two packed offsets,
                # and optionally a depth reference. Keep all four results live through image atomics.
                gather = (0x000f4600001e2f0e | (int(shadow) << 14),
                          (0x3000041006189b63 & ~((7 << 61) | (1 << 60))) | dim << 61)
                uses = [(use[0], (use[1] & ~(255 << 32)) | reg << 32) for reg in (24, 25, 14, 15)]
                result = self.translate_code(root, 'metal', (load0, load1, reference, gather, *uses, ampere.EXIT),
                                             nvn2_cs=[0, 0, 3, 0x40, 0])
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                source = (root / 'metal.metal').read_text()
                self.assertEqual(source.count('.gather_compare(' if shadow else '.gather('), 4)
                self.assertIn(('depth2d' if shadow else 'texture2d') + ('_array' if dim == 5 else ''), source)
                if sys.platform == 'darwin' and shutil.which('xcrun'):
                    import dmsh_chain
                    from dm.ios.tools import ios_metal
                    for command in (dmsh_chain.MAC_METAL, ios_metal.METAL):
                        compiled = subprocess.run([*command, str(root / 'metal.metal'), '-o', str(root / 'out.air')],
                                                  capture_output=True, text=True)
                        self.assertEqual(compiled.returncode, 0, compiled.stderr)

    def test_paired_vertex_locations_keep_high_locations_and_old_mask_jobs(self):
        header = struct.pack('<32I', 0x000c444a, *([0] * 31))
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for required, expected in (([0, 31, 32, 47], [0, 31, 32, 47]), (0x80000001, [0, 31])):
                result = self.translate_code(root, 'metal', (ampere.EXIT,), stage='vs', header=header,
                                             metal_required_varyings=required)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                outputs = json.loads((root / 'metal.res.json').read_text())['metal']['outputs']
                self.assertEqual(sorted(int(f['attribute'][9:-1]) for f in outputs if f['attribute'].startswith('user(locn')),
                                 expected)
                if sys.platform == 'darwin' and shutil.which('xcrun'):
                    from test_dmsh_alpha import compile_lib
                    for sdk in ('macosx', 'iphoneos'):
                        compile_lib((root / 'metal.metal').read_text(), root, f'padding_{sdk}', sdk)

    def test_repeated_uniform_comparisons_read_volatile_only_for_game_banks(self):
        from test_dmsh_nvn2_buffers import ISETP_NE_P0_R5

        store = (0x000fe20000000900, 0x0000000608ff7986)
        guarded = (store[0], store[1] & ~(15 << 12))
        mov = (0x000fc20000000fff, 0x00067802)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for bank, repeated in ((3, True), (3, False), (2, True)):
                load = (0x000fe20000000f00, 0x7a02 | 5 << 16 | 0x10 << 38 | bank << 54)
                compare = ISETP_NE_P0_R5
                other = (compare[0], (compare[1] & ~0xfff) | 0x80c | 7 << 32)
                ops = [ampere.ULDC_SB0, ampere.MOV_R8_UR4, ampere.MOV_R9_UR5, load,
                       ampere.waiting(compare), mov, ampere.waiting(guarded)]
                if repeated:
                    ops += [other, (guarded[0], guarded[1] | 4 << 40)]
                result = self.translate_code(root, 'metal', (*ops, ampere.EXIT))
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                source = (root / 'metal.metal').read_text()
                self.assertEqual(source.count('const volatile constant uint*'), 2 if bank == 3 and repeated else 0)
                if sys.platform == 'darwin' and shutil.which('xcrun'):
                    from test_dmsh_alpha import compile_lib
                    compile_lib(source, root, 'uniform_tests', 'macosx')

    def test_wide_image_min_max_use_one_bounded_native_reduction(self):
        import dmsh_reflect
        import dmsh_chain
        from dm.ios.tools import ios_metal
        from test_dmsh_ampere_mem import SURED64, SURED_ADD_U64, SURED_MAX_U64, SURED_MIN_U64

        inputs = [struct.unpack('<QQ', op)[::-1] for op in SURED64[:-1]]
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for operation, op, dimension, shape, guard in (
                ('max', SURED_MAX_U64, 3, '2d', 'coord < uint2(image.get_width(), image.get_height())'),
                ('min', SURED_MIN_U64, 4, '2d_array', 'layer < image.get_array_size()'),
                ('max', SURED_MAX_U64, 5, '3d', 'coord < uint3(image.get_width(), image.get_height(), image.get_depth())'),
                ('add', SURED_ADD_U64, 3, '2d', ''),
            ):
                with self.subTest(operation=operation, shape=shape):
                    name = f'{operation}_{shape}'
                    hi, lo = op
                    result = self.translate_code(root, 'metal', (*inputs, (hi, (lo & ~(7 << 61)) | dimension << 61), ampere.EXIT),
                                                 key=name, nvn2_cs=[0, 0, 3, 0x40, 0])
                    if operation == 'add':
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn('64-bit image atomics', result.stderr)
                        continue
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    source = (root / f'{name}.metal').read_text()
                    self.assertEqual(source.count(f'.atomic_{operation}('), 1)
                    self.assertNotIn('.atomic_fetch_', source)
                    self.assertIn(guard, source)
                    self.assertIn('as_type<ulong>(uint2(lo, hi))', source)
                    res = json.loads((root / f'{name}.res.json').read_text())
                    [binding] = dmsh_reflect.reflect(name, 'cs', '', res)
                    self.assertTrue(binding['atomic'])
                    self.assertEqual(binding['msl_type'], f'texture{shape}<ulong, access::read_write>')
                    if sys.platform == 'darwin' and shutil.which('xcrun'):
                        for flags in (dmsh_chain.MAC_METAL, ios_metal.METAL):
                            compiled = subprocess.run([*flags, str(root / f'{name}.metal'), '-o', str(root / 'out.air')],
                                                      capture_output=True, text=True)
                            self.assertEqual(compiled.returncode, 0, compiled.stderr)

    def test_a_64_bit_image_atomic_another_instruction_reaches_is_refused(self):
        # dmsh_atomic.check_msl's fail-closed half (shader_rewrite_audit.md 1). The translator names an image binding by
        # the instruction's own format, so SURED.MAX.U64 and a 32-bit SURED on the same image slot become two bindings,
        # one the ulong atomic view: the host would bind two views of one image. The generator cannot see that (it sees
        # two bindings), so the reflection refuses the shader, as wide_atomics does for one declaration.
        import dmsh_reflect
        from test_dmsh_ampere_mem import SURED_MAX_U64, mov

        hi, lo = SURED_MAX_U64
        sured_u32_max = (hi & ~(0xf << 9), lo)   # the size field (bits 73..76) back to U32, everything else the same
        before = mov(0, 5) + mov(1, 2) + mov(2, 0xffffffff) + mov(3, 1)
        wide, narrow = ampere.inst(*SURED_MAX_U64), ampere.inst(*sured_u32_max)
        for order, ops in (('atomic first', (wide, narrow)), ('atomic last', (narrow, wide))):
            with self.subTest(order=order), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                result = self.translate_code(root, 'metal', (ampere.EXIT,), header=before + b''.join(ops),
                                             key='wide', nvn2_cs=[0, 0, 3, 0x40, 0])
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                source = (root / 'wide.metal').read_text()
                self.assertIn('texture2d<ulong, access::read_write>', source)
                self.assertIn('texture2d<uint, access::read_write>', source)
                res = json.loads((root / 'wide.res.json').read_text())
                with self.assertRaises(ValueError) as got:
                    dmsh_reflect.reflect('wide', 'cs', '', res)
                self.assertIn('64-bit image atomic', str(got.exception))

    @unittest.skipUnless(sys.platform == 'darwin' and shutil.which('xcrun'), 'needs Metal')
    def test_packed_half_fma_precision_on_gpu(self):
        import dmsh_chain
        import metal_kernel

        hi, lo = ampere.HalfRed.LDG_R6

        def load(reg, offset):
            return hi, (lo & ~((0xffffff << 40) | (0xff << 16))) | offset << 40 | reg << 16

        fma = (0x000fe20000000014, 0x0000001513067231)  # HFMA2 R6, R19, R21, R20.
        store = (0x000fe20000000900, 0x0000000608ff7986)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            instructions = (
                ampere.ULDC_SB0, ampere.MOV_R8_UR4, ampere.MOV_R9_UR5, load(19, 4), load(21, 8), load(20, 12),
                ampere.waiting(fma), ampere.waiting(store), ampere.EXIT)
            for backend in ('spirv', 'metal'):
                with self.subTest(backend=backend):
                    result = self.translate_code(root, backend, instructions)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    if backend == 'metal':
                        source = (root / 'metal.metal').read_text()
                    else:
                        source = subprocess.run(
                            [dmsh_chain.SPIRV_CROSS, *dmsh_chain.CROSS_MSL, str(root / 'spirv.spv')],
                            check=True, capture_output=True, text=True).stdout
                    self.assertEqual('fma(half(' in source, backend == 'metal')
                    for inputs, expected in (
                            # Native half FMA gives 0x46dd; FP32 compatibility double-rounds.
                            ([0x3c00353a, 0x40004d41, 0x42000c5f],
                             0x450046dd if backend == 'metal' else 0x450046de),
                            # Smallest subnormal is retained; negative zero keeps its sign.
                            ([0x80000001, 0x3c003c00, 0x80000000], 0x80000001)):
                        self.assertEqual(metal_kernel.run(source, 'main0', [0, *inputs], 1, argument_buffer=True),
                                         [expected, *inputs])

                    if subprocess.run(['xcrun', '--sdk', 'iphoneos', '--show-sdk-path'],
                                      capture_output=True).returncode == 0:
                        from dm.ios.tools import ios_metal

                        (root / 'ios.metal').write_text(source)
                        ios_metal.compile(str(root / 'ios.metal'), str(root / 'ios.metallib'))

    @unittest.skipUnless(sys.platform == 'darwin' and shutil.which('xcrun'), 'needs Metal')
    def test_hmma_half_accumulator_rounds_after_each_eight_products(self):
        import metal_kernel
        from test_dmsh_hmma import TranslatorFlags
        from test_dmsh_nvn2_buffers import ISETP_NE_P0_R5

        def mov(reg, word):
            return 0x000fc20000000fff, word << 32 | 0xff007802 | reg << 16

        hmma = (0x041ff0000000082c, TranslatorFlags.HMMA0[1])  # HMMA.16816.F16 R46, R36, R4, R44.
        exit_if_not_lane_zero = (ampere.EXIT[0], ampere.EXIT[1] & ~(0xf << 12))
        store = (0x000fe20000000b00, 0x0000002e08ff7986)  # STG.64: both D words, including the helper's out argument
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            result = self.translate_code(root, 'metal', (
                ampere.ULDC_SB0, ampere.MOV_R8_UR4, ampere.MOV_R9_UR5,
                *(mov(r, 0x04000400) for r in range(36, 40)),
                *(mov(r, 0x3c003c00) for r in (4, 5, 44, 45)),
                ampere.waiting(hmma), ampere.s2r_tid(5), ampere.waiting(ISETP_NE_P0_R5),
                ampere.waiting(exit_if_not_lane_zero), ampere.waiting(store), ampere.EXIT), shared=0x1000)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            source = (root / 'metal.metal').read_text()
            self.assertIn('simdgroup_multiply_accumulate(', source)
            # Each block adds half an ULP to 1.0 and ties to even. Rounding just once adds a full ULP.
            self.assertEqual(metal_kernel.run(source, 'main0', [0, 0], 32, argument_buffer=True), [0x3c003c00] * 2)

    @unittest.skipUnless(sys.platform == 'darwin' and shutil.which('xcrun'), 'needs Metal')
    def test_hmma_chain_keeps_packed_accumulator(self):
        import metal_kernel
        from test_dmsh_hmma import TranslatorFlags
        from test_dmsh_nvn2_buffers import ISETP_NE_P0_R5

        def mov(reg, word):
            return 0x000fc20000000fff, word << 32 | 0xff007802 | reg << 16

        exit_if_not_lane_zero = (ampere.EXIT[0], ampere.EXIT[1] & ~(0xf << 12))
        store = (0x000fe20000000b00, 0x0000002e08ff7986)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            result = self.translate_code(root, 'metal', (
                ampere.ULDC_SB0, ampere.MOV_R8_UR4, ampere.MOV_R9_UR5,
                *(mov(r, 0x34003400) for r in range(36, 40)),
                *(mov(r, 0x3c003c00) for r in (4, 5)),
                *(mov(r, 0x38003800) for r in (6, 7)),
                ampere.waiting(TranslatorFlags.HMMA0), ampere.waiting(TranslatorFlags.HMMA1),
                ampere.s2r_tid(5), ampere.waiting(ISETP_NE_P0_R5),
                ampere.waiting(exit_if_not_lane_zero), ampere.waiting(store), ampere.EXIT), shared=0x1000)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            source = (root / 'metal.metal').read_text()
            self.assertIn('dm_hmma_acc', source)
            self.assertEqual(metal_kernel.run(source, 'main0', [0, 0], 32, argument_buffer=True), [0x46004600] * 2)

    def test_shared_fragment_reciprocal_and_directed_multiply(self):
        import dmsh_chain
        from test_dmsh_nvn2_buffers import PS_SPH

        def ald(reg, offset):
            return 0x000fe20000000000, 0x7321 | reg << 16 | 255 << 24 | offset << 40

        def rcp(dst, src):
            return 0x000fe20000001000, 0x7308 | dst << 16 | src << 32

        def mul(dst, a, b, directed=False):
            flags = (3 << 14 | 1 << 16) if directed else 0  # .RZ.FTZ
            return 0x000fe20000400000 | flags, 0x7220 | dst << 16 | a << 24 | b << 32

        for backend in ('metal', 'spirv'):
            for kind in ('reciprocal', 'ordinary', 'directed'):
                with self.subTest(backend=backend, kind=kind), tempfile.TemporaryDirectory() as work:
                    root = Path(work)
                    if kind == 'reciprocal':
                        ops = (ald(4, 0x7c), rcp(0, 4))
                    else:
                        w, x = ald(4, 0x7c), ald(5, 0x1f0)
                        v, y = ald(6, 0x7c), ald(7, 0x1f4)
                        ops = (w, x, mul(5, 5, 4), rcp(0, 4), mul(0, 0, 5, kind == 'directed'),
                               v, y, mul(7, 7, 6), rcp(1, 6), mul(1, 1, 7, kind == 'directed'))
                    result = self.translate_code(root, backend, (*map(ampere.waiting, ops), ampere.EXIT),
                                                 header=PS_SPH, stage='ps', reduced=True)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    if backend == 'metal':
                        source = (root / 'metal.metal').read_text()
                        source = source.split('inline void dm_stage_body(thread DmContext& ctx)\n{', 1)[1].split('\n}', 1)[0]
                        self.assertEqual(source.count('1.0f / '), 1, source)
                        self.assertNotIn('as_type<float>(0)', source)
                        if kind == 'ordinary':
                            products = re.findall(r'ctx\.stageOut\.color0\[[01]\] = (.*);', source)
                            self.assertEqual(len(products), 2, source)
                            self.assertTrue(all(p.count(' * ') == 2 for p in products), source)
                    else:
                        result = subprocess.run([dmsh_chain.SPIRV_CROSS, str(root / 'spirv.spv'), '--msl'],
                                                capture_output=True, text=True)
                        self.assertEqual(result.returncode, 0, result.stderr)
                        source = result.stdout
                        self.assertEqual(source.count('1.0 / '), 1, source)
                    masks = re.findall(r'2139095040|0x7f800000', source.lower())
                    if kind == 'directed':
                        self.assertNotIn('as_type<uint>(as_type<int>(as_type<uint>', source)
                        self.assertEqual(len(masks), 13, source)
                        self.assertEqual(source.count('fma('), 2, source)
                        self.assertNotRegex(source, r'8388608|0x0*800000u')
                    else:
                        self.assertFalse(masks, source)

    def test_fragment_compare_skips_nan_checks_for_literals(self):
        from test_dmsh_nvn2_buffers import PS_SPH

        depth = (0x000fe20000000000, 0x7321 | 19 << 16 | 255 << 24 | 0x78 << 40)
        hi, _ = ampere.CompareFtz.FSETP
        compare = (hi & ~(0xf << 12)) | (5 << 12), 0x000000ff1300720b  # FSETP.NE.FTZ with zero.
        kill = (0x000fe20000000000, 0x95b)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            result = self.translate_code(root, 'metal', (*map(ampere.waiting, (depth, compare, kill)), ampere.EXIT),
                                         header=PS_SPH, stage='ps')
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            source = (root / 'metal.metal').read_text()
            body = source.split('inline void dm_stage_body(thread DmContext& ctx)\n{', 1)[1]
            self.assertIn('discard_fragment();', body)
            self.assertIn('> 0x7f800000u', body)
            self.assertIn('& 2139095040', body)
            self.assertNotIn('as_type<uint>(0.0f)', body)
            self.assertNotIn('1.175494', body)

    def test_float_compare_skips_nan_check_for_integer_conversion(self):
        convert = (0x000fe20000201000, 0x0000000500137306)  # I2F.U32 R19, R5.
        hi, _ = ampere.CompareFtz.FSET
        compare = ((hi & ~(0x1f << 12)) | (5 << 12), 0x000000ff1306720a)  # FSET.NE.AND R6, R19, RZ, PT.
        store = (0x000fe20000000900, 0x0000000608ff7986)
        hi, lo = ampere.HalfRed.LDG_R6
        read = hi, (lo & ~((0xffffff << 40) | (0xff << 16))) | 19 << 16 | 4 << 40
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for value, expect_nan_check in ((convert, False), (read, True)):
                with self.subTest(expect_nan_check=expect_nan_check):
                    result = self.translate_code(root, 'metal', (
                        ampere.ULDC_SB0, ampere.MOV_R8_UR4, ampere.MOV_R9_UR5, ampere.s2r_tid(5),
                        ampere.waiting(value), ampere.waiting(compare), ampere.waiting(store), ampere.EXIT))
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    source = (root / 'metal.metal').read_text()
                    self.assertEqual('> 0x7f800000u' in source, expect_nan_check, source)
                    if sys.platform == 'darwin' and shutil.which('xcrun'):
                        import metal_kernel

                        nan = 0x7fc00001
                        self.assertEqual(metal_kernel.run(source, 'main0', [1, nan], 1, argument_buffer=True),
                                         [0, nan])

    @unittest.skipUnless(sys.platform == 'darwin' and shutil.which('xcrun'), 'needs Metal')
    def test_fset_relations_preserve_nan_and_ftz_on_gpu(self):
        import metal_kernel

        load_high, load_low = ampere.HalfRed.LDG_R6

        def load(register, offset):
            bits = load_low & ~((0xffffff << 40) | (0xff << 16))
            return load_high, bits | offset << 40 | register << 16

        high, low = ampere.CompareFtz.FSET
        ops = [ampere.ULDC_SB0, ampere.MOV_R8_UR4, ampere.MOV_R9_UR5, load(19, 48), load(20, 52)]
        for index, predicate in enumerate((1, 2, 3, 4, 6, 5, 9, 10, 11, 12, 14, 13)):
            ops.append(((high & ~(0xf << 12)) | predicate << 12, low & ~(1 << 63)))
            ops.append((0x000fe20000000900, 0x0000000608ff7986 | index * 4 << 40))

        equal = (0, 1, 1, 0, 1, 0)
        less = (1, 0, 1, 0, 0, 1)
        greater = (0, 0, 0, 1, 1, 1)
        cases = (
            (0, 0x80000000, equal), (1, 0, equal), (0x80000001, 0, equal),
            (0x3f800000, 0x40800000, less), (0x7f800000, 0xff800000, greater),
            (0x7fc00000, 0x3f800000, None), (0x3f800000, 0xff800001, None),
        )
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            result = self.translate_code(root, 'metal', (*map(ampere.waiting, ops), ampere.EXIT))
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            source = (root / 'metal.metal').read_text()
            inputs = ([0] * 12 + [lhs, rhs] for lhs, rhs, _ in cases)
            results = metal_kernel.run_cases(source, 'main0', inputs, 1, argument_buffer=True)
            for (lhs, rhs, mask), actual in zip(cases, results, strict=True):
                with self.subTest(lhs=hex(lhs), rhs=hex(rhs)):
                    expected_mask = (0,) * 6 + (1,) * 6 if mask is None else mask * 2
                    expected = [0x3f800000 if passed else 0 for passed in expected_mask]
                    self.assertEqual(actual, expected + [lhs, rhs])

    def test_fragment_position_shares_render_scale_load(self):
        from test_dmsh_nvn2_buffers import PS_SPH

        ipa_x = (0x000ee200000e001c, 0x000000ff00007326)
        ipa_y = (0x000ee200000e001d, 0x000000ff00017326)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            result = self.translate_code(root, 'metal', (*map(ampere.waiting, (ipa_x, ipa_y)), ampere.EXIT),
                                         header=PS_SPH, stage='ps', reduced=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            source = (root / 'metal.metal').read_text()
            body = source.split('inline void dm_stage_body(thread DmContext& ctx)\n{', 1)[1].split('\n}', 1)[0]
            self.assertEqual(body.count('ctx.resources->support_buffer['), 1, body)
            self.assertEqual(body.count(' / '), 2, body)

    def translate_reverse_unsigned_flo(self, root):
        hi, lo = ampere.HalfRed.LDG_R6
        read = hi, (lo & ~(255 << 16)) | 19 << 16
        brev = (0x001e240000000000, 0x0000001300067301)  # BREV R6, R19
        flo = (0x000fc200000e0400, 0x0000000600067300)  # FLO.U32.SH R6, R6
        store = (0x000fe20000000900, 0x0000000608ff7986)
        result = self.translate_code(root, 'metal', (
            ampere.ULDC_SB0, ampere.MOV_R8_UR4, ampere.MOV_R9_UR5,
            *map(ampere.waiting, (read, brev, flo, store)), ampere.EXIT))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return (root / 'metal.metal').read_text()

    def test_reverse_and_unsigned_flo_shift_emit_trailing_zero_count(self):
        with tempfile.TemporaryDirectory() as work:
            source = self.translate_reverse_unsigned_flo(Path(work))
            self.assertIn('ctz(', source)
            self.assertIn(')), -1, ', source)
            self.assertNotIn('reverse_bits(', source)

    @unittest.skipUnless(sys.platform == 'darwin' and shutil.which('xcrun'), 'needs Metal')
    def test_reverse_and_unsigned_flo_shift_gpu_results(self):
        import metal_kernel

        with tempfile.TemporaryDirectory() as work:
            source = self.translate_reverse_unsigned_flo(Path(work))
            for value, expected in ((0, 0xffffffff), (1, 0), (12, 2), (0x80000000, 31)):
                with self.subTest(value=value):
                    self.assertEqual(metal_kernel.run(source, 'main0', [0, value], 1, argument_buffer=True),
                                     [expected, value])

    @unittest.skipUnless(sys.platform == 'darwin' and shutil.which('xcrun'), 'needs Metal')
    def test_double_reciprocal_lowers_before_direct_metal_emission(self):
        import metal_kernel

        rcp64h = (0x000fe60000001800, 0x0000000600067308)  # MUFU.RCP64H R6, R6.
        store = (0x000fe20000000900, 0x0000000608ff7986)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            result = self.translate_code(root, 'metal', (
                ampere.ULDC_SB0, ampere.MOV_R8_UR4, ampere.MOV_R9_UR5, ampere.HalfRed.LDG_R6,
                ampere.waiting(rcp64h), ampere.waiting(store), ampere.EXIT))
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertFalse((root / 'metal.spv').exists())
            source = (root / 'metal.metal').read_text()
            self.assertEqual(metal_kernel.run(source, 'main0', [0, 0x40000000], 1, argument_buffer=True),
                             [0x3fe00000, 0x40000000])

    @unittest.skipUnless(sys.platform == 'darwin' and shutil.which('xcrun'), 'needs Metal')
    def test_compute_private_memory_above_default_size(self):
        import metal_kernel

        stl = (0x000fe20000100800, 0x00125006ff007387)  # STL.32 [RZ + 0x1250], R6.
        ldl = (0x000ea80000100800, 0x00125000ff077983)  # LDL.32 R7, [RZ + 0x1250].
        stg = (0x000fe20000000900, 0x0000000708ff7986)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            result = self.translate_code(root, 'metal', (
                ampere.ULDC_SB0, ampere.MOV_R8_UR4, ampere.MOV_R9_UR5, ampere.HalfRed.LDG_R6,
                *map(ampere.waiting, (stl, ldl, stg)), ampere.EXIT), compute_local_bytes=4752)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            source = (root / 'metal.metal').read_text()
            self.assertIn('local0[1188]', source)
            self.assertEqual(metal_kernel.run(source, 'main0', [0, 0x12345678], 1, argument_buffer=True),
                             [0x12345678, 0x12345678])

    def test_private_wide_load_preserves_guest_width_and_lane_order(self):
        hi, lo = ampere.HalfRed.LDG_R6

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for width, dynamic in ((2, False), (4, False), (4, True)):
                with self.subTest(width=width, dynamic=dynamic):
                    loads = [(hi, (lo & ~((0xffffff << 40) | (0xff << 16))) | (4 * i << 40) | ((20 + i) << 16))
                             for i in range(width)]
                    # The end of the load coincides with the end of the private allocation.
                    stores = [(0x000fe20000100800, 0x00000000ff007387 | ((4 + 4 * i) << 40) | ((20 + i) << 32))
                              for i in range(width)]
                    ra = 5 if dynamic else 255
                    load = (0x000ea80000100000 | ((5 if width == 2 else 6) << 9), 0x00000400000c7983 | ra << 24)
                    outputs = [(0x000fe20000000900, 0x0000000008ff7986 | ((12 + i) << 32) | (4 * i << 40))
                               for i in range(width)]
                    result = self.translate_code(root, 'metal', (
                        ampere.ULDC_SB0, ampere.MOV_R8_UR4, ampere.MOV_R9_UR5, ampere.s2r_tid(5),
                        *map(ampere.waiting, (*loads, *stores, load, *outputs)), ampere.EXIT),
                        compute_local_bytes=4 + 4 * width)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    source = (root / 'metal.metal').read_text()
                    if dynamic:
                        copy = re.search(r'__builtin_memcpy\(&(\w+), &ctx\.local0\[(?!1\])[^\n]+\], sizeof\(\1\)\);', source)
                        self.assertIsNotNone(copy, source)
                        self.assertRegex(source, rf'\buint{width} {copy[1]}\b')
                    else:
                        accesses = ', '.join(f'ctx.local0[{i + 1}]' for i in range(width))
                        self.assertIn(f'= uint{width}({accesses});', source)
                        self.assertNotIn('__builtin_memcpy', source)
                    self.assertNotIn('dm_private_load', source)
                    if sys.platform == 'darwin' and shutil.which('xcrun'):
                        import metal_kernel

                        words = [0x12345678, 0xfedcba98, 0x80000000, 0x7fc00001][:width]
                        self.assertEqual(metal_kernel.run(source, 'main0', words, 1, argument_buffer=True), words)

    def test_private_wide_store_preserves_guest_width_and_lane_order(self):
        hi, lo = ampere.HalfRed.LDG_R6

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for width, dynamic in ((2, False), (4, False), (4, True)):
                with self.subTest(width=width, dynamic=dynamic):
                    loads = [(hi, (lo & ~((0xffffff << 40) | (0xff << 16))) | (4 * i << 40) | ((24 + i) << 16))
                             for i in range(width + 2)]
                    ra = 5 if dynamic else 255
                    store = (0x000fe20000100000 | ((5 if width == 2 else 6) << 9), 0x0000041800007387 | ra << 24)
                    guards = [(0x000fe20000100800, 0x00000000ff007387 | (4 * j << 40) | (r << 32))
                              for j, r in [(0, 24 + width), (width + 1, 25 + width)]]
                    reads = [(0x000ea80000100800, 0x00000000ff007983 | (4 * i << 40) | ((16 + i) << 16))
                             for i in range(width + 2)]
                    outputs = [(0x000fe20000000900, 0x0000000008ff7986 | ((16 + i) << 32) | (4 * i << 40))
                               for i in range(width + 2)]
                    result = self.translate_code(root, 'metal', (
                        ampere.ULDC_SB0, ampere.MOV_R8_UR4, ampere.MOV_R9_UR5, ampere.s2r_tid(5),
                        *map(ampere.waiting, (*loads, *guards, store, *reads, *outputs)), ampere.EXIT),
                        compute_local_bytes=4 * (width + 2))
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    source = (root / 'metal.metal').read_text()
                    self.assertRegex(source, rf'uint{width} dm_words = uint{width}\(')
                    if dynamic:
                        self.assertRegex(source, r'__builtin_memcpy\(&ctx\.local0\[(?!1\])[^\n]+\], &dm_words, sizeof\(dm_words\)\);')
                    else:
                        for lane in range(width):
                            self.assertIn(f'ctx.local0[{lane + 1}] = dm_words[{lane}];', source)
                        self.assertNotIn('__builtin_memcpy', source)
                    self.assertNotIn('dm_private_store', source)
                    if sys.platform == 'darwin' and shutil.which('xcrun'):
                        import metal_kernel

                        words = [0x12345678, 0xfedcba98, 0x80000000, 0x7fc00001, 0xaaaaaaaa, 0x55555555][:width + 2]
                        self.assertEqual(metal_kernel.run(source, 'main0', words, 1, argument_buffer=True),
                                         [words[-2], *words[:width], words[-1]])

    @unittest.skipUnless(sys.platform == 'darwin' and shutil.which('xcrun'), 'needs Metal')
    def test_raw_vector_load_preserves_word_alignment(self):
        from dmsh_chain import MAC_METAL
        import metal_kernel
        from test_dmsh_raw_last import sts

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for width in (2, 4):
                with self.subTest(width=width):
                    hi, _ = ampere.HalfRed.LDG_R6
                    load = ((hi & ~(7 << 9)) | (5 if width == 2 else 6) << 9, 0x0000003f050c7981)
                    result = self.translate_code(root, 'metal', (
                        ampere.s2r_tid(9), ampere.s2r_tid(5), ampere.waiting(load),
                        *(sts(12 + i, 4 * i) for i in range(width)), ampere.EXIT),
                        shared=0x1000, nvn2_cs=[0, 0, 3, 0x40, 0])
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    msl = (root / 'metal.metal').read_text()
                    start = msl.index(f'typedef uint{width} dm_uint{width}_a4 ')
                    end = msl.index('\n}', start) + 2
                    kernel = '#include <metal_stdlib>\nusing namespace metal;\n' + msl[start:end] + f'''
kernel void k(device uint* data [[buffer(0)]])
{{
    uint tail[{width - 1}];
    data[0] = dm_raw_load{width}(reinterpret_cast<ulong>(data + 1), tail);
    for (uint i = 1; i < {width}; ++i)
        data[i] = tail[i - 1];
}}
'''
                    src, air = root / 'k.metal', root / 'k.ll'
                    src.write_text(kernel)
                    subprocess.run([*MAC_METAL, '-S', '-emit-llvm', str(src), '-o', str(air)], check=True)
                    self.assertRegex(air.read_text(), rf'load <{width} x i32>, [^\n]*addrspace\(1\)[^\n]*align 4\b')
                    words = [0, 0x12345678, 0xfedcba98, 0x80000000, 0xffffffff]
                    self.assertEqual(metal_kernel.run(kernel, 'k', words, 1),
                                     words[1:width + 1] + words[width:])

    def test_coalesced_raw_reads_fold_their_offset_and_mask_like_the_legacy_route(self):
        """A raw global read that GlobalToStorage folds into its coalesced helpers (test_dmsh_raw_last.py RawCoalesced)
        names its byte offset after the address, and a word mask when two of them share a word. Direct emits the same
        address arithmetic the legacy route compiles; it refused these shapes until 2026-12-02, which left 863 of
        Ocarina of Time's shaders unbuilt."""
        from dmsh_chain import CROSS_MSL, SPIRV_CROSS
        from test_dmsh_raw_last import LDG_PT, sts

        def loads(size, offsets):   # the LDG size field: 3 B16, 4 B32, 5 B64, 6 B128
            def ldg(rd, off):
                return ((LDG_PT[0] & ~(7 << 9)) | size << 9,
                        (LDG_PT[1] & ~(0xff << 16) & ~(0xffffff << 40)) | rd << 16 | off << 40)
            ops, rd = [ampere.s2r_tid(9), ampere.s2r_tid(5)], 12
            for off in offsets:
                ops.append(ldg(rd, off))
                rd += {6: 4, 5: 2}.get(size, 1)
            ops += [sts(r, 4 * i) for i, r in enumerate(range(12, rd))]
            return tuple(ampere.waiting(op) for op in ops) + (ampere.EXIT,)

        for size, offsets, direct, legacy, mask in (
                (6, (0, 16), 'dm_raw_load4((', 'reinterpret_cast<const device uint4*>(', False),
                (5, (0, 8, 16), 'dm_raw_load2((', 'reinterpret_cast<const device uint2*>(', False),
                (3, (0, 4, 16, 32), '*reinterpret_cast<device uint*>(', 'reinterpret_cast<const device uint*>(', True)):
            with self.subTest(size=size), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                code = loads(size, offsets)
                direct_run = self.translate_code(root, 'metal', code, shared=0x1000, nvn2_cs=[0, 0, 3, 0x40, 0])
                self.assertEqual(direct_run.returncode, 0, direct_run.stdout + direct_run.stderr)
                source = (root / 'metal.metal').read_text()
                self.assertIn(direct, source)
                self.assertIn(') + (ulong)', source)
                self.assertEqual('& ~3UL' in source, mask)
                self.assertFalse((root / 'metal.spv').exists())
                legacy_run = self.translate_code(root, 'spirv', code, shared=0x1000, nvn2_cs=[0, 0, 3, 0x40, 0])
                self.assertEqual(legacy_run.returncode, 0, legacy_run.stdout + legacy_run.stderr)
                cross = subprocess.run([SPIRV_CROSS, *CROSS_MSL, str(root / 'spirv.spv')], capture_output=True, text=True)
                self.assertEqual(cross.returncode, 0, cross.stderr)
                self.assertIn(legacy, cross.stdout)
                self.assertIn(') + ulong(', cross.stdout)
                self.assertEqual('& 18446744073709551612ul' in cross.stdout, mask)
                if sys.platform == 'darwin' and shutil.which('xcrun'):
                    for sdk in ('macosx', 'iphoneos'):
                        air = root / f'raw.{sdk}.air'
                        run = subprocess.run(['xcrun', '-sdk', sdk, 'metal', '-c', str(root / 'metal.metal'), '-o', str(air)],
                                             capture_output=True, text=True)
                        self.assertEqual(run.returncode, 0, run.stderr[-3000:])

    def test_bounded_four_word_load_shares_bounds_without_a_branch(self):
        from test_dmsh_storage_bounds import LDG_R8_R5_UR4

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            hi, lo = ampere.HalfRed.LDG_R6
            offset = hi, (lo & ~((0xffffff << 40) | (0xff << 16))) | (5 << 16)  # LDG R5, [R8.64]
            hi, lo = LDG_R8_R5_UR4
            load = (hi & ~(7 << 9)) | (6 << 9), (lo & ~(0xff << 16)) | (16 << 16)  # LDG.128 R16, [R5 + UR4]
            stores = [(0x000fe20000000900, 0x0000000008ff7986 | ((16 + i) << 32) | ((4 + 4 * i) << 40))
                      for i in range(4)]  # STG [R8.64 + 4 + 4*i], R16+i
            ops = (ampere.ULDC_SB0, ampere.MOV_R8_UR4, ampere.MOV_R9_UR5, offset, load, *stores)
            result = self.translate_code(root, 'metal', (*map(ampere.waiting, ops), ampere.EXIT))
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            source = (root / 'metal.metal').read_text()
            start = source.index('inline uint4 dm_storage_read4(')
            end = source.index('\n}', start) + 2
            helper = source[start:end]
            self.assertNotRegex(helper, r'\bif\b|\?')
            self.assertRegex(source, r'uint4 dm_words_\w+ = dm_storage_read4\(')

            if sys.platform == 'darwin' and shutil.which('xcrun'):
                import metal_kernel

                inputs = [[byte, *([0xdeadbeef] * 4), 11, 22, 33, 44]
                          for byte in (20, 21, 28, 36, 0xfffffff8, 0xffffffff)]
                expected = []
                for data in inputs:
                    indices = [((data[0] + 4 * lane) & 0xffffffff) >> 2 for lane in range(4)]
                    expected.append([data[0], *(data[i] if i < len(data) else 0 for i in indices), *data[5:]])
                self.assertEqual(metal_kernel.run_cases(source, 'main0', inputs, 1, argument_buffer=True), expected)

                kernel = '#include <metal_stdlib>\nusing namespace metal;\n' + helper + '''
kernel void k(device uint* data [[buffer(0)]], uint tid [[thread_position_in_grid]])
{
    device uint* item = data + 11 * tid;
    uint4 loaded = dm_storage_read4(item + 4, item[0], item[1], item[2]);
    for (uint lane = 0u; lane < 4u; ++lane)
        item[7 + lane] = loaded[lane];
}
'''
                cases = [
                    (0, 0, 4, [11, 22, 33, 44]),
                    (1, 0, 3, [11, 22, 33, 0]),
                    (8, 1, 4, [33, 0, 0, 0]),
                    (0xfffffff9, 0, 3, [0, 0, 11, 22]),
                    (0, 0, 0, [0, 0, 0, 0]),
                ]
                data = [word for offset, before, total, _ in cases
                        for word in (offset, before, total, 0, 11, 22, 33, 44, 0, 0, 0)]
                output = metal_kernel.run(kernel, 'k', data, len(cases))
                for i, (_, _, _, expected) in enumerate(cases):
                    self.assertEqual(output[11 * i + 7:11 * (i + 1)], expected)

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

    def test_a_loop_break_after_a_ballot_waits_for_the_lanes_the_branch_left(self):
        # dmsh_metalwa's KK9 (shader_rewrite_audit.md 19): Apple's GPU back end lets a ballot before the only break of a
        # loop see the lanes the branch left out. test_dmsh_control_flow.py's warp-aggregated atomic (PRAGMATA
        # 607ceeefb9478700) is the shape: the lanes whose key matches the leader's branch out, reduce as one cohort, break.
        from test_dmsh_control_flow import WORK, EXIT, SIZE, PT, bits

        def gbra(at, to, pred=PT):   # the game's encoding: bit 15 negates the predicate
            hi, lo = bits((0, 12, 0x947), (12, 4, pred), (34, 48, (to - at - 1) * SIZE // 4), (87, 3, PT))
            return hi | 0x000fea0000000000, lo

        voteu = (0x000fe400038e0000, 0x0000000000047886)   # VOTEU.ALL UR4
        iadd = (0x000fc80007ffe0ff, 0x000000010c0c7810)    # IADD3 R12, R12, 1, RZ
        guard = 'if ((ulong)simd_active_threads_mask()) break;'
        shapes = (('ballot', (voteu, (0x000fe20008000f00, 0x00000004000c7c02)), guard), ('plain', (iadd, iadd), 'break;'))
        for how, target, expected in shapes:
            with self.subTest(target=how), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                program = [(0x000e260000002100, 0x00000000000d7919), voteu,
                           (0x001fda0003f0507f, 0x000000ff0d00720c), gbra(3, 9, pred=8), iadd,
                           (0x000fda0003f06270, 0x000001000c00780c), gbra(6, 1, pred=8), WORK,
                           gbra(8, 9 + len(target)), *target, WORK, EXIT]
                result = self.translate_code(root, 'metal', program, shared=0x1000)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                source = (root / 'metal.metal').read_text()
                loop = source[source.index('do'):source.index('while')]
                self.assertIn(expected, loop)
                self.assertEqual(guard in loop, how == 'ballot', loop)
                if how == 'ballot':
                    self.assertIn('dm_mwa_ballot(', loop)
                    self.assertEqual(loop.count('break;'), 1, loop)   # the guard is what that one break became
                if sys.platform == 'darwin' and shutil.which('xcrun'):
                    import dmsh_chain

                    compiled = subprocess.run([*dmsh_chain.MAC_METAL, str(root / 'metal.metal'),
                                               '-o', str(root / 'out.air')], capture_output=True, text=True)
                    self.assertEqual(compiled.returncode, 0, compiled.stderr)

    @staticmethod
    def bit0_mask_program(branch):
        """The mask of a tested bit 0 next to the test it comes from, in the games' own encodings: LOP3.LUT R6, R7, 1, RZ, 0xc0
        (R6 = R7 & 1) and ISETP.NE.U32.AND P1, PT, R6, RZ, PT (its predicate destination P1 at bits 81..84), both from
        test_dmsh_nvn2_buffers.py, and SEL R5, RZ, -0x1, !P1 (R5 = P1 ? -1 : 0), whose encoding is test_dmsh_ampere_alu.py's SEL with its
        predicate operand (bits 87..89, bit 90 its negation) taken to P1. R7 is the
        storage word at 4 and R5 goes to storage word 0; with branch, a store of R6 under P1 is the compare's other user: its branch."""
        from test_dmsh_nvn2_buffers import ISETP_NE_P0_R5, LOP3_R6_OR_SAMPLER
        sel_r = (0x000fc200040000ff, 0x00000001ff067807)                   # SEL R6, RZ, 0x1, !P0 (test_dmsh_ampere_alu.py)

        hi, lo = ampere.HalfRed.LDG_R6      # LDG.E R6, [R8.64 + 4], its destination moved to R7
        read = (hi, (lo & ~(0xff << 16)) | 7 << 16)
        lop = (LOP3_R6_OR_SAMPLER[0] & ~(0xff << 8) | 0xc0 << 8, 0x812 | 7 << 12 | 6 << 16 | 7 << 24 | 1 << 32)
        isetp = (ISETP_NE_P0_R5[0] & ~(0xf << 17) | 1 << 17, ISETP_NE_P0_R5[1] & ~(0xff << 24) | 6 << 24)
        sel = (sel_r[0] & ~(7 << 23) | 1 << 23, 0x807 | 7 << 12 | 5 << 16 | 0xff << 24 | 0xffffffff << 32)
        guard = (0x000fe20000000900, (0x0000000608ff7986 & ~(7 << 12)) | 1 << 12 | 8 << 40)   # @P1 STG.E.32 [R8.64 + 8], R6
        sink = (0x000fe20000000900, 0x0000000508ff7986)                                       # STG.E.32 [R8.64], R5
        body = (guard,) if branch else ()
        return (ampere.ULDC_SB0, ampere.MOV_R8_UR4, ampere.MOV_R9_UR5, read,
                *(ampere.waiting(i) for i in (lop, isetp, *body)), ampere.waiting(sel), ampere.waiting(sink), ampere.EXIT)

    def mask_of_the_tested_bit_on_gpu(self, source):
        """The translator's own kernel: bit 0 of storage word 1 gives storage word 0, all ones for a set bit and 0 for a clear one"""
        import metal_kernel

        for word, mask in ((4, 0), (5, 0xffffffff)):
            with self.subTest(word=word):
                self.assertEqual(metal_kernel.run(source, 'main0', [0, word, 0], 1, argument_buffer=True, runtime=True)[0], mask)

    def test_the_mask_of_a_tested_bit_0_is_taken_from_the_bit_under_its_branch(self):
        # The Direct form of dmsh_rewrite.bit0_mask (docs/reference/shaders.md, shader_rewrite_audit.md entry 3): the 0 / -1 mask of a
        # tested bit, written from the bit so the compare keeps one user, its branch. Apple's GPU compiler for applegpu_g15 and up can
        # otherwise pick a bit-test jump it has no encoding for (LLVM ERROR: Failed to encode., PRAGMATA's pixel shader c4ac3ca598cea32e),
        # which ends the compiler service while a pipeline with the shader is built. Only under that branch: with none, the compare has
        # the mask alone for a user and the choice stays the choice.
        for branch, masked in ((True, True), (False, False)):
            with self.subTest(branch=branch), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                result = self.translate_code(root, 'metal', self.bit0_mask_program(branch))
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                source = (root / 'metal.metal').read_text()
                self.assertEqual(bool(re.search(r'-\(as_type<int>\(v\d+\) & 1\)', source)), masked, source)
                self.assertEqual('? 0 : -1' in source, not masked, source)
                self.mask_of_the_tested_bit_on_gpu(source)

    @staticmethod
    def ballot_mask_program():
        """VOTEU.ALL UR4; MOV R12, UR4; STG the mask word: the ballot's first word, kept."""
        voteu = (0x000fe400038e0000, 0x0000000000047886)   # VOTEU.ALL UR4, UPT, PT
        move = (0x000fe20008000f00, 0x00000004000c7c02)    # MOV R12, UR4
        store = (0x000fe20000000900, 0x0000000c08ff7986 | 8 << 40)   # STG.E.32 [R8.64 + 8], R12
        return (ampere.ULDC_SB0, ampere.MOV_R8_UR4, ampere.MOV_R9_UR5, voteu, move, ampere.waiting(store), ampere.EXIT)

    def test_a_direct_ballot_holds_both_forms_behind_the_function_constant(self):
        # KK_WORKAROUND_3 (shader_rewrite_audit.md 19a, dmsh_metalwa.py): Apple's GPU back end answers a ballot reached
        # under divergent control flow with every active lane of the SIMD group, not the lanes of the branch
        # (FB20113490; macOS 15.4-26, repaired in macOS 27). The generator emits KosmicKrisp's lane-bit reduction beside
        # simd_ballot and DMSH_MWA_FC (dmsh_abi.h, dm_mwa3_fc) chooses: off or undefined, the branch folds away and only
        # simd_ballot is compiled. The lane comes from the entry point as a by-value uint, never a reference (#2825).
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            result = self.translate_code(root, 'metal', self.ballot_mask_program())
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            source = (root / 'metal.metal').read_text()
            self.assertIn('constant bool dm_mwa3_fc [[function_constant(220)]]', source)
            self.assertIn('__attribute__((always_inline)) uint dm_mwa_ballot(bool value, uint lane)', source)
            self.assertIn('dm_mwa_ballot(true, ctx.lane)', source)
            self.assertIn('uint lane [[thread_index_in_simdgroup]]', source)
            self.assertEqual(source.count('simd_ballot('), 1, source)   # inside the helper alone: no ballot is left unguarded

    def test_a_vertex_ballot_stays_one_lane(self):
        # A vertex function has no SIMD group to ballot over (dmsh_build answers its subgroups one lane at a time), so it
        # keeps the one-lane form and the shader declares no rewrite and asks for no lane.
        header = struct.pack('<32I', 0x000c444a, *([0] * 31))
        def store(component, reg):   # AST position[component] <- Rreg, so the mask is kept
            return (0x000fe20000000000, 0x7322 | 255 << 24 | reg << 32 | (0x70 + 4 * component) << 40)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            result = self.translate_code(root, 'metal', (*self.ballot_mask_program()[3:5],
                                                         *(store(i, 12) for i in range(4)), ampere.EXIT),
                                         header=header, stage='vs')
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            source = (root / 'metal.metal').read_text()
            self.assertIn('v0 = uint(true);', source)
            for text in ('dm_mwa_ballot', 'dm_mwa3_fc', 'thread_index_in_simdgroup', 'simd_'):
                self.assertNotIn(text, source)

    @unittest.skipUnless(sys.platform == 'darwin' and shutil.which('clang'), 'needs Metal')
    def test_both_ballot_forms_answer_the_lanes_that_voted(self):
        # Run the emitted helper over one SIMD group of 32 lanes: with dm_mwa3_fc undefined (what the host leaves it
        # unless DM_NVN_METALWA=1) and with the rewrite forced, both forms must give the mask of the voting lanes.
        import metal_kernel

        for predicate, expected in (('(lane & 3u) == 0u', 0x11111111), ('(lane < 5u)', 0x1f), ('false', 0)):
            with self.subTest(predicate=predicate), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                self.assertEqual(self.translate_code(root, 'metal', self.ballot_mask_program()).returncode, 0)
                emitted = (root / 'metal.metal').read_text()
                helper = re.search(r'constant bool dm_mwa3_fc[\s\S]*?\n\}\n', emitted).group(0)
                probe = ('#include <metal_stdlib>\nusing namespace metal;\n' + helper +
                         '\nkernel void probe(device uint* w, uint lane [[thread_index_in_simdgroup]])\n'
                         f'{{ w[lane] = dm_mwa_ballot({predicate}, lane); }}\n')
                for gate in ('default', 'forced'):
                    with self.subTest(gate=gate):
                        source = probe if gate == 'default' else probe.replace(
                            'is_function_constant_defined(dm_mwa3_fc) && dm_mwa3_fc', 'true')
                        self.assertEqual(metal_kernel.run(source, 'probe', [0] * 32, 32), [expected] * 32)

    def test_subgroup_helpers_are_out_of_line_only_for_mesh(self):
        from test_dmsh_control_flow import branch

        instructions = (
            branch(0x944, 16), ampere.EXIT,
            ampere.s2r_tid(6), ampere.s2r_tid(9), ampere.s2r_tid(19), ampere.s2r_tid(20),
            *(ampere.waiting(i) for i in
              (ampere.Vote.FSETP, ampere.Vote.VOTE, ampere.Vote.MOV_P0, ampere.STORE)),
            branch(0x950, 0))
        for kind in (None, 'ts', 'ms'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                overrides = {'mesh_stage': {'kind': kind}} if kind else {}
                result = self.translate_code(root, 'metal', instructions, shared=0x1000, **overrides)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                source = (root / 'metal.metal').read_text()
                self.assertIn('simd_any(', source)
                self.assertEqual(source.count('__attribute__((noinline)) '), 2 if kind == 'ms' else 0)

    def test_mesh_shuffle_passes_only_the_data_word_by_reference(self):
        from test_dmsh_shfl import program

        instructions = [(hi, lo) for lo, hi in struct.iter_unpack('<QQ', program('sm86', 0, False))]
        for kind in (None, 'ts', 'ms'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                overrides = {'mesh_stage': {'kind': kind}} if kind else {}
                result = self.translate_code(root, 'metal', instructions, shared=512, **overrides)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                source = (root / 'metal.metal').read_text()
                helper = re.search(r'(?m)^([^\n]+dm_func\d+\(DmContext ctx, [^\n]+\))\n\{', source)
                self.assertIsNotNone(helper)
                expected = 'thread const int& a0' if kind == 'ms' else 'int a0'
                self.assertIn(f'DmContext ctx, {expected}, int a1, int a2, thread int& a3)', helper[1])
                self.assertIn('simd_shuffle(', source)

    @unittest.skipUnless(sys.platform == 'darwin' and shutil.which('xcrun'), 'needs Metal')
    def test_compute_helper_loop_emits_host_containment_state(self):
        import dmsh_chain
        from test_dmsh_control_flow import bits, branch

        add = (0x000fc80007ffe0ff, 0x000000010c0c7810)  # IADD3 R12, R12, 1, RZ.
        compare = (0x000fda0003f06270, 0x000001000c00780c)  # ISETP.GE P0, R12, 256, PT.
        store = (0x000fe80000000800, 0x0000000cff007388)  # STS.U32 [RZ], R12.
        for barrier in (False, True):
            with self.subTest(barrier=barrier), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                loop = [add, compare]
                if barrier:
                    loop.insert(0, bits((0, 12, 0xb1d), (12, 3, 7)))  # BAR.SYNC 0.
                repeat = bits((0, 12, 0x947), (12, 4, 8), (34, 48, -4 * (len(loop) + 1)), (87, 3, 7))
                result = self.translate_code(root, 'metal', (
                    branch(0x944, 16), ampere.EXIT, *loop, repeat, store, branch(0x950, 0)), shared=16)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                path = root / 'metal.metal'
                source = path.read_text()
                reflection = json.loads((root / 'metal.res.json').read_text())['metal']
                self.assertEqual(reflection['loop_sites'], [{'site': 1, 'function': 'dm_func1', 'barrier': barrier}])
                check = 'dm_lg_cap(dm_lg_b1' if barrier else 'dm_lg_go(dm_lg'
                self.assertIn(f'{check}, *ctx.loop, 1u)', source)
                self.assertIn('device DmLoopState& dm_loop [[buffer(28)]]', source)
                metal = subprocess.run([*dmsh_chain.mac_metal(), str(path), '-o', str(root / 'metal.air')],
                                       capture_output=True, text=True)
                self.assertEqual(metal.returncode, 0, metal.stderr)

    def test_compute_counted_loop_below_abort_poll_needs_no_watchdog(self):
        from test_dmsh_control_flow import bits, bra

        init = bits((0, 12, 0x802), (12, 3, 7), (16, 8, 12), (72, 4, 15))
        add = (0x000fc80007ffe0ff, 0x000000010c0c7810)
        repeat = bra(3, 1, 0)
        repeat = repeat[0], repeat[1] | 1 << 15
        store = (0x000fe20000000900, 0x0000000c08ff7986)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for limit, loops, guarded in ((256, 1, False), (1024, 1, False), (1025, 1, True), (600, 2, True)):
                with self.subTest(limit=limit, loops=loops):
                    compare = (0x000fda0003f06270, 0x000000000c00780c | limit << 32)
                    counted = (init, add, compare, repeat)
                    result = self.translate_code(root, 'metal', (
                        ampere.ULDC_SB0, ampere.MOV_R8_UR4, ampere.MOV_R9_UR5,
                        *map(ampere.waiting, (*counted * loops, store)), ampere.EXIT))
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    source = (root / 'metal.metal').read_text()
                    self.assertIn('while (', source)
                    self.assertEqual('dm_lg_go(' in source, guarded, source)
                    if not guarded and sys.platform == 'darwin' and shutil.which('xcrun'):
                        import metal_kernel

                        self.assertEqual(metal_kernel.run(source, 'main0', [0], 1, argument_buffer=True), [limit])

    @unittest.skipUnless(sys.platform == 'darwin' and shutil.which('xcrun'), 'needs Metal')
    def test_compute_threadgroup_spill_keeps_full_grid_slices(self):
        import metal_kernel

        store = (0x000fe80000000800, 0x007ffc06ff007388)  # STS.U32 [RZ + 0x7ffc], R6.
        for size in (0x8000, 0x8004):
            with self.subTest(size=size), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                result = self.translate_code(root, 'metal', (
                    ampere.s2r_tid(6), ampere.waiting(store), ampere.EXIT), shared=size)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                source = (root / 'metal.metal').read_text()
                reflection = json.loads((root / 'metal.res.json').read_text())['metal']
                self.assertEqual(reflection['tg_spill'], 0 if size == 0x8000 else 0x8010)
                if size == 0x8000:
                    self.assertIn('threadgroup uint shared0[8192]', source)
                    self.assertNotIn('[[buffer(30)]]', source)
                else:
                    self.assertIn('device uchar* dm_tg [[buffer(30)]]', source)
                    self.assertIn('device uint* shared0', source)
                    words = [0x12345678] * (2 * reflection['tg_spill'] // 4)
                    result = metal_kernel.run(source, 'main0', words, 2, per_group=1, buffer_index=30)
                    for i in (0x7ffc // 4, (reflection['tg_spill'] + 0x7ffc) // 4):
                        words[i] = 0
                    self.assertEqual(result, words)

    @unittest.skipUnless(sys.platform == 'darwin' and shutil.which('xcrun'), 'needs Metal')
    def test_the_direct_blend_guard_truncates_a_16_bit_float_target_toward_zero(self):
        # DMSH_ROUND_F16 (dm/gfx/nvn/dmsh_abi.h): NVIDIA converts a colour into a 16-bit float target toward
        # zero, where Apple's newer GPUs round to nearest even (docs/reference/rendering.md, "align color stores
        # with the FP16 rounding ABI"). test_dmsh_blend_zero.py checks the legacy text and its CPU rule; this is
        # that rule on the helper the Direct generator emits, run on this Mac's GPU.
        import metal_kernel
        import test_dmsh_nvn2_buffers as graphics

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            result = self.translate_code(root, 'metal', (ampere.EXIT,), header=graphics.PS_SPH, stage='ps', stage_bank=29)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            source = (root / 'metal.metal').read_text()
            self.assertIn('if (roundMode == 4u)', source)   # the F16 class of the guard, behind the state word
            self.assertTrue(json.loads((root / 'metal.res.json').read_text())['metal']['blend_fixup'])
            source += """
constant DmBlendState dm_test_state = { 0u, 4u };   // round: DMSH_ROUND_F16 for colour output 0
kernel void dm_rop_f16(device uint* io [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    float4 c = as_type<float4>(uint4(io[i], 0u, 0u, 0x3f800000u));
    io[i] = as_type<uint>(dm_blend_color(c, dm_test_state, 0u).x);
}
"""
            import math, struct

            def bits_of(value): return struct.unpack('>I', struct.pack('>f', value))[0]

            def truncated(bits):   # the float on the 16-bit float grid, toward zero, as the guard's rule
                x = struct.unpack('>f', struct.pack('>I', bits))[0]
                if math.isnan(x) or math.isinf(x): return bits
                if abs(x) < 2.0 ** -24: return bits & 0x80000000   # below the smallest half: a zero of its sign
                if abs(x) > 65504.0: return (bits & 0x80000000) | bits_of(65504.0)
                e = math.floor(math.log2(abs(x)))
                step = 2.0 ** (e - 10) if e >= -14 else 2.0 ** -24
                return (bits & 0x80000000) | bits_of(math.floor(abs(x) / step) * step)

            values = []
            for k in range(-26, 17):   # a power of two, one half ULP above it, and one float ULP above that
                for factor in (1.0, 1.0 + 2.0 ** -10, 1.0 + 2.0 ** -11, 1.0 + 2.0 ** -22):
                    values += [math.ldexp(factor, k), -math.ldexp(factor, k)]
            values += [0.0, -0.0, 65504.0, 65520.0, 1e30, -1e30, struct.unpack('>f', b'\x7f\xc0\x00\x01')[0],
                       float('inf'), float('-inf'), struct.unpack('>f', b'\x00\x00\x00\x01')[0]]
            def nearest(bits):   # what Apple's newer GPUs do to the same colour: round to nearest even
                x = struct.unpack('>f', struct.pack('>I', bits))[0]
                if math.isnan(x) or math.isinf(x) or abs(x) > 65504.0: return bits
                return bits_of(struct.unpack('>e', struct.pack('>e', x))[0])

            want = [truncated(bits_of(v)) for v in values]
            got = metal_kernel.run(source, 'dm_rop_f16', [bits_of(v) for v in values], len(values))[:len(values)]
            self.assertEqual(got, want)
            self.assertNotEqual([nearest(bits_of(v)) for v in values], got)   # the rule checked is not Metal's own

    def test_the_threadgroup_size_is_named_only_where_a_pipeline_can_refuse_it(self):
        # dmsh_rewrite.max_threads' rule, on the IR: a threadgroup of up to 384 threads fits even a kernel that
        # takes the most registers a thread can have, so the attribute would only change that kernel's code
        # (Tears of the Kingdom: 257 kernels of 1 to 256 threads, whose pipelines allow 384 to 1,024 without it)
        for local, named in (([32, 1, 1], False), ([384, 1, 1], False), ([7, 8, 8], True), ([32, 32, 1], True),
                             ([8, 8, 8], True), ([64, 32, 1], False)):   # 512 as in issue #2425; past Metal's 1,024, no attribute either
            threads = local[0] * local[1] * local[2]
            with self.subTest(local=local), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                result = self.translate(root, 'metal', local=local)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                source = (root / 'metal.metal').read_text()
                self.assertEqual('[[max_total_threads_per_threadgroup(%d)]]' % threads in source, named)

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

    SWIZZLE_ADD = (0x000fe20000000015, 0x0000000113067822)   # FSWZADD R6, R19, R6: the 2-bit selector of each of
    # the four positions of the guest's 2x2 quad sits at bits 32..39, so one byte picks what every lane adds.

    def swizzle_add_job(self, selector):
        hi, lo = ampere.HalfRed.LDG_R6

        def load(reg, offset):
            return hi, (lo & ~((0xffffff << 40) | (0xff << 16))) | offset << 40 | reg << 16

        swz_hi, swz_lo = self.SWIZZLE_ADD
        byte_index = (0x000fe200078e02ff, 0x0000000405057824)  # IMAD R5, R5, 4, RZ
        store = (0x000fe20008000904, 0x0000100605ff7986)  # STG.E [R5 + UR4.64 + 16], R6
        return (ampere.ULDC_SB0, ampere.MOV_R8_UR4, ampere.MOV_R9_UR5, load(19, 4), load(21, 8),
                ampere.s2r_tid(5), ampere.waiting(byte_index),
                ampere.waiting((swz_hi, swz_lo & ~(0xff << 32) | selector << 32)),
                ampere.waiting(store), ampere.EXIT)

    def swizzle_probe(self, root, selector, form):
        """The emitted helper, or a plain add or subtract: what dropping the helper would leave for those positions."""
        self.assertEqual(self.translate_code(root, 'metal', self.swizzle_add_job(selector)).returncode, 0)
        emitted = (root / 'metal.metal').read_text()
        defs = '\n'.join(re.findall(r'inline float dm_swizzle_add\([^)]*\)[^{]*\{[^}]*\}', emitted))
        self.assertTrue(defs, 'the translator emitted no swizzle-add helper')
        x, y = 'as_type<float>(w[0])', 'as_type<float>(w[1])'
        call = (f'dm_swizzle_add({x}, {y}, {selector}u, lane)' if form == 'helper' else
                f'({x} + {y})' if form == 'add' else f'({x} - {y})')
        return ('#include <metal_stdlib>\nusing namespace metal;\n' + defs +
                '\nkernel void probe(device uint* w, uint lane [[thread_index_in_simdgroup]])\n'
                f'{{ w[4 + (lane & 3u)] = as_type<uint>({call}); }}\n')

    def test_swizzle_add_keeps_one_helper_for_every_selector(self):
        # One lane-taking helper for every selector. An integer sign xor (flip the sign bit of the operand the
        # position negates, then one add) is exact wherever no position asks for 0 times x, and it costs the same
        # AGX instructions and 4% less time, which does not pay for a chain change and a full shader rebuild;
        # the selectors that do ask for it (bit pairs 11: 0xff, 0x0f, 0xeb) need the multiply itself.
        for selector in (0x00, 0x55, 0xaa, 0xff, 0x66, 0x5a, 0xeb, 0x0f):
            with self.subTest(selector=selector), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                result = self.translate_code(root, 'metal', self.swizzle_add_job(selector))
                self.assertEqual(result.returncode, 0, result.stderr)
                msl = (root / 'metal.metal').read_text()
                self.assertRegex(msl, r'dm_swizzle_add\(')
                self.assertIn('thread_index_in_simdgroup', msl)

    def guest_swizzle(self, x, y, selector, lane):
        import ctypes
        import struct
        field = (selector >> (2 * (lane & 3))) & 3
        total = x * (1.0, -1.0, 1.0, 0.0)[field] + y * (1.0, 1.0, -1.0, 1.0)[field]
        return ctypes.c_float(total).value   # the guest's one float32 add, overflow included

    @unittest.skipUnless(sys.platform == 'darwin' and shutil.which('clang'), 'needs Metal')
    def test_decoded_swizzle_add_matches_the_guest_at_every_lane_position(self):
        # Execute the translated instruction and write each quad lane's result to a separate word.
        import math
        import metal_kernel
        import struct
        values = ((2.0, 10.0), (-2.0, 10.0), (2.0, 2.0), (0.0, -0.0), (-0.0, 0.0), (-0.0, -0.0),
                  (float('inf'), 1.0), (-float('inf'), 1.0), (float('nan'), 1.0), (1.0, float('nan')),
                  (float('inf'), float('inf')), (float('inf'), -float('inf')),
                  (-3.4028234663852886e+38, 1e+38), (3.4028234663852886e+38, 3.4028234663852886e+38))
        inputs = [[0, *struct.unpack('<2I', struct.pack('<2f', *pair)), 0x12345678, *([0xdeadbeef] * 4)]
                  for pair in values]
        for selector in (0x00, 0x55, 0xaa, 0xff, 0x66, 0x5a, 0xeb, 0x0f):
            with self.subTest(selector=selector), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                result = self.translate_code(root, 'metal', self.swizzle_add_job(selector))
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                source = (root / 'metal.metal').read_text()
                results = metal_kernel.run_cases(source, 'main0', inputs, 4, argument_buffer=True)
                for (x, y), before, out in zip(values, inputs, results, strict=True):
                    self.assertEqual(out[:4], before[:4])
                    for lane in range(4):
                        want = self.guest_swizzle(x, y, selector, lane)
                        got = struct.unpack('<f', struct.pack('<I', out[4 + lane]))[0]
                        detail = f'lane {lane}, selector 0x{selector:02x}, x={x}, y={y}'
                        if math.isnan(want):
                            self.assertTrue(math.isnan(got), detail)
                        else:
                            self.assertEqual(struct.pack('<f', got), struct.pack('<f', want), detail)

    @unittest.skipUnless(sys.platform == 'darwin' and shutil.which('clang'), 'needs Metal')
    def test_the_swizzle_add_zero_position_needs_the_multiply(self):
        # With an infinite x, 0 times x produces NaN and a plain add or subtract produces infinity.
        import math
        import metal_kernel
        import struct

        def nan_words(words):
            return [math.isnan(struct.unpack('<f', struct.pack('<I', w))[0]) for w in words]

        one = struct.unpack('<I', struct.pack('<f', 1.0))[0]
        with tempfile.TemporaryDirectory() as work:
            helper = self.swizzle_probe(Path(work), 0xff, 'helper')
        for form in ('add', 'sub'):
            with self.subTest(form=form), tempfile.TemporaryDirectory() as work:
                folded = self.swizzle_probe(Path(work), 0xff, form)
                for x in (float('inf'), float('-inf')):
                    words = [struct.unpack('<I', struct.pack('<f', x))[0], one] + [0] * 6
                    kept = nan_words(metal_kernel.run(helper, 'probe', words, 4)[4:])
                    gone = nan_words(metal_kernel.run(folded, 'probe', words, 4)[4:])
                    self.assertTrue(all(kept), f'{form}, x={x}: the helper gave {kept}')
                    self.assertFalse(any(gone), f'{form}, x={x}: the folded result gave {gone}')

    def test_unsupported_stage_has_no_fallback(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            result = self.translate(root, 'metal', stage='hs')
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Direct Metal does not support stage 'hs'", result.stderr)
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

    def test_a_storage_slot_the_shader_never_writes_is_const(self):
        # dmsh_wide.constant_reads on the legacy route (shader_rewrite_audit.md 12): the compiler may keep
        # the reads of a slot nothing writes in registers, so Direct declares that slot const.
        hi, lo = ampere.HalfRed.LDG_R6
        read = (hi, (lo & ~(0xffffff << 40)) | 4 << 40)   # LDG.E R6, [R8.64 + 4]
        store = (0x000fe20000000900, 0x0000000608ff7986 | 8 << 40)   # STG.E.32 [R8.64 + 8], R6
        from test_dmsh_nvn2_buffers import ULDC64_C0_10
        from test_dmsh_storage_bounds import LDG_R8_R5_UR4, MOV_R20_UR4, MOV_R21_UR5, S2R_R5, ATOMG_ADD, waiting
        atomic = (ULDC64_C0_10, S2R_R5, waiting(LDG_R8_R5_UR4), MOV_R20_UR4, MOV_R21_UR5, waiting(ATOMG_ADD))
        # the read alone would be dead: ampere.STORE keeps it in a threadgroup word
        shapes = (('read', (ampere.ULDC_SB0, ampere.MOV_R8_UR4, ampere.MOV_R9_UR5, read, ampere.waiting(ampere.STORE)), {}, 'const device uint*'),
                  ('store', (ampere.ULDC_SB0, ampere.MOV_R8_UR4, ampere.MOV_R9_UR5, read, ampere.waiting(store)),
                   {}, 'device uint*'),
                  ('atomic', atomic, {'nvn2_cs': [1, 0, 0, 0x40, 0, 0, 0, 0x10]}, 'device uint*'))
        for how, ops, overrides, expected in shapes:
            with self.subTest(shape=how), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                result = self.translate_code(root, 'metal', (*ops, ampere.EXIT), **overrides)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                metal = json.loads((root / 'metal.res.json').read_text())['metal']
                slot = next(a for a in metal['arguments'] if a['binding'] == 2)
                self.assertEqual(slot['msl_type'], expected)
                source = (root / 'metal.metal').read_text()
                self.assertIn(f"{expected} {slot['msl_name']} [[id({slot['arg_id']})]];", source)
                if how == 'read':
                    self.assertIn(f'dm_storage_read(ctx.resources->{slot["msl_name"]},', source)
                if sys.platform == 'darwin' and shutil.which('xcrun'):
                    import dmsh_chain

                    compiled = subprocess.run([*dmsh_chain.MAC_METAL, str(root / 'metal.metal'),
                                               '-o', str(root / 'out.air')], capture_output=True, text=True)
                    self.assertEqual(compiled.returncode, 0, compiled.stderr)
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

    def test_fragment_reflects_discard_only_when_emitted(self):
        import test_dmsh_nvn2_buffers as graphics

        kill = (ampere.EXIT[0], (ampere.EXIT[1] & ~0xfff) | 0x95b)
        for ops, may_discard in (((ampere.EXIT,), False), ((kill, ampere.EXIT), True)):
            with self.subTest(may_discard=may_discard), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                result = self.translate_code(root, 'metal', ops, header=graphics.PS_SPH, stage='ps', stage_bank=29)
                self.assertEqual(result.returncode, 0, result.stderr)
                metal = json.loads((root / 'metal.res.json').read_text())['metal']
                self.assertIs(metal['may_discard'], may_discard)

    def test_fragment_pool_marks_preserve_early_depth_only_without_guest_side_effects(self):
        import dmsh_abi
        from test_dmsh_nvn2_buffers import ISETP_NE_P0_R5, MOV_R6_C3_10_NP0, PS_SPH

        # A computed texture handle uses the pool; the gather writes the fragment's R0.
        mov = (0x000fe20000000f00, 0x0100000000107a02)
        mask = (0x000fe400078ec0ff, 0x00007fff10107812)
        sampler = (0x000fe400078efcff, 0x1080000010107812)
        gather = (0x00014200001e0f12, 0x3800001002001364)
        wait_exit = (ampere.EXIT[0] | 1 << 58, ampere.EXIT[1])
        kill = (wait_exit[0], (wait_exit[1] & ~0xffff) | 0x95b)  # KILL @P0
        hi, lo = MOV_R6_C3_10_NP0
        predicate_input = (hi, (lo & ~0xfff000) | 7 << 12 | 5 << 16)
        store = (0x000fe20000000900, 0x0000080608ff7986)
        writes = (ampere.ULDC_SB0, ampere.MOV_R8_UR4, ampere.MOV_R9_UR5, ampere.HalfRed.LDG_R6,
                  ampere.waiting(store))
        for case in ('pool', 'no_pool', 'discard', 'sample_mask', 'depth', 'store', 'guest_early'):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                header = bytearray(PS_SPH)
                struct.pack_into('<I', header, 19 * 4, {'sample_mask': 1, 'depth': 2}.get(case, 0))
                pool = case != 'no_pool'
                ops = (mov, mask, sampler, gather, wait_exit) if pool else (ampere.EXIT,)
                if case == 'discard':
                    ops = (*ops[:-1], predicate_input, ISETP_NE_P0_R5, kill, ops[-1])
                if case == 'store':
                    ops = writes + ops
                result = self.translate_code(root, 'metal', ops, header=header, stage='ps', stage_bank=29,
                                             early_fragment_tests=case == 'guest_early')
                self.assertEqual(result.returncode, 0, result.stderr)
                src = (root / 'metal.metal').read_text()
                self.assertEqual('dm_pool_mark(ctx.resources->' in src, pool)
                constant = f'constant bool dm_pool_mark_off [[function_constant({dmsh_abi.POOL_MARK_FC})]];'
                self.assertEqual(constant in src, pool)
                if pool:
                    guard = 'if (!is_function_constant_defined(dm_pool_mark_off) || !dm_pool_mark_off)'
                    self.assertLess(src.index(guard), src.index('atomic_fetch_or_explicit', src.index(guard)))
                entries = re.findall(r'(?m)^fragment \w+ (main0\w*)\(', src)
                self.assertTrue(entries)
                early = re.findall(r'(?m)^\[\[early_fragment_tests\]\]\nfragment \w+ (main0\w*)\(', src)
                keeps_late = case in ('sample_mask', 'depth', 'store')
                early_entry = pool and not keeps_late and case != 'guest_early'
                self.assertEqual(early, entries if case == 'guest_early' else ['main0_early'] if early_entry else [])
                facts = json.loads((root / 'metal.res.json').read_text())['metal']
                self.assertEqual(facts['entry_early'], 'main0_early' if early_entry else None)
                # A discard can be rejected by an early read-only depth comparison before it runs;
                # the entry is then usable only under that state, which is what the flag says.
                self.assertIs(facts['early_read_only'], early_entry and case == 'discard')
                if case == 'discard':
                    body = src.split('inline void dm_stage_body')[1].split('\nfragment ')[0]
                    self.assertIn('discard_fragment();', body)   # the shared body keeps the discard

    def test_bound_float_sample_emits_a_reflected_border_twin(self):
        import dmsh_reflect
        from test_dmsh_nvn2_buffers import PS_SPH, TEX_LZ_R6

        hi, lo = TEX_LZ_R6
        args = (lo & ~((1 << 16) - 1 | 255 << 16 | 0x7ffff << 40)) | 8 << 40 | 2 << 54
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            result = self.translate_code(root, 'metal', ((hi, args | 0x7b60), ampere.EXIT),
                                         header=PS_SPH, stage='ps', stage_bank=29)
            self.assertEqual(result.returncode, 0, result.stderr)
            source = (root / 'metal.metal').read_text()
            self.assertIn('dm_sample_border(ctx.resources->fp_t_tcb_8,', source)
            body = source.split('inline void dm_stage_body(thread DmContext& ctx)\n{', 1)[1].split('\n}', 1)[0]
            self.assertNotIn('dm_sample_coords(', source)
            self.assertEqual(body.count('float2 dm_coord = float2('), 1, body)
            self.assertIn('select(dm_coord, float2(0.0f), (as_type<uint2>(dm_coord)', body)
            res = json.loads((root / 'metal.res.json').read_text())
            bindings = dmsh_reflect.reflect('metal', 'ps', '', res)
            self.assertEqual([(b['kind'], b.get('border_bit')) for b in bindings],
                             [('tex', None), ('samp_tex', None), ('samp_tex', 0), ('border', None)])
            if runner := os.environ.get('DM_TEST_BORDER'):
                start = source.index('constant bool dm_border_off')
                end = source.index('\n}', start) + 2
                from test_dmsh_border import KERNEL

                shader = KERNEL.replace('struct spvDescriptorSetBuffer0', source[start:end] + '\nstruct spvDescriptorSetBuffer0')
                shader = shader.replace('sampler cp_t_tcb_8Smplr [[id(1)]];', '''
    sampler cp_t_tcb_8Smplr [[id(1)]];
    sampler twin [[id(2)]];
    constant DmBorder* border [[id(3)]];''')
                shader = shader.replace('spvDescriptorSet0.cp_t_tcb_8.sample(spvDescriptorSet0.cp_t_tcb_8Smplr, uv[i], level(0.0))',
                                        'dm_sample_border(spvDescriptorSet0.cp_t_tcb_8, spvDescriptorSet0.cp_t_tcb_8Smplr, '
                                        'spvDescriptorSet0.twin, spvDescriptorSet0.border, 0u, uv[i], level(0.0))')
                probe = root / 'border.metal'
                probe.write_text(shader)
                draw = subprocess.run([runner, str(probe)], capture_output=True, text=True)
                self.assertEqual(draw.returncode, 0, draw.stdout + draw.stderr)

    def test_fragment_depth_snaps_only_against_an_available_texture_read(self):
        from test_dmsh_nvn2_buffers import PS_SPH, TEX_LZ_R6

        depth = (0x000fe20000000000, 0x7321 | 19 << 16 | 255 << 24 | 0x78 << 40)
        hi, lo = TEX_LZ_R6
        texture = (hi, (lo & ~(255 << 16)) | 20 << 16)
        handle = (0x000fc20000000fff, 0x0000000000067802)
        kill = (0x000fe20000000000, 0x95b)
        for ops, snap in (((handle, texture, depth), True), ((depth, handle, texture), False)):
            with self.subTest(snap=snap), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                instructions = (*ops, ampere.CompareFtz.FSETP, kill, ampere.EXIT)
                result = self.translate_code(root, 'metal', tuple(map(ampere.waiting, instructions)),
                                             header=PS_SPH, stage='ps', stage_bank=29)
                self.assertEqual(result.returncode, 0, result.stderr)
                text = (root / 'metal.metal').read_text()
                self.assertIn('discard_fragment();', text)
                self.assertEqual(text.count('dm_depth_snap('), 2 if snap else 0)
                self.assertEqual('fwidth(ctx.stageIn.position.z)' in text, snap)

    def test_dynamic_uniform_checks_only_the_row_when_lane_is_proven(self):
        ldc = (0x000e620000000800, 0x7b82 | 12 << 16 | 5 << 24 | 3 << 54)
        store = (0x000fe20000000900, 0x0000000c08ff7986)
        hi, lo = ampere.HalfRed.LDG_R6
        read_offset = hi, (lo & ~((0xffffff << 40) | (0xff << 16))) | 5 << 16
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            result = self.translate_code(root, 'metal', (
                ampere.ULDC_SB0, ampere.MOV_R8_UR4, ampere.MOV_R9_UR5,
                ampere.waiting(read_offset), ampere.waiting(ldc), ampere.waiting(store), ampere.EXIT))
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            source = (root / 'metal.metal').read_text()
            self.assertNotRegex(source, r'\bdm_uniform_read(?:_row)?\(')
            self.assertRegex(source, r'bool dm_valid = dm_index < \([^\n]+ >> 2\);')
            self.assertRegex(source, r'reinterpret_cast<constant uint\*>\([^\n]+\)\[select\(0u, dm_index, dm_valid\)\]')
            if sys.platform == 'darwin' and shutil.which('xcrun'):
                import metal_kernel

                for offset, size, expected in ((0, 0, 0), (12, 16, 13), (28, 32, 17), (32, 32, 0), (65536, 65536, 0)):
                    with self.subTest(offset=offset, size=size):
                        self.assertEqual(metal_kernel.run(source, 'main0', [offset, size], 1, uniform_fixture=True),
                                         [expected, size])

    @unittest.skipUnless(sys.platform == 'darwin' and shutil.which('xcrun'), 'needs Metal')
    def test_fragment_reflects_fixed_uniform_extent(self):
        import test_dmsh_nvn2_buffers as graphics

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            # MOV R0, c[3][0x10] @PT; the fragment exports R0.
            hi, lo = graphics.MOV_R6_C3_10_NP0
            mov = hi, (lo & ~0xfff000) | 7 << 12
            driver_mov = hi, (mov[1] & ~(0x1f << 54)) | 2 << 54 | 1 << 16
            result = self.translate_code(root, 'metal', (mov, driver_mov, ampere.EXIT),
                                         header=graphics.PS_SPH, stage='ps', stage_bank=29)
            self.assertEqual(result.returncode, 0, result.stderr)
            metal = json.loads((root / 'metal.res.json').read_text())['metal']
            self.assertEqual(metal['fixed_uniform_bytes']['fp_c3'], 32)
            self.assertEqual(metal['driver_reads'], {'2': {'vec4_offsets': [16], 'dynamic': False}})

    @unittest.skipUnless(sys.platform == 'darwin' and shutil.which('xcrun'), 'needs Metal')
    def test_fragment_primitive_id_is_a_raster_input(self):
        import dmsh_chain
        from test_dmsh_nvn2_buffers import PS_SPH

        ald = (0x000fe20000000000, 0x7321 | 255 << 24 | 0x60 << 40)  # ALD R0, [primitive_id]
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            result = self.translate_code(root, 'metal', (ald, ampere.EXIT), header=PS_SPH, stage='ps')
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            metal = json.loads((root / 'metal.res.json').read_text())['metal']
            self.assertIn({'name': 'primitiveId', 'type': 'uint', 'attribute': 'primitive_id'}, metal['inputs'])
            source = root / 'metal.metal'
            self.assertIn('ctx.stageIn.primitiveId', source.read_text())
            compiled = subprocess.run([*dmsh_chain.MAC_METAL, str(source), '-o', str(root / 'out.air')],
                                      capture_output=True, text=True)
            self.assertEqual(compiled.returncode, 0, compiled.stderr)

    @unittest.skipUnless(sys.platform == 'darwin' and shutil.which('xcrun'), 'needs Metal')
    def test_fragment_ldtram_reads_all_three_vertices_at_the_linked_location(self):
        import dmsh_chain
        import dmsh_rewrite
        import ios_metal
        from test_dmsh_nvn2_buffers import PS_SPH

        # LDTRAM.AB R0, a[0xa0]; LDTRAM.C R2, a[0xa0].
        ops = ((0x000fe20000000028, 0x73ad), (0x000fe20000000128, 0x273ad), ampere.EXIT)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for backend in ('spirv', 'metal'):
                result = self.translate_code(root, backend, ops, header=PS_SPH, stage='ps')
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                source = root / f'{backend}.metal'
                if backend == 'spirv':
                    cross = subprocess.run([dmsh_chain.SPIRV_CROSS, str(root / 'spirv.spv'), *dmsh_chain.CROSS_MSL,
                                            '--output', str(source)], capture_output=True, text=True)
                    self.assertEqual(cross.returncode, 0, cross.stderr)
                    source.write_text(dmsh_rewrite.per_vertex(source.read_text()))
                else:
                    metal = json.loads((root / 'metal.res.json').read_text())['metal']
                    self.assertIn({'name': 'v2', 'type': 'vertex_value<float4>', 'attribute': 'user(locn2)'}, metal['inputs'])
                    self.assertFalse((root / 'metal.spv').exists())
                text = source.read_text()
                self.assertEqual(len(re.findall(r'vertex_value<float4> \w+ \[\[user\(locn2\)\]\]', text)), 1)
                for vertex in ('first', 'second', 'third'):
                    self.assertIn(f'.get(vertex_index::{vertex})', text)
                for compiler in (dmsh_chain.MAC_METAL, ios_metal.METAL + [ios_metal.METAL4_FLAG]):
                    compiled = subprocess.run([*compiler, str(source), '-o', str(root / 'out.air')],
                                              capture_output=True, text=True)
                    self.assertEqual(compiled.returncode, 0, compiled.stderr)

    @unittest.skipUnless(sys.platform == 'darwin' and shutil.which('xcrun'), 'needs Metal')
    def test_fragment_sample_mask_follows_sparse_color_registers(self):
        import dmsh_chain
        from test_dmsh_nvn2_buffers import PS_SPH

        header = bytearray(PS_SPH)
        struct.pack_into('<II', header, 18 * 4, 0x10f, 3)
        # Two targets occupy R0–R7, even though target 2 only writes red.
        mask = (0x000fc20000000fff, 0x0000000500087802)  # MOV R8, 5
        depth = (0x000fc20000000fff, 0x3f00000000097802)  # MOV R9, 0.5
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            result = self.translate_code(root, 'metal', (mask, depth, ampere.EXIT), header=header, stage='ps')
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            metal = json.loads((root / 'metal.res.json').read_text())['metal']
            self.assertIn({'name': 'sampleMask', 'type': 'uint', 'attribute': 'sample_mask'}, metal['outputs'])
            source = root / 'metal.metal'
            self.assertRegex(source.read_text(), r'ctx\.stageOut\.sampleMask = 0x5u')
            compiled = subprocess.run([*dmsh_chain.MAC_METAL, str(source), '-o', str(root / 'out.air')],
                                      capture_output=True, text=True)
            self.assertEqual(compiled.returncode, 0, compiled.stderr)

    @unittest.skipUnless(sys.platform == 'darwin' and shutil.which('xcrun'), 'needs Metal')
    def test_vertex_base_instance_replaces_only_the_fixed_driver_word(self):
        import dmsh_chain

        header = struct.pack('<32I', 0x000c444a, *([0] * 31))
        def mov_c0(reg, offset):
            return (0x000fe20000000f00, 0x7a02 | reg << 16 | offset << 38)

        # Feed both c0 words to the output so the translator cannot drop either read.
        ast = (0x000fe20000000c00, 0x7322 | 255 << 24 | 0x70 << 40)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            code = (mov_c0(0, 0x644), mov_c0(1, 0x640), ast, ampere.EXIT)
            result = self.translate_code(root, 'metal', code, header=header, stage='vs')
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            source = root / 'metal.metal'
            text = source.read_text()
            self.assertIn('uint base_instance [[base_instance]]', text)
            self.assertIn('ctx.base_instance', text)
            self.assertIn('vp_c0[100].x', text)
            self.assertNotIn('vp_c0[100].y', text)
            compiled = subprocess.run([*dmsh_chain.MAC_METAL, str(source), '-o', str(root / 'out.air')],
                                      capture_output=True, text=True)
            self.assertEqual(compiled.returncode, 0, compiled.stderr)

    @unittest.skipUnless(sys.platform == 'darwin' and shutil.which('xcrun'), 'needs Metal')
    def test_vertex_pulling_and_shadow_share_the_typed_body(self):
        import dmsh_side
        import pso_offline
        from test_dmsh_fetch import compile_lib

        header = struct.pack('<32I', 0x000c444a, *([0] * 31))
        pull, shadow = {'main0_p', 'main0_z_p'}, {'main0_v', 'main0_z_v'}
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for loc in (0, 16):
                with self.subTest(location=loc):
                    ald = (0x000fe20000000000, 0x7321 | 255 << 24 | (0x80 + loc * 16) << 40)
                    ast = (0x000fe20000000000, 0x7322 | 255 << 24 | 0x70 << 40)
                    run = self.translate_code(root, 'metal', tuple(map(ampere.waiting, (ald, ast, ampere.EXIT))),
                                              header=header, stage='vs', attr={str(loc): 'uint'})
                    self.assertEqual(run.returncode, 0, run.stderr)
                    facts = json.loads((root / 'metal.res.json').read_text())['metal']
                    self.assertTrue(facts['vertex_pull'])
                    self.assertEqual(facts['vertex_shadows'], [{'location': 0, 'float': 16, 'sint': 17}] if loc == 0 else [])
                    src = (root / 'metal.metal').read_text()
                    self.assertIn('float4 position [[position, invariant]];', src)
                    self.assertIn(f'dm_fetch(dm_lay, {loc}u, vertex_id, instance_id, base_instance)', src)
                    for sdk in ('macosx', 'iphoneos'):
                        lib = compile_lib(src, root, sdk, sdk)
                        groups = [pull, shadow] if loc == 0 else [pull]
                        pieces = dmsh_side.cut(lib.read_bytes(), *groups)
                        for piece, entries in zip(pieces, [{'main0', 'main0_z', 'main0_gs'}, *groups]):
                            lib.write_bytes(piece)
                            self.assertEqual(set(pso_offline.functions(lib)), entries)

    @unittest.skipUnless(sys.platform == 'darwin' and shutil.which('xcrun'), 'needs Metal')
    def test_vertex_layer_excludes_point_size_from_raster_interface(self):
        import dmsh_chain

        header = struct.pack('<32I', 0x000c444a, *([0] * 31))
        mov = (0x000fc20000000fff, 0x0000000100007802)  # MOV R0, 1
        store = (0x000fe20000000000, 0x322 | 0x7000 | 255 << 24 | 0x64 << 40)  # AST [layer], R0
        point_size = (store[0], store[1] + (8 << 40))  # AST [point_size], R0
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for layer in (False, True):
                with self.subTest(layer=layer):
                    code = (mov, point_size, *((store,) if layer else ()), ampere.EXIT)
                    result = self.translate_code(root, 'metal', code, header=header, stage='vs')
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    metal = json.loads((root / 'metal.res.json').read_text())['metal']
                    attributes = {field['attribute'] for field in metal['outputs']}
                    self.assertEqual('render_target_array_index' in attributes, layer)
                    self.assertEqual('point_size' in attributes, not layer)
                    compiled = subprocess.run([*dmsh_chain.MAC_METAL, str(root / 'metal.metal'), '-o', str(root / 'out.air')],
                                              capture_output=True, text=True)
                    self.assertEqual(compiled.returncode, 0, compiled.stderr)

    @unittest.skipUnless(sys.platform == 'darwin' and shutil.which('xcrun'), 'needs Metal')
    def test_vertex_discard_preserves_storage_writes(self):
        import dmsh_chain

        header = struct.pack('<32I', 0x000c444a, *([0] * 31))
        bank = (ampere.ULDC_SB0[0], ampere.ULDC_SB0[1] | 25 << 54)
        store = (0x000fe20000000900, 0x0000000608ff7986)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for writes in (False, True):
                with self.subTest(writes=writes):
                    code = (bank, ampere.MOV_R8_UR4, ampere.MOV_R9_UR5, ampere.waiting(store)) if writes else ()
                    result = self.translate_code(root, 'metal', (*code, ampere.EXIT), header=header,
                                                 stage='vs', stage_bank=25)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    metal = json.loads((root / 'metal.res.json').read_text())['metal']
                    self.assertEqual(metal['entry_discard'], 'main0_discard' if writes else None)
                    source = root / 'metal.metal'
                    if writes:
                        self.assertIn('vertex void main0_discard(', source.read_text())
                        compiled = subprocess.run([*dmsh_chain.MAC_METAL, str(source), '-o', str(root / 'out.air')],
                                                  capture_output=True, text=True)
                        self.assertEqual(compiled.returncode, 0, compiled.stderr)

    @unittest.skipUnless(sys.platform == 'darwin' and shutil.which('xcrun'), 'needs Metal')
    def test_vertex_geometry_capture_writes_the_unremapped_record(self):
        header = struct.pack('<32I', 0x000c444a, *([0] * 31))
        mov_x = (0x000fc20000000fff, 0x3f00000000007802)
        mov_w = (0x000fc20000000fff, 0x3f80000000017802)
        ast_x = (0x000fe20000000000, 0x7322 | 255 << 24 | 0x70 << 40)
        ast_w = (ast_x[0], ast_x[1] + (1 << 32) + (12 << 40))
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            result = self.translate_code(root, 'metal', (mov_x, mov_w, ast_x, ast_w, ampere.EXIT),
                                         header=header, stage='vs')
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.check_vertex_capture(root, 'entry_geometry_capture', 'main0_gs')

    def test_vertex_viewport_mask_accepts_only_unconditional_uniform_stores(self):
        header = struct.pack('<32I', 0x000c444a, *([0] * 31))
        mov_x = (0x000fc20000000fff, 0x3f00000000007802)
        mov_w = (0x000fc20000000fff, 0x3f80000000017802)
        ast_x = (0x000fe20000000000, 0x7322 | 255 << 24 | 0x70 << 40)
        ast_w = (ast_x[0], ast_x[1] + (1 << 32) + (12 << 40))
        mask = (ast_x[0], ast_x[1] + (1 << 32) + ((0x3a0 - 0x70) << 40))
        zero = (0x000fc20000000fff, 0x00017802)
        uniform = (0x000fe20000000f00, 0x7a02 | 1 << 16 | 0x10 << 38 | 3 << 54)
        varying = (0x000fe20000000000, 0x00017321 | 255 << 24 | 255 << 32 | 0x2fc << 40)
        tf = [dict(stride=4, outputs=[[0, 1]]), [], [], []]
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for name, stores, valid in (
                ('literal', (zero, mask), True),
                ('uniform', (uniform, mask), True),
                ('varying', (varying, mask), False),
                ('predicated', (zero, (mask[0], mask[1] & ~(0xf << 12))), False),
                ('multiple', (zero, mask, mov_w, mask), False),
            ):
                with self.subTest(case=name):
                    result = self.translate_code(root, 'metal', (mov_x, mov_w, ast_x, ast_w, *stores, ampere.EXIT),
                                                 header=header, stage='vs', key=name, tf=tf)
                    if not valid:
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn('vertex viewport mask requires one unconditional draw-uniform', result.stderr)
                        self.assertFalse((root / f'{name}.metal').exists())
                        continue
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertTrue(json.loads((root / f'{name}.res.json').read_text())['metal']['viewport_mask'])
                    text = (root / f'{name}.metal').read_text()
                    raster, capture = text.split('vertex void main0_gs(', 1)
                    self.assertEqual(raster.count('(ctx.viewportMask & 1) == 0'), 2)
                    self.assertNotIn('(ctx.viewportMask & 1) == 0', capture)
                    if sys.platform == 'darwin' and shutil.which('xcrun'):
                        from test_dmsh_alpha import compile_lib

                        for sdk in ('macosx', 'iphoneos'):
                            compile_lib(text, root, f'{name}_{sdk}', sdk)

    def test_a_vertex_shader_that_stores_one_value_in_position_depth_and_w_is_marked_far_plane(self):
        # Such a draw puts every fragment at the viewport's far value, which Apple's rasterizer fills one step short
        # of, so the host pins it with a depth bias and depth clamping (docs/reference/rendering.md, "Depth on the
        # far plane"; raster.far, nvn_refl.m). MetalGenerator proves it on the structured AST.
        header = struct.pack('<32I', 0x000c444a, *([0] * 31))
        half, one = 0x3f000000, 0x3f800000

        def mov(value, reg):  # MOV Rreg, immediate
            return (0x000fc20000000fff, value << 32 | reg << 16 | 0x7802)

        def store(component, reg, predicated=False):  # AST position[component] <- Rreg
            word = 0x7322 | 255 << 24 | reg << 32 | (0x70 + 4 * component) << 40
            return (0x000fe20000000000, word & ~(0xf << 12) if predicated else word)

        def uniform(reg, row):  # LDCI Rreg, [RZ.64 + c3][row].w
            return (0x000fe20000000f00, 0x7a02 | reg << 16 | row * 16 << 38 | 3 << 54)

        xy = (store(0, 0), store(1, 0))
        cases = (
            ('one constant', True, (mov(half, 0), *xy, store(2, 0), store(3, 0))),
            ('two registers holding that constant', True,
             (mov(half, 0), mov(half, 1), *xy, mov(half, 0), mov(half, 1), store(2, 0), store(3, 1))),
            ('one uniform word', True, (uniform(0, 1), *xy, uniform(0, 1), store(2, 0), uniform(0, 1), store(3, 0))),
            ('zero', False, (mov(0, 0), *xy, store(2, 0), store(3, 0))),
            ('a different constant for each', False, (mov(half, 0), mov(one, 1), *xy, store(2, 0), store(3, 1))),
            ('a uniform word and a constant', False, (uniform(0, 1), mov(one, 1), *xy, store(2, 0), store(3, 1))),
            ('two uniform words', False, (uniform(0, 1), uniform(1, 2), *xy, store(2, 0), store(3, 1))),
            ('w under a predicate', False, (mov(half, 0), *xy, store(2, 0), store(3, 0, True))),
            ('no store of w', False, (mov(half, 0), *xy, store(2, 0))),
        )
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for name, marked, instructions in cases:
                with self.subTest(case=name):
                    result = self.translate_code(root, 'metal', (*instructions, ampere.EXIT), header=header, stage='vs', key=name)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    metal = json.loads((root / f'{name}.res.json').read_text())['metal']
                    self.assertIs(metal['far_plane'], marked)
                    self.assertIn('ctx.stageOut.position[3] =', (root / f'{name}.metal').read_text())

    @unittest.skipUnless(sys.platform == 'darwin' and shutil.which('xcrun'), 'needs Metal')
    def test_vertex_transform_feedback_writes_interleaved_streams(self):
        header = struct.pack('<32I', 0x000c444a, *([0] * 31))
        mov = (0x000fc20000000fff, 0x3f00000000007802)
        store = (0x000fe20000000000, 0x7322 | 255 << 24 | 0x80 << 40)
        tf = [dict(stride=20, outputs=[[0, 1], [1, 4]]), [], [], dict(stride=4, outputs=[[0, 1]])]
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            result = self.translate_code(root, 'metal', (mov, store, ampere.EXIT), header=header, stage='vs', tf=tf)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.check_vertex_capture(root, 'entry_tf', 'main0_tf', 'tf')

    def check_vertex_capture(self, root, field, entry, *args):
        from test_dmsh_alpha import compile_lib

        facts = json.loads((root / 'metal.res.json').read_text())['metal']
        self.assertEqual(facts[field], entry)
        lib = compile_lib((root / 'metal.metal').read_text(), root, 'capture')
        if field == 'entry_tf':
            compile_lib((root / 'metal.metal').read_text(), root, 'feedback_ios', 'iphoneos')
        tests = Path(__file__).resolve().parent
        runner = root / 't_vs_unit'
        subprocess.run(['clang', '-O1', '-fobjc-arc', str(tests / 't_vs_unit.m'),
                        '-framework', 'Metal', '-framework', 'Foundation', '-o', str(runner)], check=True)
        result = subprocess.run([str(runner), str(lib), *args], cwd=tests,
                                env=dict(os.environ, MTL_DEBUG_LAYER='1'), capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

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
            self.assertEqual(metal['entry_alpha'], 'main0_a')
            self.assertTrue(metal['entry_u_dual'])
            self.assertTrue(metal['blend_fixup'])
            self.assertEqual([x['attribute'] for x in metal['outputs']], ['color(0)', 'color(1)'])
            source = root / 'metal.metal'
            text = source.read_text()
            self.assertIn(f'dm_uint0 [[function_constant({dmsh_abi.UINT_FC})]]', text)
            self.assertIn(f'dm_sint1 [[function_constant({dmsh_abi.SINT_FC + 1})]]', text)
            self.assertIn(f'dm_dual_on [[function_constant({dmsh_abi.TYPED_DUAL_FC})]]', text)
            self.assertIn('color1_dual [[color(0), index(1), function_constant(dm_dual)]]', text)
            self.assertIn('dm_fp1 = !dm_ui1 && !dm_si1 && !dm_dual;', text)
            self.assertIn('as_type<uint4>(value.color0)', text)
            self.assertIn('as_type<int4>(value.color1)', text)
            self.assertIn(f'blend [[buffer({dmsh_abi.BLEND_BUFFER})]]', text)
            self.assertIn(f'dm_blend_off [[function_constant({dmsh_abi.BLEND_OFF_FC})]]', text)
            self.assertIn(f'dm_alpha_on [[function_constant({dmsh_abi.TYPED_ALPHA_FC})]]', text)
            self.assertIn('if (!dm_alpha_pass(ctx.stageOut.color0.w, alpha)) discard_fragment();', text)
            self.assertIn('if (dm_has_alpha && !dm_alpha_pass(ctx.stageOut.color0.w, alpha)) discard_fragment();', text)
            self.assertIn('ctx.stageOut.color1 = dm_blend_color(ctx.stageOut.color1, blend, 1u);', text)
            self.assertIn('if (dm_fp1) result.color1_fp = dm_blend_color(value.color1, blend, 1u);', text)
            self.assertIn('if (dm_si1) result.color1_si = as_type<int4>(value.color1);', text)
            compiled = subprocess.run([*dmsh_chain.MAC_METAL, str(source), '-o', str(root / 'out.air')],
                                      capture_output=True, text=True)
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            blend = text[text.index('struct DmBlendState'):text.index('constant bool dm_dual_on')]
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

            # Target 1 uses separate bit strides for blend zero and ROP rounding.
            state = (f'{{{1 << dmsh_abi.BLEND_ZERO_BITS}u, '
                     f'{dmsh_abi.ROUND_F16 << dmsh_abi.BLEND_ROUND_BITS}u}}')
            f16_probe = probe.replace('{1u, 0u}', state).replace('state, 0u)', 'state, 1u)')
            values = [0x7fc00000, 0xff800000, 0x3f801001, 0,
                      0x47800000, 0x337fffff, 0x33ffffff, 0x80000000,
                      0x7fc00000, 0xff800000, 0xc7800000, 0x3f800000]
            expected = [0, 0, 0x3f800000, 0,
                        0x477fe000, 0, 0x33800000, 0x80000000,
                        0x7fc00000, 0xff800000, 0xc77fe000, 0x3f800000]
            self.assertEqual(metal_kernel.run(f16_probe, 'probe', values, 3), expected)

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

    def red_e(self, offset):   # unpredicated RED.E.F32.FTZ.RN [R8.64 + offset], R6, as agl's analysis shaders write it
        hi, lo = ampere.FloatRed.RED_E
        return (hi, (lo & ~(0xffffff << 40) & ~(7 << 12) | 7 << 12) | (offset & 0xffffff) << 40)

    def test_a_float_add_to_storage_is_one_native_atomic(self):
        # dmsh_rewrite.float_add_msl on the Direct route (shader_rewrite_audit.md 6): the translator's compare-and-swap
        # retry loop for a float add (InstEmitMemory.cs EmitAtomicAddF32) becomes Metal's own float atomic, kept in a
        # noinline leaf because AGX3 aborts on an inlined one (GitHub issue #2825).
        ops = (ampere.ULDC_SB0, ampere.MOV_R8_UR4, ampere.MOV_R9_UR5, ampere.s2r_tid(6),
               ampere.waiting(self.red_e(0)), ampere.waiting(self.red_e(4)), ampere.waiting(self.red_e(8)))
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            result = self.translate_code(root, 'metal', (*ops, ampere.EXIT))
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            source = (root / 'metal.metal').read_text()
            for word in (0, 1, 2):
                self.assertIn(f'dm_atomic_add_f32((device atomic_float*)&ctx.resources->cp_s0[{word}], ', source)
            self.assertIn('static __attribute__((noinline)) uint dm_atomic_add_f32(device atomic_float* word, float value)', source)
            self.assertNotIn('atomic_compare_exchange', source)
            self.assertNotIn('DmLoopState', source)   # with the loop gone there is nothing to contain
            self.assertEqual(json.loads((root / 'metal.res.json').read_text())['metal']['loop_sites'], [])
            if sys.platform == 'darwin' and shutil.which('xcrun'):
                import dmsh_chain

                compiled = subprocess.run([*dmsh_chain.MAC_METAL, str(root / 'metal.metal'),
                                           '-o', str(root / 'out.air')], capture_output=True, text=True)
                self.assertEqual(compiled.returncode, 0, compiled.stderr)

    @unittest.skipUnless(sys.platform == 'darwin' and shutil.which('xcrun'), 'needs Metal')
    def test_a_float_add_to_storage_sums_on_gpu(self):
        # 1,024 threads each add the half (0x3fc00000 = 1.5f) that storage word 1 holds: 1536.0, exact in float32, on this
        # Mac's GPU. Direct's one atomic and the translator's retry loop through spirv-cross reach the same word, as
        # test_dmsh_float_add.py checks the rewrite on its own kernel.
        import dmsh_chain
        import metal_kernel
        import struct

        ops = (ampere.ULDC_SB0, ampere.MOV_R8_UR4, ampere.MOV_R9_UR5, ampere.HalfRed.LDG_R6, ampere.waiting(self.red_e(0)))
        expected = struct.unpack('<I', struct.pack('<f', 1024 * 1.5))[0]
        for backend in ('metal', 'spirv'):
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                result = self.translate_code(root, backend, (*ops, ampere.EXIT))
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                if backend == 'metal':
                    source = (root / 'metal.metal').read_text()
                    self.assertIn('dm_atomic_add_f32(', source)
                else:
                    cross = subprocess.run([dmsh_chain.SPIRV_CROSS, *dmsh_chain.CROSS_MSL, str(root / 'spirv.spv')],
                                           check=True, capture_output=True, text=True)
                    source = cross.stdout
                    self.assertIn('atomic_compare_exchange_weak_explicit', source)   # the loop dmsh_rewrite replaces
                self.assertEqual(metal_kernel.run(source, 'main0', [0, 0x3fc00000, 0, 0], 1024, argument_buffer=True)[0],
                                 expected)

    def atomg(self, operation, size):
        """ATOMG.E.<op> on [R20.64] with R19, the storage-bounds fixture's form, with the operation (1 min, 2 max)
        and the size field (73..76: 0 unsigned, 1 signed) of the word set."""
        from test_dmsh_storage_bounds import ATOMG_ADD

        hi, lo = ATOMG_ADD
        return (hi & ~(0xf << 9) & ~(0x1f << 23) | size << 9 | operation << 23, lo)

    def atomg_program(self, atomic):
        from test_dmsh_nvn2_buffers import ULDC64_C0_10
        from test_dmsh_storage_bounds import LDG_R8_R5_UR4, MOV_R20_UR4, MOV_R21_UR5, S2R_R5, waiting

        # R20.64 is the storage buffer's address and R19 the value; the tid keeps both live.
        return (ULDC64_C0_10, S2R_R5, waiting(LDG_R8_R5_UR4), MOV_R20_UR4, MOV_R21_UR5,
                (0x000fe20008000000, 0x0000000500137c02), waiting(atomic))   # MOV R19, R5

    def test_a_signed_min_or_max_on_a_storage_word_is_one_native_atomic(self):
        # A game's ATOMG/ATOMS.SMIN/SMAX (InstEmitMemory.cs's AtomicMinS32 / AtomicMaxS32) had no signed atomic for the
        # Metal target, so GlobalToStorage wrote it as a bounds-checked read, a min and a compare-and-swap retry loop -
        # Tears of the Kingdom's c7830fac6bbcb5b7 is that loop, which the build also had to contain (shader_rewrite_audit.md 6).
        # Metal's atomic_fetch_min / _max take atomic_int as well as atomic_uint, so each form is one atomic now.
        for name, atomic, reduction, word in (('min, signed', self.atomg(1, 1), 'min', 'int'),
                                              ('max, signed', self.atomg(2, 1), 'max', 'int'),
                                              ('min, unsigned', self.atomg(1, 0), 'min', 'uint')):
            with self.subTest(reduction=name), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                result = self.translate_code(root, 'metal', (*self.atomg_program(atomic), ampere.EXIT))
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                source = (root / 'metal.metal').read_text()
                self.assertIn(f'atomic_fetch_{reduction}_explicit((device atomic_{word}*)&words[index]', source)
                self.assertIn(f'dm_storage_{reduction}{"_s32" if word == "int" else ""}(ctx.resources->cp_s0,', source)
                self.assertNotIn('dm_storage_cas', source)
                self.assertNotIn('DmLoopState', source)   # with the loop gone there is nothing to contain
                self.assertNotIn('dm_storage_read', source)   # the read was the loop's first step
                if sys.platform == 'darwin' and shutil.which('xcrun'):
                    import dmsh_chain

                    compiled = subprocess.run([*dmsh_chain.MAC_METAL, str(root / 'metal.metal'),
                                               '-o', str(root / 'out.air')], capture_output=True, text=True)
                    self.assertEqual(compiled.returncode, 0, compiled.stderr)

    def test_every_storage_reduction_keeps_its_own_name(self):
        # The bounded helper is named after the reduction and calls Metal's intrinsic of that reduction:
        # dm_storage_or calls atomic_fetch_or, dm_storage_min_s32 calls atomic_fetch_min. The reduction
        # names are not all three letters long - "or" is two - so taking the intrinsic name as a fixed
        # three-letter prefix of the helper name threw ArgumentOutOfRangeException in the translator on
        # a game shader that reduces with ATOMG.E.OR (Tears of the Kingdom's 588e242a52f5f7aa).
        forms = (('add', self.atomg(0, 0), 'uint'), ('or', self.atomg(6, 0), 'uint'),
                 ('min', self.atomg(1, 0), 'uint'), ('max', self.atomg(2, 0), 'uint'),
                 ('min_s32', self.atomg(1, 1), 'int'), ('max_s32', self.atomg(2, 1), 'int'))
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            ops = (*self.atomg_program(self.atomg(0, 0))[:-1],
                   *(ampere.waiting(op) for _, op, _ in forms), ampere.EXIT)
            result = self.translate_code(root, 'metal', ops)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            source = (root / 'metal.metal').read_text()
            for reduction, _, word in forms:
                self.assertIn(f'inline uint dm_storage_{reduction}(device uint* words', source)
                self.assertIn(f'atomic_fetch_{reduction.removesuffix("_s32")}_explicit((device atomic_{word}*)&words[index]', source)
            self.assertNotIn('atomic_fetch_ex', source)   # a name cut short leaves the intrinsic without its reduction
        with tempfile.TemporaryDirectory() as work:
            # The same intrinsic name is emitted without a helper when the word needs no bounds guard:
            # ATOMS.OR on a threadgroup word (InstEmitMemory.cs's AtomicOr on SharedMemory).
            root = Path(work)
            atoms_or = (0x004e680000000000 & ~(0x1f << 23) | 6 << 23, 0x0007fc0cff0c738c)   # ATOMS.OR.U32 R12, [RZ + 0x7fc], R12
            result = self.translate_code(root, 'metal', (atoms_or, ampere.EXIT), shared=0x800)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('atomic_fetch_or_explicit((threadgroup atomic_uint*)', (root / 'metal.metal').read_text())
            if sys.platform == 'darwin' and shutil.which('xcrun'):
                import dmsh_chain

                compiled = subprocess.run([*dmsh_chain.MAC_METAL, str(root / 'metal.metal'),
                                           '-o', str(root / 'out.air')], capture_output=True, text=True)
                self.assertEqual(compiled.returncode, 0, compiled.stderr)

    @unittest.skipUnless(sys.platform == 'darwin' and shutil.which('clang'), 'needs Metal')
    def test_a_signed_min_atomic_answers_the_smallest_signed_value(self):
        # Run both emitted helpers over one SIMD group of 32 lanes writing the same word: with negative operands the
        # signed and unsigned reductions differ, so this is what makes the signed form an atomic_int and not an
        # atomic_uint read as an int. Expected after the race: the signed minimum, -20, and the unsigned one, 0.
        import ctypes
        import metal_kernel

        helpers = {}
        for name, atomic in (('s32', self.atomg(1, 1)), ('u32', self.atomg(1, 0))):
            with tempfile.TemporaryDirectory() as work:
                root = Path(work)
                self.assertEqual(self.translate_code(root, 'metal', (*self.atomg_program(atomic), ampere.EXIT)).returncode, 0)
                emitted = (root / 'metal.metal').read_text()
                helpers[name] = re.search(r'inline uint dm_storage_min(?:_s32)?\([^;]*;[^}]*\}\n', emitted).group(0)
        probe = ('#include <metal_stdlib>\nusing namespace metal;\n' + helpers['s32'] + helpers['u32'] +
                 '\nkernel void probe(device uint* w, uint lane [[thread_index_in_simdgroup]])\n'
                 '{ int v = as_type<int>(lane) - 20; dm_storage_min_s32(w, 0, 0u, 32u, v); dm_storage_min(w, 1, 0u, 32u, uint(v)); }\n')
        out = metal_kernel.run(probe, 'probe', [0] * 32, 32)
        self.assertEqual(ctypes.c_int(out[0]).value, -20)
        self.assertEqual(out[1], 0)

    def test_a_half_pair_add_keeps_its_swap_loop(self):
        # RED.ADD.F16x2 (EmitAtomicAddF16x2) adds each half of the word, and Metal has no atomic of a half: MSL's atomic
        # types are atomic_int / _uint / _ulong / _float / _bool, and no fetch_add is offered for a threadgroup float
        # either (metal_atomic, toolchain 32023.922, MSL 3.1 and 4.0). So the pair add keeps its loop on both routes,
        # and the loop is Metal's own compare-and-swap. Donkey Kong Bananza's muck normal pass is that shape.
        ops = (ampere.ULDC_SB0, ampere.MOV_R8_UR4, ampere.MOV_R9_UR5, ampere.HalfRed.LDG_R6,
               ampere.waiting(ampere.HalfRed.RED_E_PT))
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            result = self.translate_code(root, 'metal', (*ops, ampere.EXIT))
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            source = (root / 'metal.metal').read_text()
            self.assertIn('atomic_compare_exchange_weak_explicit', source)
            self.assertIn('dm_storage_cas(', source)   # the retry sits on Metal's intrinsic, not on an emulation
            self.assertNotIn('dm_atomic_add_f32', source)

    @unittest.skipUnless(sys.platform == 'darwin' and shutil.which('xcrun'), 'needs Metal')
    def test_a_half_pair_add_sums_on_gpu_like_legacy(self):
        # The same pair add both ways on this Mac's GPU, on the word every thread contends for: 1,024 threads each add
        # the half pair (1.0, 0.5) held in storage word 1 into word 0, which starts at zero and ends exactly at
        # (1024.0, 512.0); one thread adds (3.0, 1.5) to (2048.0, 2048.0), where 2051 is a tie and rounds to the even
        # 2052. test_dmsh_ampere_alu.py HalfRed checks those two values on the translator's spirv route.
        import dmsh_chain
        import metal_kernel

        ops = (ampere.ULDC_SB0, ampere.MOV_R8_UR4, ampere.MOV_R9_UR5, ampere.HalfRed.LDG_R6,
               ampere.waiting(ampere.HalfRed.RED_E_PT))
        for backend in ('metal', 'spirv'):
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                result = self.translate_code(root, backend, (*ops, ampere.EXIT))
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                if backend == 'metal':
                    source = (root / 'metal.metal').read_text()
                else:
                    cross = subprocess.run([dmsh_chain.SPIRV_CROSS, *dmsh_chain.CROSS_MSL, str(root / 'spirv.spv')],
                                           check=True, capture_output=True, text=True)
                    source = cross.stdout
                for word, value, threads, expected in ((0, 0x38003c00, 1024, 0x60006400),
                                                       (0x68006800, 0x3e004200, 1, 0x68016802)):
                    with self.subTest(word=word, value=value, threads=threads):
                        self.assertEqual(metal_kernel.run(source, 'main0', [word, value], threads,
                                                          argument_buffer=True)[0], expected)


@unittest.skipUnless(os.environ.get('DMSH_TEST_XLATE'), 'needs offline translator')
class MaxwellSelectOfARead(unittest.TestCase):
    """A choice of a read, as a Maxwell (Switch 1) program writes one.

    SEL takes a constant-bank operand of its own (InstTable.cs SelC: SEL Rd, Ra, c[slot][off], P), and a pixel
    shader chooses between two texture reads with a predicate, so the read lies inside the ConditionalSelect in the
    game's own code. The Direct backend must emit the choice with the read inside it, which is what it did until
    the refusal of entry 4 of docs/shader_rewrite_audit.md was added, and must not refuse it: of a 1,437-shader
    sample of Tears of the Kingdom, 772 are that shape (dmsh_dryrun.py, 2026-11-30)."""

    def selc(self, rd, a, slot, off, pred=0):
        # SEL Rd, Ra, c[slot][off], P<pred> (the fields of Decoders/InstDecoders.cs InstSelC)
        return 0x4ca << 52 | rd | a << 8 | maxwell.PT << 16 | slot << 34 | off << 20 | pred << 39

    def metal(self, body, **job):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            (root / 'k.bin').write_bytes(maxwell.code(*body))
            entry = dict(key='k', backend='metal', stage='cs', code=str(root / 'k.bin'), tex={}, img={}, attr={},
                         fout={}, local=[32, 1, 1], debug=True, reduced=True, shared=0x1000)
            entry.update(job)
            (root / 'jobs.json').write_text(json.dumps([entry]))
            result = subprocess.run([os.environ['DMSH_TEST_XLATE'], str(root / 'jobs.json'), work],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            return (root / 'k.metal').read_text()

    def test_a_choice_of_a_uniform_read_keeps_the_read_inside_the_choice(self):
        # R3 = (R1 != R2 as floats) ? R1 : c[0x3][0x14], then STS [RZ + 8], R3
        msl = self.metal((maxwell.s2r_tid(1), maxwell.s2r_tid(2), maxwell.fsetp(1, 2),
                          self.selc(3, 1, 3, 5), maxwell.sts(3, 8), maxwell.EXIT))
        [choice] = [ln for ln in msl.splitlines() if 'cp_c3' in ln and '?' in ln]
        self.assertIn('shared0[2] = ', msl)   # STS [RZ + 8] is shared0[2]: the store takes the choice, not a value read before it
        self.assertIn(') ? as_type<int>(v0) : as_type<int>(ctx.resources->cp_c3[1].y)', choice, msl)
        if sys.platform == 'darwin' and shutil.which('xcrun'):
            import dmsh_chain

            with tempfile.TemporaryDirectory() as work:
                source = Path(work, 'k.metal')
                source.write_text(msl)
                compiled = subprocess.run([*dmsh_chain.MAC_METAL, str(source), '-o', str(Path(work, 'k.air'))],
                                          capture_output=True, text=True)
                self.assertEqual(compiled.returncode, 0, compiled.stderr)
