#!/usr/bin/env python3
"""Maxwell packed-half arithmetic (HADD2 / HMUL2 / HFMA2) through both backends of the chain.

The packed result rounds to binary16. In particular, FP32 FMA followed by half packing can double-round a value near a
half midpoint. Direct Metal uses native half arithmetic when every live source and the result are half-typed; the legacy
SPIR-V route keeps its FP32 lanes. Constant-bank sources and explicit FP32 source/result forms retain FP32 arithmetic.

Encodings follow the Maxwell decoders (sm50). Expected finite results use exact rational IEEE round-to-nearest-even
arithmetic, including subnormals and overflow. The GPU tests feed runtime operands through shared memory; selected inputs
come from the existing Orin FMA recording, but these tests do not claim a new Maxwell hardware recording.
Set DMSH_TEST_XLATE to the translator, and DMSH_TEST_GPU=1 on a Mac for GPU checks."""
from fractions import Fraction
import json
import random
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from test_dmsh_maxwell_ftz import EXIT, code, s2r_tid   # noqa: E402
from test_dmsh_ampere_orin import RUNNER, chain_rewrites, run_op   # noqa: E402

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
import dmsh_chain   # noqa: E402

PT = 7
SHL_R8_R9_4 = 0x3848000000070008 | 9 << 8 | 4 << 20          # SHL R8, R9, 4: the thread's 16 shared bytes


def lds(rd, off, base=8): return 0xef4c000000070000 | rd | base << 8 | off << 20      # LDS Rd, [Rbase + off]
def sts(off, rd, base=8): return 0xef5c000000070000 | rd | base << 8 | off << 20      # STS [Rbase + off], Rd


def hadd2r(rd=4, a=1, b=2, ofmt=0, aswz=0, bswz=0):
    return 0xba2 << 51 | rd | a << 8 | PT << 16 | b << 20 | bswz << 28 | aswz << 47 | ofmt << 49


def hmul2r(rd=4, a=1, b=2, ofmt=0, aswz=0, bswz=0):
    return 0xba1 << 51 | rd | a << 8 | PT << 16 | b << 20 | bswz << 28 | aswz << 47 | ofmt << 49


def hfma2r(rd=4, a=1, b=2, c=3, ofmt=0, aswz=0, bswz=0, cswz=0):
    return 0xba0 << 51 | rd | a << 8 | PT << 16 | b << 20 | bswz << 28 | c << 39 | cswz << 35 | aswz << 47 | ofmt << 49


def hadd2i(rd=4, a=1, imm=0, ofmt=0, aswz=0):
    # The 10-bit halves of the immediate: BimmH0 bits 20..29, BimmH1 bit 56 and bits 30..38. Each holds the half without its low 6 bits.
    lo, hi = imm & 0xffff, imm >> 16
    return 0x3d << 57 | rd | a << 8 | PT << 16 | (lo >> 6) << 20 | (hi >> 6 & 0x1ff) << 30 | (hi >> 6 & 0x200) << 47 | aswz << 47 | ofmt << 49


def hmul2i(rd=4, a=1, imm=0, ofmt=0, aswz=0):
    lo, hi = imm & 0xffff, imm >> 16
    return 0x3c << 57 | rd | a << 8 | PT << 16 | (lo >> 6) << 20 | (hi >> 6 & 0x1ff) << 30 | (hi >> 6 & 0x200) << 47 | aswz << 47 | ofmt << 49


def hfma2i(rd=4, a=1, imm=0, c=3, ofmt=0, aswz=0, cswz=0):
    lo, hi = imm & 0xffff, imm >> 16
    return 0xe << 59 | rd | a << 8 | PT << 16 | (lo >> 6) << 20 | (hi >> 6 & 0x1ff) << 30 | c << 39 | cswz << 53 | aswz << 47 | ofmt << 49 | (hi >> 6 & 0x200) << 47


def hadd232i(rd=4, a=1, imm=0, aswz=0):
    return 22 << 57 | rd | a << 8 | PT << 16 | (imm & 0xffffffff) << 20 | aswz << 53


def hmul232i(rd=4, a=1, imm=0, aswz=0):
    return 21 << 57 | rd | a << 8 | PT << 16 | (imm & 0xffffffff) << 20 | aswz << 53


def hfma232i(rd=4, a=1, imm=0, aswz=0):
    return 0x14 << 57 | rd | a << 8 | PT << 16 | (imm & 0xffffffff) << 20 | aswz << 47


def hadd2c(rd=4, a=1, slot=3, off=5, ofmt=0, aswz=0):
    return 0x3d << 57 | 1 << 55 | rd | a << 8 | PT << 16 | off << 20 | slot << 34 | aswz << 47 | ofmt << 49


def hfma2rc(rd=4, a=1, slot=3, off=5, c=2, ofmt=0, aswz=0, cswz=0):
    return 0xc << 59 | 1 << 55 | rd | a << 8 | PT << 16 | off << 20 | slot << 34 | c << 39 | cswz << 53 | aswz << 47 | ofmt << 49


def hmul2c(rd=4, a=1, slot=3, off=5, ofmt=0, aswz=0):
    return 0x3c << 57 | 1 << 55 | rd | a << 8 | PT << 16 | off << 20 | slot << 34 | aswz << 47 | ofmt << 49


def hfma2c(rd=4, a=1, slot=3, off=5, c=2, ofmt=0, aswz=0, cswz=0):
    return 0xe << 59 | 1 << 55 | rd | a << 8 | PT << 16 | off << 20 | slot << 34 | c << 39 | cswz << 53 | aswz << 47 | ofmt << 49


def program(*ops):
    """three inputs and the result of each thread: LDS R1..R4, the ops (R4 is the result), STS it back"""
    return code(s2r_tid(9), SHL_R8_R9_4, *(lds(r, 4 * (r - 1)) for r in (1, 2, 3, 4)), *ops, sts(12, 4), EXIT)


def half_value(bits):
    """A finite binary16 pattern as an exact Fraction."""
    sign, biased, field = bits >> 15, (bits >> 10) & 0x1f, bits & 0x3ff
    if biased == 31:
        raise ValueError('the oracle takes finite inputs only')
    value = Fraction(field, 1 << 24) if biased == 0 else Fraction(1024 + field) * Fraction(2) ** (biased - 25)
    return -value if sign else value


def round_bits(exact, mant=10, exponent=5):
    """Exact round-to-nearest-even onto a binary16 or binary32 grid."""
    sign, value = int(exact < 0), abs(exact)
    bias = (1 << (exponent - 1)) - 1
    sign <<= mant + exponent
    if not value:
        return sign
    e = value.numerator.bit_length() - value.denominator.bit_length()
    if Fraction(2) ** e > value:
        e -= 1
    step = Fraction(2) ** (max(e, 1 - bias) - mant)
    n, remainder = divmod(value / step, 1)
    n = int(n) + int(remainder > Fraction(1, 2) or (remainder == Fraction(1, 2) and int(n) % 2))
    if n == 2 << mant:
        e, n = e + 1, 1 << mant
    if e > bias:
        return sign | ((1 << exponent) - 1) << mant
    if e < 1 - bias:
        return sign | n
    return sign | (e + bias) << mant | (n - (1 << mant))


def arithmetic(kind, a, b, c, *, legacy=False, saturate=False):
    """Two independent exact lanes; legacy models the intermediate FP32 rounding."""
    out = []
    for shift in (0, 16):
        av, bv, cv = (half_value((v >> shift) & 0xffff) for v in (a, b, c))
        exact = av + bv if kind == 'add' else av * bv + (cv if kind == 'fma' else 0)
        if legacy:
            bits = round_bits(exact, 23, 8)
            exact = Fraction(struct.unpack('<f', struct.pack('<I', bits))[0])
        if saturate:
            exact = min(Fraction(1), max(Fraction(0), exact))
        result = round_bits(exact)
        if exact == 0 and not saturate:
            sa, sb, sc = (v >> (shift + 15) & 1 for v in (a, b, c))
            negative_zero = (sa and sb) if kind == 'add' else (sa ^ sb)
            if kind == 'fma':
                negative_zero = av * bv == 0 and cv == 0 and negative_zero and sc
            result |= int(negative_zero) << 15
        out.append(result)
    return out[0] | out[1] << 16


class HalfOracle(unittest.TestCase):
    def test_every_finite_half_round_trips(self):
        for bits in range(0x7c00):
            value = half_value(bits)
            self.assertEqual(round_bits(value), bits)
            if bits:
                self.assertEqual(round_bits(-value), bits | 0x8000)

    def test_ties_subnormals_and_overflow(self):
        for value, expected in ((Fraction(1, 1 << 25), 0), (Fraction(3, 1 << 25), 2),
                                (Fraction(2047, 1 << 25), 0x400), (Fraction(2049, 2048), 0x3c00),
                                (Fraction(2051, 2048), 0x3c02), (Fraction(65519), 0x7bff), (Fraction(65520), 0x7c00)):
            with self.subTest(value=value):
                self.assertEqual(round_bits(value), expected)
                self.assertEqual(round_bits(-value), expected | 0x8000)


@unittest.skipUnless(os.environ.get('DMSH_TEST_XLATE'), 'set DMSH_TEST_XLATE to the translator')
class MaxwellHalfForms(unittest.TestCase):
    """what each encoded form lowers to: half arithmetic only where the whole operation is half-typed"""

    def msl(self, ops, backend):
        with tempfile.TemporaryDirectory(prefix='maxwell_half_') as tmp:
            work = Path(tmp)
            (work / 'k.bin').write_bytes(program(*ops))
            (work / 'jobs.json').write_text(json.dumps([dict(key='k', stage='cs', arch='sm50', backend=backend, code=str(work / 'k.bin'),
                                                             tex={}, img={}, attr={}, fout={}, local=[32, 1, 1], debug=True, reduced=True, shared=512)]))
            r = subprocess.run([os.environ['DMSH_TEST_XLATE'], str(work / 'jobs.json'), tmp], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            if backend == 'metal':
                return (work / 'k.metal').read_text()
            self.assertTrue((work / 'k.spv').exists(), r.stdout + r.stderr)
            import dmsh_geometry
            dmsh_geometry.flatten_sets(work / 'k.spv')
            r = subprocess.run([dmsh_chain.SPIRV_CROSS, *dmsh_chain.CROSS_MSL, str(work / 'k.spv')], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            return r.stdout

    NATIVE = (('HADD2R', lambda: (hadd2r(),)), ('HMUL2R', lambda: (hmul2r(),)), ('HFMA2R', lambda: (hfma2r(),)),
              ('HADD2I', lambda: (hadd2i(imm=0x3c003c00),)), ('HMUL2I', lambda: (hmul2i(imm=0x3c003c00),)),
              ('HFMA2I', lambda: (hfma2i(imm=0x3c003c00),)), ('HADD232I', lambda: (hadd232i(imm=0x3c003c00),)),
              ('HMUL232I', lambda: (hmul232i(imm=0x3c003c00),)), ('HFMA232I', lambda: (hfma232i(imm=0x3c003c00),)),
              ('HADD2R H0H0/H1H1', lambda: (hadd2r(bswz=3, aswz=2),)),
              ('HFMA2R merge low', lambda: (hfma2r(ofmt=2),)),
              ('HFMA2R merge high', lambda: (hfma2r(ofmt=3),)))
    FP32 = (('HMUL2C (a 32-bit constant)', lambda: (hmul2c(),)),
            ('HADD2C (a 32-bit constant)', lambda: (hadd2c(),)),
            ('HFMA2C (a 32-bit constant)', lambda: (hfma2c(),)),
            ('HFMA2Rc (a 32-bit constant)', lambda: (hfma2rc(),)),
            ('HADD2R with a 32-bit source', lambda: (hadd2r(aswz=1),)),
            ('HMUL2R with a 32-bit source', lambda: (hmul2r(bswz=1),)),
            ('HFMA2R with a 32-bit A source', lambda: (hfma2r(aswz=1),)),
            ('HFMA2R with a 32-bit B source', lambda: (hfma2r(bswz=1),)),
            ('HFMA2R with a 32-bit C source', lambda: (hfma2r(cswz=1),)),
            ('HADD2R with a 32-bit result', lambda: (hadd2r(ofmt=1),)),
            ('HMUL2R with a 32-bit result', lambda: (hmul2r(ofmt=1),)),
            ('HFMA2R with a 32-bit result', lambda: (hfma2r(ofmt=1),)))

    def test_a_half_typed_form_lowers_to_half_arithmetic(self):
        for name, ops in self.NATIVE:
            with self.subTest(form=name):
                src = self.msl(ops(), 'metal')
                self.assertIn('as_type<half2>', src, src)          # the pair still arrives unpacked
                self.search_native(src)

    def search_native(self, src):
        self.assertTrue(re.search(r'float\((half\(|fma\(half\()', src), src)

    def test_a_32_bit_operand_or_result_keeps_the_fp32_lanes(self):
        for name, ops in self.FP32:
            for backend in ('metal', 'spirv'):
                with self.subTest(form=name, backend=backend):
                    src = self.msl(ops(), backend)
                    self.assertIn('as_type<half2>', src, src)
                    self.search_plain(src)

    def search_plain(self, src):
        self.assertFalse(re.search(r'float\((half\(|fma\(half\()', src), src)

    @unittest.skipUnless(shutil.which('xcrun'), 'needs the iOS Metal compiler')
    def test_native_forms_compile_for_iphone(self):
        sys.path.insert(0, str(TOOLS.parents[1] / 'ios/tools'))
        import ios_metal
        with tempfile.TemporaryDirectory(prefix='maxwell_half_ios_') as tmp:
            work = Path(tmp)
            for name, ops in self.NATIVE + self.FP32:
                with self.subTest(form=name):
                    (work / 'k.metal').write_text(self.msl(ops(), 'metal'))
                    result = subprocess.run([*ios_metal.METAL, str(work / 'k.metal'), '-o', str(work / 'k.air')],
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)


@unittest.skipUnless(os.environ.get('DMSH_TEST_XLATE') and os.environ.get('DMSH_TEST_GPU') == '1'
                     and sys.platform == 'darwin' and shutil.which('xcrun'), 'set DMSH_TEST_XLATE and DMSH_TEST_GPU=1 on Mac')
class MaxwellHalfGpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='maxwell_half_gpu_')
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.work = Path(cls.tmp.name)
        (cls.work / 'run.m').write_text(RUNNER)
        cls.runner = cls.work / 'run'
        subprocess.run(['clang', '-fobjc-arc', '-O1', str(cls.work / 'run.m'), '-framework', 'Metal',
                        '-framework', 'Foundation', '-o', str(cls.runner)], check=True, capture_output=True)
        cls.steps, cls.xc = chain_rewrites()
        rng = random.Random(1602)
        # Finite normals of both signs, small enough to avoid overflow; explicit zero and infinity cases are below.
        def pair():
            return sum((rng.randrange(0x0400, 0x5400) | rng.randrange(2) << 15) << shift for shift in (0, 16))
        cls.rows = [[pair(), pair(), pair()] for _ in range(1024)]

    def check_gpu(self, name, ops, rows, want, *, direct=True, cbuf=None, nan_equal=False):
        op = dict(name=name, arch='sm50', program=program(*ops), ins=['u', 'u', 'u'], outs=['u'], rows_in=rows)
        if cbuf is not None:
            op['cbuf'] = cbuf
        stage, got = run_op(op, self.work, self.runner, self.steps, self.xc, dict(os.environ), direct=direct)
        self.assertEqual(stage, 'ok', got)
        if isinstance(got, str):
            self.fail(got)
        self.assertEqual(len(got), len(want))
        if nan_equal:
            def canonical(word):
                return sum((0x7e00 if (word >> shift & 0x7fff) > 0x7c00 else word >> shift & 0xffff) << shift for shift in (0, 16))
            got = [[canonical(row[0])] for row in got]
            want = [canonical(word) for word in want]
        mismatch = next(((i, rows[i], hex(actual[0]), hex(expected)) for i, (actual, expected)
                         in enumerate(zip(got, want)) if actual != [expected]), None)
        self.assertIsNone(mismatch, mismatch)

    def test_register_arithmetic_and_saturation(self):
        for kind, encode in (('add', hadd2r), ('mul', hmul2r), ('fma', hfma2r)):
            for sat in (False, True):
                for direct in (False, True):
                    with self.subTest(kind=kind, sat=sat, direct=direct):
                        want = [arithmetic(kind, *row, legacy=not direct, saturate=sat) for row in self.rows]
                        self.check_gpu(f'{kind}_{sat}_{direct}', [encode() | int(sat) << 32], self.rows, want, direct=direct)

    def test_special_values_and_half_rounding_boundaries(self):
        # Single-lane contracts duplicated in both halves. NaN payloads are platform-specific; NaN versus infinity is still checked.
        cases = {
            'add': (hadd2r, [(0, 0x8000, 0, 0), (0x8000, 0x8000, 0, 0x8000),
                            (0x7c00, 0xfc00, 0, 0x7e00), (0x7bff, 0x7bff, 0, 0x7c00)]),
            'mul': (hmul2r, [(0, 0xbc00, 0, 0x8000), (0x8000, 0xbc00, 0, 0),
                            (0x7c00, 0, 0, 0x7e00), (1, 0x3800, 0, 0), (3, 0x3800, 0, 2)]),
            'fma': (hfma2r, [(0x8000, 0x3c00, 0x8000, 0x8000), (0x7c00, 0, 0x3c00, 0x7e00),
                            (0x7bff, 0x4000, 0xfbff, 0x7bff), (1, 0x3800, 1, 2)]),
        }
        for kind, (encode, values) in cases.items():
            rows = [[x | x << 16 for x in row[:3]] for row in values]
            want = [row[3] | row[3] << 16 for row in values]
            with self.subTest(kind=kind):
                self.check_gpu('special_' + kind, [encode()], rows, want, nan_equal=True)
            self.check_gpu('sat_nan_' + kind, [encode() | 1 << 32], [[0x7e007e00, 0, 0]], [0])

    def test_single_rounding_differs_from_fp32_intermediate(self):
        # The existing Orin recording supplies inputs with half-ULP boundaries. The expected Maxwell values here are exact IEEE arithmetic,
        # not a claim that this is a Maxwell hardware recording.
        blob = (HERE / 'ampere_orin/hfma_orin_fixture.u32').read_bytes()
        count, = struct.unpack_from('<I', blob)
        columns = struct.unpack(f'<{4 * count}I', blob[4:])
        rows = list(zip(*(columns[i:i + count] for i in range(0, 3 * count, count))))
        rows = [r for r in rows if all((v >> shift & 0x7c00) != 0x7c00 for v in r for shift in (0, 16))]
        want = [arithmetic('fma', *r) for r in rows]
        legacy = [arithmetic('fma', *r, legacy=True) for r in rows]
        self.assertGreater(sum(a != b for a, b in zip(want, legacy)), 0, 'fixture no longer exercises double rounding')
        self.check_gpu('single_round', [hfma2r()], rows, want)
        self.check_gpu('double_round', [hfma2r()], rows, legacy, direct=False)
        # A following unpack and full-width multiply may not erase the first instruction's half-rounding boundary.
        consumed = [struct.unpack('<I', struct.pack('<f', struct.unpack('<e', struct.pack('<H', word & 0xffff))[0]))[0] for word in want]
        self.check_gpu('unpacked_round', [hfma2r(rd=1), hadd232i(rd=2, a=255, imm=0x3c003c00), hmul2r(a=1, b=2, ofmt=1)],
                       rows, consumed)


    def test_immediates_swizzles_and_destination_merges(self):
        fixed = 0x3800bc00
        for kind, forms in (('add', (hadd2i, hadd232i)), ('mul', (hmul2i, hmul232i)), ('fma', (hfma2i,))):
            for encode in forms:
                rows = self.rows[:128]
                want = [arithmetic(kind, a, fixed, c) for a, _, c in rows]
                with self.subTest(form=encode.__name__):
                    self.check_gpu(encode.__name__, [encode(imm=fixed)], rows, want)
        fixed32 = 0x20002000
        rows = self.rows[:128]
        want = [arithmetic('fma', a, fixed32, c) for a, _, c in rows]
        self.check_gpu('hfma232i', [hadd2r(a=3, b=255), hfma232i(imm=fixed32)], rows, want)
        for ofmt in (2, 3):
            # Initialize destination from C; HFMA2 merges the untouched lane from that register.
            rows = self.rows[:128]
            mask = 0xffff if ofmt == 2 else 0xffff0000
            want = [(arithmetic('fma', a, b, c) & mask) | (c & ~mask) for a, b, c in rows]
            with self.subTest(ofmt=ofmt):
                self.check_gpu(f'merge_{ofmt}', [hfma2r(rd=3, ofmt=ofmt), hadd2r(a=3, b=255)], rows, want)
        rows = self.rows[:128]
        def repeat(word, high):
            lane = word >> (16 if high else 0) & 0xffff
            return lane | lane << 16
        want = [arithmetic('fma', repeat(a, False), repeat(b, True), c) for a, b, c in rows]
        self.check_gpu('swizzles', [hfma2r(aswz=2, bswz=3)], rows, want)

    def test_fp32_sources_and_results_do_not_round_inputs_to_half(self):
        fixed = 1.0003
        fixed_bits, = struct.unpack('<I', struct.pack('<f', fixed))
        fixed_exact = Fraction(struct.unpack('<f', struct.pack('<I', fixed_bits))[0])
        rows = self.rows[:128]
        for name, encode, kind in (('add_c', hadd2c, 'add'), ('mul_c', hmul2c, 'mul'), ('fma_c', lambda: hfma2c(c=3), 'fma')):
            want = []
            for a, _, c in rows:
                lanes = []
                for shift in (0, 16):
                    av, cv = half_value(a >> shift & 0xffff), half_value(c >> shift & 0xffff)
                    exact = av + fixed_exact if kind == 'add' else av * fixed_exact + (cv if kind == 'fma' else 0)
                    rounded = struct.unpack('<f', struct.pack('<I', round_bits(exact, 23, 8)))[0]
                    lanes.append(round_bits(Fraction(rounded)))
                want.append(lanes[0] | lanes[1] << 16)
            with self.subTest(form=name):
                self.check_gpu(name, [encode()], rows, want, cbuf=(3, 20, fixed_bits))
        want = [round_bits(half_value(a & 0xffff) * half_value(b & 0xffff) + half_value(c & 0xffff), 23, 8) for a, b, c in rows]
        self.check_gpu('f32_output', [hfma2r(ofmt=1)], rows, want)


if __name__ == '__main__':
    unittest.main()
