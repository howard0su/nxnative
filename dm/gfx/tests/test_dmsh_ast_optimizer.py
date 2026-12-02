#!/usr/bin/env python3
"""Ordinary IR calls and memory snapshots through the SPIR-V and Metal backends.

Needs .NET SDK 10+, spirv-val and SPIRV-Cross. DMSH_TEST_GPU=1 also checks every
data/guard word on Metal. Build artifacts live in a temporary directory. Optional
DMSH_TEST_DOTNET and DMSH_TEST_RYU_SRC select an SDK or candidate Shader source tree.
"""
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
FIXTURE = HERE / 'ast_optimizer'


class AstOptimizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dotnet = shutil.which(os.environ.get('DMSH_TEST_DOTNET', 'dotnet'))
        cls.validator = shutil.which('spirv-val')
        cls.cross = shutil.which('spirv-cross')
        bundled = HERE.parent / 'tools/spirv_cross_bin/spirv-cross'
        if not cls.cross and platform.system() == 'Darwin' and bundled.is_file():
            cls.cross = str(bundled)
        if not all((cls.dotnet, cls.validator, cls.cross)):
            raise unittest.SkipTest('needs .NET SDK 10+, spirv-val and SPIRV-Cross')
        version = subprocess.run([cls.dotnet, '--version'], capture_output=True, text=True)
        major = version.stdout.strip().split('.')[0]
        if version.returncode or not major.isdigit() or int(major) < 10:
            raise unittest.SkipTest('needs .NET SDK 10 or newer')
        cls.tmp = tempfile.TemporaryDirectory(prefix='dm-ast-optimizer-')
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.work = Path(cls.tmp.name)
        command = [cls.dotnet, 'build', str(FIXTURE / 'AstOptimizer.csproj'), '-c', 'Release',
                   '--artifacts-path', str(cls.work / 'artifacts'), '-o', str(cls.work / 'bin')]
        if os.environ.get('DMSH_TEST_RYU_SRC'):
            command.append('-p:RyuSrc=' + str(Path(os.environ['DMSH_TEST_RYU_SRC']).resolve()))
        cls.run_checked(command)
        cls.run_checked([cls.dotnet, str(cls.work / 'bin/AstOptimizer.dll'), str(cls.work)])

    @classmethod
    def run_checked(cls, command, **kwargs):
        result = subprocess.run(command, capture_output=True, text=True, **kwargs)
        if result.returncode:
            raise AssertionError(f'{command!r}\n{result.stdout}\n{result.stderr}')
        return result.stdout

    def cross_modes(self):
        for mode in ('optimized', 'debug'):
            source = self.work / f'{mode}.spv'
            self.run_checked([self.validator, str(source)])
            self.run_checked([self.cross, str(source), '--msl', '--msl-version', '24000',
                              '--msl-decoration-binding', '--output', str(source.with_suffix('.metal'))])

    def test_call_lvalues_and_effects_produce_valid_spirv(self):
        self.cross_modes()

    @unittest.skipUnless(platform.system() == 'Darwin' and shutil.which('xcrun'), 'needs Metal')
    def test_direct_graphics_interfaces(self):
        sys.path.insert(0, str(HERE.parent / 'tools'))
        import dmsh_chain
        for stage in ('vs', 'ps'):
            source = self.work / f'direct_{stage}.metal'
            self.run_checked([*dmsh_chain.mac_metal(), str(source), '-o', str(source.with_suffix('.air'))])
            self.run_checked(['xcrun', '-sdk', 'macosx', 'metallib', str(source.with_suffix('.air')),
                              '-o', str(source.with_suffix('.metallib'))])
        if os.environ.get('DMSH_TEST_GPU') == '1':
            executable = self.build_gpu_runner()
            result = subprocess.run([str(executable), str(self.work), 'graphics'], capture_output=True, text=True,
                                    env=dict(os.environ, MTL_DEBUG_LAYER='1'))
            if result.returncode == 77:
                self.skipTest('no Metal device')
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def build_gpu_runner(self):
        executable = self.work / 'gpu'
        if not executable.exists():
            self.run_checked(['clang', '-O1', '-Wall', '-Wextra', '-Werror', '-fobjc-arc', str(FIXTURE / 'gpu.m'),
                              '-framework', 'Foundation', '-framework', 'Metal', '-o', str(executable)])
        return executable

    @unittest.skipUnless(os.environ.get('DMSH_TEST_GPU') == '1', 'set DMSH_TEST_GPU=1 for Metal execution')
    def test_call_results_and_memory_order_on_gpu(self):
        if platform.system() != 'Darwin' or not shutil.which('clang'):
            self.skipTest('needs macOS, clang and a Metal device')
        self.cross_modes()
        executable = self.build_gpu_runner()
        result = subprocess.run([str(executable), str(self.work)], capture_output=True, text=True,
                                env=dict(os.environ, MTL_DEBUG_LAYER='1'))
        if result.returncode == 77:
            self.skipTest('no Metal device')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('optimized: 64 words, 0 mismatches', result.stdout)
        self.assertIn('debug: 64 words, 0 mismatches', result.stdout)

    @unittest.skipUnless(os.environ.get('DMSH_TEST_GPU') == '1', 'set DMSH_TEST_GPU=1 for Metal execution')
    def test_direct_calls_and_memory_order_on_gpu(self):
        if platform.system() != 'Darwin' or not shutil.which('clang'):
            self.skipTest('needs macOS, clang and a Metal device')
        sys.path.insert(0, str(HERE))
        import metal_kernel
        for mode in ('direct_optimized', 'direct_debug'):
            with self.subTest(mode=mode):
                initial = list(range(64))
                initial[10:13] = [0x40700000, 0xc0000000, 0x80000000]
                initial[13] = 0x87654321
                initial[15:17] = [0xffc01234, 0x7f800000]
                initial[33:35] = [0x3f800001, 0x3f7ffffe]
                initial[40] = 0
                expected = [42, 13, 77, 99, 10, 13, 21, 12, 0x40400000, 0x4f000000] + initial[10:]
                expected[14] = 0x543
                expected[17:23] = [0xffffffff, 0, 0xffffffff, 0, 0xc0004380, 0xc0000000]
                expected[23:25] = [1, 0]
                expected[25:31] = [31, 0xffffffff, 0, 0x40700000, 30, 8]
                expected[31:33] = [0, 0x87654321]
                expected[35:37] = [0, 0xa8800000]
                expected[37:39] = [165, 37]
                expected[39] = 0xbe800000
                expected[40:45] = [0xffffffff, 31, 123, 42, 123]
                source = (self.work / f'{mode}.metal').read_text()
                self.assertEqual(metal_kernel.run(source, 'main0', initial, 1, per_group=1, argument_buffer=True), expected)

    @unittest.skipUnless(os.environ.get('DMSH_TEST_GPU') == '1', 'set DMSH_TEST_GPU=1 for Metal execution')
    def test_direct_image_and_texture_access_on_gpu(self):
        if platform.system() != 'Darwin' or not shutil.which('clang'):
            self.skipTest('needs macOS, clang and a Metal device')
        sys.path.insert(0, str(HERE))
        import metal_kernel
        source = (self.work / 'direct_textures.metal').read_text()
        initial = [0, 0, 0x7fc00000, 0, 0, 1, 2, 0, 0, 0, 0, 0, 0, 0] + [0] * 4 + [1, 0xffffffff, 0]
        expected = [0x3f400000, 0x3e800000, 0x7fc00000, 0x3e800000, 0x3f400000, 1234, 0, 2,
                    0, 0x3f800000, 0x3f800000, 0xfffffffc, 0, 0x3ee00000,
                    0x3f400000, 0x3e800000, 0x3e800000, 0x3f400000, 0x3e800000, 0x3f000000, 0x3f800000]
        results = metal_kernel.run_cases(source, 'main0', [initial + [c] + [0] * 5 for c in range(4)],
                                         1, per_group=1, texture_fixture=True)
        for component, result in enumerate(results):
            with self.subTest(component=component):
                value = 0x3e800000 if component == 0 else 0x3f800000 if component == 3 else 0
                offsets = expected[14:18] if component == 0 else [value] * 4
                self.assertEqual(result, expected + [component, value, *offsets])



if __name__ == '__main__':
    unittest.main()
