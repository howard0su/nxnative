"""Direct geometry: decoded kernels/readers, typed bindings and production replay ABI."""
import ast
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import types
import unittest

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent / 'tools'
RYU = HERE.parents[1] / 'third_party/ryujinx/src/Ryujinx.Graphics.Shader'
sys.path[:0] = [str(TOOLS), str(HERE)]
import dmsh_chain
import dmsh_geometry
import dmsh_reflect
import dmsh_abi as abi
from test_dmsh_maxwell_ftz import code as instructions
from test_dmsh_hull_cbe import mov32i


def instruction(name, emitter=None):
    pattern = r'Add\("([01x]{64})",\s*InstName\.' + name + r'\s*,'
    if emitter: pattern += r'\s*InstEmit\.' + emitter + r'\s*,'
    match = re.search(pattern, (RYU / 'Decoders/InstTable.cs').read_text())
    return int(match[1].replace('x', '0'), 2) | 7 << 16


def program(*, general=False, mask=False, viewport=False, invocations=1):
    header = bytearray(0x50)
    struct.pack_into('<5I', header, 0, (0 if general else 1 << 24) | 4 << 10 | 3 << 5 | 1,
                     0, invocations << 24, 7 << 24, 3 if general else 1)
    ops = []
    if general:
        for vertex in range(3):
            ops.append(mov32i(5, vertex))
            for component in range(4):
                attr = 0x70 + 4 * component
                ops.extend((instruction('Ald') | 255 << 8 | 5 << 39 | attr << 20,
                            instruction('Ast') | 255 << 8 | attr << 20))
            ops.append(instruction('Out', 'OutI') | 255 << 8 | 255 | 1 << 39)
        ops.append(instruction('Out', 'OutI') | 255 << 8 | 255 | 2 << 39)
    if mask or viewport:
        ops.append(instruction('Ald') | 255 << 8 | 255 << 39 | 0x60 << 20)
        if mask: ops.append(instruction('Iadd', 'IaddI') | 1 << 20)
        ops.append(instruction('Ast') | 255 << 8 | (0x3a0 if mask else 0x68) << 20)
    ops.append(instruction('Exit') | 15)
    return bytes(header) + instructions(*ops)


@unittest.skipUnless(os.environ.get('DMSH_TEST_XLATE'), 'needs offline translator')
class DirectGeometry(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix='direct_geometry_')
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def translate(self, *, general=False, mask=False, viewport=False, tf=False, invocations=1):
        binary = self.root / 'geometry.bin'
        binary.write_bytes(program(general=general, mask=mask, viewport=viewport, invocations=invocations))
        jobs = [dict(key=f'pass{t}', backend='metal', stage='gs', code=str(binary), geometry_topology=t,
                     tex={}, img={}, attr={}, fout={}, debug=True, reduced=True) for t in (range(5) if not general else (3,))]
        if tf:
            for job in jobs: job['tf'] = [dict(stride=16, outputs=[[0, 4]]), [], [], []]
        path = self.root / 'jobs.json'; path.write_text(json.dumps(jobs))
        result = subprocess.run([os.environ['DMSH_TEST_XLATE'], str(path), str(self.root)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse(list(self.root.glob('*.spv')), 'Direct geometry must stay SPIR-V-free')
        return jobs

    def compile(self, stem, sdk):
        from dm.ios.tools import ios_metal
        source = self.root / (stem + '.metal')
        air = self.root / (stem + '.' + sdk + '.air')
        command = dmsh_chain.MAC_METAL if sdk == 'macosx' else ios_metal.METAL
        result = subprocess.run([*command, str(source), '-o', str(air)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        result = subprocess.run(['xcrun', '-sdk', sdk, 'metallib', str(air), '-o', str(self.root / (stem + '.metallib'))],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_all_topologies_have_distinct_typed_auxiliary_bindings(self):
        for job in self.translate():
            key = job['key']
            res = json.loads((self.root / (key + '.res.json')).read_text())
            args = res['metal']['arguments']
            self.assertEqual({a['msl_name'] for a in args}, set(dmsh_geometry.HELPERS) - {'vb_input'})
            self.assertEqual(len({a['binding'] for a in args}), len(args))
            for arg in args:
                self.assertGreaterEqual(arg['binding'], 11000 if arg['msl_name'] == 'trb_data' else
                                        10000 if arg['msl_name'] != 'vb_info' else 0)
            binds = dmsh_reflect.reflect(key, 'gs', '', res)
            self.assertEqual({b['kind'] for b in binds}, {abi.KIND_GEOMETRY})
            self.assertEqual({b['reg'] for b in binds}, set(range(5)))
            self.assertIn('volatile', next(a['msl_type'] for a in args if a['msl_name'] == 'vertex_output'))
            self.assertEqual(res['geometry_stride'], 133)
            reader = json.loads((self.root / (key + '.reader.res.json')).read_text())
            self.assertEqual([(b['kind'], b['reg']) for b in dmsh_reflect.reflect(key, 'vs', '', reader)],
                             [(abi.KIND_GEOMETRY, 1)])
            self.assertEqual(reader['metal']['entry_z'], 'main0_z')
            if shutil.which('xcrun'):
                for sdk in ('macosx', 'iphoneos'):
                    self.compile(key, sdk); self.compile(key + '.reader', sdk)

    def test_viewport_and_feedback_reader_use_typed_outputs(self):
        self.translate(mask=True, tf=True, invocations=3)
        for t in range(5):
            key = f'pass{t}'
            reader = json.loads((self.root / (key + '.reader.res.json')).read_text())['metal']
            self.assertTrue(reader['viewport_mask'])
            self.assertEqual(reader['entry_tf'], 'main0_tf')
            src = (self.root / (key + '.reader.metal')).read_text()
            self.assertIn('vertex_id = tf.order[dm_geometry_linear]', src)
            self.assertIn('uint linear = dm_geometry_linear', src)
            if shutil.which('xcrun'):
                for sdk in ('macosx', 'iphoneos'):
                    self.compile(key, sdk); self.compile(key + '.reader', sdk)
        self.translate(viewport=True)
        reader = json.loads((self.root / 'pass3.reader.res.json').read_text())['metal']
        self.assertIn('viewport_array_index', [f['attribute'] for f in reader['outputs']])
        if shutil.which('xcrun'):
            for sdk in ('macosx', 'iphoneos'): self.compile('pass3.reader', sdk)

    @unittest.skipUnless(os.environ.get('DMSH_TEST_GPU') == '1', 'set DMSH_TEST_GPU=1 for Metal execution')
    def test_compute_records_and_reader_raster_on_gpu(self):
        executable = self.root / 'gpu'
        command = ['clang', '-O1', '-Wall', '-Wextra', '-Werror', '-fobjc-arc', str(HERE / 'geometry_direct/gpu.m'),
                   '-framework', 'Metal', '-framework', 'Foundation', '-o', str(executable)]
        subprocess.run(command, check=True, capture_output=True)
        for general, mask in ((True, False), (False, True)):
            with self.subTest(general=general, mask=mask):
                self.translate(general=general, mask=mask, tf=mask)
                for stem in ('pass3', 'pass3.reader'): self.compile(stem, 'macosx')
                result = subprocess.run([str(executable), str(self.root / 'pass3'), str(int(mask))],
                                        capture_output=True, text=True, env=dict(os.environ, MTL_DEBUG_LAYER='1'))
                if result.returncode == 77: self.skipTest('no Metal device')
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def builder(self, targets=('mac',)):
        tree = ast.parse((TOOLS / 'dmsh_build.py').read_text())
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('geometry_finish_direct', 'cache_outputs')]
        output = self.root / 'out'; output.mkdir(exist_ok=True)
        ios = self.root / 'ios'; ios.mkdir(exist_ok=True)
        class Compiler:
            def compile(self, target, source, library):
                Path(library).write_bytes(b'test library')
            def with_compiler(self, target, meta): return meta
        ns = dict(os=os, json=json, subprocess=subprocess, tempfile=tempfile, dmsh_geometry=dmsh_geometry,
                  dmsh_reflect=dmsh_reflect, abi=abi, XLATE=os.environ['DMSH_TEST_XLATE'], TARGETS=set(targets),
                  out=str(output), IOSOUT=str(ios) if 'ios' in targets else None, CHAIN='test',
                  loc={'shader': ('synthetic', 0)}, pc_of={'shader': None}, MTL=Compiler(), METAL_DIRECT=True,
                  dmsh_rt_compile=types.SimpleNamespace(KEY='rt'),
                  cache_path=lambda digest: 'cache', atomic_json=lambda path, value: Path(path).write_text(json.dumps(value)))
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(TOOLS / 'dmsh_build.py'), 'exec'), ns)
        return ns

    def test_builder_publishes_all_variants_and_rejects_incomplete_cache(self):
        self.translate()
        for targets in (('mac',), ('ios',)):
            ns = self.builder(targets)
            job = dict(stage='gs', backend='metal', code=str(self.root / 'geometry.bin'),
                       tex={}, img={}, attr={}, fout={}, debug=True, reduced=True)
            result = ns['geometry_finish_direct']('shader', str(self.root), job, b'')
            self.assertEqual(result[0], 'ok')
            self.assertEqual(result[2]['stage'], 'gs')
            self.assertIsNotNone(ns['cache_outputs']('shader', 'digest'))
            selected = Path(ns['out'] if 'mac' in targets else ns['IOSOUT'])
            (selected / 'shader_bg3.metallib').unlink()
            self.assertIsNone(ns['cache_outputs']('shader', 'digest'))
            self.assertTrue((Path(ns['out']) / 'shader_b.metal').exists(), 'iOS-only builds retain Mac analysis')

    def test_compile_failure_publishes_no_partial_geometry_library(self):
        self.translate()
        ns = self.builder()
        def fail(target, source, library):
            if source.endswith('_bg4.metal'): raise subprocess.CalledProcessError(1, ['synthetic failure'])
            Path(library).write_bytes(b'test library')
        ns['MTL'].compile = fail
        job = dict(stage='gs', code=str(self.root / 'geometry.bin'), tex={}, img={}, attr={}, fout={}, debug=True, reduced=True)
        with self.assertRaises(subprocess.CalledProcessError): ns['geometry_finish_direct']('shader', str(self.root), job, b'')
        self.assertEqual(list(Path(ns['out']).iterdir()), [])


import test_dmsh_geometry as legacy_geometry


class DirectComputeSplitPrimitiveId(legacy_geometry.ComputeSplitPrimitiveId):
    backend = 'metal'


if __name__ == '__main__': unittest.main()
