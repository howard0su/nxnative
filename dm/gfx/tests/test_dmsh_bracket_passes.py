#!/usr/bin/env python3
"""A/B Direct Metal propagation and integer-chain balancing; regress deep unflattened ladders.

The shipped debug=true mode and the optional debug=false mode are both exercised.
Only a temporary source copy is patched; no production translator or chain changes.
DMSH_TEST_GPU=1 checks every output/guard word and measures -O1 and -O2 dispatches.
DMSH_BRACKET_REPORT=<path> saves compile results and <path>.gpu.tsv saves GPU times.
Needs .NET SDK 10+ and Apple's Metal compiler. Run from any directory.
"""
from array import array
import hashlib
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

HERE = Path(__file__).resolve().parent
FIXTURE = HERE / 'bracket_passes'
RYU = HERE.parent.parent / 'third_party/ryujinx/src/Ryujinx.Graphics.Shader'
sys.path.insert(0, str(HERE.parent / 'tools'))
PASSES = ('inline', 'chain')
EXTRA = [('off-propagate', 'propagate'), ('off-chain-propagate', 'chain,propagate')]
DEPTH = 1024
WORDS = 4096
OUTPUT = 2048
THREADS = 1024


def shape_depth(shape):
    match = re.search(r'\d+$', shape)
    assert match, f'fixture shape has no depth: {shape}'
    return int(match.group())


def settings():
    for mask in range(1 << len(PASSES)):
        off = [p for i, p in enumerate(PASSES) if mask >> i & 1]
        yield ('all' if not off else 'off-' + '-'.join(off)), ','.join(off)
    yield from EXTRA


EDITS = [
    ('StructuredIr/StructuredProgram.cs',
     'inlineLocalMetalExpressions: targetLanguage == TargetLanguage.Metal);',
     'inlineLocalMetalExpressions: targetLanguage == TargetLanguage.Metal && !PassControl.Off("inline"));'),
    ('StructuredIr/AstOptimizer.cs',
     '            if (!context.DebugMode || inlineLocalMetalExpressions)',
     '            if ((!context.DebugMode || inlineLocalMetalExpressions) && !Ryujinx.Graphics.Shader.Translation.PassControl.Off("propagate"))'),
    ('Translation/Transforms/IntegerChainBalance.cs',
     '            return true;\n        }\n\n        public static LinkedListNode<INode> RunPass',
     '            return !PassControl.Off("chain");\n        }\n\n        public static LinkedListNode<INode> RunPass'),
]
PASS_CONTROL = '''using System;
using System.Linq;

namespace Ryujinx.Graphics.Shader.Translation
{
    // Experiment harness only: dm/gfx/tests/test_dmsh_bracket_passes.py patches this into a copy of the tree, so the shipped translator is
    // untouched and no chain version moves. DMSH_PASS_OFF names passes to skip, separated by commas: inline (AstOptimizer's Metal expression
    // propagation extension), chain (IntegerChainBalance), propagate (all AST expression propagation).
    static class PassControl
    {
        static readonly string[] Skipped = (Environment.GetEnvironmentVariable("DMSH_PASS_OFF") ?? string.Empty)
            .Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        public static bool Off(string name) => Skipped.Contains(name);
    }
}
'''


def candidate_tree(root):
    """Fail if an experiment switch no longer matches exactly once."""
    target = root / 'Ryujinx.Graphics.Shader'
    shutil.copytree(RYU, target, ignore=shutil.ignore_patterns('obj', 'bin'))
    for name, before, after in EDITS:
        path = target / name
        source = path.read_text()
        if source.count(before) != 1:
            raise AssertionError(f'{name}: switch has {source.count(before)} matches; update EDITS')
        path.write_text(source.replace(before, after))
    (target / 'Translation/PassControl.cs').write_text(PASS_CONTROL)
    return target


def nesting(source):
    """Maximum bracket depth, excluding comments and quoted literals."""
    tokens = re.sub(r'/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', '', source, flags=re.S)
    depth = deepest = 0
    for ch in tokens:
        if ch in '({[':
            depth += 1
            deepest = max(deepest, depth)
        elif ch in ')}]':
            depth -= 1
    return len(source.splitlines()), deepest


class BracketPasses(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dotnet = shutil.which(os.environ.get('DMSH_TEST_DOTNET', 'dotnet'))
        if not cls.dotnet or not shutil.which('xcrun'):
            raise unittest.SkipTest('needs .NET SDK 10+ and the Metal compiler')
        version = subprocess.run([cls.dotnet, '--version'], capture_output=True, text=True)
        major = version.stdout.strip().split('.')[0]
        if version.returncode or not major.isdigit() or int(major) < 10:
            raise unittest.SkipTest('needs .NET SDK 10 or newer')
        import dmsh_chain
        cls.metal = dmsh_chain.mac_metal()
        cls.tmp = tempfile.TemporaryDirectory(prefix='dm-bracket-')
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.work = Path(cls.tmp.name)
        cls.run_checked([cls.dotnet, 'build', str(FIXTURE / 'BracketPasses.csproj'), '-c', 'Release',
                         '--artifacts-path', str(cls.work / 'artifacts'), '-o', str(cls.work / 'bin'),
                         '-p:RyuSrc=' + str(candidate_tree(cls.work))])
        cls.sources = {}
        for name, off in settings():
            directory = cls.work / name
            cls.run_checked([cls.dotnet, str(cls.work / 'bin/BracketPasses.dll'), str(directory)],
                            env=dict(os.environ, DMSH_PASS_OFF=off))
            for path in sorted(directory.glob('*.metal')):
                cls.sources[(name, path.stem)] = path
        cls.measure()

    @classmethod
    def run_checked(cls, command, **kwargs):
        result = subprocess.run(command, capture_output=True, text=True, **kwargs)
        if result.returncode:
            raise AssertionError(f'{command!r} (exit {result.returncode})\n{result.stdout}\n{result.stderr}')
        return result.stdout

    @classmethod
    def compile(cls, source, depth):
        """Serial compiles, best of three; AIR bytes are not final native GPU bytes."""
        flags = cls.metal + ([f'-fbracket-depth={depth}'] if depth else [])
        times = []
        out = source.with_suffix('.air')
        for _ in range(3):
            started = time.perf_counter()
            result = subprocess.run([*flags, str(source), '-o', str(out)], capture_output=True, text=True)
            times.append(time.perf_counter() - started)
            if result.returncode:
                return None, 0, 'bracket limit' if 'bracket nesting level exceeded' in result.stderr else result.stderr[-500:]
        size = out.stat().st_size
        out.unlink()
        return min(times), size, ''

    @classmethod
    def measure(cls):
        cls.rows = {}
        cache = {}
        # Compile identical sources once, so switch combinations that emit identical MSL
        # share a measurement. No concurrent compiles contaminate the wall times.
        for (setting, shape), source in sorted(cls.sources.items()):
            text = source.read_text()
            key = hashlib.sha256(text.encode()).hexdigest()
            row = dict(setting=setting, shape=shape, lines=nesting(text)[0], nesting=nesting(text)[1])
            for depth, column in ((DEPTH, 'at1024'), (None, 'default')):
                if depth is None and shape_depth(shape) < 257:
                    continue
                if (key, depth) not in cache:
                    cache[(key, depth)] = cls.compile(source, depth)
                row[column] = cache[(key, depth)]
            cls.rows[(setting, shape)] = row
        lines = ['setting\tshape\tlines\tnesting\tO1_seconds\tair_bytes\tdefault_limit']
        for row in cls.rows.values():
            seconds, size, error = row['at1024']
            default = row.get('default', (None, 0, '-'))
            lines.append(f"{row['setting']}\t{row['shape']}\t{row['lines']}\t{row['nesting']}\t"
                         f"{seconds if seconds is not None else error}\t{size}\t"
                         f"{'ok' if default[0] is not None else default[2]}")
        print('\n'.join(lines), flush=True)
        if path := os.environ.get('DMSH_BRACKET_REPORT'):
            Path(path).write_text('\n'.join(lines) + '\n')

    def test_chain_balancing_and_the_existing_flag_cover_deep_shapes(self):
        for shape in ('chain257', 'chain600'):
            with self.subTest(shape=shape):
                on, disabled = self.rows[('all', shape)], self.rows[('off-chain', shape)]
                self.assertLess(on['nesting'], 64)
                self.assertIsNotNone(on['default'][0])
                self.assertGreater(disabled['nesting'], 256)
                self.assertEqual(disabled['default'][2], 'bracket limit')
                self.assertIsNotNone(disabled['at1024'][0])
        # Regression for removing IfLadderFlattening: both deep control-flow shapes
        # must compile with the chain's existing flag, without a guard-based rewrite.
        for shape in ('ladder257', 'ladder600'):
            for setting, _ in settings():
                row = self.rows[(setting, shape)]
                self.assertGreater(row['nesting'], 256)
                self.assertEqual(row['default'][2], 'bracket limit')
                self.assertIsNotNone(row['at1024'][0])
        for row in self.rows.values():
            self.assertIsNotNone(row['at1024'][0], str(row))

    def test_propagation_causality_depends_on_the_shipped_debug_flag(self):
        # debug=true (the shipped chain): inline off disables propagation altogether.
        self.assertLess(self.rows[('off-inline-chain', 'chain257')]['nesting'], 64)
        self.assertEqual(self.sources[('off-inline', 'chain257')].read_bytes(),
                         self.sources[('off-propagate', 'chain257')].read_bytes())
        # debug=false: the classic single-use propagation still nests the chain.
        self.assertGreater(self.rows[('off-inline-chain', 'classic-chain257')]['nesting'], 256)
        self.assertLess(self.rows[('off-chain-propagate', 'classic-chain257')]['nesting'], 64)
        # The ladder is structural, regardless of propagation and debug mode.
        for shape in ('ladder257', 'classic-ladder257'):
            self.assertGreater(self.rows[('off-propagate', shape)]['nesting'], 256)

    def test_thresholds_and_unchanged_operation_counts(self):
        for shape in ('chain8', 'chain31', 'chain32', 'ladder8', 'ladder31'):
            for name in ('off-chain',):
                self.assertEqual(self.sources[('all', shape)].read_bytes(), self.sources[(name, shape)].read_bytes())
        # Chain length counts operations; 33 inputs meet its 32-operation threshold.
        self.assertLess(self.rows[('all', 'chain33')]['nesting'], self.rows[('off-chain', 'chain33')]['nesting'])
        for shape in ('chain257', 'ladder257'):
            for token in ('max(', 'if ('):
                expected = self.sources[('all', shape)].read_text().count(token)
                for name, _ in settings():
                    self.assertEqual(self.sources[(name, shape)].read_text().count(token), expected)

    @staticmethod
    def input(shape, limit=None):
        n = shape_depth(shape)
        words = array('I', [0]) * (OUTPUT + THREADS * (WORDS - OUTPUT))
        expected = array('I', words)
        if shape.startswith('chain'):
            values = [(i * 7919) % 1021 for i in range(n)]
            # Include signed extrema: the reduction is IMaximumS32, not unsigned max.
            values[0:2] = [-2147483648, -1]
            for i, value in enumerate(values):
                words[i] = expected[i] = value & 0xffffffff
            for invocation in range(THREADS):
                expected[OUTPUT + invocation * (WORDS - OUTPUT)] = max(values) & 0xffffffff
        else:
            limit = n // 2 if limit is None else limit
            words[0] = expected[0] = limit
            for i in range(n):
                words[1 + i] = expected[1 + i] = i
            for invocation in range(THREADS):
                base = OUTPUT + invocation * (WORDS - OUTPUT)
                for i in range(min(limit, n)):
                    expected[base + i] = i + 1
                if limit >= n:
                    expected[base + n] = 1
        return words.tobytes(), expected.tobytes()

    @unittest.skipUnless(os.environ.get('DMSH_TEST_GPU') == '1', 'set DMSH_TEST_GPU=1 for GPU checks/times')
    def test_every_word_and_gpu_times(self):
        if not shutil.which('clang'):
            self.skipTest('needs clang')
        runner = self.work / 'timing'
        self.run_checked(['clang', '-O1', '-Wall', '-Wextra', '-Werror', '-fobjc-arc', str(FIXTURE / 'timing.m'),
                          '-framework', 'Foundation', '-framework', 'Metal', '-o', str(runner)])
        cases = []
        for shape in ('chain257', 'ladder257'):
            initial, expected = self.input(shape)
            (self.work / f'{shape}.input').write_bytes(initial)
            (self.work / f'{shape}.expected').write_bytes(expected)
            for level in ('-O1', '-O2'):
                for name, _ in settings():
                    air = self.work / f'{name}-{shape}{level}.air'
                    flags = [level if flag == '-O1' else flag for flag in self.metal]
                    self.run_checked([*flags, f'-fbracket-depth={DEPTH}', str(self.sources[(name, shape)]), '-o', str(air)])
                    library = air.with_suffix('.metallib')
                    self.run_checked(['xcrun', '-sdk', 'macosx', 'metallib', str(air), '-o', str(library)])
                    cases.append((name, shape, level, library))
        # Load all variants before timing, then interleave them in one process.
        # Identical-MSL combinations are controls for clock and dispatch noise.
        times = {}
        rng = random.Random(1729)
        for shape in ('chain257', 'ladder257'):
            group = [case for case in cases if case[1] == shape]
            rng.shuffle(group)
            libraries = [str(case[3]) for case in group]
            command = [str(runner), libraries[0], str(self.work / f'{shape}.input'),
                       str(self.work / f'{shape}.expected'), str(THREADS), '32', '20', '31', *libraries[1:]]
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode == 77:
                self.skipTest('no Metal device')
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('verified ', result.stdout)
            matches = re.findall(r'^gpu (\d+) (\S+) (\S+) (\S+)$', result.stdout, re.M)
            self.assertEqual(len(matches), len(group))
            for index, median, low, high in matches:
                name, _, level, _ = group[int(index)]
                times[(name, shape, level)] = (float(median), float(low), float(high))
            print(f'{shape}: all {len(group)} pipelines matched every word in 31 interleaved samples', flush=True)
        # Exercise ladder exit at the first, boundary, last and no-exit paths too.
        for limit in (0, 1, 31, 32, 256, 257):
            initial, expected = self.input('ladder257', limit)
            (self.work / 'edge.input').write_bytes(initial)
            (self.work / 'edge.expected').write_bytes(expected)
            for name in ('all', 'off-inline', 'off-inline-chain'):
                library = self.work / f'{name}-ladder257-O1.metallib'
                self.run_checked([str(runner), str(library), str(self.work / 'edge.input'), str(self.work / 'edge.expected'),
                                  str(THREADS), '32', '1', '1'])
        lines = ['setting\tshape\toptimization\tmedian_ms\tmin_ms\tmax_ms']
        for (name, shape, level), (median, low, high) in sorted(times.items()):
            lines.append(f'{name}\t{shape}\t{level}\t{median:.6f}\t{low:.6f}\t{high:.6f}')
        print('\n'.join(lines), flush=True)
        if path := os.environ.get('DMSH_BRACKET_REPORT'):
            Path(path + '.gpu.tsv').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    unittest.main(verbosity=2)
