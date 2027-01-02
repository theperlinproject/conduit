import importlib.util
import pathlib
import struct
import tempfile
import unittest
import subprocess
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("packer", pathlib.Path(__file__).resolve().parents[1] / "tools/pack_shaders.py")
packer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(packer)

class Compiler:
    def __init__(self, *args): pass
    def compile(self, path, stage, target, define):
        return f"{path.stem}|{stage}|{target}|{define}".encode()
    def reflect(self, path, stage, define): return {}

def read_pack(path):
    data = path.read_bytes()
    magic, version, length, programs = struct.unpack_from("<IIII", data)
    assert magic == packer.MAGIC and version == packer.VERSION
    end = 16 + length
    pos = 16
    def take(fmt):
        nonlocal pos
        result = struct.unpack_from(fmt, data, pos)
        pos += struct.calcsize(fmt)
        return result
    def string():
        nonlocal pos
        n, = take("<H")
        text = data[pos:pos+n].decode()
        pos += n
        return text
    assert take("<H") == (0,)
    assert take("<I") == (programs,)
    result = {}
    for _ in range(programs):
        name = string()
        assert take("<IH") == (0, 0)
        n, = take("<B")
        stages = {}
        for _ in range(n):
            stage, count = take("<BB")
            targets = {}
            for _ in range(count):
                target, offset, size = take("<BII")
                targets[target] = data[end+offset:end+offset+size]
            stages[stage] = targets
        result[name] = stages
    assert pos == end
    return result

class Variants(unittest.TestCase):
    def test_pack(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(packer, "Packer", Compiler):
            root = pathlib.Path(folder)
            sources = [root / "terrain.slang", root / "ui.slang"]
            for file in sources: file.write_text("void vsMain() {} void fsMain() {}")
            output = root / "shader.pack"
            variant = packer.parse_variant("terrain:_indexed:INDEXED:spirv,dxil")
            packer.build("mock", [], sources, ["spirv", "dxil", "wgsl"], None, output, {}, {}, [variant])
            result = read_pack(output)
            self.assertEqual(list(result), ["terrain", "ui", "terrain_indexed"])
            for stage in (0, 1):
                self.assertEqual(set(result["terrain"][stage]), {0, 1, 4})
                self.assertEqual(set(result["terrain_indexed"][stage]), {0, 1})
                self.assertTrue(result["terrain_indexed"][stage][0].endswith(b"|INDEXED"))
                self.assertNotEqual(result["terrain"][stage][0], result["terrain_indexed"][stage][0])
            packer.build("mock", [], sources, ["wgsl"], None, output, {}, {}, [variant])
            self.assertEqual(list(read_pack(output)), ["terrain", "ui"])
            with self.assertRaises(ValueError):
                packer.build("mock", [], sources, ["spirv"], None, output, {}, {}, [variant, variant])
            with self.assertRaises(ValueError):
                packer.build("mock", [], sources, ["spirv"], None, output, {}, {}, [("missing", "_v", "X", ["spirv"])])

    def test_optional_variant(self):
        class FailingCompiler(Compiler):
            def compile(self, path, stage, target, define):
                if define == "EXPERIMENT" and target == "wgsl" and stage == "fragment":
                    raise RuntimeError("unsupported target")
                return super().compile(path, stage, target, define)
            def reflect(self, path, stage, define):
                if define == "BAD_REFLECTION":
                    raise RuntimeError("reflection failed")
                return super().reflect(path, stage, define)
        with tempfile.TemporaryDirectory() as folder, patch.object(packer, "Packer", FailingCompiler):
            root = pathlib.Path(folder)
            source = root / "terrain.slang"
            source.write_text("void vsMain() {} void fsMain() {}")
            output = root / "shader.pack"
            v = packer.parse_variant("terrain:_rt:EXPERIMENT:spirv,wgsl")
            bad = packer.parse_variant("terrain:_bad:BAD_REFLECTION:spirv,wgsl")
            packer.build("mock", [], [source], ["spirv", "wgsl"], None, output, {}, {},
                         optional_variants=[v, bad])
            result = read_pack(output)
            self.assertEqual(list(result), ["terrain", "terrain_rt"])
            self.assertEqual(set(result["terrain"][0]), {0, 4})
            self.assertEqual(set(result["terrain_rt"][0]), {0})
            self.assertEqual(set(result["terrain_rt"][1]), {0})
            with self.assertRaises(RuntimeError):
                packer.build("mock", [], [source], ["spirv", "wgsl"], None, output, {}, {}, variants=[v])

    def test_optional_program_and_strict_preflight(self):
        class FailingCompiler(Compiler):
            def compile(self, path, stage, target, define):
                if path.stem == "pt" and target == "wgsl":
                    raise RuntimeError("unsupported optional target")
                return super().compile(path, stage, target, define)
        with tempfile.TemporaryDirectory() as folder, patch.object(packer, "Packer", FailingCompiler):
            root = pathlib.Path(folder)
            base, pt, out = root / "base.slang", root / "pt.slang", root / "shader.pack"
            base.write_text("void vsMain() {} void fsMain() {}")
            pt.write_text("// conduit:optional-program\nvoid vsMain() {} void fsMain() {}")
            packer.build("mock", [], [base, pt], ["spirv", "wgsl"], None, out, {}, {})
            self.assertEqual(set(read_pack(out)["pt"][0]), {0})
            with self.assertRaises(RuntimeError):
                packer.build("mock", [], [base, pt], ["spirv", "wgsl"], None, out, {}, {}, strict_optional=True)

    def test_target_directive(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(packer, "Packer", Compiler):
            root = pathlib.Path(folder)
            plain, native = root / "plain.slang", root / "native.slang"
            plain.write_text("void csMain() {}")
            native.write_text("// conduit:targets spirv,dxil\nvoid csMain() {}")
            output = root / "shader.pack"
            variant = packer.parse_variant("native:_v:V:spirv,wgsl")
            packer.build("mock", [], [plain, native], ["spirv", "dxil", "wgsl"], None, output, {}, {}, [variant])
            result = read_pack(output)
            self.assertEqual(list(result), ["plain", "native", "native_v"])
            self.assertEqual(set(result["plain"][2]), {0, 1, 4})
            self.assertEqual(set(result["native"][2]), {0, 1})
            self.assertEqual(set(result["native_v"][2]), {0})
            # No requested target is allowed: the program and its variants are left out.
            packer.build("mock", [], [plain, native], ["wgsl"], None, output, {}, {}, [variant])
            self.assertEqual(list(read_pack(output)), ["plain"])
            for bad in ("// conduit:targets spirv,bogus\nvoid csMain() {}",
                        "// conduit:targets spirv\n// conduit:targets dxil\nvoid csMain() {}"):
                native.write_text(bad)
                with self.assertRaises(RuntimeError):
                    packer.build("mock", [], [native], ["spirv"], None, output, {}, {}, [])

    def test_source_snapshot(self):
        with tempfile.TemporaryDirectory() as folder:
            # Dependencies come back resolved; on macOS the temporary folder sits behind the
            # /var -> /private/var symlink, so compare against resolved paths.
            root = pathlib.Path(folder).resolve()
            program, shared, nested = (root / x for x in ("program.slang", "shared.slang", "nested.slang"))
            program.write_text('#include "shared.slang"\nvoid vsMain() {}')
            shared.write_text('#include "nested.slang"\n')
            nested.write_text("// common data")
            snapshot = packer.SourceSnapshot([root])
            expected = snapshot.fingerprint(program, "vertex|dxil")
            self.assertEqual(snapshot.dependencies(program.resolve()), tuple(sorted((shared, nested))))
            self.assertNotEqual(expected, snapshot.fingerprint(program, "fragment|dxil"))
            nested.write_text("// edited data")
            self.assertEqual(snapshot.fingerprint(program, "vertex|dxil"), expected)
            self.assertNotEqual(packer.SourceSnapshot([root]).fingerprint(program, "vertex|dxil"), expected)
            nested.write_text('#include "shared.slang"\n')
            self.assertEqual(packer.SourceSnapshot([root]).dependencies(program.resolve()), tuple(sorted((shared, nested))))

    def test_atomic_and_unchanged_pack(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(packer, "Packer", Compiler):
            root = pathlib.Path(folder)
            source, output = root / "shader.slang", root / "shader.pack"
            source.write_text("void vsMain() {} void fsMain() {}")
            packer.build("mock", [], [source], ["spirv", "dxil"], None, output, {}, {}, workers=1)
            first = output.read_bytes()
            original_mtime = output.stat().st_mtime_ns
            packer.build("mock", [], [source], ["spirv", "dxil"], None, output, {}, {}, workers=4)
            self.assertEqual(first, output.read_bytes())
            self.assertEqual(original_mtime, output.stat().st_mtime_ns)
            self.assertEqual(set(root.iterdir()), {source, output})
            with self.assertRaises(ValueError):
                packer.build("mock", [], [source], ["spirv"], None, output, {}, {}, workers=0)

    def test_real_packer_cache(self):
        calls = []
        def fake_slang(command, **kwargs):
            if command[-1] == '-v':
                return subprocess.CompletedProcess(command, 0, 'test compiler', '')
            calls.append(tuple(command))
            output = pathlib.Path(command[command.index('-o') + 1])
            source = pathlib.Path(command[1])
            data = source.read_bytes() + (source.parent / 'shared.slang').read_bytes()
            output.write_bytes(data + command[command.index('-entry') + 1].encode())
            if '-reflection-json' in command:
                pathlib.Path(command[command.index('-reflection-json') + 1]).write_text('{}')
            return subprocess.CompletedProcess(command, 0, '', '')
        with tempfile.TemporaryDirectory() as folder, patch.object(packer.subprocess, 'run', fake_slang):
            root = pathlib.Path(folder)
            source, shared = root / 'shader.slang', root / 'shared.slang'
            source.write_text('#include "shared.slang"\nvoid vsMain() {} void fsMain() {}')
            shared.write_text('// common')
            cache, output = root / 'cache', root / 'shader.pack'
            def build():
                packer.build('mock', [root], [source], ['spirv', 'dxil'], cache, output, {}, {}, workers=4)
            build()
            self.assertEqual(len(calls), 5)  # four code targets and one reflection
            self.assertEqual(len(list(cache.iterdir())), 5)
            before = output.read_bytes()
            build()
            self.assertEqual(len(calls), 5)
            self.assertEqual(before, output.read_bytes())
            shared.write_text('// changed')
            build()
            self.assertEqual(len(calls), 10)
            self.assertNotEqual(before, output.read_bytes())
            self.assertEqual(len(list(cache.iterdir())), 10)

    def test_interpolation_needs_a_location(self):
        varying = b"""struct input_0 {
    @location(4) @interpolate(flat) tile_0 : f32,
    @location(5)
    @interpolate(flat)  quad_0 : u32,
};
struct plain_0 {
    @align(16) uv_0 : vec2<f32>,
    @interpolate(flat)  tile_5 : f32,
};"""
        repaired = packer.repair_wgsl(varying).decode()
        self.assertEqual(repaired.count("@interpolate"), 2)
        self.assertIn("    tile_5 : f32,", repaired)
        self.assertIn("@location(4) @interpolate(flat) tile_0 : f32,", repaired)

    def test_invalid_cli(self):
        for value in ("a:b:c", "a:b:c:bogus", "a:b:BAD-D:spirv"):
            with self.assertRaises(Exception): packer.parse_variant(value)

if __name__ == "__main__": unittest.main()
