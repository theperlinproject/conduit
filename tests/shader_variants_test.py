import importlib.util
import pathlib
import struct
import tempfile
import unittest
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

    def test_invalid_cli(self):
        for value in ("a:b:c", "a:b:c:bogus", "a:b:BAD-D:spirv"):
            with self.assertRaises(Exception): packer.parse_variant(value)

if __name__ == "__main__": unittest.main()
