#!/usr/bin/env python3
"""Exercise physical trace replay with scaled limits and real cache methods."""
import json
import os
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "engine/src/dsv41_mi50"


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux replay")
class BurstReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cxx = os.environ.get("CXX", "g++")
        if not shutil.which(cxx):
            raise unittest.SkipTest("C++17 compiler required")
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        work = Path(tmp.name)
        cls.pack = work / "test.bin"
        cls.pack.write_bytes(b"DSE1" + struct.pack(
            "<6i512i104q", 512, 2, 4, 8, 256, 2, *range(512),
            11, 311, 277, 783, 61, 43, 839, 759,
            *([9907] * 48), *(10000 * (i % 24) for i in range(48))))
        # Keep production's 4096-row blocks, short base and partial final
        # grants. Scale the snapshot too so restoration fits into the base.
        for header, edits in {
            "ds4_egburst17.hpp": [("(2ull << 30) / 144", "8229"),
                                  ("(4ull << 30) / 144", "16500"),
                                  ("(6400ull << 20) / 144", "21000"),
                                  ("2 * 3072 * 48", "4200")],
            "ds4_egwarm17.hpp": [("512ULL << 20", "128ULL << 10")],
        }.items():
            text = (SRC / header).read_text()
            for old, new in edits:
                if text.count(old) != 1:
                    raise AssertionError(f"review test scale for {header} {old}")
                text = text.replace(old, new)
            (work / header).write_text(text)
        cls.plain, cls.burst = work / "plain", work / "burst"
        for binary in (cls.plain, cls.burst):
            flags = ["-O1", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pthread"]
            if os.environ.get("UBSAN") == "1":
                flags.extend(["-fsanitize=undefined", "-fno-sanitize-recover=all"])
            if binary == cls.burst:
                flags.extend(["-DSTRATA_USE_HIP", "-DSTRATA_EXPERIMENTAL_GFX906"])
            subprocess.run([cxx, *flags, f"-I{work}", f"-I{SRC}", f"-I{ROOT / 'engine/include'}",
                            str(ROOT / "tools/mi50_engram_trace17.cpp"), "-o", str(binary)], check=True)

    def replay(self, binary, args, frames, rc=0):
        wire = b""
        for frame in frames:
            if isinstance(frame, int):
                wire += struct.pack("<I", frame)
            else:
                wire += struct.pack(f"<I{len(frame)}i", len(frame), *frame)
        p = subprocess.run([binary, self.pack, *args], input=wire + bytes(4),
                           capture_output=True, timeout=10)
        self.assertEqual(p.returncode, rc, (args, p.stderr))
        if rc:
            self.assertFalse(p.stdout)
        return [json.loads(row) for row in p.stdout.splitlines()]

    def test_parser(self):
        flag = "--burst17"
        for binary in (self.plain, self.burst):
            for args in ([flag], [flag, "2048"], [flag, "04096"], [flag, "4096", "1"],
                         [flag, flag, "4096"], [flag, "--footprint17", "4096"],
                         ["--footprint17", flag], ["6400"], ["--recent17", "--recent17", "1"]):
                self.replay(binary, args, [[1]], 1)
        for size in ("4096", "6400"):
            self.replay(self.plain, [flag, size], [[1]], 1)

    def test_fixed_restart(self):
        for binary in (self.plain, self.burst):
            rows = self.replay(binary, ["--recent17", "1"], [[1], 0xffffffff, [1], 0xfffffffe, [1]])
            self.assertEqual([r["hits"] for r in rows], [0, 48, 0])
            self.assertEqual(set(rows[0]), set("mib index tokens initial hits duplicates misses final evictions".split()))

    def test_growth_and_restart(self):
        rng = random.Random(1214)
        ids = [rng.randrange(512) for _ in range(600)]
        for size, limit, grants in (("4096", 16500, 3), ("6400", 21000, 4)):
            for flags in (["--burst17"], ["--recent17", "--burst17"], ["--burst17", "--recent17"]):
                rows = self.replay(self.burst, flags + [size],
                                   [ids[:90], ids, [1], 0xffffffff, [1], 0xfffffffe, [1], ids])
                self.assertEqual([r["capacity"] for r in rows], [12288, limit, limit, 8229, 8229, limit])
                self.assertEqual([r["grants"] for r in rows], [1, grants, grants, 0, 0, grants])
                self.assertEqual(rows[1]["final"], limit)
                self.assertGreater(rows[1]["evictions"], 0)
                self.assertTrue(0 < rows[3]["initial"] < 1024)
                self.assertEqual(rows[4]["initial"], 0)
                for r in rows:
                    self.assertEqual(r["mib"], int(size))
                    self.assertEqual(r["hits"] + r["misses"] + r["duplicates"], 48 * r["tokens"])
                    self.assertEqual(r["initial"] + r["misses"] - r["evictions"], r["final"])


if __name__ == "__main__":
    unittest.main()
