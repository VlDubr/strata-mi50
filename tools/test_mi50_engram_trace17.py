#!/usr/bin/env python3
"""Offline Engram replay tests. No tokenizer, server or GGUF files required."""
import io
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

if __package__:
    from . import mi50_engram_trace17 as trace
else:
    import mi50_engram_trace17 as trace

ROOT = Path(__file__).resolve().parents[1]
VOCAB = [i // 2 for i in range(512)]
MUL = [11, 311, 277, 783, 61, 43, 839, 759]
MOD = [9907 + i for i in range(48)]
OFF = [10000 * (i % 24) for i in range(48)]
HEADER = b"DSE1" + struct.pack("<6i", len(VOCAB), 2, 4, 8, 256, 2)
PACK = HEADER + struct.pack("<512i104q", *VOCAB, *MUL, *MOD, *OFF)


def oracle(seqs, capacity):
    # Independent reference, direct membership and second chances. Layer ID
    # remains part of each key because the two tables share row numbers.
    live = []
    resident = set()
    second = set()
    hand = 0
    results = []
    for ids in seqs:
        if ids is None:
            live.clear()
            resident.clear()
            second.clear()
            hand = 0
            continue
        hits = duplicates = misses = 0
        history = [2, 2, 2] + [VOCAB[x] if x < len(VOCAB) else 0 for x in ids]
        for base in range(0, len(ids), 3072):
            for layer in (0, 1):
                queue = {}
                for pos in range(base + 3, min(len(history), base + 3 + 3072)):
                    product = [history[pos-j] * MUL[4*layer+j] for j in range(4)]
                    for n in (2, 3, 4):
                        prefix = product[0] ^ product[1]
                        if n >= 3:
                            prefix ^= product[2]
                        if n >= 4:
                            prefix ^= product[3]
                        for h in range(8):
                            c = 24 * layer + (n-2) * 8 + h
                            key = (layer, prefix % MOD[c] + OFF[c])
                            if key in resident:
                                hits += 1
                                second.add(key)
                            elif key in queue:
                                duplicates += 1
                            else:
                                queue[key] = None
                misses += len(queue)
                for key in queue:
                    if len(live) < capacity:
                        live.append(key)
                    else:
                        while live[hand] in second:
                            second.remove(live[hand])
                            hand = (hand + 1) % capacity
                        resident.remove(live[hand])
                        live[hand] = key
                        hand = (hand + 1) % capacity
                    resident.add(key)
        results.append((hits, duplicates, misses, len(live)))
    return results


def frames(sequence):
    def item(ids):
        if isinstance(ids, str):
            return None, {"reset": ids}
        return ids, {"size": len(ids)}

    out, meta = io.BytesIO(), io.StringIO()
    trace.emit(map(item, sequence), out, meta)
    return out.getvalue(), list(map(json.loads, meta.getvalue().splitlines()))


class Protocol(unittest.TestCase):
    def test_wire(self):
        blob, meta = frames([[3, 1], "snapshot", "empty", [2]])
        self.assertEqual(struct.unpack("<8I", blob), (2, 3, 1, 0xFFFFFFFF, 0xFFFFFFFE, 1, 2, 0))
        self.assertEqual([x["index"] for x in meta], list(range(4)))
        self.assertNotIn("token_hash", meta[1])
        self.assertNotEqual(meta[0]["token_hash"], meta[3]["token_hash"])
        with self.assertRaises(ValueError):
            frames([[]])


@unittest.skipUnless(sys.platform == "linux", "requires Linux")
class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cxx = os.environ.get("CXX", "g++")
        if not shutil.which(cxx):
            raise unittest.SkipTest("C++17 compiler unavailable")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.bin = Path(cls.tmp.name) / "trace"
        cls.path = Path(cls.tmp.name) / "engram.bin"
        flags = ["-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pthread"]
        if os.environ.get("UBSAN") == "1":
            flags.extend(["-fsanitize=undefined", "-fno-sanitize-recover=all"])
        subprocess.run([cxx, *flags, "-Iengine/src/dsv41_mi50", "-Iengine/include",
                        "tools/mi50_engram_trace17.cpp", "-o", cls.bin], cwd=ROOT, check=True)

    def invoke(self, wire, sizes=("1",), good=True, pack=PACK):
        self.path.write_bytes(pack)
        test = subprocess.run([self.bin, self.path, *sizes], input=wire, capture_output=True, timeout=30)
        self.assertEqual(test.returncode == 0, good, test.stderr)
        return list(map(json.loads, test.stdout.splitlines()))

    def test_batches(self):
        rng = random.Random(37)
        cold = [rng.randrange(513) for _ in range(108)]
        other = [rng.randrange(512) for _ in range(103)]
        boundary = (cold + other) * 15 + [777, 0, 1]
        docs = [cold, cold[:45], other, cold, boundary, "empty", [3]*130, cold]
        rows = self.invoke(frames(docs)[0], ("1", "2"))
        self.assertEqual(len(rows), 14)
        for size in (1, 2):
            expected = oracle([None if x == "empty" else x for x in docs], (size << 20) // 144)
            got = [(x["hits"], x["duplicates"], x["misses"], x["final"])
                   for x in rows if x["mib"] == size]
            self.assertEqual(got, expected)
        self.assertTrue(any(x["evictions"] for x in rows))

    def test_snapshot(self):
        rows = self.invoke(frames([list(range(99)), "snapshot", list(range(99))])[0])
        self.assertEqual(rows[1]["hits"], 99*48)
        self.assertEqual(rows[1]["misses"], 0)
        self.assertEqual(rows[1]["initial"], rows[0]["final"])

    def test_invalid(self):
        valid, _ = frames([[2, 3, 11]])
        for wire in (valid[:-1], valid+b"\0", struct.pack("<I", 262145), struct.pack("<3I", 1, 2**31, 0)):
            self.invoke(wire, good=False)
        for pack in (b"BAD!" + PACK[4:], PACK[:-1], PACK+b"x", HEADER+struct.pack("<i", -1)+PACK[32:],
                     PACK[:2076]+struct.pack("<q", 2**62)+PACK[2084:]):
            self.invoke(valid, good=False, pack=pack)
        for sizes in (("0",), ("4097",), ("1MB",), ("4096", "4096", "1")):
            self.invoke(valid, sizes, False)


if __name__ == "__main__":
    unittest.main()
