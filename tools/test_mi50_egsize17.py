#!/usr/bin/env python3
"""Exact Engram working-set sizes, resets, sparse offsets and memory bounds."""
import array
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

REPO_ROOT = Path(__file__).resolve().parents[1]

VOCAB = [i // 2 for i in range(512)]
PAD = 2
MUL = [11, 311, 277, 783, 61, 43, 839, 759]
MOD = [9907 + i for i in range(48)]
OFF = [10000 * (i % 24) for i in range(48)]

FOOTPRINT_KEYS = frozenset(("index", "tokens", "lookups", "new_rows", "unique_rows"))


def make_pack(vocab=VOCAB, mul=MUL, mod=MOD, off=OFF, pad=PAD):
    header = b"DSE1" + struct.pack("<6i", len(vocab), 2, 4, 8, 256, pad)
    return header + struct.pack(f"<{len(vocab)}i104q", *vocab, *mul, *mod, *off)


PACK = make_pack()


def encode_wire(sequence):
    buf = io.BytesIO()
    for item in sequence:
        if item == "snapshot":
            buf.write(struct.pack("<I", 0xFFFFFFFF))
        elif item == "empty":
            buf.write(struct.pack("<I", 0xFFFFFFFE))
        else:
            packed = array.array("I", item)
            if packed.itemsize != 4:
                raise RuntimeError("expected 4-byte unsigned int array")
            if sys.byteorder == "big":
                packed.byteswap()
            buf.write(struct.pack("<I", len(item)))
            buf.write(packed.tobytes())
    buf.write(struct.pack("<I", 0))
    return buf.getvalue()


def footprint_oracle(sequence, vocab=VOCAB, mul=MUL, mod=MOD, off=OFF, pad=PAD):
    seen = set()
    out = []
    for index, item in enumerate(sequence):
        if item in ("empty", "snapshot"):
            seen.clear()
            continue
        history = [pad, pad, pad] + [vocab[x] if x < len(vocab) else 0 for x in item]
        before = len(seen)
        lookups = 0
        for layer in (0, 1):
            for pos in range(3, len(history)):
                rolling = history[pos] * mul[4 * layer]
                for n in (1, 2, 3):
                    rolling ^= history[pos - n] * mul[4 * layer + n]
                    for h in range(8):
                        c = 24 * layer + (n - 1) * 8 + h
                        row_id = rolling % mod[c] + off[c]
                        seen.add((layer, row_id))
                        lookups += 1
        out.append({
            "index": index,
            "tokens": len(item),
            "lookups": lookups,
            "new_rows": len(seen) - before,
            "unique_rows": len(seen),
        })
    return out


def clock_oracle(seqs, capacity, vocab=VOCAB, mul=MUL, mod=MOD, off=OFF, pad=PAD):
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
        history = [pad, pad, pad] + [vocab[x] if x < len(vocab) else 0 for x in ids]
        for base in range(0, len(ids), 3072):
            for layer in (0, 1):
                queue = {}
                for pos in range(base + 3, min(len(history), base + 3 + 3072)):
                    product = [history[pos - j] * mul[4 * layer + j] for j in range(4)]
                    for n in (2, 3, 4):
                        prefix = product[0] ^ product[1]
                        if n >= 3:
                            prefix ^= product[2]
                        if n >= 4:
                            prefix ^= product[3]
                        for h in range(8):
                            c = 24 * layer + (n - 2) * 8 + h
                            key = (layer, prefix % mod[c] + off[c])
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


@unittest.skipUnless(sys.platform == "linux", "requires Linux")
class EgSize17Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cxx = os.environ.get("CXX", "g++")
        if not shutil.which(cxx):
            raise unittest.SkipTest(f"C++17 compiler unavailable: {cxx}")
        staged = REPO_ROOT / "tools" / "mi50_engram_trace17.cpp"
        cls.tmp = tempfile.TemporaryDirectory(prefix="egsize17t_")
        cls.addClassCleanup(cls.tmp.cleanup)
        work = Path(cls.tmp.name)
        cls.bin = work / "trace17"
        cls.pack_path = work / "engram.bin"
        flags = ["-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pthread"]
        if os.environ.get("UBSAN") == "1":
            flags.extend(["-fsanitize=undefined", "-fno-sanitize-recover=all"])
        if os.environ.get("ASAN") == "1":
            flags.extend(["-fsanitize=address", "-fno-omit-frame-pointer"])
        subprocess.run(
            [
                cxx,
                *flags,
                f"-I{REPO_ROOT / 'engine' / 'src' / 'dsv41_mi50'}",
                f"-I{REPO_ROOT / 'engine' / 'include'}",
                str(staged),
                "-o",
                str(cls.bin),
            ],
            check=True,
        )

    def run_bin(self, wire, args=("--footprint17",), pack=PACK, expected_rc=0, timeout=30):
        self.pack_path.write_bytes(pack)
        res = subprocess.run(
            [str(self.bin), str(self.pack_path), *args],
            input=wire,
            capture_output=True,
            timeout=timeout,
        )
        self.assertEqual(
            res.returncode,
            expected_rc,
            f"args={args} rc={res.returncode} expected={expected_rc} stderr={res.stderr!r}",
        )
        if expected_rc != 0:
            return []
        text = res.stdout.decode("utf-8")
        if not text:
            return []
        self.assertTrue(text.endswith("\n"))
        return [json.loads(line) for line in text.splitlines()]

    def assert_footprint_schema(self, rows):
        for row in rows:
            self.assertEqual(set(row.keys()), FOOTPRINT_KEYS)
            for k, v in row.items():
                self.assertIs(type(v), int, f"{k} must be int")
                self.assertGreaterEqual(v, 0, f"{k} must be non-negative")
            self.assertEqual(row["lookups"], row["tokens"] * 48)
            self.assertLessEqual(row["new_rows"], row["lookups"])
            self.assertLessEqual(row["new_rows"], row["unique_rows"])

    def test_cycles_4_8_15_documents(self):
        rng = random.Random(1214)
        docs = []
        for i in range(15):
            length = 3200 if i in (0, 7, 14) else 140 + 17 * i
            docs.append([rng.randrange(540) for _ in range(length)])

        seq = (
            docs[:4]
            + [docs[0], "empty"]
            + docs[:8]
            + [docs[3], "snapshot"]
            + docs[:15]
            + [docs[14]]
        )
        self.assertLessEqual(len(seq), 64)
        got = self.run_bin(encode_wire(seq))
        expected = footprint_oracle(seq)
        self.assert_footprint_schema(got)
        self.assertEqual(got, expected)

        # Exact repeats inside each cycle must add zero new rows.
        by_index = {r["index"]: r for r in got}
        for repeat_idx in (4, 14, 31):
            self.assertEqual(by_index[repeat_idx]["new_rows"], 0)
        # Reset indices 5 ("empty") and 15 ("snapshot") are omitted from output.
        self.assertNotIn(5, by_index)
        self.assertNotIn(15, by_index)
        # First frame after each reset starts from zero unique rows.
        for after_reset in (6, 16):
            self.assertEqual(by_index[after_reset]["unique_rows"], by_index[after_reset]["new_rows"])

    def test_matches_unlimited_trace_cache(self):
        rng = random.Random(5417)
        a = [rng.randrange(520) for _ in range(3250)]
        b = [rng.randrange(520) for _ in range(410)]
        c = a[:120] + b[:90] + [777, 0, 1]
        seq = [a, b, a, c, "empty", c, b]
        wire = encode_wire(seq)

        fp_rows = self.run_bin(wire, args=("--footprint17",))
        tr_rows = self.run_bin(wire, args=("64",))
        self.assertEqual(len(fp_rows), len(tr_rows))
        self.assert_footprint_schema(fp_rows)

        for fp, tr in zip(fp_rows, tr_rows):
            self.assertEqual(tr["evictions"], 0)
            self.assertEqual(fp["index"], tr["index"])
            self.assertEqual(fp["tokens"], tr["tokens"])
            self.assertEqual(fp["lookups"], tr["hits"] + tr["duplicates"] + tr["misses"])
            self.assertEqual(fp["new_rows"], tr["misses"])
            self.assertEqual(fp["unique_rows"], tr["final"])

    def test_snapshot_and_empty_resets_and_edge_sequences(self):
        doc1 = list(range(120))
        doc2 = [((i * 19 + 7) % 512) for i in range(95)]
        wire_snap = encode_wire([doc1, "snapshot", doc1])

        # Existing Trace retains warm snapshot rows; --footprint17 performs a full reset.
        tr_rows = self.run_bin(wire_snap, args=("1",))
        self.assertEqual(tr_rows[1]["hits"], len(doc1) * 48)
        self.assertEqual(tr_rows[1]["misses"], 0)

        fp_rows = self.run_bin(wire_snap, args=("--footprint17",))
        self.assert_footprint_schema(fp_rows)
        self.assertEqual([r["index"] for r in fp_rows], [0, 2])
        self.assertEqual(fp_rows[1]["new_rows"], fp_rows[0]["unique_rows"])
        self.assertEqual(fp_rows[1]["unique_rows"], fp_rows[0]["unique_rows"])

        # Leading, consecutive, and trailing resets.
        edge_seq = ["empty", "snapshot", doc1, "empty", "snapshot", doc2, doc1, "snapshot"]
        got = self.run_bin(encode_wire(edge_seq))
        self.assert_footprint_schema(got)
        self.assertEqual(got, footprint_oracle(edge_seq))
        self.assertEqual([r["index"] for r in got], [2, 5, 6])

        # Repeated resets must not leak stale bits.
        repeat_seq = []
        for k in range(10):
            repeat_seq.append(doc1 if k % 2 == 0 else doc2)
            repeat_seq.append("snapshot" if k % 2 == 0 else "empty")
        got_rep = self.run_bin(encode_wire(repeat_seq))
        self.assertEqual(got_rep, footprint_oracle(repeat_seq))

    def test_offset_geometries_and_layer_separation(self):
        rng = random.Random(9001)
        docs = [[rng.randrange(520) for _ in range(90)] for _ in range(3)]
        seq = [docs[0], docs[1], docs[0], "empty", docs[2]]
        wire = encode_wire(seq)

        # 1. Contiguous single-span layers (fast path: spans.size() == 1).
        mod_contig = [997 + i * 3 for i in range(48)]
        off_contig = []
        for layer in (0, 1):
            cur = 0
            for c in range(24):
                off_contig.append(cur)
                cur += mod_contig[layer * 24 + c]
        pack_contig = make_pack(mod=mod_contig, off=off_contig)
        self.assertEqual(
            self.run_bin(wire, pack=pack_contig),
            footprint_oracle(seq, mod=mod_contig, off=off_contig),
        )

        # 2. High non-zero base offset (must not allocate from 0).
        base0, base1 = 1_500_000_000, 1_800_000_000
        off_high = [base0 + off_contig[i] for i in range(24)] + [base1 + off_contig[24 + i] for i in range(24)]
        pack_high = make_pack(mod=mod_contig, off=off_high)
        self.assertEqual(
            self.run_bin(wire, pack=pack_high),
            footprint_oracle(seq, mod=mod_contig, off=off_high),
        )

        # 3. Huge sparse gap within a layer (2B gap, tiny total bits -> tiny allocation).
        mod_sparse = [101 + i for i in range(48)]
        off_sparse = []
        for layer in (0, 1):
            for c in range(24):
                off_sparse.append((0 if c < 12 else 2_000_000_000) + c * 1000)
        pack_sparse = make_pack(mod=mod_sparse, off=off_sparse)
        self.assertEqual(
            self.run_bin(wire, pack=pack_sparse),
            footprint_oracle(seq, mod=mod_sparse, off=off_sparse),
        )

        # 4. Unsorted column offsets.
        perm = list(range(24))
        rng.shuffle(perm)
        mod_unsorted = [mod_contig[p] for p in perm] + [mod_contig[24 + p] for p in perm]
        off_unsorted = [off_contig[p] for p in perm] + [off_contig[24 + p] for p in perm]
        pack_unsorted = make_pack(mod=mod_unsorted, off=off_unsorted)
        self.assertEqual(
            self.run_bin(wire, pack=pack_unsorted),
            footprint_oracle(seq, mod=mod_unsorted, off=off_unsorted),
        )

        # 5. Overlapping columns within a layer must deduplicate by (layer, id), matching EgRowCache.
        mod_overlap = [257 + (i % 7) * 13 for i in range(48)]
        off_overlap = [100 + (i % 4) * 50 for i in range(48)]
        pack_overlap = make_pack(mod=mod_overlap, off=off_overlap)
        fp_ov = self.run_bin(wire, args=("--footprint17",), pack=pack_overlap)
        tr_ov = self.run_bin(wire, args=("16",), pack=pack_overlap)
        self.assertEqual(fp_ov, footprint_oracle(seq, mod=mod_overlap, off=off_overlap))
        for fp, tr in zip(fp_ov, tr_ov):
            self.assertEqual(tr["evictions"], 0)
            self.assertEqual(fp["new_rows"], tr["misses"])
            self.assertEqual(fp["unique_rows"], tr["final"])

        # 6. Layer separation + key 0 (id=0 on both layer 0 and layer 1 => exactly 2 unique rows).
        mod_one = [1] * 48
        off_zero = [0] * 48
        pack_zero = make_pack(mod=mod_one, off=off_zero)
        fp_zero = self.run_bin(encode_wire([[0, 1, 2], [3, 4]]), pack=pack_zero)
        self.assertEqual(
            fp_zero,
            [
                {"index": 0, "tokens": 3, "lookups": 144, "new_rows": 2, "unique_rows": 2},
                {"index": 1, "tokens": 2, "lookups": 96, "new_rows": 0, "unique_rows": 2},
            ],
        )

    def test_real_scale_384m_tables_memory(self):
        # Two contiguous tables of 384,000,000 rows each => 768,000,000 bits = 91.55 MiB.
        per_col = 16_000_000
        mod_384m = [per_col] * 48
        off_384m = [per_col * (i % 24) for i in range(48)]
        pack_384m = make_pack(mod=mod_384m, off=off_384m)
        self.pack_path.write_bytes(pack_384m)

        rng = random.Random(2027)
        d0 = [rng.randrange(512) for _ in range(300)]
        d1 = [rng.randrange(512) for _ in range(250)]
        seq = [d0, d1, d0, "snapshot", d1, "empty", d0]
        wire = encode_wire(seq)

        # Spawn directly and collect child's exact ru_maxrss via os.wait4 (KiB on Linux).
        proc = subprocess.Popen(
            [str(self.bin), str(self.pack_path), "--footprint17"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
        try:
            proc.stdin.write(wire)
            proc.stdin.close()
            stdout_data = proc.stdout.read()
            stderr_data = proc.stderr.read()
        finally:
            proc.stdout.close()
            proc.stderr.close()
            _, status, rusage = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(status)
        self.assertEqual(proc.returncode, 0, stderr_data)

        got = [json.loads(line) for line in stdout_data.decode("utf-8").splitlines()]
        self.assert_footprint_schema(got)
        self.assertEqual(got, footprint_oracle(seq, mod=mod_384m, off=off_384m))

        peak_mib = rusage.ru_maxrss / 1024.0
        # Sanitizers add shadow-memory overhead; plain build sits around ~92-105 MiB.
        if os.environ.get("ASAN") != "1" and os.environ.get("UBSAN") != "1":
            self.assertLess(peak_mib, 160.0, f"unexpected peak RSS: {peak_mib:.2f} MiB")

    def test_excessive_and_invalid_inputs(self):
        valid = encode_wire([[2, 3, 11]])

        # Excessive bitset sizes (> 1<<30 bits = 128 MiB) must be rejected before allocation.
        excessive_cases = [
            ([600_000_000] + [1] * 23 + [600_000_000] + [1] * 23, [0] * 48),  # 1.2B bits > 128 MiB
            ([2_147_483_647] + [1] * 47, [0] * 48),  # single layer INT32_MAX (256 MiB)
            ([(1 << 29) + 1] + [1] * 23 + [1 << 29] + [1] * 23, [0] * 48),  # (1<<30) + 1 exact cap+1
        ]
        for mod_bad, off_bad in excessive_cases:
            self.run_bin(valid, args=("--footprint17",), pack=make_pack(mod=mod_bad, off=off_bad), expected_rc=1)

        # Invalid CLI combinations.
        for bad_args in (
            (),
            ("--footprint17", "1"),
            ("--footprint17", "--recent17"),
            ("--recent17", "--footprint17"),
            ("1", "--footprint17"),
            ("--recent17",),
        ):
            self.run_bin(valid, args=bad_args, expected_rc=1)

        # Invalid wire streams in --footprint17 mode.
        for bad_wire in (
            valid[:-1],
            valid + b"\0",
            struct.pack("<I", 0),
            struct.pack("<I", 262145),
            struct.pack("<3I", 1, 1 << 31, 0),
        ):
            self.run_bin(bad_wire, args=("--footprint17",), expected_rc=1)

        # More than 64 frames returns exit code 2 (same parser limit as existing modes).
        too_many = encode_wire([[1]] * 65)
        self.run_bin(too_many, args=("--footprint17",), expected_rc=2)

        # Invalid DSE1 packs.
        header = b"DSE1" + struct.pack("<6i", len(VOCAB), 2, 4, 8, 256, PAD)
        for bad_pack in (
            b"BAD!" + PACK[4:],
            PACK[:-1],
            PACK + b"x",
            header + struct.pack("<i", -1) + PACK[32:],
            PACK[:2076] + struct.pack("<q", 1 << 62) + PACK[2084:],
        ):
            self.run_bin(valid, args=("--footprint17",), pack=bad_pack, expected_rc=1)

    def test_existing_modes_unchanged(self):
        rng = random.Random(37)
        cold = [rng.randrange(513) for _ in range(108)]
        other = [rng.randrange(512) for _ in range(103)]
        boundary = (cold + other) * 15 + [777, 0, 1]
        docs = [cold, cold[:45], other, cold, boundary, "empty", [3] * 130, cold]
        wire = encode_wire(docs)

        for extra_flag in ((), ("--recent17",)):
            rows = self.run_bin(wire, args=(*extra_flag, "1", "2"))
            self.assertEqual(len(rows), 14)
            for size in (1, 2):
                expected = clock_oracle([None if x == "empty" else x for x in docs], (size << 20) // 144)
                got = [(x["hits"], x["duplicates"], x["misses"], x["final"]) for x in rows if x["mib"] == size]
                self.assertEqual(got, expected)
            self.assertTrue(any(x["evictions"] for x in rows))

        valid = encode_wire([[2, 3, 11]])
        for bad_sizes in (("0",), ("4097",), ("1MB",), ("4096", "4096", "1")):
            self.run_bin(valid, args=bad_sizes, expected_rc=1)


if __name__ == "__main__":
    unittest.main()
