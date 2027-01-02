"""Run beside the patched perf17 scripts with python -B transfers17_test.py.

The fixture changes only J startup metadata. It contains no K measurements.
"""
import io
from pathlib import Path
import unittest
from unittest.mock import patch

import pipeline
import transfers
import waits

ROOT = Path(transfers.__file__).resolve().parent
J = "ds4: reuse plan17 groups=48,64,64,48 bytes=25580666880"
K = (
    (48, 64, 56, 32, 40, 40, 64, 64, 32, 40),
    (64, 72, 80, 48, 56, 64, 48, 64, 72, 64),
    (72, 48, 64, 80, 48, 64, 72, 56, 72, 64),
    (40, 48, 64, 40, 56, 64, 32, 32, 56, 48),
)
BYTES = (5382144000, 7201013760, 7419985920, 5488312320)


def header(plan=K, sizes=BYTES):
    rows = [f"ds4 shadow_layers17 gpu={g} slots={','.join(map(str, counts))} bytes={sizes[g]}"
            for g, counts in enumerate(plan)]
    return rows + [f"ds4: reuse plan17 groups=48,64,64,48 bytes={sum(sizes)}"]


def fixture(lines):
    original = Path.open

    def read(path, *args, **kwargs):
        if path == ROOT / "p17k-counters.log":
            return io.StringIO("\n".join(lines))
        if path.parent == ROOT and path.name.startswith("p17k-") and path.suffix == ".jsonl":
            path = path.with_name("p17j-" + path.name[5:])
        return original(path, *args, **kwargs)
    return patch.object(Path, "open", read)


class LayerTests(unittest.TestCase):
    def test_sizes(self):
        types = ROOT.parent / "20261231-mi50x4-v0247-dsv41-perf3" / "types.txt"
        width = [2*int(gate)+int(down) for _, _, gate, _, down in
                 (line.split() for line in types.read_text(encoding="utf-8").splitlines())]
        self.assertEqual(len(width), 40)
        for g, counts in enumerate(K):
            for i, count in enumerate(counts):
                self.assertEqual(transfers.shadow_bytes(g, (0,)*i + (count,)), width[10*g+i]*count)
            self.assertEqual(transfers.shadow_bytes(g, counts), BYTES[g])

    def test_public_and_synthetic(self):
        for tag in ("p17h", "p17i", "p17j"):
            baseline = [r for r, _ in transfers.contexts(ROOT, tag)]
            self.assertEqual([r["rows"] for r in baseline], [131072, 196608, 262040])
            for row in baseline:
                self.assertEqual(row["live_slots"], (48, 64, 64, 48) if tag == "p17j" else 48)
                self.assertNotIn("requested_group_slots", row)
        log = (ROOT / "p17j-counters.log").read_text(encoding="utf-8")
        self.assertEqual(log.count(J), 1)
        with fixture(log.replace(J, "\n".join(header())).splitlines()):
            self.assertEqual(transfers.report(ROOT, "p17k")["live_slots"], K)
            current = [r for r, _ in transfers.contexts(ROOT, "p17k")]
            self.assertEqual(len(current), 3)
            for row, base, stage in zip(current, baseline, pipeline.contexts(ROOT, "p17k", False)):
                self.assertEqual(row["live_slots"], K)
                self.assertEqual(row["requested_group_slots"], (48, 64, 64, 48))
                self.assertEqual(tuple(row["shadow_bytes_by_gpu"]), BYTES)
                self.assertEqual(row["shadow_bytes"], 25491456000)
                for key in ("actual", "H2D_by_gpu", "evictions_by_gpu", "ttft_s", "rows", "group"):
                    self.assertEqual(row[key], base[key])
                self.assertEqual([c["H2D_full_bytes"] for c in stage["cards"]], base["H2D_by_gpu"])
                cards = waits.report(ROOT, f'p17k:{row["rows"]}')["cards"]
                self.assertEqual(tuple(c["slots"] for c in cards), K)
        with fixture(log.splitlines()):
            self.assertEqual(transfers.report(ROOT, "p17k")["live_slots"], (48, 64, 64, 48))

    def test_invalid_headers(self):
        h = header()
        # Move eight counts from GPU1 to GPU0, keeping total bytes constant.
        over = ((56, *K[0][1:]), (56, *K[1][1:]), *K[2:])
        delta = 8*11_151_360
        invalid = [
            h[:-1], h[-1:], h[1:], h[:1]+h, h+[J], [h[1], h[0], *h[2:]],
            [h[0].replace("48,64,", "48,"), *h[1:]], [h[0].replace("48,64,", "47,65,"), *h[1:]],
            [h[0].replace("48,64,", "56,64,"), *h[1:]], h[:-1]+[J],
            h[:-1]+[h[-1].replace("48,64,", "64,48,")],
            header(over, (BYTES[0]+delta, BYTES[1]-delta, *BYTES[2:])),
        ]
        for i, lines in enumerate(invalid):
            with self.subTest(case=i), fixture(lines), self.assertRaises(ValueError):
                list(transfers.groups(ROOT / "p17k-counters.log"))


if __name__ == "__main__":
    unittest.main()
