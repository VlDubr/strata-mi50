"""Exercise decode comparison on actual archived 1214 client records."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

if __package__:
    from .mi50_decode_compare import compare, parse
else:
    from mi50_decode_compare import compare, parse


RUN = Path(__file__).resolve().parents[1] / "docs/gfx906-results/20261231-mi50x4-v0247-dsv41-perf10/p10-decode.jsonl"


class Compare(unittest.TestCase):
    def setUp(self):
        self.base = parse(RUN)
        self.new = deepcopy(self.base)

    def test_matched(self):
        rows = list(compare(self.base, self.new))
        self.assertEqual([r["n"] for r in rows], [1, 2, 4, 8])
        self.assertEqual(sum(r["checked"] for r in rows), 45)
        self.assertAlmostEqual(rows[0]["median_decode"]["before"], 32.25, places=2)
        self.assertAlmostEqual(rows[-1]["aggregate"]["after"], 166.01, places=2)
        self.assertEqual(rows[-1]["aggregate"]["change_pct"], 0)

    def test_mismatch(self):
        last = self.new[8, 2]["rows"][-1]
        last["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "different answer"):
            list(compare(self.base, self.new))
        last["usage"]["prompt_tokens_details"]["cached_tokens"] = 0
        with self.assertRaisesRegex(ValueError, "different tokens"):
            list(compare(self.base, self.new))
        self.new.pop((8, 2))
        with self.assertRaisesRegex(ValueError, "coverage"):
            list(compare(self.base, self.new))
        with self.assertRaisesRegex(ValueError, "missing samples"):
            list(compare(self.new, self.new))

    def test_corrupted_capture(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "rows.jsonl"
            sample = self.new[1, 0]
            path.write_text((json.dumps(sample) + "\n") * 2)
            with self.assertRaisesRegex(ValueError, "invalid group"):
                parse(path)
            sample["aggregate"] *= 1.01
            path.write_text(json.dumps(sample))
            with self.assertRaisesRegex(ValueError, "invalid timing"):
                parse(path)
            sample["rows"][0]["finish"] = "stop"
            path.write_text(json.dumps(sample))
            with self.assertRaisesRegex(ValueError, "incomplete output"):
                parse(path)
