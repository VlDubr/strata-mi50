"""Verify stream comparisons against the archived four-MI50 runs."""
from copy import deepcopy
from pathlib import Path
import unittest

if __package__:
    from .mi50_ttft_compare import compare, load
else:
    from mi50_ttft_compare import compare, load

ROOT = Path(__file__).resolve().parents[1] / "docs/gfx906-results/20261231-mi50x4-v0247-dsv41-perf7"


class CompareTest(unittest.TestCase):
    def test_matched_runs(self):
        control, candidate = [load([ROOT / file]) for file in ("p7base.jsonl", "p7exact.jsonl")]
        report = compare(control, candidate)
        self.assertIn("118.32% on stream256 row 1", report)
        self.assertIn("TTFT 11.952 -> 12.844 s", report)
        self.assertIn("max gap 10555.9 -> 182.0 ms", report)

    def test_stress(self):
        runs = load([ROOT / "p7stress.jsonl"])
        report = compare(runs, runs)
        self.assertEqual(report.count("  prompt "), 4)
        self.assertEqual(report.count("  reply "), 9)
        self.assertIn("Lowest decode retention 100.00%", report)

    def test_reject_bad_pairs(self):
        runs = load([ROOT / "p7exact.jsonl"])
        for field, value in (("input_hash", "changed"), ("sha256", "changed"),
                             ("max_gap", .01), ("decode", 999), ("after_events", 1)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                other = deepcopy(runs)
                other["stream64"]["rows"][1][field] = value
                compare(runs, other)
        runs["stream64"]["rows"][0]["timings"]["cache_n"] = 1
        with self.assertRaisesRegex(ValueError, "cached"):
            compare(runs, runs)
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            compare(runs, {})


if __name__ == "__main__":
    unittest.main()
