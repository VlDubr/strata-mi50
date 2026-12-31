"""Use the archived MI50 prompt groups to exercise cold-run comparisons."""
from copy import deepcopy
from pathlib import Path
import unittest

if __package__:
    from .mi50_tail_compare import compare, load
else:
    from mi50_tail_compare import compare, load

ROOT = Path(__file__).resolve().parents[1] / "docs/gfx906-results/20261231-mi50x4-v0247-dsv41-perf8"


class TailTest(unittest.TestCase):
    def setUp(self):
        self.old = load(ROOT / "p8groupbase.jsonl")
        self.new = load(ROOT / "p8bgroupnew.jsonl")

    def test_ranks_and_repeats(self):
        report = compare(self.old * 2, self.new * 2)
        self.assertIn("6 eight N=8", report)
        self.assertEqual(report.count("penultimate"), 4)
        self.assertEqual(report.count("49.287 -> 53.163 s (+7.87%)"), 2)
        self.assertIn("49.287 -> 60.433 s (+22.62%)", report)
        self.assertIn("51.208 -> 61.670 s", report)
        self.assertIn("16.174 -> 25.607 tok/s", report)

    def test_unpaired(self):
        for other in ([], self.new[1:], self.new[::-1]):
            with self.assertRaises(ValueError):
                compare(self.old, other)
        with self.assertRaises(ValueError):
            compare([], [])

    def test_bad_group(self):
        for field, value in (("model", "other"), ("mode", "serial"), ("repeat", 42),
                             ("n", 4), ("rows", []), ("errors", ["timeout"]), ("wall", 1),
                             ("total", 1), ("ttft_max", 1), ("median_decode", 1)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                other = deepcopy(self.new)
                other[-1][field] = value
                compare(self.old, other)

    def test_bad_answer(self):
        for field, value in (("i", 2), ("finish", "stop"), ("input_hash", "changed"),
                             ("sha256", "changed"), ("ttft", -1), ("seconds", 5),
                             ("end", float("inf")), ("decode", 0.1)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                other = deepcopy(self.new)
                other[-1]["rows"][0][field] = value
                compare(self.old, other)
        row = self.new[0]["rows"][0]
        row["usage"]["completion_tokens_details"]["reasoning_tokens"] = 1
        with self.assertRaisesRegex(ValueError, "different usage"):
            compare(self.old, self.new)
        row["timings"]["cache_n"] = 1
        with self.assertRaisesRegex(ValueError, "cached"):
            compare(self.new, self.new)


if __name__ == "__main__":
    unittest.main()
