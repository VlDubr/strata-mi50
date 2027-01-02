"""Run alongside summary17.py and the published H, I and J results."""
import unittest
from unittest.mock import patch

import overview
import summary17 as summary


class StabilityTests(unittest.TestCase):
    def test_matched_order_and_ties(self):
        pair = summary.paired([10, 20, 40, 100, 8], [11, 20, 12, 200, 8])
        self.assertEqual(pair["positive"], 2)
        self.assertEqual(pair["ties"], 2)
        self.assertEqual(pair["positive_pct"], 40)
        self.assertEqual(pair["median"], 0)
        self.assertAlmostEqual(pair["minimum"], -70)
        self.assertAlmostEqual(pair["maximum"], 100)
        with self.assertRaises(ValueError):
            summary.paired([1], [1, 2])

    def test_passes_and_dispersion(self):
        first = [1, 2, 3, 4, 99]
        second = [2, 4, 6, 8, 198]
        result = summary.describe([first, second], [first])
        self.assertEqual(result["passes"][0]["mad"], 1)
        self.assertEqual(result["pooled"]["waves"], 10)
        self.assertEqual(result["pooled"]["median"], 4)
        self.assertEqual(result["pass_median_change_pct"], 100)
        self.assertEqual(result["pass_pairs_pct"]["positive"], 5)
        self.assertEqual(result["vs_first_pct"]["waves"], 5)
        self.assertEqual(result["vs_first_pct"]["ties"], 5)

    def test_against_overview(self):
        result = summary.report(["p17h", "p17i", "p17j"])
        self.assertEqual((result["checked"], result["total_waves"]), (450, 120))
        for build in result["builds"]:
            ref = overview.decode(build["tag"])
            self.assertEqual(ref["matches"], build["checked"])
            levels = build["levels"]
            self.assertEqual(sum(r["gaps"]["ge100ms"] for r in levels), ref["gaps_100ms"])
            self.assertEqual(max(r["gaps"]["max_ms"] for r in levels), ref["max_gap_ms"])
            for level in levels:
                n = level["n"]
                self.assertEqual(level["checked"], 10*n)
                self.assertEqual(level["stream"]["pooled"]["median"], ref["per_stream"][n])
                self.assertEqual(level["group"]["pooled"]["median"], ref["aggregate"][n])
                if build["tag"] != result["reference"]:
                    self.assertEqual(level["group"]["vs_first_pct"]["waves"], 10)
        self.assertEqual(result["builds"][2]["levels"][0]["stream"]["vs_first_pct"]["positive"], 9)

    def test_single_pass_control(self):
        result = summary.report(["p17base", "p17h"])
        self.assertEqual(result["checked"], 225)
        control, trial = result["builds"]
        for level in control["levels"]:
            self.assertNotIn("pass_pairs_pct", level["stream"])
        for level in trial["levels"]:
            self.assertEqual(level["group"]["vs_first_pct"]["waves"], 5)
            self.assertEqual(level["group"]["pooled"]["waves"], 10)

    def test_invalid_runs(self):
        control = summary.read_pass("p17base")
        for field, value in (("sha256", "0"*64), ("ttft", float("nan")), ("decode", 1.0)):
            trial = summary.read_pass("p17h")
            trial[1, 0]["rows"][0][field] = value
            with self.subTest(field=field), patch.object(summary, "parse", return_value=trial):
                with self.assertRaises(ValueError):
                    summary.read_pass("p17h", control)
        trial.pop((8, 4))
        with patch.object(summary, "parse", return_value=trial), self.assertRaises(ValueError):
            summary.read_pass("p17h", control)


if __name__ == "__main__":
    unittest.main()
