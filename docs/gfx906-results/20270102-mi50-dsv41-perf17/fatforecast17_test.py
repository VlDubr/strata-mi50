#!/usr/bin/env python3
"""Offline packet algebra and archive validation tests."""
from collections import Counter
import contextlib
import io
import unittest

if __package__:
    from . import fatforecast17 as f
else:
    import fatforecast17 as f

ROOT = f.tiles.HERE


class Forecast(unittest.TestCase):
    def test_overlap(self):
        for shared in range(10):
            whole = {n: 4 if n < 92 else 3 for n in range(89, 96)}
            whole[92] = shared
            plans = f.packings(whole, f.BANDS[0])
            feasible = [(x, y) for x in range(5) for y in range(4) if x+y <= shared]
            best = max(map(sum, feasible))
            winners = [p for p in feasible if sum(p) == best]
            self.assertEqual([(p[3], p[4]) for p in plans], sorted({min(winners), max(winners)}))

    def test_no_suffix_credit_and_negative_delta(self):
        whole = {77: 1, 78: 1, 79: 1, 80: 1, 1104: 2, 1024: 1, 65: 10, 96: 1}
        h = f.pieces(whole)
        trials = {(i, t): dict(base_packet_ms=20, candidate_packet_ms=21,
                                median_pct=-10, abba_pct=-8, baab_pct=-12)
                  for i in range(5) for t in f.TYPES}
        result = f.estimate(whole, h, trials, f.BANDS[0])
        self.assertEqual([result[k] for k in ("target", "suffix", "direct", "covered")], [6, 2, 4, 4])
        self.assertAlmostEqual(result["paired"], -.002)
        self.assertAlmostEqual(result["separate"], -.001)
        self.assertAlmostEqual(result["mapped"], -.003)
        self.assertAlmostEqual(result["low"], -.0024)
        self.assertAlmostEqual(result["high"], -.0016)
        with self.assertRaises(ValueError):
            f.estimate(whole, h+Counter({77: 1}), trials, f.BANDS[0])

    def test_unmeasured_sizes(self):
        whole = {n: 1 for n in (481, 482, 501, 512, 513, 576, 577, 640, 641, 672, 673, 1023, 1024)}
        trials = {(i, t): dict(base_packet_ms=20, candidate_packet_ms=10,
                                median_pct=50, abba_pct=50, baab_pct=50)
                  for i in f.BANDS[1] for t in f.TYPES}
        r = f.estimate(whole, f.pieces(whole), trials, f.BANDS[1])
        self.assertEqual((r["target"], r["direct"], r["covered"]), (7, 6, 0))
        self.assertEqual(r["paired"], 0)
        self.assertAlmostEqual(r["mapped"], .0175)

    def test_archive_rejections(self):
        lines = (ROOT / "p17-fat17l-1.log").read_text(encoding="utf-8").splitlines()
        for bad in (lines[:-1], lines[1:], lines+lines[-1:], lines[:12]+lines[13:],
                    lines[:11]+lines[10:], lines[:12]+lines[12:13]*2+lines[13:]):
            with self.assertRaises(ValueError):
                f.probe(bad, 1)
        for i, old, new in ((0, "packet=4", "packet=2"), (1, "exact=1", "exact=0"),
                            (1, "seed=1214", "seed=5417"), (12, "guards=0", "guards=1"),
                            (12, "phase=gu", "phase=down"), (12, "662 ", "681 "),
                            (12, "median_pct=+", "median_pct=+999"),
                            (12, "base_packet_ms=", "base_packet_ms=nan"),
                            (12, "seeds=2", "seeds=2 seeds=2")):
            bad = lines.copy()
            self.assertIn(old, bad[i])
            bad[i] = bad[i].replace(old, new)
            with self.assertRaises(ValueError):
                f.probe(bad, 1)
        for g in (0, 2, 3):
            with self.assertRaises(ValueError):
                f.probe(lines, g)

    def test_cold_archives(self):
        hist = f.baseline(ROOT)
        for g, expected in ((1, [(2241, 1804, .9199), (1846, 84, .0483)]),
                            (2, [(2380, 1812, .9851), (1695, 52, .0364)])):
            p = f.probe((ROOT / f"p17-fat17l-{g}.log").read_text(encoding="utf-8").splitlines(), g)
            self.assertEqual(len(p), 30)
            results = [f.estimate(*hist[g], p, group) for group in (*f.BANDS, range(10))]
            for r, (n, grouped, seconds) in zip(results, expected):
                self.assertEqual((r["target"], r["covered"]), (n, grouped))
                self.assertAlmostEqual(r["paired"], seconds, places=4)
            for k, v in results[2].items():
                self.assertAlmostEqual(results[0][k]+results[1][k], v)

    def test_isolated_archive(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            f.isolated(ROOT, f.baseline(ROOT))
        self.assertIn("1 3->4 0/2 0.4946/0.4992 0.6237/0.6311", output.getvalue())
        self.assertIn("2 4->5 1/3 0.0150/0.0169 0.5854/0.6326", output.getvalue())


if __name__ == "__main__":
    unittest.main()
