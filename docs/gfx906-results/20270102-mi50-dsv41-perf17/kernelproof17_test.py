"""Mutation tests for the published probe logs. Accepts --root like kernelproof17.py."""
import argparse
from pathlib import Path
import unittest
from unittest.mock import patch

import kernelproof17 as kp

ROOT = kp.HERE


class Proof(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = kp.report(ROOT)

    def test_schedules(self):
        for gpu in (1, 2):
            f = self.out[f"p17-fat17l-{gpu}.log"]
            self.assertEqual((f["packets"], f["distinct_n"], f["parity_packets"], f["timed"]), (10, 39, 60, 30))
            for group in ("77-95", "wide"):
                self.assertEqual(f["groups"][group]["both_positive"], 15)
            a = self.out[f"p17-att17l-{gpu}.log"]
            self.assertEqual((a["guarded_per_mode"], a["shapes"], a["timed"]), (31, 11, 33))
            for mode in kp.MODES:
                self.assertLess(a["groups"][mode]["saved_pct"]["maximum"], 0)
        for gpu in (1, 3):
            q = self.out[f"p17-fat17q-{gpu}.log"]
            self.assertEqual((q["timed"], q["comparisons"]), (42, 1050))
            self.assertLess(q["groups"]["all"]["abba_pct"]["maximum"], 0)
            self.assertLess(q["groups"]["all"]["baab_pct"]["maximum"], 0)
            w = self.out[f"p17-waitdnprod17-{gpu}.log"]
            self.assertEqual((w["ready_checks"], w["delayed_checks"], len(w["detail"])), (80, 48, 16))
            self.assertEqual(w["groups"]["ready"]["normalized_pct"]["positive"], 4)
            self.assertEqual(w["groups"]["delayed"]["normalized_pct"]["positive"], 3)
            self.assertEqual(w["groups"]["delay 40 us"]["normalized_pct"]["positive"], 1)

    def test_statistics(self):
        f = self.out["p17-fat17l-1.log"]["groups"]["77-95"]["saved_pct"]
        self.assertEqual((f["minimum"], f["median"], f["maximum"]), (15.618, 27.486, 29.647))
        w = self.out["p17-waitdnprod17-1.log"]["detail"][0]
        self.assertAlmostEqual(w["normalized_pct"], 100*2.963/54.355)
        self.assertNotAlmostEqual(w["normalized_pct"], 100*(1-51.402/54.355))
        if "p17-att17large-1.log" in self.out:
            large = self.out["p17-att17large-1.log"]["groups"]["g4_t256_b2_s15"]["median_ratio_pct"]
            self.assertEqual(large["positive"], 9)
            self.assertAlmostEqual(large["median"], 100*(1-18594.1445/20152.4648))

    def reject(self, family, text):
        path = ROOT / f"p17-{family}-1.log"
        with patch.object(Path, "read_text", return_value=text), self.assertRaises(ValueError):
            kp.audit(path, family, 1)

    def test_truncation_duplicate_and_wrong_device(self):
        for family in kp.PROBES:
            name = f"p17-{family}-1.log"
            if name not in self.out:
                continue
            lines = (ROOT / name).read_text(encoding="utf-8").splitlines()
            for bad in (lines[:-1], lines+lines[:1], lines[:6]+lines[5:6]+lines[7:], lines[1:]):
                with self.subTest(family=family):
                    self.reject(family, "\n".join(bad))
            if family != "att17large":
                with self.assertRaises(ValueError):
                    kp.audit(ROOT / name, family, kp.PROBES[family][1][1])

    def test_malformed_guard_shape_time_and_control(self):
        mutations = {
            "fat17l": [("seed2=2654436615", "seed2=1"), ("77,78,79,80", "77,78,79,81"),
                       ("id=-605559662", "id=-605559681"), ("exact=1", "exact=0"),
                       ("guards=0", "guards=1"), ("rounds=4", "rounds=3"),
                       ("min_pct=", "min_pct=1000"), ("base_packet_ms=", "base_packet_ms=-")],
            "att17l": [("exact=25165824", "exact=25165823"), ("guards=0", "guards=2"),
                       ("t0=0", "t0=1"), ("31 guarded", "30 guarded"),
                       ("median_pct=-17.448", "median_pct=95.000")],
            "fat17q": [("seed=18231", "seed=1"), ("count=2 rows=49", "count=1 rows=49"),
                       ("exact=25", "exact=24"), ("refused=0", "refused=1"),
                       ("guards=0", "guards=1"), ("abba_pct=-92.0473", "abba_pct=nan")],
            "waitdnprod17": [("wins=9/9", "wins=1/9"), ("wins=9/9", "wins=10/9"),
                             ("target_us=40", "target_us=15"), ("ready=80", "ready=79"),
                             ("poll_copy", "poll"), ("test_us=51.402", "test_us=0.000")],
            "att17large": [("+99.46%", "-99.46%"), ("exact=25165824", "exact=1")],
        }
        for family, pairs in mutations.items():
            name = f"p17-{family}-1.log"
            if name not in self.out:
                continue
            text = (ROOT / name).read_text(encoding="utf-8")
            for old, new in pairs:
                with self.subTest(family=family, field=old):
                    self.assertIn(old, text)
                    self.reject(family, text.replace(old, new, 1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--root", type=Path, default=ROOT)
    args, rest = p.parse_known_args()
    ROOT = args.root
    unittest.main(argv=[__file__, *rest])
