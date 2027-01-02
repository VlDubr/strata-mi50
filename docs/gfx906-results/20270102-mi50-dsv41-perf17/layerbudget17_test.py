"""Run beside layerbudget17.py and the published perf17 counters."""
from pathlib import Path
import unittest
from unittest.mock import patch

import layerbudget17 as lb

ROOT = Path(lb.tr.__file__).resolve().parent


class Budget(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = lb.report(ROOT)
        cls.cold = ROOT / "p17ka-cold-counters.log"
        cls.lines = cls.cold.read_text(encoding="utf-8").splitlines()
        cls.fixture = next(lb.tr.groups(ROOT / "p17i-counters.log", ("ds4 alloc17",)))
        cls.rec = lb.replay(cls.fixture[6], cls.fixture[2], cls.fixture[3], 0)

    def test_matched_cold_and_distinct_mixed(self):
        out = self.out
        self.assertEqual(sum(out["pinned"]), 25491456000)
        self.assertEqual(out["held_out"], ("cold196608", "cold262040"))
        self.assertEqual([sum(c["H2D"] for c in out["forecast"][n]) for n in out["held_out"]],
                         [632011991040, 849317806080])
        for tag in ("p17i", "p17j", "p17ka-cold"):
            for name, case in out["live"][tag]["cases"].items():
                if tag == "p17i" or name.startswith("cold"):
                    self.assertTrue(all(c["exact"] for c in case["cards"]))
        ka = out["live"]["p17ka-cold"]["cases"]["cold131072"]["cards"]
        self.assertEqual([c["copies"] for c in ka], [10526, 27154, 31962, 22705])
        self.assertEqual([sum(c[k] for c in ka) for k in ("H2D", "copies", "logical", "restores")],
                         [405298391040, 92347, 35145, 6544])
        self.assertEqual(sum(c["early"]["bytes"] for c in ka), 61138759680)
        mixed = out["live"]["p17j"]["cases"]["mix131072"]["cards"]
        self.assertEqual([c["delta"]["H2D"] for c in mixed], [0, 44605440, 0, 12625920])
        with self.assertRaisesRegex(ValueError, "mix131072 GPU1"):
            lb.report(ROOT, strict_mixed=True)

    def test_independent_inputs(self):
        # The solver receives exactly three complete matrices. Reject a
        # fourth trace or a longer sample substituted for any training run.
        with self.assertRaises(ValueError):
            lb.solve([self.rec]*4, 0)
        with self.assertRaises(ValueError):
            lb.solve([self.rec, self.rec, {(0, 24): {"chunks": 64}}], 0)
        _, _, actual, evicted, _, _, samples, _ = self.fixture
        p = next(i for i, (_, line) in enumerate(samples) if line.startswith("ds4 alloc17 "))
        for modified in (samples[:p]+samples[p+1:], samples+[samples[p]]):
            with self.assertRaises(ValueError):
                lb.replay(modified, actual, evicted, 0)
        fewer = [(w, l) for w, l in samples if not l.startswith("ds4 layer17 gpu=0 layer=0 ")]
        with self.assertRaises(ValueError):
            lb.tr.coverage(fewer, 43, 1)

    def test_no_rate_fitting(self):
        active, meta = lb.source_info(self.cold)
        self.assertTrue(active)
        for g, plan in enumerate(self.out["slots"]):
            observed = self.out["live"]["p17ka-cold"]["cases"]["cold131072"]["cards"][g]
            def check(counters, active, subset=meta[0][g]):
                observed_counts = {k: counters[k] for k in lb.tr.ACTUAL}
                return lb.verify(self.rec, g, plan, active, observed_counts, counters["evictions"], subset, "case")
            with self.assertRaises(ValueError):
                check(observed, False)
            logical = dict(observed, copies=observed["logical"])
            self.assertTrue(check(logical, False)["exact"])
            with self.assertRaises(ValueError):
                check(logical, True)
            for k in lb.alloc.COUNTS:
                with self.subTest(gpu=g, field=k), self.assertRaises(ValueError):
                    check(dict(observed, **{k: observed[k]+1}), True)
            for field in (0, 1, 2):
                bad = list(meta[0][g])
                bad[field] += 1
                with self.assertRaises(ValueError):
                    check(observed, True, bad)

    def test_activation_and_early_binding(self):
        def read(lines):
            with patch.object(Path, "read_text", return_value="\n".join(lines)):
                return lb.source_info(self.cold)
        active = next(l for l in self.lines if l.startswith("ds4 filepin17 active="))
        without = [l for l in self.lines if l != active]
        self.assertFalse(read(without)[0])
        self.assertFalse(read(["ds4 filepin17 fallback=1"]+without)[0])
        early = next(l for l in self.lines if l.startswith("ds4 early_restore17 gpu=0"))
        for bad in ([early]+self.lines, [active]+self.lines, ["ds4 filepin17 fallback=1"]+self.lines,
                    [l.replace(early, early.replace("gpu=0", "gpu=1")) for l in self.lines]):
            with self.assertRaises(ValueError):
                read(bad)


if __name__ == "__main__":
    unittest.main()
