"""Exercise temporary board limits with four mock sysfs directories."""
from pathlib import Path
import tempfile
import unittest

if __package__:
    from .mi50_prefill_budget import budget, run, WATT
else:
    from mi50_prefill_budget import budget, run, WATT


class PrefillBudgetTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cards = [Path(tmp.name) / str(i) for i in range(4)]
        self.paths = [d / "power1_cap" for d in self.cards]
        for d, p in zip(self.cards, self.paths):
            d.mkdir()
            p.write_text("225000000")
            for i in range(1, 4):
                (d / f"temp{i}_input").write_text("40000")
        self.log = []

    def limits(self):
        return [int(p.read_text()) // WATT for p in self.paths]

    def exercise(self, apply, stop):
        run(self.cards, apply, stop, lambda *args: self.log.append(args))

    def test_hotspot_and_hbm(self):
        self.assertEqual(budget(40, 50, 42), 145 * WATT)
        self.assertEqual(budget(57, 84, 55), 110 * WATT)
        self.assertEqual(budget(80, 84, 55), 100 * WATT)
        self.assertEqual(budget(55, 74, 84), 100 * WATT)
        with self.assertRaises(ValueError):
            budget(40, 0, 40)

    def test_preview_and_preflight(self):
        self.exercise(False, lambda: True)
        self.assertEqual(self.limits(), [225] * 4)
        self.assertEqual(self.log, [("dry-run", 145, 145, 145, 145)])
        self.paths[3].write_text("170000000")
        with self.assertRaises(RuntimeError):
            self.exercise(True, lambda: True)
        self.assertEqual(self.limits(), [225, 225, 225, 170])

    def test_per_card_only_steps_down(self):
        observed = []

        def tick():
            observed.append(self.limits())
            (self.cards[1] / "temp2_input").write_text("88000" if len(observed) == 1 else "65000")
            return len(observed) == 3

        self.exercise(True, tick)
        self.assertEqual(observed, [[145] * 4, [145, 100, 145, 145], [145, 100, 145, 145]])
        self.assertEqual(self.limits(), [225] * 4)
        self.assertEqual(self.log[-1], ("restored",))

    def test_missing_sensor_restores_all(self):
        def tick():
            (self.cards[2] / "temp2_input").unlink()
            return False

        with self.assertRaises(OSError):
            self.exercise(True, tick)
        self.assertEqual(self.limits(), [225] * 4)

    def test_external_change_is_preserved(self):
        def tick():
            self.paths[1].write_text("140000000")
            return False

        with self.assertRaises(RuntimeError):
            self.exercise(True, tick)
        self.assertEqual(self.limits(), [225, 140, 225, 225])
