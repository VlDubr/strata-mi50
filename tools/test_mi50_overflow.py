"""Check the evidence required to compare an oversubscribed MI50 service."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

if __package__:
    from .mi50_overflow import prompts, validate
else:
    from mi50_overflow import prompts, validate


class OverflowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = Path(__file__).resolve().parents[1] / "docs/gfx906-results/20261231-mi50x4-v0247-dsv41-perf9"
        cls.run_data = json.loads((folder / "p9cover.jsonl").read_bytes())
        cls.stagger = json.loads((folder / "p9cstagger.jsonl").read_bytes())
        cls.messages = [[dict(role="user", content=t)] for t in prompts("Ridge")]

    def test_lead_before_other_long_requests(self):
        messages = [[dict(role="user", content=t)] for t in prompts("Fjord")]
        data = deepcopy(self.stagger)
        validate(data, messages)
        data["rows"][1]["start"] = 0
        with self.assertRaisesRegex(RuntimeError, "stagger"):
            validate(data, messages)

    def test_native_and_visible_slots(self):
        data = deepcopy(self.run_data)
        validate(data, self.messages)
        for key in ("full", "overflow"):
            s = data[key]
            s.update(occupied=8, long_reads=8, outside_slots=s["running"] - 8)
        validate(data, self.messages)
        data["overflow"]["long_reads"] -= 1
        with self.assertRaisesRegex(RuntimeError, "saturation"):
            validate(data, self.messages)

    def test_missing_overlap(self):
        for section, key, value in (("full", "active", 7), ("overflow", "running", 9),
                                    ("full", "at", .01), ("overflow", "at", 90),
                                    ("release", "active", 10), ("overflow", "generated", 1)):
            with self.subTest(section=section, key=key):
                data = deepcopy(self.run_data)
                data[section][key] = value
                with self.assertRaises(RuntimeError):
                    validate(data, self.messages)

    def test_incomplete_or_cached(self):
        for i in (0, 9):
            for field, value in (("input_hash", "wrong"), ("finish", "stop"), ("ttft", -1), ("sha256", "")):
                data = deepcopy(self.run_data)
                data["rows"][i][field] = value
                with self.assertRaises(RuntimeError):
                    validate(data, self.messages)
            data = deepcopy(self.run_data)
            data["rows"][i]["timings"]["cache_n"] = 1
            with self.assertRaisesRegex(RuntimeError, "Cached"):
                validate(data, self.messages)


if __name__ == "__main__":
    unittest.main()
