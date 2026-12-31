"""Check the evidence required to compare an oversubscribed MI50 service."""
from copy import deepcopy
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from .mi50_overflow import Bench, compare, digest, long_metrics, measure, prompts, report_metrics, validate
else:
    from mi50_overflow import Bench, compare, digest, long_metrics, measure, prompts, report_metrics, validate


class OverflowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = Path(__file__).resolve().parents[1] / "docs/gfx906-results/20261231-mi50x4-v0247-dsv41-perf9"
        cls.run_data = json.loads((folder / "p9cover.jsonl").read_bytes())
        cls.stagger = json.loads((folder / "p9cstagger.jsonl").read_bytes())
        cls.candidate = json.loads((folder / "p9fover.jsonl").read_bytes())
        cls.mismatch = json.loads((folder / "p9fstagger.jsonl").read_bytes())
        cls.messages = [[dict(role="user", content=t)] for t in prompts("Ridge")]

    def test_compact_prompts_and_capture(self):
        labels = prompts("Ridge", 18, True)
        self.assertEqual(labels[8:], prompts("Ridge", 18)[8:])
        self.assertTrue(all(t.count("Temperature, pressure") == 96 for t in labels[:8]))
        data = deepcopy(self.run_data)
        data.update(seed=18, compact=True)
        for i, (row, text) in enumerate(zip(data["rows"], labels)):
            row["input_hash"] = digest(json.dumps([dict(role="user", content=text)]))
            if i < 8:
                row["timings"]["prompt_n"] = row["usage"]["prompt_tokens"] = 1202
                row["usage"]["total_tokens"] = 1234
        self.assertIn("overflow", compare([data], [data]))
        data["compact"] = False
        with self.assertRaises(RuntimeError):
            compare([data], [data])

    def test_seeded_inputs(self):
        baseline = prompts("Ridge")
        seeded = prompts("Ridge", 0)
        self.assertEqual(seeded, prompts("Ridge", 0))
        self.assertEqual([x.split(" ", 1)[1] for x in seeded], baseline)
        names = {x.split(" ", 1)[0] for x in seeded + prompts("Ridge", 1)}
        self.assertEqual(len(names), 20)
        with self.assertRaisesRegex(RuntimeError, "seed"):
            prompts("Ridge", -1)

    def test_long_times_exclude_late_short_responses(self):
        data = deepcopy(self.run_data)
        last = data["rows"][-1]
        last["seconds"] += 30
        last["end"] += 30
        data["wall"] = last["end"]
        rows = data["rows"][:8]
        data.update(long_metrics(data["rows"]))
        validate(data, self.messages)
        self.assertEqual(data["long_ttft"], sorted(r["ttft"] for r in rows))
        self.assertEqual(data["long_wall"], max(r["end"] for r in rows))
        self.assertLess(data["long_wall"], data["wall"])
        self.assertEqual(data["long_decode"], median(r["decode"] for r in rows))
        self.assertNotEqual(data["long_decode"], data["median_decode"])
        metrics = report_metrics(data)
        self.assertEqual(metrics["short_done_first"], data["rows"][8]["seconds"])
        self.assertEqual(metrics["short_done_last"], last["seconds"])
        self.assertNotEqual(metrics["short_done_last"], data["wall"])
        for key in ("long_wall", "long_decode", "long_ttft"):
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, "long request"):
                validate(dict(data, **{key: 0}), self.messages)

    def test_long_and_short_output_limits(self):
        def resize(row, count):
            usage = row["usage"]
            usage["completion_tokens"] = row["timings"]["predicted_n"] = count
            usage["total_tokens"] = usage["prompt_tokens"] + count

        data = deepcopy(self.run_data)
        data["long_tokens"] = 128
        for row in data["rows"][:8]:
            resize(row, 128)
            row["seconds"] += 96 / row["decode"]
            row["end"] = row["start"] + row["seconds"]
        data["first_long_end"] = min(r["end"] for r in data["rows"][:8])
        data["wall"] = max(r["end"] for r in data["rows"])
        self.assertIn("8 x 128 + 2 x 32", compare([data], [data]))
        self.assertIn("8 x 32", compare([self.run_data], [dict(self.run_data, long_tokens=32)]))
        with self.assertRaisesRegex(RuntimeError, "Different long token limits"):
            compare([self.run_data], [data])
        with self.assertRaisesRegex(RuntimeError, "Invalid long token limit"):
            validate(dict(data, long_tokens=64), self.messages)
        for index, count in ((0, 32), (7, 64), (8, 128), (9, 128)):
            changed = deepcopy(data)
            resize(changed["rows"][index], count)
            with self.subTest(index=index), self.assertRaisesRegex(RuntimeError, f"Incomplete row {index}"):
                validate(changed, self.messages)

    def test_mismatched_reference_fails_before_network(self):
        b = SimpleNamespace(args=SimpleNamespace(reference=True, long_tokens=128),
                            reference={("overflow", 10): self.run_data})
        with self.assertRaisesRegex(RuntimeError, "Different long token limits"):
            measure(b, prompts("Ridge"))

    def test_http_request_limit(self):
        b = Bench.__new__(Bench)
        b.model, b.headers, b.args = self.run_data["model"], {}, SimpleNamespace(port=8095, timeout=1)
        with patch("http.client.HTTPConnection") as http:
            request = http.return_value.request
            request.side_effect = OSError("captured")
            for kwargs, expected in (({}, 32), ({"max_tokens": 128}, 128)):
                with self.assertRaisesRegex(OSError, "captured"):
                    b.ask(0, self.messages[0], None, False, **kwargs)
                self.assertEqual(json.loads(request.call_args.kwargs["body"])["max_tokens"], expected)

    def test_compare_old_and_seeded_groups(self):
        data = deepcopy(self.stagger)
        data.update(prefix="Rose", seed=3)
        for row, text in zip(data["rows"], prompts("Rose", 3)):
            row["input_hash"] = digest(json.dumps([dict(role="user", content=text)]))
        data.update(long_metrics(data["rows"]))
        report = compare([self.run_data, data], [self.candidate, data])
        self.assertIn("1 overflow", report)
        self.assertIn("2 stagger", report)
        self.assertIn("52.558 -> 16.788 s", report)
        self.assertIn("55.427 -> 62.532 s", report)
        self.assertIn("19.959 -> 25.288 tok/s", report)
        for key in ("long_last", "long_median", "long_wall"):
            self.assertGreater(report_metrics(self.candidate)[key], report_metrics(self.run_data)[key])
        with self.assertRaisesRegex(RuntimeError, "Different input_hash"):
            compare([self.stagger], [data])
        with self.assertRaisesRegex(RuntimeError, "Incomplete row"):
            compare([data], [dict(data, seed=4)])

    def test_compare_rejects_bad_pairs(self):
        with self.assertRaisesRegex(RuntimeError, "unpaired"):
            compare([], [])
        with self.assertRaisesRegex(RuntimeError, "unpaired"):
            compare([self.run_data], [self.run_data, self.run_data])
        with self.assertRaisesRegex(RuntimeError, "Different case"):
            compare([self.run_data], [self.stagger])
        with self.assertRaisesRegex(RuntimeError, "Different sha256"):
            compare([self.stagger], [self.mismatch])
        data = deepcopy(self.run_data)
        data["rows"][9]["usage"]["completion_tokens_details"]["reasoning_tokens"] = 1
        with self.assertRaisesRegex(RuntimeError, "Different usage"):
            compare([self.run_data], [data])
        data = deepcopy(self.run_data)
        data["rows"][0]["timings"]["cache_n"] = 1
        with self.assertRaisesRegex(RuntimeError, "Cached"):
            compare([data], [data])

    def test_rejects_impossible_decode_and_usage(self):
        for value in (0, float("inf"), float("nan"), .1):
            data = deepcopy(self.run_data)
            data["rows"][0]["decode"] = value
            with self.subTest(decode=value), self.assertRaises(RuntimeError):
                validate(data, self.messages)
        data = deepcopy(self.run_data)
        data["rows"][-1]["usage"]["total_tokens"] += 1
        with self.assertRaisesRegex(RuntimeError, "Incomplete row"):
            validate(data, self.messages)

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
        data = deepcopy(self.run_data)
        early = data["rows"][8]
        early["ttft"] = (data["overflow"]["at"] - early["start"]) / 2
        data["short_ttft"] = sorted(r["ttft"] for r in data["rows"][8:])
        with self.assertRaisesRegex(RuntimeError, "overlap"):
            validate(data, self.messages)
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
