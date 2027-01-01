#!/usr/bin/env python3
"""Offline checks for the MI50 quality report and local HTTP contract."""
import io
import json
import re
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

if __package__:
    from . import mi50_quality16 as q
else:
    import mi50_quality16 as q


def count(prompt):
    # Synthetic chat template and one token per padding unit.
    return 9 + len(prompt.replace(" x", "x"))


class QualityTest(unittest.TestCase):
    def setUp(self):
        config = dict(model_name="private-model", api_key="private-key")
        args = SimpleNamespace(config=SimpleNamespace(read_text=lambda **kw: json.dumps(config)),
                               reference=None, port=8095, timeout=3600)
        self.bench = q.QualityBench(args)
        self.cache = self.drift = 0
        self.finish, self.override = "stop", None
        self.prompts, self.counted = [], []
        self.answers = {prompt: expected for _, prompt, expected in q.SHORT}
        http = patch("http.client.HTTPConnection")
        self.addCleanup(http.stop)
        conn = http.start().return_value
        conn.request.side_effect = self.request
        conn.getresponse.side_effect = lambda: self.response

    def request(self, method, path, body=None, headers=None):
        self.assertEqual(headers["Authorization"], "Bearer private-key")
        if method == "GET":
            obj = {"/v1/models": {"data": [{"id": self.bench.model}]},
                   "/v1/status": {"loaded": True, "activity": {"in_flight": 0}}}[path]
            data = json.dumps(obj)
        else:
            req = json.loads(body)
            prompt = req["messages"][0]["content"]
            if path == "/v1/messages/count_tokens":
                self.assertEqual(req["thinking"], {"type": "disabled"})
                self.counted.append(prompt)
                data = json.dumps({"input_tokens": count(prompt)})
            else:
                self.assertEqual(path, "/v1/chat/completions")
                self.assertEqual(req["reasoning_effort"], "none")
                self.assertTrue(req["stream"] and req["stream_options"]["include_usage"])
                self.assertEqual(req["temperature"], 0)
                self.prompts.append(prompt)
                if prompt in self.answers:
                    answer = self.answers[prompt].upper()
                else:
                    a, b, c = re.findall(r"K[0-9]{6}", prompt)
                    answer = f"{b} {c} {a}"
                n = count(prompt) + self.drift
                event = dict(choices=[dict(delta=dict(content=self.override or answer), finish_reason=self.finish)],
                             usage=dict(prompt_tokens=n, completion_tokens=1, private="private-extra",
                                        prompt_tokens_details=dict(cached_tokens=self.cache)),
                             timings=dict(prompt_n=n - self.cache, cache_n=self.cache))
                data = "data: " + json.dumps(event) + "\n\ndata: [DONE]\n"
        self.response = io.BytesIO(data.encode())
        self.response.status = 200

    def test_short(self):
        report = q.run(self.bench)
        self.assertEqual((report["correct"], report["total"]), (15, 15))
        self.assertEqual(len(set(self.prompts)), 15)
        self.assertNotIn("private", json.dumps(report))
        self.assertFalse(self.counted)
        self.finish = "length"
        self.assertEqual(q.run(self.bench)["correct"], 0)

    def test_exact_context_and_positions(self):
        for size in q.SIZES:
            with self.subTest(size=size):
                row = q.run(self.bench, size, "Seabird")["rows"][0]
                self.assertTrue(row["correct"])
                self.assertEqual(row["correct_positions"], 3)
                prompt = self.prompts[-1]
                self.assertEqual(prompt, self.counted[-1])
                self.assertEqual(count(prompt), size)
                b, c, a = row["expected_codes"]
                self.assertEqual(len({a, b, c}), 3)
                for code, position in zip((a, b, c), (0, 0.5, 1)):
                    self.assertEqual(prompt.count(code), 1)
                    self.assertAlmostEqual(prompt.index(code) / len(prompt), position, delta=0.01)

    def test_unsuitable_measurements(self):
        for self.cache, self.drift in ((1, 0), (0, -1)):
            with self.assertRaisesRegex(RuntimeError, "context or cache"):
                q.run(self.bench, 131072, "Seabird")

    def test_side_requests(self):
        for _, prompt, expected in q.SIDE_CASES:
            self.answers[prompt] = expected
        future = Mock()
        future.done.return_value = False
        progress = [None, dict(prompt_read=34000, prompt_total=131072, reused=42),
                    dict(prompt_read=35000, prompt_total=196608, reused=0),
                    dict(prompt_read=36000, prompt_total=131072, reused=0),
                    dict(prompt_read=101000, prompt_total=131072, reused=0)]
        with patch.object(self.bench, "get", side_effect=[{"live": row} for row in progress]), \
                patch.object(q.time, "sleep"):
            rows = q.inject(self.bench, future, 131072)
        self.assertEqual([r["at_read"] for r in rows], [36000, 101000])
        self.assertTrue(all(r["correct"] and r["finished_before_long"] for r in rows))
        self.assertNotIn("private", json.dumps(rows))
        future.done.return_value = True
        with self.assertRaisesRegex(RuntimeError, "Missed"):
            q.inject(self.bench, future, 131072)
        with self.assertRaisesRegex(RuntimeError, "Interleaving"):
            q.run(self.bench, interleave=True)

    def test_incorrect_order_and_redaction(self):
        _, (b, c, a) = q.long_case(count, 131072, "Seabird")
        self.override = f"{a} {b} {c}"
        row = q.run(self.bench, 131072, "Seabird")["rows"][0]
        self.assertFalse(row["correct"])
        self.assertEqual(row["correct_positions"], 0)
        self.override = "private content K123456"
        for report in (q.run(self.bench), q.run(self.bench, 131072, "Seabird")):
            self.assertEqual(report["correct"], 0)
            self.assertNotIn("private", json.dumps(report))
            self.assertNotIn("K123456", json.dumps(report))


if __name__ == "__main__":
    unittest.main()
