#!/usr/bin/env python3
"""Offline checks for the MI50 side-burst stress workload and CLI."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import re
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

if __package__:
    from . import mi50_sidestress17 as s
    from .mi50_prompt_batch import digest
else:
    import mi50_sidestress17 as s
    from mi50_prompt_batch import digest


def count(prompt):
    return 9 + len(prompt.replace(" x", "x"))


class FakeBench:
    def __init__(self, progress, *, block_long=True, timeout=3600):
        self.args = SimpleNamespace(timeout=timeout)
        self.model = "private-model"
        self.lock = threading.Lock()
        self.progress = iter(progress)
        self.last = dict(state="reading", prompt_read=0, prompt_total=s.SIZE, reused=0)
        self.block_long = block_long
        self.release_long = threading.Event()
        self.calls = []
        self.long_prompt = None
        self.side_seen = 0
        self.active_sides = 0
        self.overlap = {}
        self.side = {prompt: (i, name, expected)
                     for i, (name, prompt, expected) in enumerate(s.SIDE_CASES)}
        self.burst_of = {}
        self.barriers = []
        offset = 0
        for index, clients in enumerate(s.BURSTS):
            self.barriers.append(threading.Barrier(clients))
            for j in range(clients):
                self.burst_of[offset + j] = index
            offset += clients
        self.side_override = {}
        self.side_finish = {}
        self.side_cache = {}
        self.side_hash = {}
        self.side_error = {}
        self.long_override = None
        self.long_cache = 0
        self.long_tokens_delta = 0

    def count(self, prompt):
        return count(prompt)

    def get(self, name):
        if name == "models":
            return {"data": [{"id": self.model}]}
        if name == "status":
            return {"loaded": True, "activity": {"in_flight": 0}}
        if name == "metrics":
            with self.lock:
                try:
                    self.last = next(self.progress)
                except StopIteration:
                    pass
                return {"live": self.last}
        raise RuntimeError("Unexpected GET")

    def active(self):
        return 0

    def ask(self, i, messages, barrier, cancel, *, max_tokens=32):
        prompt = messages[0]["content"]
        with self.lock:
            self.calls.append((prompt, max_tokens))
        if prompt in self.side:
            index, name, expected = self.side[prompt]
            burst = self.burst_of[index]
            with self.lock:
                self.active_sides += 1
                self.overlap[burst] = max(self.overlap.get(burst, 0), self.active_sides)
            try:
                self.barriers[burst].wait(timeout=2)
                if name in self.side_error:
                    self.release_long.set()
                    raise self.side_error[name]
                with self.lock:
                    self.side_seen += 1
                    if self.side_seen == len(s.SIDE_CASES):
                        self.release_long.set()
                if name in self.side_cache or name in self.side_hash:
                    self.release_long.set()
                text = self.side_override.get(name, expected.upper())
                tokens = self.count(prompt)
                cache = self.side_cache.get(name, 0)
                row = dict(i=0, start=1.0, end=2.0,
                           ttft=0.1 + index * 0.01, seconds=0.5 + index * 0.01,
                           finish=self.side_finish.get(name, "stop"),
                           usage=dict(prompt_tokens=tokens, completion_tokens=1,
                                      private="private-extra"),
                           timings=dict(prompt_n=tokens - cache, cache_n=cache),
                           input_hash=self.side_hash.get(name, digest(json.dumps(messages))),
                           sha256=digest(text))
                return row, text
            finally:
                with self.lock:
                    self.active_sides -= 1
        self.long_prompt = prompt
        if self.block_long:
            self.release_long.wait(timeout=5)
        if self.long_override is not None:
            text = self.long_override
        else:
            a, b, c = re.findall(r"K[0-9]{6}", prompt)
            text = f"{b} {c} {a}"
        tokens = self.count(prompt) + self.long_tokens_delta
        row = dict(i=0, start=1.0, end=2.0, ttft=0.2, seconds=1.5, finish="stop",
                   usage=dict(prompt_tokens=tokens, completion_tokens=max(1, len(text.split())),
                              private="private-extra"),
                   timings=dict(prompt_n=tokens - self.long_cache, cache_n=self.long_cache),
                   input_hash=digest(json.dumps(messages)), sha256=digest(text))
        return row, text


def live(read, total=s.SIZE, reused=0, state="reading"):
    return dict(state=state, prompt_read=read, prompt_total=total, reused=reused)


class SidestressTest(unittest.TestCase):
    def make_bench(self, progress, **kw):
        bench = FakeBench(progress, **kw)
        self.addCleanup(bench.release_long.set)
        return bench

    def test_cases_and_long_case(self):
        self.assertEqual(len(s.SIDE_CASES), 14)
        self.assertEqual(sum(s.BURSTS), 14)
        names = [name for name, _, _ in s.SIDE_CASES]
        words = [prompt.split()[0] for _, prompt, _ in s.SIDE_CASES]
        prompts = [prompt for _, prompt, _ in s.SIDE_CASES]
        answers = [answer for _, _, answer in s.SIDE_CASES]
        self.assertEqual((len(set(names)), len(set(words)), len(set(prompts)), len(set(answers))),
                         (14, 14, 14, 14))
        for _, prompt, expected in s.SIDE_CASES:
            match = re.search(r"what is (\d+) \+ (\d+)\?", prompt)
            self.assertIsNotNone(match)
            self.assertEqual(int(match.group(1)) + int(match.group(2)), int(expected))

        prompt, expected = s.long_case(count, s.SIZE, "Seabird")
        self.assertEqual(count(prompt), s.SIZE)
        codes = re.findall(r"K[0-9]{6}", prompt)
        self.assertEqual((len(codes), len(set(codes))), (3, 3))
        self.assertEqual(expected, [codes[1], codes[2], codes[0]])
        for code in codes:
            self.assertEqual(prompt.count(code), 1)
        with self.assertRaisesRegex(RuntimeError, "Invalid size or first word"):
            s.long_case(count, 131072, "Seabird")
        with self.assertRaisesRegex(RuntimeError, "Invalid size or first word"):
            s.long_case(count, s.SIZE, "not a word")

    def test_row_validation(self):
        row = dict(input_hash=s.input_hash("prompt"), sha256=digest("answer"),
                   cache_n=0, prompt_tokens=5, completion_tokens=1, finish="stop")
        s.validate_row(row, "prompt")
        s.validate_row({**row, "finish": "length"}, "prompt")
        for changes, message in (({"input_hash": "0" * 64}, "Invalid input hash"),
                                 ({"sha256": "x"}, "Invalid response hash"),
                                 ({"cache_n": 1}, "cache hit"),
                                 ({"prompt_tokens": 0}, "Incomplete response"),
                                 ({"completion_tokens": 0}, "Incomplete response"),
                                 ({"finish": "error"}, "Incomplete response")):
            with self.subTest(changes=changes), self.assertRaisesRegex(RuntimeError, message):
                s.validate_row({**row, **changes}, "prompt")

    def test_correct_run_and_all_arrivals(self):
        bench = self.make_bench([
            live(0),
            live(20000, reused=3),
            live(20000, total=131072),
            live(20000, state="generating"),
            live(14000),
            live(27000),
            live(40000),
        ])
        with patch.object(s.time, "sleep"):
            report = s.run(bench, s.SIZE, "Seabird")
        self.assertEqual(set(report), {"suite", "model_sha256", "size", "correct", "total",
                                       "long", "bursts", "side_requests"})
        self.assertEqual((report["suite"], report["size"], report["correct"], report["total"]),
                         ("sidestress17", s.SIZE, 15, 15))
        self.assertEqual(len(report["side_requests"]), 14)
        self.assertEqual([b["n"] for b in report["bursts"]], [2, 4, 8])
        self.assertEqual([b["target"] for b in report["bursts"]], [13108, 26215, 39322])
        self.assertEqual([b["at_read"] for b in report["bursts"]], [14000, 27000, 40000])
        self.assertEqual(bench.overlap, {0: 2, 1: 4, 2: 8})
        self.assertEqual([row["case"] for row in report["side_requests"]],
                         [f"side{i}" for i in range(1, 15)])
        for row in report["side_requests"]:
            self.assertTrue(row["correct"])
            self.assertEqual((row["finish"], row["cache_n"]), ("stop", 0))
            self.assertEqual(len(row["input_hash"]), 64)
            self.assertEqual(len(row["sha256"]), 64)
            self.assertGreater(row["prompt_tokens"], 0)
            self.assertGreater(row["ttft"], 0)
            self.assertGreaterEqual(row["seconds"], row["ttft"])
            self.assertEqual(row["at_read"], report["bursts"][row["burst"]]["at_read"])
            self.assertEqual(row["finished_before_long"],
                             report["bursts"][row["burst"]]["finished_before_long"])
        self.assertTrue(report["bursts"][0]["finished_before_long"])
        self.assertTrue(report["bursts"][1]["finished_before_long"])
        for burst in report["bursts"]:
            self.assertGreaterEqual(burst["seconds"], 0)
            self.assertGreater(burst["ttft_max"], 0)
            self.assertEqual(burst["correct"], burst["n"])

        long = report["long"]
        self.assertTrue(long["correct"])
        self.assertEqual((long["prompt_tokens"], long["cache_n"], long["finish"]),
                         (s.SIZE, 0, "stop"))
        self.assertEqual((long["correct_positions"], len(long["expected_codes"])), (3, 3))
        self.assertEqual(long["received_codes"], long["expected_codes"])
        self.assertEqual(bench.count(bench.long_prompt), s.SIZE)
        for code in long["expected_codes"]:
            self.assertEqual(bench.long_prompt.count(code), 1)

        side_limits = [limit for prompt, limit in bench.calls if prompt in bench.side]
        self.assertEqual(len(side_limits), 14)
        self.assertTrue(all(limit <= 32 for limit in side_limits))
        output = json.dumps(report)
        for secret in ("private", "Seabird", "check. Request", "shipping log"):
            self.assertNotIn(secret, output)

    def test_slow_previous_burst_postpones_next(self):
        bench = self.make_bench([live(14000), live(45000)])
        with patch.object(s.time, "sleep"):
            report = s.run(bench, s.SIZE, "Seabird")
        self.assertEqual((report["correct"], report["total"]), (15, 15))
        self.assertEqual([b["target"] for b in report["bursts"]], [13108, 26215, 39322])
        self.assertEqual([b["at_read"] for b in report["bursts"]], [14000, 45000, 45000])
        self.assertEqual([b["n"] for b in report["bursts"]], [2, 4, 8])
        self.assertEqual(len(report["side_requests"]), 14)

    def test_missed_intervals_and_timeout(self):
        bench = self.make_bench([live(0)])
        future = Mock()
        future.done.return_value = True
        future.result.return_value = None
        with self.assertRaisesRegex(RuntimeError, "Missed the requested prefill interval"):
            s.inject(bench, future, s.SIZE)

        class FirstBurstFuture:
            def done(self):
                return bench.side_seen >= 2

            def result(self):
                return None

        bench = self.make_bench([live(14000)])
        with patch.object(s.time, "sleep"):
            with self.assertRaisesRegex(RuntimeError, "Missed the requested prefill interval"):
                s.inject(bench, FirstBurstFuture(), s.SIZE)
        self.assertEqual(bench.side_seen, 2)

        bench = self.make_bench([live(0)], timeout=10)
        future = Mock()
        future.done.return_value = False
        with patch.object(s.time, "sleep"), \
                patch.object(s.time, "monotonic", side_effect=[0.0, 0.0, 11.0]):
            with self.assertRaisesRegex(RuntimeError, "No prefill progress before timeout"):
                s.inject(bench, future, s.SIZE)

    def test_bad_results_cross_requests_and_redaction(self):
        bench = self.make_bench([live(45000)])
        bench.side_override["side1"] = "private side answer"
        bench.side_override["side2"] = s.SIDE_CASES[3][2].upper()
        bench.side_finish["side3"] = "length"
        bench.long_override = "private content ZZZZZZ"
        with patch.object(s.time, "sleep"):
            report = s.run(bench, s.SIZE, "Seabird")
        rows = {row["case"]: row for row in report["side_requests"]}
        self.assertFalse(rows["side1"]["correct"])
        self.assertFalse(rows["side2"]["correct"])
        self.assertEqual(rows["side3"]["finish"], "length")
        self.assertFalse(rows["side3"]["correct"])
        self.assertTrue(rows["side4"]["correct"])
        self.assertEqual(sum(rows[name]["correct"] for name in rows), 11)
        self.assertFalse(report["long"]["correct"])
        self.assertEqual((report["long"]["received_codes"],
                          report["long"]["correct_positions"]), ([], 0))
        self.assertEqual((report["correct"], report["total"]), (11, 15))
        output = json.dumps(report)
        for secret in ("private", "ZZZZZZ", "side answer", "check. Request"):
            self.assertNotIn(secret, output)

    def test_errors_are_rejected(self):
        bench = self.make_bench([live(45000)])
        bench.side_error["side1"] = TimeoutError("private timeout detail")
        with patch.object(s.time, "sleep"):
            with self.assertRaisesRegex(RuntimeError, "^Side request timed out$") as err:
                s.run(bench, s.SIZE, "Seabird")
        self.assertNotIn("private", str(err.exception))

        bench = self.make_bench([live(45000)])
        bench.side_cache["side1"] = 1
        with patch.object(s.time, "sleep"):
            with self.assertRaisesRegex(RuntimeError, "Invalid prompt cache hit"):
                s.run(bench, s.SIZE, "Seabird")

        bench = self.make_bench([live(45000)])
        bench.side_hash["side1"] = "0" * 64
        with patch.object(s.time, "sleep"):
            with self.assertRaisesRegex(RuntimeError, "Invalid input hash"):
                s.run(bench, s.SIZE, "Seabird")

        bench = self.make_bench([live(0)], block_long=False)
        bench.long_tokens_delta = 1
        real_sleep = time.sleep
        with patch.object(s.time, "sleep") as sleep:
            sleep.side_effect = lambda _: real_sleep(0.001)
            with self.assertRaisesRegex(RuntimeError, "Invalid long context or cache hit"):
                s.run(bench, s.SIZE, "Seabird")

    def test_parse_args_and_cli_output(self):
        args = s.parse_args(["--size", "65536", "--word", "Seabird", "--port", "9000",
                             "--timeout", "5.5"])
        self.assertEqual((args.size, args.word, args.port, args.timeout, args.reference),
                         (s.SIZE, "Seabird", 9000, 5.5, None))
        self.assertEqual(args.config, Path.home() / "strata-data/config/dsv41.json")
        for argv in ([], ["--word", "Seabird"], ["--size", "65536"],
                     ["--size", "131072", "--word", "Seabird"],
                     ["--size", "65536", "--word", "Seabird", "--timeout", "0"],
                     ["--size", "65536", "--word", "Seabird", "--timeout", "nan"]):
            with self.subTest(argv=argv):
                with redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as err:
                        s.parse_args(argv)
                self.assertEqual(err.exception.code, 2)

        bench = self.make_bench([live(45000)])

        def quality_bench(parsed):
            bench.args = parsed
            return bench

        out = io.StringIO()
        with patch.object(s.q, "QualityBench", quality_bench), \
                patch.object(s.time, "sleep"), redirect_stdout(out):
            s.main(["--size", "65536", "--word", "Seabird", "--port", "9000",
                    "--timeout", "7", "--config", "ignored.json"])
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 1)
        report = json.loads(lines[0])
        self.assertEqual((report["total"], report["correct"]), (15, 15))
        self.assertEqual((bench.args.port, bench.args.timeout), (9000, 7.0))
        self.assertNotIn("private", out.getvalue())

        bench = self.make_bench([live(45000)])
        bench.side_error["side1"] = TimeoutError("private timeout detail")
        out = io.StringIO()

        def failing_bench(parsed):
            bench.args = parsed
            return bench

        with patch.object(s.q, "QualityBench", failing_bench), \
                patch.object(s.time, "sleep"), redirect_stdout(out):
            with self.assertRaises(SystemExit) as err:
                s.main(["--size", "65536", "--word", "Seabird", "--timeout", "7"])
        self.assertEqual(str(err.exception), "Side request timed out")
        self.assertEqual(out.getvalue(), "")
        self.assertNotIn("private", str(err.exception))


if __name__ == "__main__":
    unittest.main()
