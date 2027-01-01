"""Offline checks for the MI50 RAM-slot wear workload: prompts, validation, HTTP and CLI."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

if __package__:
    from . import mi50_wear17 as w
    from .mi50_prompt_batch import digest, receive
else:
    import mi50_wear17 as w
    from mi50_prompt_batch import digest, receive


class WordTokenizer:
    def count(self, text):
        return len(text.split())


class FakeResponse:
    def __init__(self, data=b"", lines=(), status=200):
        self.status = status
        self.data = data
        self.lines = iter(lines)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self.data

    def __iter__(self):
        return self

    def __next__(self):
        return next(self.lines)


class HangingResponse:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __iter__(self):
        return self

    def __next__(self):
        raise TimeoutError("private-timeout-detail")


def sse_lines(prompt_tokens, completion, cached, text="ABCDEFGH"):
    usage = dict(prompt_tokens=prompt_tokens, completion_tokens=completion,
                 prompt_tokens_details=dict(cached_tokens=cached))
    timings = dict(cache_n=cached, prompt_n=prompt_tokens - cached, predicted_n=completion)
    lines = []
    for k in range(completion):
        event = dict(choices=[dict(delta=dict(content=text[k % len(text)]),
                                   finish_reason="length" if k == completion - 1 else None)])
        if k == completion - 1:
            event.update(usage=usage, timings=timings)
        lines.append(b"data: " + json.dumps(event).encode() + b"\n")
    lines.append(b"data: [DONE]\n")
    return lines


def walk_row(cached=0, prompt=1280, tokens=8, finish="length", predicted=None, row_id=7):
    usage = dict(prompt_tokens=prompt, completion_tokens=tokens,
                 prompt_tokens_details=dict(cached_tokens=cached))
    timings = dict(cache_n=cached, prompt_n=prompt - cached, predicted_n=tokens if predicted is None else predicted)
    return dict(id=row_id, start=10.0, end=12.0, ttft=.5, seconds=2.0, decode=1.0, finish=finish,
                cache_n=cached, usage=usage, timings=timings,
                input_hash="a" * 64, sha256="b" * 64)


class WearPromptTest(unittest.TestCase):
    def test_default_prompt_ids_are_distinct_and_sized(self):
        bench = WordTokenizer()
        prompts = [w.make_prompt(bench, "wear17", 0, pid) for pid in range(24)]
        words = [w.first_word("wear17", 0, pid) for pid in range(24)]
        self.assertEqual(len(set(words)), 24)
        for pid, (prompt, target) in enumerate(prompts):
            self.assertIn(target, w.TARGETS)
            self.assertGreaterEqual(target, 1024)
            self.assertLessEqual(target, 1408)
            self.assertTrue(words[pid].isascii() and words[pid].isalpha())
        self.assertTrue(all(bench.count(prompt) == target for prompt, target in prompts))
        self.assertEqual(len({prompt for prompt, _ in prompts}), 24)
        self.assertTrue(all(prompt.startswith(words[i]) for i, (prompt, _) in enumerate(prompts)))

    def test_seed_and_namespace_change_inputs_and_same_id_is_stable(self):
        bench = WordTokenizer()
        base = w.make_prompt(bench, "run1", 7, 5)
        again = w.make_prompt(bench, "run1", 7, 5)
        other_seed = w.make_prompt(bench, "run1", 8, 5)
        other_ns = w.make_prompt(bench, "run2", 7, 5)
        self.assertEqual(base, again)
        self.assertNotEqual(base[0], other_seed[0])
        self.assertNotEqual(base[0], other_ns[0])
        # ID content depends only on ID, seed and namespace, not on the set size.
        self.assertEqual(base, w.make_prompt(bench, "run1", 7, 5))
        words = {w.first_word("run1", 7, pid) for pid in range(24)}
        self.assertEqual(len(words), 24)

    def test_impossible_prompt_sizing_fails_closed(self):
        class FlatTokenizer:
            def count(self, text):
                return 2000

        with self.assertRaisesRegex(RuntimeError, "Cannot fit prompt"):
            w.make_prompt(FlatTokenizer(), "wear17", 0, 0)


class WearValidationTest(unittest.TestCase):
    def test_fresh_and_repeat_validation(self):
        row = walk_row(cached=0)
        w.validate_row(row, 8, fresh=True, target=1280)
        w.validate_row(row, 8, fresh=False, target=1280)
        restored = walk_row(cached=1279)
        w.validate_row(restored, 8, fresh=False, target=1280)
        partial = walk_row(cached=1024)
        w.validate_row(partial, 8, fresh=False, target=1280)
        with self.assertRaisesRegex(RuntimeError, "reused a fresh prompt"):
            w.validate_row(restored, 8, fresh=True, target=1280)
        for cached in (1280, 1290):
            with self.subTest(cached=cached), self.assertRaisesRegex(RuntimeError, "invalid restored prefix"):
                w.validate_row(walk_row(cached=cached), 8, fresh=False, target=1280)

        for changes in (dict(finish="stop"),):
            bad = deepcopy(row)
            bad.update(changes)
            with self.assertRaisesRegex(RuntimeError, "incomplete generation"):
                w.validate_row(bad, 8, fresh=True, target=1280)
        for section, field, value in (("usage", "completion_tokens", 7),
                                      ("timings", "predicted_n", 7)):
            bad = deepcopy(row)
            bad[section][field] = value
            with self.assertRaisesRegex(RuntimeError, "incomplete generation"):
                w.validate_row(bad, 8, fresh=True, target=1280)
        for section, field, value in (("timings", "cache_n", 1),
                                      ("timings", "prompt_n", 1279)):
            bad = deepcopy(row)
            bad[section][field] = value
            with self.assertRaisesRegex(RuntimeError, "inconsistent token or cache"):
                w.validate_row(bad, 8, fresh=False, target=1280)
        short = walk_row(cached=0, prompt=1023)
        with self.assertRaisesRegex(RuntimeError, "invalid prompt length"):
            w.validate_row(short, 8, fresh=True, target=None)
        with self.assertRaisesRegex(RuntimeError, "invalid prompt length"):
            w.validate_row(walk_row(cached=0, prompt=1281), 8, fresh=True, target=1280)

    def test_group_summary_and_absolute_monotonic_times(self):
        a = walk_row(cached=0)
        b = walk_row(cached=0, row_id=8)
        a.update(start=10.0, end=13.0, ttft=.4, decode=4.0)
        b.update(start=11.0, end=15.0, ttft=.7, decode=6.0)
        group = w.make_group("private-model", 1, 2, [7, 8], [a, b])
        self.assertEqual(list(group), ["model", "pass_index", "group", "ids", "n", "wall", "total",
                                       "aggregate", "median_decode", "ttft_max", "rows"])
        self.assertEqual((group["pass_index"], group["group"], group["ids"], group["n"]), (1, 2, [7, 8], 2))
        self.assertAlmostEqual(group["wall"], 5.0)
        self.assertEqual(group["total"], 16)
        self.assertAlmostEqual(group["aggregate"], 16 / 5.0)
        self.assertAlmostEqual(group["median_decode"], 5.0)
        self.assertAlmostEqual(group["ttft_max"], .7)
        self.assertEqual((a["start"], a["end"], b["start"], b["end"]), (10.0, 13.0, 11.0, 15.0))


class FakeServer:
    def __init__(self, *, cached_always=False, hang=False):
        self.cached_always = cached_always
        self.hang = hang
        self.calls = []
        self.sessions = set()
        self.lock = threading.Lock()

    def __call__(self, host, port, timeout=None):
        return FakeConnection(self, host, port, timeout)


class FakeConnection:
    def __init__(self, server, host, port, timeout):
        self.server = server
        self.host = host
        self.port = port
        self.timeout = timeout
        self.response = None

    def request(self, method, path, body=None, headers=None):
        server = self.server
        with server.lock:
            server.calls.append((method, path, self.timeout, body, headers))
        if method == "GET" and path == "/v1/models":
            self.response = FakeResponse(json.dumps({"data": [{"id": "private-model"}]}).encode())
        elif method == "GET" and path == "/v1/status":
            self.response = FakeResponse(json.dumps({"loaded": True, "activity": {"in_flight": 0}}).encode())
        elif method == "POST" and path == "/v1/messages/count_tokens":
            req = json.loads(body)
            content = req["messages"][0]["content"]
            self.response = FakeResponse(json.dumps({"input_tokens": len(content.split())}).encode())
        elif method == "POST" and path == "/v1/chat/completions":
            if server.hang:
                self.response = HangingResponse()
                return
            req = json.loads(body)
            content = req["messages"][0]["content"]
            prompt_tokens = len(content.split())
            limit = req["max_tokens"]
            with server.lock:
                cached = prompt_tokens - 1 if (server.cached_always or content in server.sessions) else 0
                server.sessions.add(content)
            self.response = FakeResponse(lines=sse_lines(prompt_tokens, limit, cached))
        else:
            self.response = FakeResponse(status=404)

    def getresponse(self):
        return self.response

    def close(self):
        pass


class WearHttpTest(unittest.TestCase):
    def test_ask_request_row_and_timeout(self):
        bench = w.WearBench.__new__(w.WearBench)
        bench.model = "private-model"
        bench.headers = {"Authorization": "Bearer private-key", "Content-Type": "application/json"}
        bench.args = SimpleNamespace(port=8095, timeout=3.5, tokens=8)
        messages = [{"role": "user", "content": "private-prompt-content"}]
        lines = sse_lines(1280, 8, 0, "private-answer")
        with patch("http.client.HTTPConnection") as ctor:
            conn = ctor.return_value
            conn.getresponse.return_value = FakeResponse(lines=lines)
            row, text = bench.ask(7, messages, None, False, max_tokens=8, fresh=True, target=1280)
            ctor.assert_called_once_with("127.0.0.1", 8095, timeout=3.5)
            call = conn.request.call_args
            self.assertEqual(call.args, ("POST", "/v1/chat/completions"))
            self.assertEqual(call.kwargs["headers"], bench.headers)
            body = json.loads(call.kwargs["body"])
            self.assertEqual(list(body), ["model", "messages", "max_tokens", "stream",
                                          "temperature", "seed", "reasoning_effort", "stream_options"])
            self.assertEqual((body["model"], body["messages"], body["max_tokens"], body["stream"],
                              body["temperature"], body["seed"], body["reasoning_effort"],
                              body["stream_options"]),
                             ("private-model", messages, 8, True, 0, 42, "none", {"include_usage": True}))
        self.assertEqual(text, "private-answer"[:8])
        self.assertEqual(list(row), ["id", "start", "end", "ttft", "seconds", "decode", "finish",
                                     "cache_n", "usage", "timings", "input_hash", "sha256"])
        self.assertEqual((row["id"], row["finish"], row["cache_n"]), (7, "length", 0))
        self.assertEqual(row["input_hash"], digest(json.dumps(messages)))
        self.assertEqual(row["sha256"], digest(text))
        self.assertLessEqual(row["start"], row["end"])
        self.assertNotIn("private", json.dumps(row))

        restored_lines = sse_lines(1280, 8, 1279, "private-answer")
        with patch("http.client.HTTPConnection") as ctor:
            conn = ctor.return_value
            conn.getresponse.return_value = FakeResponse(lines=restored_lines)
            row, _ = bench.ask(7, messages, None, False, max_tokens=8, fresh=False, target=1280)
            self.assertEqual(row["cache_n"], 1279)
            conn.getresponse.return_value = FakeResponse(lines=sse_lines(1280, 8, 1279))
            with self.assertRaisesRegex(RuntimeError, "reused a fresh prompt"):
                bench.ask(7, messages, None, False, max_tokens=8, fresh=True, target=1280)

        with patch("http.client.HTTPConnection") as ctor:
            ctor.return_value.getresponse.return_value = HangingResponse()
            with self.assertRaisesRegex(RuntimeError, "^Request timed out$") as err:
                bench.ask(7, messages, None, False, max_tokens=8, fresh=True, target=1280)
            ctor.assert_called_once_with("127.0.0.1", 8095, timeout=3.5)
            self.assertNotIn("private", str(err.exception))

        with patch("http.client.HTTPConnection") as ctor:
            ctor.return_value.getresponse.return_value = FakeResponse(
                lines=[b'data: {"error":{"message":"private answer text"}}\n', b"data: [DONE]\n"])
            with self.assertRaisesRegex(RuntimeError, "API error in stream") as err:
                bench.ask(7, messages, None, False, max_tokens=8, fresh=True, target=1280)
            self.assertNotIn("private", str(err.exception))

        with patch("http.client.HTTPConnection") as ctor:
            ctor.return_value.getresponse.return_value = FakeResponse(status=503)
            with self.assertRaisesRegex(RuntimeError, "Row 7 HTTP 503"):
                bench.ask(7, messages, None, False, max_tokens=8, fresh=True, target=1280)

    def test_parse_args_and_cli_errors(self):
        args = w.parse_args([])
        self.assertEqual((args.seed, args.namespace, args.prompts, args.group, args.repeat,
                          args.tokens, args.timeout, args.port, args.ids, args.reprobe),
                         (0, "wear17", 24, 8, 3, 8, 300.0, 8095, None, False))
        self.assertEqual(args.config, Path.home() / "strata-data/config/dsv41.json")
        args = w.parse_args(["--seed", "5", "--namespace", "run2", "--prompts", "20", "--group", "4",
                             "--repeat", "2", "--tokens", "8", "--timeout", "5.5", "--port", "9000",
                             "--ids", "0", "4", "8", "--reprobe"])
        self.assertEqual((args.seed, args.namespace, args.prompts, args.group, args.repeat,
                          args.tokens, args.timeout, args.port, args.ids, args.reprobe),
                         (5, "run2", 20, 4, 2, 8, 5.5, 9000, [0, 4, 8], True))
        for argv in (["--timeout", "0"], ["--timeout", "nan"], ["--timeout", "-1"],
                     ["--prompts", "0"], ["--group", "0"], ["--group", "9"],
                     ["--repeat", "0"], ["--tokens", "0"], ["--ids", "1", "1"],
                     ["--ids", "0", "24"], ["--prompts", "4", "--ids", "4"]):
            with self.subTest(argv=argv):
                with redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as err:
                        w.parse_args(argv)
                self.assertEqual(err.exception.code, 2)


class WearMainTest(unittest.TestCase):
    def make_config(self, tmp):
        config = Path(tmp) / "dsv41.json"
        config.write_text(json.dumps({"model_name": "private-model", "api_key": "secret-key"}),
                          encoding="utf-8")
        return config

    def test_full_workload_output_privacy_and_determinism(self):
        def run(seed="5", namespace="test-ns", prompts="4", group="2", repeat="2"):
            server = FakeServer()
            with tempfile.TemporaryDirectory() as tmp:
                config = self.make_config(tmp)
                out = io.StringIO()
                with patch("http.client.HTTPConnection", side_effect=server), redirect_stdout(out):
                    w.main(["--config", str(config), "--prompts", prompts, "--group", group,
                            "--repeat", repeat, "--seed", seed, "--namespace", namespace,
                            "--timeout", "7"])
            return server, out.getvalue()

        server, output = run()
        self.assertNotIn("secret-key", output)
        self.assertNotIn("private-answer", output)
        self.assertNotIn("field notes", output)
        self.assertNotIn("Write a numbered", output)
        self.assertNotIn("normal normal", output)
        groups = [json.loads(line) for line in output.splitlines()]
        self.assertEqual(len(groups), 4)
        self.assertEqual([(g["pass_index"], g["group"], g["ids"]) for g in groups],
                         [(0, 0, [0, 1]), (0, 1, [2, 3]), (1, 0, [0, 1]), (1, 1, [2, 3])])
        for g in groups:
            self.assertEqual(list(g), ["model", "pass_index", "group", "ids", "n", "wall", "total",
                                       "aggregate", "median_decode", "ttft_max", "rows"])
            self.assertEqual((g["model"], g["n"]), ("private-model", 2))
            self.assertEqual(g["total"], 16)
            starts = [r["start"] for r in g["rows"]]
            ends = [r["end"] for r in g["rows"]]
            self.assertAlmostEqual(g["wall"], max(ends) - min(starts))
            for row, pid in zip(g["rows"], g["ids"]):
                self.assertEqual(list(row), ["id", "start", "end", "ttft", "seconds", "decode",
                                             "finish", "cache_n", "usage", "timings",
                                             "input_hash", "sha256"])
                self.assertEqual(row["id"], pid)
                self.assertEqual(row["finish"], "length")
                self.assertEqual(row["usage"]["completion_tokens"], 8)
                self.assertEqual(row["timings"]["predicted_n"], 8)
                self.assertGreaterEqual(row["usage"]["prompt_tokens"], 1024)
                self.assertIn(row["usage"]["prompt_tokens"], w.TARGETS)
                self.assertEqual(len(row["input_hash"]), 64)
                self.assertEqual(len(row["sha256"]), 64)
                self.assertLessEqual(row["start"], row["end"])
                if g["pass_index"] == 0:
                    self.assertEqual(row["cache_n"], 0)
                    self.assertEqual(row["timings"]["prompt_n"], row["usage"]["prompt_tokens"])
                else:
                    self.assertEqual(row["cache_n"], row["usage"]["prompt_tokens"] - 1)
        methods_paths = {(m, p) for m, p, _, _, _ in server.calls}
        self.assertLessEqual(methods_paths, {("GET", "/v1/models"), ("GET", "/v1/status"),
                                            ("POST", "/v1/messages/count_tokens"),
                                            ("POST", "/v1/chat/completions")})
        self.assertFalse(any(m in ("DELETE", "PUT", "PATCH") for m, *_ in server.calls))
        posts = [c for c in server.calls if c[1] == "/v1/chat/completions"]
        self.assertEqual(len(posts), 8)
        for _, _, timeout, body, headers in posts:
            req = json.loads(body)
            self.assertEqual(timeout, 7)
            self.assertEqual(headers["Authorization"], "Bearer secret-key")
            self.assertEqual((req["max_tokens"], req["temperature"], req["seed"],
                              req["reasoning_effort"], req["stream"]), (8, 0, 42, "none", True))
        counts = [c for c in server.calls if c[1] == "/v1/messages/count_tokens"]
        self.assertGreaterEqual(len(counts), 4)
        for c in counts:
            self.assertEqual(json.loads(c[3])["thinking"], {"type": "disabled"})

        _, output_again = run()
        groups_again = [json.loads(line) for line in output_again.splitlines()]
        for a, b in zip(groups, groups_again):
            self.assertEqual([r["id"] for r in a["rows"]], [r["id"] for r in b["rows"]])
            self.assertEqual([(r["input_hash"], r["sha256"], r["cache_n"]) for r in a["rows"]],
                             [(r["input_hash"], r["sha256"], r["cache_n"]) for r in b["rows"]])

        _, output_other = run(namespace="other-ns")
        other_hashes = [row["input_hash"] for g in map(json.loads, output_other.splitlines())
                        for row in g["rows"]]
        base_hashes = [row["input_hash"] for g in groups for row in g["rows"]]
        self.assertNotEqual(set(base_hashes), set(other_hashes))

    def test_reprobe_same_ids_one_pass_restores_prefix(self):
        def first_run(server):
            with tempfile.TemporaryDirectory() as tmp:
                config = self.make_config(tmp)
                out = io.StringIO()
                with patch("http.client.HTTPConnection", side_effect=server), redirect_stdout(out):
                    w.main(["--config", str(config), "--prompts", "4", "--group", "2",
                            "--repeat", "1", "--seed", "3", "--namespace", "repro"])
            return out.getvalue()

        server1 = FakeServer()
        first = [json.loads(line) for line in first_run(server1).splitlines()]
        rows = {row["id"]: row for group in first for row in group["rows"]}
        self.assertEqual(sorted(rows), [0, 1, 2, 3])

        server2 = FakeServer(cached_always=True)
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            config = self.make_config(tmp)
            with patch("http.client.HTTPConnection", side_effect=server2), redirect_stdout(out):
                # Same IDs, default --prompts, default --repeat: one short pass.
                w.main(["--config", str(config), "--seed", "3", "--namespace", "repro",
                        "--ids", "3", "1", "--reprobe", "--timeout", "7"])
        groups = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(len(groups), 1)
        self.assertEqual((groups[0]["pass_index"], groups[0]["ids"]), (0, [3, 1]))
        self.assertEqual(len(groups[0]["rows"]), 2)
        for row in groups[0]["rows"]:
            self.assertEqual(row["cache_n"], row["usage"]["prompt_tokens"] - 1)
            self.assertEqual(row["input_hash"], rows[row["id"]]["input_hash"])
        posts = [c for c in server2.calls if c[1] == "/v1/chat/completions"]
        self.assertEqual(len(posts), 2)

    def test_timeout_and_unexpected_errors_are_sanitized(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = self.make_config(tmp)
            server = FakeServer(hang=True)
            out = io.StringIO()
            with patch("http.client.HTTPConnection", side_effect=server), redirect_stdout(out):
                with self.assertRaises(SystemExit) as err:
                    w.main(["--config", str(config), "--prompts", "1", "--group", "1",
                            "--repeat", "1", "--seed", "1", "--namespace", "timeout-ns",
                            "--timeout", "5"])
            self.assertEqual(str(err.exception), "Request timed out")
            self.assertEqual(out.getvalue(), "")
            self.assertNotIn("secret-key", str(err.exception))
            self.assertNotIn("field notes", str(err.exception))

            with patch("http.client.HTTPConnection", side_effect=ValueError("private secret prompt")):
                with self.assertRaises(SystemExit) as err:
                    w.main(["--config", str(config), "--prompts", "1", "--group", "1",
                            "--repeat", "1", "--timeout", "5"])
            self.assertEqual(str(err.exception), "Wear measurement failed (ValueError)")
            self.assertNotIn("private", str(err.exception))


if __name__ == "__main__":
    unittest.main()
