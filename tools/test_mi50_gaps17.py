"""Exercise SSE gap timing, validation and decode comparison compatibility."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import time
import unittest
from unittest.mock import patch

if __package__:
    from . import mi50_gaps17 as g
    from .mi50_decode_compare import compare, parse
    from .mi50_prompt_batch import receive
else:
    import mi50_gaps17 as g
    from mi50_decode_compare import compare, parse
    from mi50_prompt_batch import receive


ARCHIVED = (Path(__file__).resolve().parents[1] /
            "docs/gfx906-results/20270101-mi50-dsv41-cold16/p16e-decode.jsonl")


class FakeResponse:
    def __init__(self, data=b"", lines=()):
        self.status = 200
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
        time.sleep(.0005)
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


class TestGaps(unittest.TestCase):
    def test_sse_chunk_semantics(self):
        usage = dict(prompt_tokens=36, completion_tokens=3,
                     prompt_tokens_details=dict(cached_tokens=35))
        timings = dict(cache_n=35, prompt_n=1, predicted_n=3)
        lines = [
            b": keepalive\n",
            b"event: message\n",
            b"\n",
            b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n',
            b'data: {"choices":[{"delta":{"content":""}}]}\n',
            b'data: {"choices":[{"delta":{"content":"A"}}]}\n',
            b'data: {"choices":[{"delta":{"reasoning_content":"B"}}]}\n',
            b'data: {"choices":[{"delta":{"content":"C"},"finish_reason":"length"}],'
            b'"usage":' + json.dumps(usage).encode() + b',"timings":' + json.dumps(timings).encode() + b'}\n',
            b'data: {"choices":[],"usage":' + json.dumps(usage).encode() + b'}\n',
            b"data: [DONE]\n",
        ]
        clock = iter([10.0, 10.02, 10.04])
        stamps = []
        self.assertEqual(list(g.content_events(iter(lines), stamps, clock.__next__)), lines)
        self.assertEqual(stamps, [10.0, 10.02, 10.04])
        text, first, last, finish, timing, got_usage = receive(iter(lines))
        self.assertEqual((text, finish, timing["predicted_n"], got_usage["completion_tokens"]),
                         ("ABC", "length", 3, 3))
        self.assertLess(first, last)
        with self.assertRaisesRegex(RuntimeError, "Missing"):
            receive(iter(lines[:-1]))
        secret = b'data: {"error":{"message":"private answer text"}}\n'
        with self.assertRaisesRegex(RuntimeError, "API error in stream") as err:
            receive(iter([secret, b"data: [DONE]\n"]))
        self.assertNotIn("private answer", str(err.exception))
        bad = [lines[-3].replace(b'"cache_n": 35', b'"cache_n": 34'), lines[-2], lines[-1]]
        with self.assertRaisesRegex(RuntimeError, "Conflicting cache"):
            receive(iter(bad))

    def test_gap_metrics(self):
        stamps = [100.0, 103.07, 103.12, 109.26]
        stats = g.gap_metrics(stamps, 3.0)
        self.assertEqual((stats["chunks"], stats["count"], stats["threshold"]), (4, 3, 3.0))
        self.assertAlmostEqual(stats["p50"], 3.07)
        self.assertAlmostEqual(stats["p95"], 6.14)
        self.assertAlmostEqual(stats["p99"], 6.14)
        self.assertAlmostEqual(stats["max"], 6.14)
        self.assertEqual([(e["start"], e["end"]) for e in stats["events"]],
                         [(100.0, 103.07), (103.12, 109.26)])
        self.assertAlmostEqual(stats["events"][0]["gap"], 3.07)
        self.assertAlmostEqual(stats["events"][1]["gap"], 6.14)
        self.assertEqual(len(g.gap_metrics([10.0, 12.5, 13.0], 2.5)["events"]), 1)
        empty = g.gap_metrics([], 1.0)
        self.assertEqual((empty["count"], empty["p50"], empty["p95"], empty["p99"], empty["max"]),
                         (0, 0.0, 0.0, 0.0, 0.0))
        one = g.gap_metrics([5.0], 1.0)
        self.assertEqual((one["count"], one["events"]), (0, []))
        self.assertEqual([g.percentile([1, 2, 3, 4], q) for q in (.50, .95, .99)], [2, 4, 4])

    def test_validation_and_cli(self):
        row = dict(i=3, finish="length",
                   usage=dict(prompt_tokens=36, completion_tokens=4,
                              prompt_tokens_details=dict(cached_tokens=35)),
                   timings=dict(cache_n=35, prompt_n=1, predicted_n=4))
        g.validate_row(row, 4)
        for field, value in (("finish", "stop"),):
            bad = deepcopy(row)
            bad[field] = value
            with self.assertRaisesRegex(RuntimeError, "incomplete generation"):
                g.validate_row(bad, 4)
        for section, field, value in (("usage", "completion_tokens", 3),
                                      ("timings", "predicted_n", 3)):
            bad = deepcopy(row)
            bad[section][field] = value
            with self.assertRaisesRegex(RuntimeError, "incomplete generation"):
                g.validate_row(bad, 4)
        for field, value in (("cache_n", 34), ("prompt_n", 2)):
            bad = deepcopy(row)
            bad["timings"][field] = value
            with self.assertRaisesRegex(RuntimeError, "inconsistent token or cache"):
                g.validate_row(bad, 4)

        args = g.parse_args([])
        self.assertEqual((args.levels, args.repeat, args.tokens, args.port, args.timeout,
                          args.gap_threshold, args.warm), ([1, 2, 4, 8], 3, 128, 8095, 300.0, 0.25, False))
        args = g.parse_args(["--levels", "8", "--repeat", "1", "--tokens", "16", "--port", "9000",
                             "--timeout", "5.5", "--gap-threshold", "1.25", "--warm"])
        self.assertEqual((args.levels, args.repeat, args.tokens, args.port, args.timeout,
                          args.gap_threshold, args.warm), ([8], 1, 16, 9000, 5.5, 1.25, True))
        for argv in (["--timeout", "0"], ["--timeout", "nan"], ["--tokens", "1"],
                     ["--repeat", "0"], ["--levels", "0"], ["--levels", "1", "1"],
                     ["--levels", "17"], ["--gap-threshold", "0"], ["--gap-threshold", "inf"],
                     ["--long", "-1"]):
            with self.subTest(argv=argv):
                with redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as err:
                        g.parse_args(argv)
                self.assertEqual(err.exception.code, 2)

    def test_ask_stamps_and_timeout(self):
        b = g.GapBench.__new__(g.GapBench)
        b.model = "private-model"
        b.headers = {"Authorization": "Bearer private-key", "Content-Type": "application/json"}
        b.args = SimpleNamespace(port=8095, timeout=3.5, tokens=4, gap_threshold=2.5)
        b.clock = iter([10.0, 10.1, 13.2, 13.25]).__next__
        usage = dict(prompt_tokens=36, completion_tokens=4,
                     prompt_tokens_details=dict(cached_tokens=35))
        timings = dict(cache_n=35, prompt_n=1, predicted_n=4)
        lines = [
            b'data: {"choices":[{"delta":{"content":"A"}}]}\n',
            b'data: {"choices":[{"delta":{"reasoning_content":"B"}}]}\n',
            b'data: {"choices":[{"delta":{"content":"C"}}]}\n',
            b'data: {"choices":[{"delta":{"content":"D"},"finish_reason":"length"}],'
            b'"usage":' + json.dumps(usage).encode() + b',"timings":' + json.dumps(timings).encode() + b'}\n',
            b"data: [DONE]\n",
        ]
        with patch("http.client.HTTPConnection") as ctor:
            conn = ctor.return_value
            conn.getresponse.return_value = FakeResponse(lines=lines)
            row, text = b.ask(0, [dict(role="user", content=g.prompt(0))], None, False)
            ctor.assert_called_once_with("127.0.0.1", 8095, timeout=3.5)
            call = conn.request.call_args
            self.assertEqual(call.args, ("POST", "/v1/chat/completions"))
            self.assertEqual(call.kwargs["headers"], b.headers)
            body = json.loads(call.kwargs["body"])
            self.assertEqual(list(body), ["model", "messages", "max_tokens", "stream",
                                          "temperature", "seed", "reasoning_effort", "stream_options"])
            self.assertEqual((body["max_tokens"], body["stream"], body["temperature"],
                              body["seed"], body["reasoning_effort"], body["stream_options"]),
                             (4, True, 0, 42, "none", {"include_usage": True}))
            self.assertEqual(body["messages"], [{"role": "user", "content": g.prompt(0)}])
        self.assertEqual(text, "ABCD")
        self.assertEqual(list(row), ["i", "start", "end", "ttft", "seconds", "decode",
                                     "finish", "usage", "timings", "sha256", "gaps"])
        self.assertEqual(row["gaps"]["count"], 3)
        self.assertAlmostEqual(row["gaps"]["max"], 3.1)
        self.assertEqual([(e["start"], e["end"]) for e in row["gaps"]["events"]], [(10.1, 13.2)])
        self.assertNotIn("private", json.dumps(row))

        with patch("http.client.HTTPConnection") as ctor:
            ctor.return_value.getresponse.return_value = HangingResponse()
            with self.assertRaisesRegex(RuntimeError, "^Request timed out$") as err:
                b.ask(0, [dict(role="user", content=g.prompt(0))], None, False)
            ctor.assert_called_once_with("127.0.0.1", 8095, timeout=3.5)
            self.assertNotIn("private", str(err.exception))

    def test_archived_compatibility(self):
        groups = [json.loads(line) for line in ARCHIVED.read_text(encoding="utf-8").splitlines()]
        source = groups[0]
        for group in groups:
            for row in group["rows"]:
                row["gaps"] = g.gap_metrics([100.0, 101.0, 104.07, 104.12, 110.26], 3.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gaps.jsonl"
            path.write_text("\n".join(json.dumps(group) for group in groups) + "\n", encoding="utf-8")
            parsed = parse(path)
            rows = list(compare(parsed, parsed))
        self.assertEqual([row["n"] for row in rows], [1, 2, 4, 8])
        self.assertEqual(len(parsed), 20)
        self.assertEqual(sum(row["checked"] for row in rows), 75)
        rebuilt = g.make_group(source["model"], source["n"], source["repeat"], deepcopy(source["rows"]))
        self.assertEqual(list(rebuilt), ["model", "n", "repeat", "wall", "total", "aggregate",
                                         "median_decode", "ttft_max", "rows"])
        self.assertEqual((rebuilt["model"], rebuilt["n"], rebuilt["repeat"], rebuilt["total"]),
                         (source["model"], source["n"], source["repeat"], source["total"]))
        for key in ("wall", "aggregate", "median_decode", "ttft_max"):
            self.assertAlmostEqual(rebuilt[key], source[key])

    def test_main_warm_output_and_privacy(self):
        seen = []

        class Server:
            def __init__(self):
                self.calls = []

            def __call__(self, host, port, timeout=None):
                return Connection(self, host, port, timeout)

        class Connection:
            def __init__(self, server, host, port, timeout):
                self.server = server
                self.timeout = timeout
                self.response = None

            def request(self, method, path, body=None, headers=None):
                self.server.calls.append((method, path, self.timeout, body, headers))
                if path == "/v1/models":
                    self.response = FakeResponse(json.dumps({"data": [{"id": "private-model"}]}).encode())
                elif path == "/v1/status":
                    self.response = FakeResponse(json.dumps(
                        {"loaded": True, "activity": {"in_flight": 0}}).encode())
                else:
                    req = json.loads(body)
                    limit = req["max_tokens"]
                    cached = 0 if sum(1 for c in self.server.calls if c[1].endswith("completions")) == 1 else 35
                    usage = dict(prompt_tokens=36, completion_tokens=limit,
                                 prompt_tokens_details=dict(cached_tokens=cached))
                    timings = dict(cache_n=cached, prompt_n=36 - cached, predicted_n=limit)
                    lines = []
                    for k in range(limit):
                        event = dict(choices=[dict(delta=dict(content="x"),
                                                   finish_reason="length" if k == limit - 1 else None)])
                        if k == limit - 1:
                            event.update(usage=usage, timings=timings)
                        lines.append(b"data: " + json.dumps(event).encode() + b"\n")
                    lines.append(b"data: [DONE]\n")
                    self.response = FakeResponse(lines=lines)

            def getresponse(self):
                return self.response

            def close(self):
                pass

        server = Server()
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "dsv41.json"
            config.write_text(json.dumps({"model_name": "private-model", "api_key": "secret-key"}),
                              encoding="utf-8")
            out = io.StringIO()
            with patch("http.client.HTTPConnection", side_effect=server), redirect_stdout(out):
                g.main(["--config", str(config), "--levels", "1", "--repeat", "1",
                        "--tokens", "4", "--warm", "--timeout", "7"])
            output = out.getvalue()
        self.assertNotIn("secret-key", output)
        self.assertNotIn("Task 1", output)
        groups = [json.loads(line) for line in output.splitlines()]
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["model"], "private-model")
        self.assertEqual(set(groups[0]), {"model", "n", "repeat", "wall", "total", "aggregate",
                                          "median_decode", "ttft_max", "rows"})
        posts = [call for call in server.calls if call[1] == "/v1/chat/completions"]
        self.assertEqual([json.loads(call[3])["max_tokens"] for call in posts], [16, 4])
        self.assertEqual([json.loads(call[3])["messages"] for call in posts],
                         [[{"role": "user", "content": g.prompt(0)}]] * 2)
        self.assertTrue(all(call[2] == 7 for call in posts))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.jsonl"
            path.write_text(output, encoding="utf-8")
            parsed = parse(path)
        self.assertEqual(list(parsed), [(1, 0)])
        self.assertEqual(parsed[1, 0]["rows"][0]["usage"]["completion_tokens"], 4)


if __name__ == "__main__":
    unittest.main()
