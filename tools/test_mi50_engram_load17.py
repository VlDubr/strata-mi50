"""Offline checks for the serial synthetic Engram load client."""
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import mi50_engram_load17 as e
else:
    import mi50_engram_load17 as e


def count(text):
    return 7 + len(text.split())


class FakeBench:
    model = "test-model"
    count = staticmethod(count)
    busy = False
    cache = 0

    def __init__(self):
        self.calls = []

    def get(self, endpoint):
        assert endpoint == "models"
        return {"data": [{"id": self.model}]}

    def active(self):
        return int(self.busy)

    def ask(self, step, messages, barrier, cancel, *, max_tokens):
        assert barrier is None and not cancel and max_tokens == 16
        self.calls.append(messages)
        prompt = messages[0]["content"]
        code, = re.findall(r"The dispatch code is (\d{8})\.", prompt)
        size = count(prompt)
        usage = dict(prompt_tokens=size, completion_tokens=4, total_tokens=size + 4,
                     prompt_tokens_details=dict(cached_tokens=self.cache))
        timings = dict(cache_n=self.cache, prompt_n=size-self.cache, predicted_n=4, prompt_ms=120)
        return dict(usage=usage, timings=timings, seconds=.25, ttft=.15, finish="stop",
                    sha256=e.digest(code), input_hash=e.digest(json.dumps(messages))), code


class EngramTest(unittest.TestCase):
    def test_new_kv_prefixes_keep_the_same_document_body(self):
        starts = set()
        for i in range(6):
            docs, code, blocks = e.documents(count, 4096, 73, "restart", i)
            content = [item.split("\n", 1)[1] for item in docs]
            if i == 0:
                reference = content, code, blocks
            self.assertEqual((content, code, blocks), reference)
            starts.update(item.split()[0] for item in docs)
        self.assertEqual(len(starts), 24)

    def test_merged_empty_padding_line(self):
        def merged(text):
            return count(text) - int("Marks:\n" in text)

        prompts, _, _ = e.documents(merged, 1024, 41, "engram17")
        self.assertEqual(list(map(merged, prompts)), [1024] * 4)

    def test_pairs(self):
        for size in e.SIZES:
            prompts, code, blocks = e.documents(count, size, 13, "audit")
            self.assertEqual(len(set(p.split()[0] for p in prompts)), 4)
            self.assertGreaterEqual(blocks, 4)
            for p in prompts:
                self.assertEqual(count(p), size)
                self.assertEqual(Counter(p.split()), Counter(prompts[0].split()))
                self.assertEqual(p.count(code), 1)
            a, b, a2, b2 = [p.splitlines()[1:] for p in prompts]
            self.assertEqual((a, b), (a2, b2))
            self.assertNotEqual(a[0], b[0])
            self.assertCountEqual(a, b)
            self.assertEqual(len(set(a)), len(a))

    def test_seed_and_tokenizer(self):
        ref = e.documents(count, 1024, 17, "audit")
        self.assertEqual(ref, e.documents(count, 1024, 17, "audit"))
        for seed, salt in ((18, "audit"), (17, "new")):
            other = e.documents(count, 1024, seed, salt)
            self.assertNotEqual(other[0][0].splitlines()[1], ref[0][0].splitlines()[1])
            self.assertNotEqual(other[1], ref[1])
        with self.assertRaises(RuntimeError):
            e.documents(lambda p: count(p) + int(p[0] == ref[0][1][0]), 1024, 17, "audit")

    def test_serial_and_redaction(self):
        b = FakeBench()
        args = e.parse_args(["--seed", "12", "--salt", "private", "--reverse"])
        with redirect_stdout(io.StringIO()) as out:
            e.run(b, args)
        rows = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual([r["case"] for r in rows], ["B", "A", "B2", "A2"])
        self.assertEqual(len({r["input_hash"] for r in rows}), 4)
        self.assertEqual(len({r["sha256"] for r in rows}), 1)
        self.assertTrue(all(r["cache_n"] == 0 and r["valid"] for r in rows))
        self.assertNotIn("private", out.getvalue())
        self.assertNotIn("dispatch", out.getvalue())
        self.assertNotIn(e.documents(count, 1024, 12, "private")[1], out.getvalue())

    def test_fail_closed(self):
        args = e.parse_args(["--seed", "17"])
        b = FakeBench()
        b.busy = True
        with self.assertRaises(RuntimeError):
            e.run(b, args)
        self.assertFalse(b.calls)
        b.busy, b.cache = False, 8
        with redirect_stdout(io.StringIO()) as out, self.assertRaises(RuntimeError):
            e.run(b, args)
        self.assertEqual(len(b.calls), 1)
        self.assertEqual(json.loads(out.getvalue()), dict(case="A", cache_n=8, valid=False))

    def test_corruption(self):
        b = FakeBench()
        prompts, code, _ = e.documents(count, 1024, 17, "audit")
        messages = [dict(role="user", content=prompts[0])]
        for group, key, value in (("", "finish", "length"), ("", "input_hash", "bad"),
                                  ("", "sha256", "bad"), ("usage", "total_tokens", 4),
                                  ("timings", "predicted_n", 5), ("timings", "prompt_n", 1),
                                  ("timings", "prompt_ms", float("nan")),
                                  ("usage", "prompt_tokens_details", dict(cached_tokens=1))):
            row, _ = b.ask(0, messages, None, False, max_tokens=16)
            (row[group] if group else row)[key] = value
            with self.assertRaises(RuntimeError):
                e.validate(row, code, messages, 1024, code)
        row, _ = b.ask(0, messages, None, False, max_tokens=16)
        with self.assertRaises(RuntimeError):
            e.validate(row, code + "\n", messages, 1024, code)

    def test_real_request_uses_variable_completion_limit(self):
        with tempfile.TemporaryDirectory() as d:
            config = Path(d) / "config.json"
            config.write_text(json.dumps(dict(api_key="private", model_name="test-model")))
            bench = e.EngramBench(e.parse_args(["--config", str(config), "--seed", "17"]))
        self.assertIs(e.EngramBench.count, e.SizeBench.count)
        with patch("http.client.HTTPConnection") as conn, \
                patch(f"{e.Bench.__module__}.receive", return_value=(
                    "12345678", 1., 2., "stop", {}, {"completion_tokens": 4})):
            conn.return_value.getresponse.return_value.__enter__.return_value.status = 200
            row, text = bench.ask(0, [], None, False, max_tokens=e.LIMIT)
            payload = conn.return_value.request.call_args.kwargs["body"]
        self.assertEqual(json.loads(payload)["max_tokens"], 16)
        self.assertEqual((row["usage"]["completion_tokens"], text), (4, "12345678"))

    def test_config_and_errors(self):
        with tempfile.TemporaryDirectory() as d:
            config = Path(d) / "config.json"
            config.write_text(json.dumps(dict(api_key="private", model_name="test-model")))
            argv = ["--config", str(config), "--seed", "17"]
            with patch.object(e.EngramBench, "get", side_effect=RuntimeError("private")), \
                    self.assertRaises(SystemExit) as exc:
                e.main(argv)
            self.assertNotIn("private", str(exc.exception))
            self.assertIn("RuntimeError", str(exc.exception))
        for option in (["--size", "65536"], ["--port", "0"], ["--timeout", "0"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                e.parse_args(["--seed", "17", *option])


if __name__ == "__main__":
    unittest.main()
