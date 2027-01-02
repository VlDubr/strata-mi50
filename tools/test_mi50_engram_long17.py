"""Offline checks for a single long retrieval. No config, models or sockets."""
from contextlib import redirect_stdout
import io
import json
import re
import unittest

if __package__:
    from . import mi50_engram_long17 as probe
else:
    import mi50_engram_long17 as probe


def count(text):
    # Simulate both a split opening word and a colon merged with a newline.
    return len(text.split()) + 8 + int(text.startswith(("South ", "River "))) + int("Marks: x" in text)


class FakeBench:
    model = "test"
    count = staticmethod(count)

    def __init__(self):
        self.calls = 0

    def get(self, name):
        assert name == "models"
        return {"data": [{"id": self.model}]}

    def active(self):
        return 0

    def ask(self, step, messages, barrier, cancel, *, max_tokens):
        assert (step, barrier, cancel, max_tokens) == (0, None, False, 16)
        self.calls += 1
        self.prompt = messages[0]["content"]
        self.code = self.prompt.split("The dispatch code is ")[1][:8]
        return answer(messages, count(self.prompt), self.code), self.code


def answer(messages, size, text):
    return dict(usage=dict(prompt_tokens=size, total_tokens=size+3, completion_tokens=3,
                           prompt_tokens_details=dict(cached_tokens=0)),
                timings=dict(cache_n=0, prompt_n=size, predicted_n=3, prompt_ms=1200),
                seconds=2, ttft=1.5, finish="stop", input_hash=probe.digest(json.dumps(messages)),
                sha256=probe.digest(text))


class LongTests(unittest.TestCase):
    def test_sizes_and_prefixes(self):
        seen = set()
        for size in probe.SIZES:
            hashes = set()
            for index in range(10):
                prompt, code, info = probe.document(count, size, 41, index)
                header, body = prompt.split("\n", 1)
                self.assertEqual(info["body_hash"], probe.digest(body))
                hashes.add(info["body_hash"])
                seen.add(header.split()[0])
                self.assertEqual(count(prompt), size)
                self.assertLessEqual(info["count_calls"], 10)
                self.assertEqual(re.findall(r"\d{8,}", prompt), [code])
                self.assertEqual(prompt.count(probe.TASK), 2)
                lines = body.splitlines()[:-2]
                self.assertEqual(len(lines), info["notes"]+1)
                self.assertEqual(len(lines), len(set(lines)))
                self.assertIn(code, lines[info["notes"]//2])
            self.assertEqual(len(hashes), 1)
        self.assertEqual(len(seen), 20)

    def test_ask_once_and_pin_hash(self):
        bench = FakeBench()
        args = probe.parse_args(["--size", "131072", "--prefix-set", "0"])
        with redirect_stdout(io.StringIO()) as output:
            probe.run(bench, args)
        result = json.loads(output.getvalue())
        self.assertTrue(result["valid"] and result["correct"])
        self.assertEqual(result["cache_n"], 0)
        self.assertNotIn(bench.prompt[:64], output.getvalue())
        self.assertNotIn(bench.code, output.getvalue())
        args.body_hash = "0"*64
        with self.assertRaises(RuntimeError):
            probe.run(bench, args)
        self.assertEqual(bench.calls, 1)

    def test_honest_miss(self):
        messages = [{"role": "user", "content": "synthetic"}]
        for text in ("12345679", "12345678\n", "unknown"):
            result = probe.validate(answer(messages, 131072, text), text, messages, 131072, "12345678")
            self.assertTrue(result["valid"])
            self.assertFalse(result["correct"])
        row = answer(messages, 131072, "unknown")
        row.update(finish="length")
        row["usage"].update(total_tokens=131088, completion_tokens=16)
        row["timings"].update(predicted_n=16)
        result = probe.validate(row, "unknown", messages, 131072, "12345678")
        self.assertTrue(result["valid"])
        self.assertFalse(result["correct"])

    def test_invalid_measurement(self):
        messages = [{"role": "user", "content": "synthetic"}]
        for group, key, value in [(None, "input_hash", "bad"), (None, "sha256", "bad"),
                                  (None, "ttft", float("nan")), (None, "finish", "length"),
                                  ("timings", "cache_n", 1), ("timings", "prompt_n", 1),
                                  ("usage", "prompt_tokens", 1), ("usage", "total_tokens", 1),
                                  ("usage", "completion_tokens", 0), ("timings", "predicted_n", 1),
                                  ("usage", "prompt_tokens_details", dict(cached_tokens=1))]:
            row = answer(messages, 131072, "12345678")
            (row[group] if group else row)[key] = value
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                probe.validate(row, "12345678", messages, 131072, "12345678")

    def test_no_colon_merge_and_new_seed(self):
        def plain(text):
            return 8 + len(text.split())

        p, _, a = probe.document(plain, 262040, 41, 0)
        q, _, b = probe.document(plain, 262040, 42, 0)
        self.assertEqual(plain(p), plain(q))
        self.assertEqual(plain(p), 262040)
        self.assertNotEqual(a["body_hash"], b["body_hash"])

    def test_invalid_tokenizer(self):
        for value in (None, True, 0, 100):
            with self.assertRaises(RuntimeError):
                probe.document(lambda _: value, 262040, 41, 0)


if __name__ == "__main__":
    unittest.main()
