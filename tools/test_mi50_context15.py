#!/usr/bin/env python3
"""Exercise the cache and repeat constraints in the long-context comparison."""
import json
from pathlib import Path
import tempfile
import unittest

if __package__:
    from .mi50_context15 import API_SLACK, BASE, DEPTHS, LAST, LIMIT, MEASURE, OUTPUT, extend
    from .mi50_context15_compare import compare_long
else:
    from mi50_context15 import API_SLACK, BASE, DEPTHS, LAST, LIMIT, MEASURE, OUTPUT, extend
    from mi50_context15_compare import compare_long


class ContextTest(unittest.TestCase):
    def test_extensions(self):
        class Tokenizer:
            @staticmethod
            def count(s):
                return 4 + len(s) // 2

        prompt = "a" * (2 * (BASE - 4))
        for prev, target in zip(DEPTHS, DEPTHS[1:]):
            grown = extend(Tokenizer(), prompt, prev, target)
            self.assertTrue(grown.startswith(prompt))
            self.assertEqual(Tokenizer.count(grown), target)
            prompt = grown
        self.assertEqual(LAST + OUTPUT + API_SLACK, LIMIT)
        self.assertEqual(len(set(DEPTHS)), 25)

    def test_long_comparison(self):
        def sample(sizes, tokens, fresh):
            rows = []
            for i, size in enumerate(sizes):
                cached = size - fresh
                usage = dict(prompt_tokens=size, completion_tokens=tokens,
                             prompt_tokens_details=dict(cached_tokens=cached))
                timing = dict(prompt_ms=fresh * 2, predicted_n=tokens, cache_n=cached, prompt_n=fresh)
                rows.append(dict(i=i, finish="length", usage=usage, timings=timing, ttft=1, start=0, end=2,
                                 seconds=2, decode=tokens - 1, input_hash=f"{size:064x}", sha256="a" * 64))
            n = len(rows)
            return dict(case="replay" if fresh == 1 else "followup", errors=[], mode="parallel", model="a",
                        n=n, total=n * tokens, prompt_tokens=n * fresh, rows=rows, wall=2,
                        aggregate=n * tokens / 2, ttft_max=1)

        def write(prefix, label, rows):
            path = Path(f"{prefix}-{label}.jsonl")
            path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            return path

        with tempfile.TemporaryDirectory() as tmp:
            a, b = [Path(tmp) / s for s in ("before", "after")]
            for index, key in enumerate((a, b)):
                for n in MEASURE:
                    prev = DEPTHS[DEPTHS.index(n) - 1]
                    write(key, prev, [sample([prev], 16, 8704)])
                    write(key, n, [sample([n], OUTPUT, n - prev + (32 if index else 512))] +
                          [sample([n], OUTPUT, 1)] * 3)
                write(key, "concurrent", [sample(MEASURE, OUTPUT, 1)] * 6)
            with self.assertRaises((ValueError, RuntimeError)):
                list(compare_long(a, b))
            self.assertEqual(sum(r["matched"] for r in compare_long(a, a)), 33)
            result = list(compare_long(a, b, 32))
            self.assertEqual(sum(r["matched"] for r in result), 33)
            self.assertEqual(result[-2]["fresh"], [8600, 8120])
            for bad in ("prompt_n", "cache_n", "predicted_n", "input_hash", "order", "incomplete"):
                rows = [sample(MEASURE, OUTPUT, 1) for _ in range(6)]
                with self.subTest(bad=bad):
                    if bad == "order":
                        rows[1]["rows"].reverse()
                    elif bad == "incomplete":
                        rows.pop()
                    elif bad == "input_hash":
                        rows[2]["rows"][0][bad] = "f" * 64
                    else:
                        rows[5]["rows"][1]["timings"][bad] += 1
                    write(b, "concurrent", rows)
                    with self.assertRaises((ValueError, RuntimeError)):
                        list(compare_long(a, b, 32))


if __name__ == "__main__":
    unittest.main()
