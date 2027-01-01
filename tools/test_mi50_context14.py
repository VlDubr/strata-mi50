#!/usr/bin/env python3
"""Exercise context sizing, prefix reuse and the matched-run acceptance checks."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

if __package__:
    from .mi50_context14 import ContextBench, EXTENSIONS
    from .mi50_context_compare import compare_context
else:
    from mi50_context14 import ContextBench, EXTENSIONS
    from mi50_context_compare import compare_context


class WordBench(ContextBench):
    def __init__(self):
        pass

    def count(self, prompt):
        return len(prompt.split()) + 4


def group(phase, size, cached, answer, latency):
    count = size - cached
    row = dict(i=0, finish="length", start=0, end=4, seconds=4, ttft=latency, decode=95 / (4 - latency),
               usage=dict(prompt_tokens=size, completion_tokens=96, prompt_tokens_details=dict(cached_tokens=cached)),
               timings=dict(cache_n=cached, prompt_n=count, predicted_n=96, prompt_ms=latency * 1000),
               input_hash="c" * 64, sha256=answer * 64)
    return dict(case=phase, model="test", mode="parallel", n=1, total=96, errors=[], rows=[row], wall=4,
                median_decode=row["decode"], prompt_tokens=count, ttft_max=latency, aggregate=24)


class ContextTest(unittest.TestCase):
    def test_exact_sizes_and_prefixes(self):
        bench = WordBench()
        p = bench.make(16384, 0, 0)
        self.assertEqual(bench.count(p), 16384)
        for size in EXTENSIONS:
            suffix = bench.make(size, 0, 0, True)
            self.assertTrue(suffix.startswith(p))
            self.assertEqual(bench.count(suffix), size)
            p = suffix
        starts = {bench.make(4096, v, r).split()[0] for v in range(4) for r in range(2)}
        self.assertEqual(len(starts), 8)

    def test_matched_phases(self):
        with tempfile.TemporaryDirectory() as d:
            paths = [Path(d) / n for n in ("before", "after")]
            first = group("followup", 32768, 15872, "a", 2)
            warm = group("replay", 32768, 32767, "b", 0.1)

            def save(path, init, repeat):
                for key, records in (("", [init, warm]), ("warm", [repeat, warm, warm])):
                    Path(f"{path}-{key}32768.jsonl").write_text(
                        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")

            save(paths[0], first, warm)
            save(paths[1], group("followup", 32768, 15872, "a", 1), warm)
            result = compare_context(*paths, 32768)
            self.assertEqual(result["last"]["change_pct"], -50)
            self.assertEqual(result["matched"], 5)
            for key, value in (("input_hash", "d" * 64), ("sha256", "d" * 64), ("finish", "stop")):
                bad = copy.deepcopy(warm)
                bad["rows"][0][key] = value
                save(paths[1], first, bad)
                with self.assertRaises(ValueError):
                    compare_context(*paths, 32768)
            for cached in (0, 15871, 32767):
                save(paths[1], group("followup", 32768, cached, "a", 1), warm)
                with self.assertRaises(ValueError):
                    compare_context(*paths, 32768)


if __name__ == "__main__":
    unittest.main()
