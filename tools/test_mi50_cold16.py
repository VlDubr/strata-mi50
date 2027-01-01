"""Guards on fresh work, the HTTP context limit and distinct prompt prefixes."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

if __package__:
    from .mi50_cold16_compare import compare_cold
    from .mi50_cold16 import cold_prompt, check_row, MEASURE, OUTPUT
else:
    from mi50_cold16_compare import compare_cold
    from mi50_cold16 import cold_prompt, check_row, MEASURE, OUTPUT


class CountingTokenizer:
    def count(self, s):
        return 131072 - 3 + s.count(" x") + (2 if s.startswith("Longword") else 0)


class ColdTest(unittest.TestCase):
    def test_padding_and_first_word(self):
        src = "Raven field notes. x x x\nWrite a detailed technical handbook"
        bench = CountingTokenizer()
        a = cold_prompt(bench, src, 131072, "Winter")
        b = cold_prompt(bench, src, 131072, "Longword")
        self.assertEqual(a, src.replace("Raven", "Winter"))
        self.assertEqual(b.count(" x"), 1)
        for word, size, data in [("Raven", 131072, src), ("A1", 131072, src),
                                 ("X", 262144, src), ("X", 131072, a),
                                 ("X", 131072, src.replace(" x", ""))]:
            with self.assertRaises(RuntimeError):
                cold_prompt(bench, data, size, word)

    def test_zero_reuse_and_complete_decode(self):
        self.assertEqual(MEASURE[-1] + OUTPUT + 8, 262144)
        for n in MEASURE:
            r = dict(usage=dict(prompt_tokens=n, prompt_tokens_details=dict(cached_tokens=0),
                                completion_tokens=OUTPUT),
                     timings=dict(cache_n=0, prompt_n=n, predicted_n=OUTPUT), finish="length")
            check_row(r, n)
            for k, field in (("timings", "prompt_n"), ("usage", "prompt_tokens"),
                             ("timings", "cache_n"), ("timings", "predicted_n"), ("usage", "completion_tokens")):
                bad = copy.deepcopy(r)
                bad[k][field] += 1
                with self.assertRaises(RuntimeError):
                    check_row(bad, n)
            r["timings"].update(cache_n=1, prompt_n=n - 1)
            r["usage"]["prompt_tokens_details"]["cached_tokens"] = 1
            with self.assertRaises(RuntimeError):
                check_row(r, n)

    def test_comparison(self):
        n = MEASURE[-1]
        r = dict(i=0, finish="length", ttft=300, seconds=303, start=0, end=303, decode=95 / 3,
                 sha256="a" * 64, input_hash="c" * 64,
                 usage=dict(prompt_tokens=n, prompt_tokens_details=dict(cached_tokens=0),
                            completion_tokens=OUTPUT),
                 timings=dict(cache_n=0, prompt_n=n, predicted_n=OUTPUT, prompt_ms=299000))
        group = dict(n=1, mode="parallel", total=OUTPUT, model="test", errors=[], case="context",
                     wall=303, prompt_tokens=n, aggregate=OUTPUT / 303, ttft_max=300,
                     median_decode=r["decode"], rows=[r])
        thermal = dict(size=n, peak=[73, 91, 77], pauses=[3.5], seconds=304)

        def save(key, g, t):
            Path(f"{key}-{n}.jsonl").write_text(json.dumps(g))
            Path(f"{key}-{n}-thermal.json").write_text(json.dumps(t))

        with tempfile.TemporaryDirectory() as tmp:
            a, b = [Path(tmp) / s for s in ("a", "b")]
            save(a, group, thermal)
            save(b, group, thermal)
            out, = compare_cold(a, b, [n])
            self.assertEqual(out["prefill"]["after"], n / 299)
            self.assertEqual(out["ttft"]["after"], 300)
            for bad in (dict(sha256="b" * 64), dict(input_hash="b" * 64), dict(finish="stop")):
                save(b, dict(group, rows=[dict(r, **bad)]), thermal)
                with self.assertRaises((ValueError, RuntimeError)):
                    list(compare_cold(a, b, [n]))
            for bad in (dict(peak=[70, 100, 79]), dict(pauses=[-1]), dict(seconds=302)):
                save(b, group, dict(thermal, **bad))
                with self.assertRaises((ValueError, RuntimeError)):
                    list(compare_cold(a, b, [n]))
