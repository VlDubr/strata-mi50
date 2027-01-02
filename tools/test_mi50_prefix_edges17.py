#!/usr/bin/env python3
"""Run python3 -B tools/test_mi50_prefix_edges17.py from repository root. No network."""
import copy
import io
import json
from types import SimpleNamespace
import unittest

if __package__:
    from . import mi50_prefix_edges17 as e
else:
    import mi50_prefix_edges17 as e


def args(quick=True):
    return SimpleNamespace(quick=quick, warm=True, repeat=2, tokens=256, after=12,
                           timeout=3, reference=None, cuts=True)


class Mock:
    broken = None

    def idle(self, drain=False):
        pass

    def get(self, path):
        return {"engine": {"gen": 3}, "data": [{"id": e.sat.MODEL}]}

    def count(self, body):
        text = json.loads(body)["messages"][-1]["content"]
        for i in range(10):
            base = e.sat.prompt(i)
            if text.startswith(base):
                return [36,36,36,36,37,36,36,36,38,37][i] + len(text[len(base):].split())
        for s in ("List 100 animals.", "List 100 cities."):
            if text.startswith(s):
                return 10+len(text[len(s):].split())
        raise AssertionError("prompt")

    def cut(self, body, n):
        return self.count(body), (b"B" if self.broken=="cut" and n==1 else b"A")*n

    def post(self, body, n, tick, deadline):
        return self.stream(body, n, tick, deadline)[:2]

    def stream(self, body, n, tick, deadline):
        p = self.count(body)
        is_tail = n == 32
        if is_tail and self.broken=="prompt":
            p += 1
        c = 0 if is_tail else p-1
        if self.broken=="cache" and is_tail:
            c = 1
        if self.broken=="initial" and n == 256:
            c = 0
        data = b"A"*n
        t = e.sat.clock()
        for k in range(1, n+1):
            tick(k)
        ts = [t + .01*max(0,k-12) for k in range(n)]
        if self.broken=="window" and n==256:
            ts = [t]*n
        usage = dict(prompt_tokens=p, completion_tokens=n, total_tokens=p+n,
                     prompt_tokens_details=dict(cached_tokens=c))
        return ts, dict(usage=usage, timings=dict(cache_n=c, prompt_n=p-c, predicted_n=n),
                        sha256=e.digest(data), finish="length"), data


class Tests(unittest.TestCase):
    def test_schedule(self):
        actual = set(p for case in e.FULL for p in case)
        self.assertEqual(len(e.FAST), 5)
        for b in range(16, 96, 16):
            self.assertTrue(set(range(b-1, b+3)) <= actual)
        self.assertEqual(max(actual), 95)
        self.assertEqual({p%4 for c in e.FAST for p in c}, set(range(4)))

    def test_all(self):
        out = []
        a = args(False)
        e.run(a, Mock(), out.append)
        self.assertEqual(out[-1]["waves"], 2*len(e.FULL))
        self.assertTrue(out[-1]["complete"])
        self.assertTrue(all(c["last_bytes"]==1 for c in out[-1]["cuts"]))
        for w in out[:-1]:
            self.assertEqual(w["trigger"], max(r["at_gate"] for r in w["rows"][:8]))
            for r in w["rows"]:
                self.assertEqual("at_gate" in r, r["i"] < 8)
                self.assertEqual(r["gaps"]["count"], r["chunks"]-1)
                self.assertAlmostEqual(r["gaps"]["max"], .01)
                self.assertAlmostEqual(r["gaps"]["p95"], .01)
        def ref(rec):
            return SimpleNamespace(stat=lambda:SimpleNamespace(st_size=1),
                                   read_text=lambda **kw:"\n".join(map(json.dumps, rec)))
        a.reference = ref(out)
        again = []
        e.run(a, Mock(), again.append)
        self.assertTrue(all(x["reference_match"] for x in again[:-1]))
        for field in ("input_hash", "sha256", "usage", "timings"):
            bad = copy.deepcopy(out)
            bad[0]["rows"][8][field] = "corrupted"
            a.reference = ref(bad)
            with self.assertRaisesRegex(e.sat.Failure, "hash_cache_or_usage_mismatch"):
                e.run(a, Mock(), lambda x:None)
        a.reference = ref(out[:-1])
        with self.assertRaisesRegex(e.sat.Failure, "reference_incomplete"):
            e.run(a, Mock(), lambda x:None)

    def test_gap_trace(self):
        a = args()
        a.repeat = 1
        plain = []
        e.run(a, Mock(), plain.append)
        a.reference = SimpleNamespace(stat=lambda: SimpleNamespace(st_size=1),
                                      read_text=lambda **kw: "\n".join(map(json.dumps, plain)))
        a.gap_trace = True
        out = []
        e.run(a, Mock(), out.append)
        for ref, wave in zip(plain[:-1], out[:-1]):
            self.assertNotIn("monotonic_start", ref)
            self.assertTrue(wave["reference_match"])
            self.assertGreater(wave["monotonic_start"], 0)
            for original, row in zip(ref["rows"], wave["rows"]):
                self.assertNotIn("chunks_us", original)
                times = row["chunks_us"]
                self.assertEqual(len(times), row["chunks"])
                self.assertEqual(times, sorted(times))
                self.assertAlmostEqual(times[0] / 1e6, row["first"], delta=0.51e-6)
                self.assertAlmostEqual(times[-1] / 1e6, row["last"], delta=0.51e-6)
                self.assertAlmostEqual(max(b-a for a,b in zip(times,times[1:])) / 1e6,
                                       row["gaps"]["max"], delta=1.01e-6)

    def test_failures(self):
        for fault, msg in [("prompt","expected"),("cache","tail_cached"),("window","missed_window"),
                           ("initial","cache_"),("cut","answer_cut_mismatch")]:
            client = Mock()
            client.broken = fault
            with self.subTest(fault=fault), self.assertRaisesRegex(e.sat.Failure, msg):
                e.run(args(), client, lambda x:None)

    def test_stream(self):
        obj = [{"choices":[{"delta":{"content":s}}]} for s in ("123","45","6")]
        obj.append(dict(choices=[dict(finish_reason="length")],
                        usage=dict(prompt_tokens=15, completion_tokens=4,total_tokens=19,
                                   prompt_tokens_details=dict(cached_tokens=0)),
                        timings=dict(cache_n=0,prompt_n=15,predicted_n=4)))
        raw = "".join("data: "+json.dumps(x)+"\n\n" for x in obj)+"data: [DONE]\n"
        cap = e.Capture(io.BytesIO(raw.encode()))
        ts, row = e.sat.receive(cap,4,lambda n:None,e.sat.clock()+1)
        self.assertEqual(bytes(cap.data), b"123456")
        self.assertEqual(row["sha256"],e.digest(cap.data))
        self.assertEqual(len(ts),3)


if __name__ == "__main__":
    unittest.main()
