"""No config, credentials or sockets. Run python3 -B tools/test_mi50_saturated17.py."""
import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import patch
import mi50_saturated17 as s


def packet(limit, chunks=4, end=True):
    def event(**kw):
        return b"data: " + json.dumps(kw).encode() + b"\n\n"
    buf = event(choices=[dict(delta={"role": "assistant"})])
    buf += event(choices=[dict(delta={"reasoning_content": "r"})])
    buf += event(choices=[dict(delta={"content": "y"})]) * (chunks-1)
    buf += event(choices=[dict(finish_reason="length")])
    buf += event(usage=dict(prompt_tokens=36, completion_tokens=limit, total_tokens=limit+36,
                            prompt_tokens_details=dict(cached_tokens=35), private="neverprint"),
                 timings=dict(cache_n=35, prompt_n=1, predicted_n=limit, private="neverprint"))
    if end:
        buf += b"data: [DONE]\n\n"
    return io.BytesIO(buf)


class Fake:
    def __init__(self, sat=True):
        self.sat = sat
        self.both = threading.Barrier(10, timeout=3)
        self.ready = set()
        self.lock = threading.Lock()

    def post(self, body, limit, progress, deadline):
        doc = json.loads(body)
        assert doc["temperature"] == 0 and doc["reasoning_effort"] == "none"
        assert doc["seed"] == 42 and doc["max_tokens"] == limit and doc["stream_options"]["include_usage"]
        text = doc["messages"][0]["content"]
        if self.sat and limit == 32:
            with self.lock:
                assert len(self.ready) == 8
            self.both.wait()
        def tick(k):
            if self.sat and limit != 32 and k == 12:
                with self.lock:
                    self.ready.add(text)
                progress(k)
                self.both.wait()
            else:
                progress(k)
        return s.receive(packet(limit, 16), limit, tick, deadline)


class Test(unittest.TestCase):
    def test_saturated(self):
        a = s.parse([])
        out = s.group(Fake(), a, "saturated", 8, 512, 0)
        self.assertEqual(out["total"], 4160)
        self.assertEqual(out["gaps"]["count"], 150)
        self.assertEqual(len(out["tail_ttft"]), 2)
        self.assertGreater(out["remaining_overlap"], 0)
        self.assertAlmostEqual(out["aggregate"] * out["wall"], 4160)
        self.assertNotIn("neverprint", json.dumps(out))
        self.assertNotIn("wind turbines", json.dumps(out))
        self.assertEqual(out["rows"][0]["sha256"], hashlib.sha256(b"r"+b"y"*15).hexdigest())
        self.assertEqual(out["rows"][0]["input_hash"], hashlib.sha256(json.dumps(
            [dict(role="user",content=s.prompt(0))]).encode()).hexdigest())
        seen = {}
        ref = copy.deepcopy(out)
        self.assertTrue(s.audit(out, seen, ref))
        # Prefix residency is allowed to change between profiles.
        ref["rows"][0]["usage"]["prompt_tokens_details"]["cached_tokens"] = 0
        self.assertTrue(s.audit(out, seen, ref))
        ref["rows"][0]["usage"]["prompt_tokens"] += 1
        self.assertFalse(s.audit(out, seen, ref))
        ref["rows"][0]["usage"]["prompt_tokens"] -= 1
        out["rows"][1]["sha256"] = "0"*64
        self.assertFalse(s.audit(out, seen, ref))
        self.assertEqual(out["hash_mismatch_rows"], [1])
        self.assertFalse(out["reference_match"])

    def test_serial(self):
        a = s.parse("--mode series --length 1024 --warm --repeat 2".split())
        self.assertEqual([x[1] for x in s.schedule(a)], [8,1,1,2,2,4,4,8,8])
        for case,n,limit,rep in s.schedule(a):
            r = s.group(Fake(False), a, case, n, limit, rep)
            self.assertEqual(r["total"], n*limit)
            self.assertNotIn("tail_ttft", r)

    def test_errors(self):
        for buf in (packet(512,end=False), packet(511), packet(512,1),
                    io.BytesIO(b'data: {"error":"neverprint"}\n'), io.BytesIO(b"x"*65537)):
            with self.assertRaises(s.Failure) as exc:
                s.receive(buf,512,lambda k:None,s.clock()+2)
            self.assertNotIn("neverprint", str(exc.exception))
        with self.assertRaisesRegex(s.Failure,"deadline"):
            s.receive(packet(512),512,lambda k:None,s.clock()-1)

    def test_missed_overlap(self):
        class Late(Fake):
            def post(self, body, limit, progress, deadline):
                stamps, row = super().post(body, limit, progress, deadline)
                # All initial events have already arrived before tail submission.
                if limit != 32:
                    stamps = [t-1 for t in stamps]
                return stamps, row
        with self.assertRaisesRegex(s.Failure, "no_overlap"):
            s.group(Late(False), s.parse([]), "saturated", 8, 512, 0)

    def test_failure_does_not_send_tails(self):
        limits = []
        class Broken:
            def post(self, body, limit, progress, deadline):
                limits.append(limit)
                raise ValueError("neverprint")
        with self.assertRaisesRegex(s.Failure, "ValueError") as exc:
            s.group(Broken(), s.parse([]), "saturated",8,512,0)
        self.assertNotIn(32, limits)
        self.assertNotIn("neverprint",str(exc.exception))

    def test_run(self):
        class Service(Fake):
            def __init__(self,a):
                super().__init__(False)
                self.drain = False
            def idle(self,drain=False):
                assert self.drain == drain
                self.drain = not drain
            def get(self,path):
                if path == "/v1/models":
                    return dict(data=[dict(id=s.MODEL)])
                assert path == "/metrics"
                return dict(engine=dict(gen=1))
        buf = io.StringIO()
        with patch.object(s,"Local",Service),contextlib.redirect_stdout(buf):
            s.run(s.parse("--mode series --levels 1 8 --warm --repeat 2".split()))
        groups = [json.loads(line) for line in buf.getvalue().splitlines()]
        self.assertEqual([r["n"] for r in groups],[1,1,8,8])
        self.assertTrue(all(not r["hash_mismatch_rows"] for r in groups))

    def test_bounds(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for cmd in ("--tokens 513","--after 0","--tail 23","--budget 2000","--length 1025",
                        "--timeout 301","--repeat 6","--levels 2 2","--levels 10"):
                with self.assertRaises(SystemExit):
                    s.parse(cmd.split())
        self.assertEqual(s.gaps(range(1,21))["p95"],19)

    def test_prompts(self):
        tools = Path(__file__).resolve().parent
        sys.path.insert(0,str(tools))
        try:
            from mi50_gaps17 import prompt
            from mi50_prompt_batch import perf4_prompt
            for i in range(10):
                self.assertEqual(s.prompt(i),prompt(i))
            for i in range(8):
                for records in [96,208]:
                    self.assertEqual(s.prompt(i,records),perf4_prompt(8,i,records=records))
        finally:
            sys.path.pop(0)


if __name__ == "__main__":
    with patch("socket.socket",side_effect=AssertionError("network not allowed")):
        unittest.main()
