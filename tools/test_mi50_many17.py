"""Host replay for mi50_many17. All inputs and slot records are synthetic."""
import contextlib
import copy
import io
import json
from pathlib import Path
import struct
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import mi50_many17 as m


def count(text):
    return len(text.split())+text.count(',')+6


class Fake:
    def __init__(self, args):
        self.size = args.total
        self.n = 0

    count = staticmethod(count)

    def idle(self, drain=False):
        if not drain:
            self.n = 2 if not self.n else self.n*2
            self.sync = threading.Barrier(self.n, timeout=1)

    def post(self, body, limit, progress, deadline):
        obj = json.loads(body)
        msg, = obj["messages"]
        n = count(msg["content"])
        assert msg["role"] == "user" and limit == obj["max_tokens"] == 64
        assert n*self.n == self.size and obj["reasoning_effort"] == "none"
        self.sync.wait()
        time.sleep(.005)
        def event(**kw):
            return b"data: "+json.dumps(kw).encode()+b"\n"
        data = event(choices=[dict(delta={"content":"private"})])*3
        data += event(choices=[dict(finish_reason="length")],
                      usage=dict(prompt_tokens=n,completion_tokens=64,total_tokens=n+64,
                                 prompt_tokens_details=dict(cached_tokens=0)),
                      timings=dict(cache_n=0,prompt_n=n,predicted_n=64))
        return m.sat.receive(io.BytesIO(data+b"data: [DONE]\n"),limit,progress,deadline)


class Many17(unittest.TestCase):
    def test_prepare(self):
        names = set()
        with tempfile.TemporaryDirectory() as tmp, patch.object(m,"Local",Fake):
            for total in m.TOTALS:
                path = Path(tmp)/str(total)
                m.run(["--total",str(total),"--prepare",str(path)])
                prompts = json.loads(path.read_text())
                self.assertEqual(len(prompts),14)
                for k,v in prompts.items():
                    names.add(v.split()[0])
                    self.assertEqual(count(v)*int(k.split("-")[2]),total)
                with self.assertRaises(FileExistsError):
                    m.run(["--total",str(total),"--prepare",str(path)])
        self.assertEqual(len(names),28)

    def test_cold_reference(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(m,"Local",Fake):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                m.run([])
            self.assertNotIn("private",out.getvalue())
            ref = Path(tmp)/"ref"
            ref.write_text(out.getvalue())
            with contextlib.redirect_stdout(io.StringIO()):
                m.run(["--reference",str(ref)])
            rows = list(map(json.loads,out.getvalue().splitlines()))
            self.assertEqual([x["n"] for x in rows],[2,4,8])
            for group in rows:
                self.assertLess(group["send_skew"],group["first"])
                self.assertLess(group["last_first"],group["wall"])
                self.assertEqual(group["gaps"]["count"],2*group["n"])
                self.assertAlmostEqual(group["prefill_tps"]*group["last_first"],32768)
                self.assertAlmostEqual(group["output_wall_tps"]*group["wall"],64*group["n"])
            for field in ("input_hash","sha256","cache_n","cached_tokens","prompt_n","predicted_n","n"):
                bad = copy.deepcopy(rows)
                r = bad[0]["rows"][0]
                if field=="n":
                    bad.pop()
                elif field=="cached_tokens":
                    r["usage"]["prompt_tokens_details"][field] = 1
                elif field in r["timings"]:
                    r["timings"][field] += 1
                else:
                    r[field] = "0"*64
                ref.write_text("".join(json.dumps(x)+"\n" for x in bad))
                with self.assertRaises(m.sat.Failure),contextlib.redirect_stdout(io.StringIO()):
                    m.run(["--reference",str(ref)])

    def test_timeout_and_error_privacy(self):
        class Client:
            def idle(self):
                pass
            def post(self,*args):
                raise ValueError("private")
        with self.assertRaisesRegex(m.sat.Failure,"^ValueError$"):
            m.wave(Client(),32768,["a","b"],2)
        release = threading.Event()
        with patch.object(Client,"post",lambda *a:release.wait(3)):
            try:
                with self.assertRaises(m.sat.Failure):
                    m.wave(Client(),32768,["a","b"],.05)
            finally:
                release.set()

    def test_read_only_exact_slot(self):
        key = m.identity(32768,8,2)
        ids = list(range(4090))
        def record(extra=63):
            t = [11,23]+ids+[0]*(4096+extra-2-len(ids))
            u = b"00000000-0000-0000-0000-000000000001\0"
            return (b"DS4META3"+struct.pack("<Q3sQQ",3,b"abc",70,len(t))+
                    struct.pack(f"<{len(t)}i",*t)+struct.pack("<5QB37s",0,3,1,70,0,2,u)+b"DS4META3")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            slots = [root/f"slot-{i}-1.meta" for i in range(7)]
            slots[0].write_bytes(record())
            slots[1].write_bytes(record()[:-1])
            slots[2].write_bytes(record(62))
            corrupt = bytearray(record())
            corrupt[43+4*(len(ids)-1)] ^= 1
            slots[3].write_bytes(corrupt)
            slots[4].write_bytes(record())
            slots[5].symlink_to(slots[4])
            expected = {p.name:p.read_bytes() for p in slots[:6]}
            self.assertEqual(m.slot_matches(root,{key:ids},1),{key:slots[4].name})
            self.assertEqual(expected,{p.name:p.read_bytes() for p in root.iterdir()})
            slots[6].write_bytes(record(64))
            with self.assertRaises(m.sat.Failure):
                m.slot_matches(root,{key:ids},1)
            with self.assertRaises(m.sat.Failure):
                m.slot_matches(root,{key:ids,m.identity(32768,8,3):ids},1)


if __name__ == "__main__":
    unittest.main()
