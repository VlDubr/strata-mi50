"""DeepSeek --parallel (Project Maya #332, mw00): several conversations in one engine, the server's side.

A fake engine (a Python script speaking maya-ds4's multi protocol: READY ... multi=N, GEN ... rid=<id>, then
`T <rid> <id>`, `PP <rid> ...`, `DONE <rid> ...`, STOP <rid>) runs behind the real StrataEngine and Service, so the
server's half is tested without a GPU: requests up to N run at once on their own queues, a request that leaves
is STOPped alone, one at a time (no multi=) is the old path, and "parallel": N in the config becomes --parallel N for
DeepSeek only.

    python -m unittest serve.test_ds_parallel -v
"""
import io
import json
import queue
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve import server
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, Service, StrataEngine, parallel_args, serve

# One token every STEP seconds per active request (a multi step serves every active request at once).  A request's
# reply is the byte of its first prompt id six times, then 257 (<|im_end|> in the ByteTokenizer), or "ok, done." then
# 257 for a longer prompt (a chat's).
FAKE_DS = r'''import os, queue, sys, threading, time
args = sys.argv[1:]
n = int(args[args.index("--parallel") + 1]) if "--parallel" in args else 1
n = min(n, int(os.environ.get("FAKE_CAP", "99")))   # (the engine runs fewer when the cards hold fewer)
log = open(args[args.index("--log") + 1], "a") if "--log" in args else None
STEP = 0.03
lines = queue.Queue()
stopped, stop_all = set(), threading.Event()
def reader():
    for l in sys.stdin:
        l = l.strip()
        if log: log.write(l[:60] + "\n"); log.flush()
        if l == "STOP":
            stop_all.set()
        elif l.startswith("STOP "):
            stopped.add(int(l.split()[1]))
        else:
            lines.put(l)
    lines.put(None)
threading.Thread(target=reader, daemon=True).start()
print("INFO engine=0.1.50", flush=True)
print("READY 4096 stop" + (f" multi={n}" if n > 1 else ""), flush=True)
active = {}    # rid -> [tokens left, produced, max_new, ids, t0]
def admit(l):
    f = l.split(" ")
    rid = next(int(x[4:]) for x in f if x.startswith("rid="))
    ids = [int(x) for x in f[-1].split(",")]
    max_new = int(f[1])
    rep = list(b"ok, done.") + [257] if len(ids) > 10 else [ids[0]] * 6 + [257]
    print(f"PP {rid} {len(ids)} {len(ids)} 1.0 1000.0 0", flush=True)
    active[rid] = [rep, 0, max_new, ids, time.time()]
def step():
    for rid in sorted(active):
        left, produced, max_new, ids, t0 = active[rid]
        if rid in stopped or stop_all.is_set():
            print(f"DONE {rid} {produced} {len(ids)} 1.0 1.0 cancel 0 0 0 0 0", flush=True)
            stopped.discard(rid)
            del active[rid]
            continue
        t = left.pop(0)
        produced += 1
        print(f"T {rid} {t}", flush=True)
        if t == 257 or produced >= max_new:
            print(f"DONE {rid} {produced} {len(ids)} 1.0 1.0 {'stop' if t == 257 else 'length'} 0 0 0 0 0", flush=True)
            del active[rid]
        else:
            active[rid][1] = produced
    if len(active) > 0 and sum(1 for _ in active) >= 0:
        print(f"STAT tok_s=1.00 ms_tok=1.00 active={len(active)}", flush=True)
while True:
    try:
        l = lines.get(timeout=STEP if active else 0.5)
    except queue.Empty:
        l = ""
    if l is None or l == "QUIT":
        if active and stop_all.is_set():
            step()
        break
    if l.startswith("GEN "):
        admit(l)
    if active:
        time.sleep(STEP)
        step()
'''


class Args(unittest.TestCase):
    def test_parallel_key_is_deepseek_parallel(self):
        ds = {"arch": "deepseek41"}
        self.assertEqual(parallel_args({**ds, "parallel": 4}, []), ["--parallel", "4"])
        self.assertEqual(parallel_args({**ds, "parallel": 1}, []), [])
        self.assertEqual(parallel_args({**ds}, []), [])                                       # (absent: as before)
        self.assertEqual(parallel_args({**ds, "parallel": 3}, ["--parallel", "2"]), [])       # the args' own value wins
        self.assertEqual(parallel_args({**ds, "parallel": 3}, ["--batch", "2"]), [])
        self.assertEqual(parallel_args({**ds, "parallel": "4"}, []), [])                      # said and ignored
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            self.assertEqual(parallel_args({**ds, "parallel": 12}, []), ["--parallel", "8"])
        self.assertIn("at most 8", buf.getvalue())

    def test_qwen_keeps_batch(self):
        self.assertEqual(parallel_args({"parallel": 4}, []), ["--batch", "4"])
        self.assertEqual(parallel_args({"arch": "qwen38", "parallel": 4}, []), ["--batch", "4"])


class Engine(unittest.TestCase):
    def start(self, n, *, pack=False):
        self.tmp = tempfile.TemporaryDirectory()
        script = Path(self.tmp.name) / "fake_ds.py"
        script.write_text(FAKE_DS, encoding="utf-8")
        self.log = Path(self.tmp.name) / "requests.log"
        real = server.subprocess.Popen
        self._script = script
        self._real_popen = real
        extra = ["--parallel", str(n), "--log", str(self.log)]
        if pack:
            extra += ["--pack", self.tmp.name]
        with mock.patch.object(server.subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            self.engine = StrataEngine("strata-dsv41" if pack else "strata", extra)

    def restart_engine(self):
        real, script = self._real_popen, self._script
        with mock.patch.object(server.subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            self.engine.restart()

    def tearDown(self):
        if getattr(self, "httpd", None):
            self.httpd.shutdown()
            self.httpd.server_close()
        if getattr(self, "engine", None):
            self.engine.unload()
        if getattr(self, "tmp", None):
            self.tmp.cleanup()

    def run_one(self, ids, out, cancel=None, stop_after=None):
        cancel = cancel or threading.Event()
        got = []
        g = self.engine.generate(ids, 64, {}, cancel)
        for t in g:
            if t is None:
                continue
            got.append(t)
            if stop_after is not None and len(got) >= stop_after:
                g.close()
                break
        out.append((got, dict(self.engine.last)))

    def test_an_engine_that_runs_fewer_than_asked_is_said(self):
        import contextlib, io
        with mock.patch.dict("os.environ", {"FAKE_CAP": "2"}), contextlib.redirect_stdout(io.StringIO()) as out:
            self.start(4)
        self.assertEqual(self.engine.multi, 2)
        self.assertEqual(self.engine.batch, 2)
        self.assertIn("parallel requests: 4 asked, the engine runs 2", out.getvalue())

    def test_ready_multi_makes_the_engine_parallel(self):
        self.start(3)
        self.assertEqual(self.engine.multi, 3)
        self.assertEqual(self.engine.batch, 3)
        self.engine.unload()
        self.start(1)
        self.assertEqual(self.engine.multi, 0)
        self.assertEqual(self.engine.batch, 0)

    def test_requests_at_once_each_their_own_tokens(self):
        self.start(3, pack=True)
        self.assertTrue(self.engine.dsv41_pack)
        self.assertEqual((self.engine.multi, self.engine.dsv41_multi), (3, 0))
        outs = [[], [], []]
        ths = [threading.Thread(target=self.run_one, args=([65 + i, 66, 67], outs[i])) for i in range(3)]
        t0 = time.monotonic()
        for t in ths:
            t.start()
        for t in ths:
            t.join(30)
        took = time.monotonic() - t0
        for i in range(3):
            got, last = outs[i][0]
            self.assertEqual(got, [65 + i] * 6 + [257])
            self.assertEqual(last["generated"], 7)         # (each its own DONE: thread-local figures)
            self.assertEqual(last["finish"], "stop")
        self.assertLess(took, 7 * 0.03 * 3 * 0.9 + 1.0)      # (together, not one after the other)
        self.assertEqual(self.engine.rid_q, {})             # every request's queue taken down

    def test_a_request_that_leaves_is_stopped_alone(self):
        self.start(2)
        outs = [[], []]
        a = threading.Thread(target=self.run_one, args=([70, 1, 2], outs[0]), kwargs={"stop_after": 2})
        b = threading.Thread(target=self.run_one, args=([71, 1, 2], outs[1]))
        a.start()
        b.start()
        a.join(30)
        b.join(30)
        self.assertEqual(outs[1][0][0], [71] * 6 + [257])   # (the other one ran to its end)
        self.assertEqual(outs[0][0][0], [70, 70])
        text = self.log.read_text()
        self.assertRegex(text, r"STOP \d+")
        self.assertNotIn("\nSTOP\n", text)                  # (not a bare STOP: that ends every request)

    def test_the_gen_line_carries_rid(self):
        self.start(2)
        out = []
        self.run_one([80, 1], out)
        first = self.log.read_text().splitlines()[0]
        self.assertTrue(first.startswith("GEN 64 rid=1 80,1"), first)

    def test_chat_requests_run_at_once(self):
        self.start(2)
        tok = ByteTokenizer()
        svc = Service(self.engine, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

        def chat(text, res, k):
            body = {"messages": [{"role": "user", "content": text}], "max_tokens": 32, "reasoning_effort": "none"}
            req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                res[k] = json.loads(r.read().decode())

        def timed(texts):
            res = {}
            ths = [threading.Thread(target=chat, args=(t, res, i)) for i, t in enumerate(texts)]
            t0 = time.monotonic()
            for t in ths:
                t.start()
            for t in ths:
                t.join(60)
            return time.monotonic() - t0, res

        one, r1 = timed(["u1"])
        two, r2 = timed(["u1", "u2"])
        self.assertEqual(len(r2), 2)
        for r in r2.values():
            self.assertIn("ok, done.", r["choices"][0]["message"]["content"])
        self.assertLess(two, one * 1.7 + 0.3)                  # two at once cost about one

    def test_invalid_max_new_does_not_leak_rid_q(self):
        self.start(2)
        with self.assertRaises(ValueError):
            list(self.engine.generate([80, 1], "bad", {}, threading.Event()))
        self.assertEqual(self.engine.rid_q, {})

    def test_restart_before_send_never_writes_successor_or_leaks_rid_q(self):
        self.start(2)
        eng = self.engine
        old_proc, old_wlock, old_rid_q, old_eof = eng._multi_state
        succ_stdin = io.StringIO()
        succ_proc = SimpleNamespace(stdin=succ_stdin, poll=lambda: 0)
        new_rid_q = {}

        class RestartOnRegisterDict(dict):
            def __setitem__(self, k, v):
                super().__setitem__(k, v)
                eng.proc = succ_proc
                eng.rid_q = new_rid_q
                eng._multi_state = (succ_proc, threading.Lock(), new_rid_q, [False])

        hooked = RestartOnRegisterDict()
        eng.rid_q = hooked
        eng._multi_state = (old_proc, old_wlock, hooked, old_eof)
        with self.assertRaises(server.EngineDied):
            list(eng.generate([80, 1], 16, {}, threading.Event()))
        self.assertEqual(succ_stdin.getvalue(), "")
        self.assertEqual(hooked, {})
        self.assertEqual(new_rid_q, {})
        eng.proc = old_proc
        eng._multi_state = (old_proc, old_wlock, hooked, old_eof)

    def test_restart_during_validation_never_writes_successor_or_leaks_rid_q(self):
        self.start(2)
        eng = self.engine
        old_proc = eng.proc
        old_multi = eng.multi
        old_state = eng._multi_state
        old_rid_q = eng.rid_q
        old_lines = eng.lines
        old_ended = eng.ended
        old_gen = eng.gen

        def run_case(mutate):
            succ_stdin = io.StringIO()
            succ_proc = SimpleNamespace(stdin=succ_stdin, poll=lambda: None)
            new_rid_q = {}

            class RestartOnValidationIds:
                def __len__(self):
                    return 2

                def __iter__(self):
                    mutate(succ_proc, new_rid_q)
                    return iter((80, 1))

            try:
                with self.assertRaises(server.EngineDied):
                    list(eng.generate(RestartOnValidationIds(), 16, {}, threading.Event()))
                self.assertEqual(succ_stdin.getvalue(), "")
                self.assertEqual(old_rid_q, {})
                self.assertEqual(new_rid_q, {})
            finally:
                eng.proc = old_proc
                eng.multi = old_multi
                eng._multi_state = old_state
                eng.rid_q = old_rid_q
                eng.lines = old_lines
                eng.ended = old_ended
                eng.gen = old_gen

        def case_pre_ready_ended(succ_proc, _new_rid_q):
            eof_q = queue.Queue()
            eof_q.put(None)
            eng.multi = 0
            eng._multi_state = None
            eng.proc = succ_proc
            eng.lines = eof_q
            eng.ended = True

        def case_pre_ready_live(succ_proc, _new_rid_q):
            eof_q = queue.Queue()
            eof_q.put(None)
            eng.multi = 0
            eng._multi_state = None
            eng.proc = succ_proc
            eng.lines = eof_q
            eng.ended = False

        def case_full_restart(succ_proc, new_rid_q):
            eng.gen = old_gen + 1
            eng.multi = 2
            eng.proc = succ_proc
            eng.rid_q = new_rid_q
            eng._multi_state = (succ_proc, threading.Lock(), new_rid_q, [False])
            eng.ended = False

        for mutate in (case_pre_ready_ended, case_pre_ready_live, case_full_restart):
            run_case(mutate)

    def test_solo_restart_during_validation_never_writes_successor(self):
        self.start(1)
        eng = self.engine
        old_proc = eng.proc
        succ_stdin = io.StringIO()
        succ_proc = SimpleNamespace(stdin=succ_stdin, poll=lambda: None)

        class RestartOnValidationIds:
            def __len__(self):
                return 2

            def __iter__(self):
                eng.proc = succ_proc
                return iter((80, 1))

        try:
            with self.assertRaises(server.EngineDied):
                list(eng.generate(RestartOnValidationIds(), 16, {}, threading.Event()))
            self.assertEqual(succ_stdin.getvalue(), "")
        finally:
            eng.proc = old_proc

    def test_paused_multi_request_after_restart_does_not_kill_successor(self):
        self.start(2)
        eng = self.engine
        eng.silence_s = 0.15
        # Case A: paused after first PP, old process crashes & restarts, resumed past silence_s.
        gen = eng.generate([80] * 12, 16, {}, threading.Event())
        self.assertIsNone(next(gen))
        old_proc = eng.proc
        old_proc.kill()
        old_proc.wait(timeout=5)
        self.restart_engine()
        succ = eng.proc
        time.sleep(0.25)
        with self.assertRaises(server.EngineDied) as cm:
            list(gen)
        self.assertNotIsInstance(cm.exception, server.EngineSilent)
        self.assertTrue(eng.alive())
        self.assertIs(eng.proc, succ)
        self.assertIsNone(succ.poll())
        self.assertIsNone(eng.silent_note)
        out = []
        self.run_one([81, 1], out)
        self.assertEqual(out[0][0], [81] * 6 + [257])

        # Case B: paused after first token, restarted, then closed (STOP-drain) past silence_s.
        gen2 = eng.generate([82] * 12, 16, {}, threading.Event())
        tok = None
        while tok is None:
            tok = next(gen2)
        self.assertEqual(tok, ord("o"))
        self.restart_engine()
        succ2 = eng.proc
        time.sleep(0.25)
        gen2.close()
        self.assertTrue(eng.alive())
        self.assertIs(eng.proc, succ2)
        self.assertIsNone(succ2.poll())
        self.assertIsNone(eng.silent_note)
        out2 = []
        self.run_one([83, 1], out2)
        self.assertEqual(out2[0][0], [83] * 6 + [257])

    def test_batched_restart_to_zero_slots_during_validation_does_not_strand(self):
        self.start(1)
        eng = self.engine
        old_proc = eng.proc
        old_gen = eng.gen
        old_batch = eng.batch
        old_multi = eng.multi
        old_state = eng._multi_state
        old_slot_busy = eng.slot_busy
        old_slot_q = eng.slot_q
        succ_stdin = io.StringIO()
        succ_proc = SimpleNamespace(stdin=succ_stdin, poll=lambda: None)

        eng.batch = 2
        eng.multi = 0
        eng._multi_state = None
        eng.slot_busy = [False, False]
        eng.slot_q = [queue.Queue(), queue.Queue()]

        def simulate_restart(*_a, **_kw):
            eng.proc = succ_proc
            eng.gen = old_gen + 1
            eng.batch = 0
            eng.slot_busy = []
            eng.slot_q = []

        try:
            with mock.patch.object(server.bias_api, "validate_request", side_effect=simulate_restart), \
                    mock.patch.object(eng, "generate_batched", side_effect=AssertionError("must not enter generate_batched")):
                with self.assertRaises(server.EngineDied):
                    list(eng.generate([80, 1], 1, {}, threading.Event()))
            self.assertEqual(succ_stdin.getvalue(), "")
        finally:
            eng.proc = old_proc
            eng.gen = old_gen
            eng.batch = old_batch
            eng.multi = old_multi
            eng._multi_state = old_state
            eng.slot_busy = old_slot_busy
            eng.slot_q = old_slot_q

    def test_close_induced_cancel_after_restart_raises_engine_closing(self):
        self.start(2)
        eng = self.engine
        gen = eng.generate([80] * 12, 64, {}, threading.Event())
        tok = None
        while tok is None:
            tok = next(gen)
        self.assertEqual(tok, ord("o"))
        self.restart_engine()
        self.assertFalse(eng.closing)
        self.assertTrue(eng.alive())
        with self.assertRaises(server.EngineClosing):
            list(gen)
        self.assertTrue(eng.alive())
        out = []
        self.run_one([84, 1], out)
        self.assertEqual(out[0][0], [84] * 6 + [257])

    def test_predecessor_fatal_gpu_error_after_restart_does_not_kill_successor(self):
        # Solo path: predecessor queues ERR fatal GPU error, restart brings up healthy successor
        eng = StrataEngine.__new__(StrataEngine)
        old_lines = queue.Queue()
        old_proc = SimpleNamespace(stdin=io.StringIO(), poll=lambda: None, wait=lambda timeout=None: None)
        succ_proc = SimpleNamespace(stdin=io.StringIO(), poll=lambda: None, wait=lambda timeout=None: None)
        eng.proc, eng.lines, eng.ended, eng.closing = old_proc, old_lines, False, False
        eng._closing_flag = [False]
        eng.gen, eng.batch, eng.multi, eng._multi_state = 1, 0, 0, None
        eng.can_stop, eng.silence_s, eng.log_path, eng.last_err = True, 0, None, None
        eng.sampling_keys = lambda sampling, **kw: ""
        old_lines.put("T 80\n")
        old_lines.put("ERR fatal GPU error: simulated device lost\n")
        gen = eng.generate([80, 1], 16, {}, threading.Event())
        self.assertEqual(next(gen), 80)
        # Restart installs healthy successor
        eng.proc, eng.lines, eng.gen, eng.ended, eng.closing = succ_proc, queue.Queue(), 2, False, False
        eng._closing_flag = [False]
        with self.assertRaises(server.EngineDied):
            list(gen)
        self.assertTrue(eng.alive())
        self.assertFalse(eng.ended)
        self.assertIsNone(eng.last_err)

        # Multi path: real fake engine restarted before old request consumes ERR fatal GPU error
        self.start(2)
        eng2 = self.engine
        gen2 = eng2.generate([80] * 12, 64, {}, threading.Event())
        self.assertIsNone(next(gen2))
        old_rq = eng2.rid_q[1]
        old_proc2 = eng2.proc
        old_proc2.kill()
        old_proc2.wait(timeout=5)
        self.restart_engine()
        # Drain EOF pushed by old pump and inject a late fatal GPU ERR on the predecessor queue
        while not old_rq.empty():
            old_rq.get_nowait()
        old_rq.put("ERR fatal GPU error: late predecessor fault\n")
        with self.assertRaises(server.EngineDied):
            list(gen2)
        self.assertTrue(eng2.alive())
        self.assertFalse(eng2.ended)
        self.assertIsNone(eng2.last_err)
        out = []
        self.run_one([85, 1], out)
        self.assertEqual(out[0][0], [85] * 6 + [257])

    @staticmethod
    def _bare_batched_engine(n=2):
        import collections
        eng = StrataEngine.__new__(StrataEngine)
        eng.proc = SimpleNamespace(stdin=io.StringIO(), poll=lambda: None, wait=lambda timeout=None: None)
        eng.lines = queue.Queue()
        eng.ended, eng.closing, eng.starting = False, False, False
        eng._closing_flag = [False]
        eng.gen, eng.batch, eng.multi, eng._multi_state = 1, n, 0, None
        eng.can_stop, eng.silence_s, eng.log_path, eng.last_err = True, 0, None, None
        eng.slot_groups, eng.slot_gs = 1, 0
        eng.slot_order = list(range(n))
        eng.slot_group = [0] * n
        eng.slot_q = [queue.Queue() for _ in range(n)]
        eng.slot_busy = [False] * n
        eng.slot_claims, eng.slot_releasing, eng._orphan_seen = set(), set(), {}
        eng.slot_held = [[] for _ in range(n)]
        eng.slot_prompt = [[] for _ in range(n)]
        eng.slot_used = [0.0] * n
        eng.slot_live = [None] * n
        eng.slot_cv = threading.Condition()
        eng.waiting, eng.admitting = 0, 0
        eng.par_counters = {"queued": 0, "queue_wait_s": 0.0}
        eng.wait_lens = []
        eng.arrivals = collections.deque(maxlen=64)
        eng.ctl_epoch = 0
        eng.ctl = threading.Lock()
        eng.wlock = threading.Lock()
        eng.sampling_keys = lambda sampling, **kw: ""
        eng.pen_from_key = lambda *a, **kw: ""
        eng.info = {}
        return eng

    def test_batched_close_cancel_solo_and_bdone_after_restart_raise_engine_closing(self):
        # Part A: batched solo leg receives DONE ... cancel after close() + restart; must raise EngineClosing and never BGEN successor
        eng = self._bare_batched_engine(2)
        cflag1 = eng._closing_flag
        eng.lines.put("T 81\n")
        eng.lines.put("DONE 1 2 1.0 1.0 cancel 0 0 0\n")
        gen = eng.generate_batched([81, 1], 8, {}, threading.Event())
        self.assertEqual(next(gen), 81)
        # Close + restart installs live successor with closing=False
        cflag1[0] = True
        succ_stdin = io.StringIO()
        eng.proc = SimpleNamespace(stdin=succ_stdin, poll=lambda: None, wait=lambda timeout=None: None)
        eng.gen, eng.closing, eng._closing_flag = 2, False, [False]
        eng.lines = queue.Queue()
        eng.slot_q = [queue.Queue(), queue.Queue()]
        eng.slot_busy = [False, False]
        eng.slot_held = [[], []]
        eng.slot_prompt = [[], []]
        eng.slot_live = [None, None]
        eng.slot_used = [0.0, 0.0]
        with self.assertRaises(server.EngineClosing):
            list(gen)
        self.assertEqual(succ_stdin.getvalue(), "")
        self.assertFalse(eng.ctl.locked())

        # Part B: slot leg receives BDONE ... cancel after close() + restart to 0 batch slots; must raise EngineClosing, not IndexError
        eng2 = self._bare_batched_engine(2)
        cflag2 = eng2._closing_flag
        eng2.slot_busy[1] = True  # force slot 0 admission instead of solo leg
        eng2.lines.put("T 81\n")
        eng2.lines.put("DONE 1 2 1.0 1.0 stop 0 0 0\n")
        eng2.lines.put("BADM 0 1\n")
        gen2 = eng2.generate_batched([81, 1], 8, {}, threading.Event())
        self.assertEqual(next(gen2), 81)  # admission token (BGEN sent, slot 0 cleared)
        eng2.slot_q[0].put("BT 0 81\n")
        eng2.slot_q[0].put("BDONE 0 2 cancel 1.0\n")
        self.assertEqual(next(gen2), 81)  # slot BT token
        # Close + restart to successor with 0 batch slots
        cflag2[0] = True
        eng2.proc = SimpleNamespace(stdin=io.StringIO(), poll=lambda: None, wait=lambda timeout=None: None)
        eng2.gen, eng2.closing, eng2._closing_flag = 2, False, [False]
        eng2.batch, eng2.slot_q, eng2.slot_busy, eng2.slot_held, eng2.slot_prompt, eng2.slot_live, eng2.slot_used = (
            0, [], [], [], [], [], []
        )
        with self.assertRaises(server.EngineClosing):
            list(gen2)

    def test_batched_restart_to_zero_slots_after_dispatch_and_during_ctl_wait(self):
        # Part A: restart to batch=0 right after generate()'s dispatch check, before generate_batched() runs
        eng = self._bare_batched_engine(2)
        orig_batched = eng.generate_batched

        def restart_then_batched(*a, **kw):
            eng.proc = SimpleNamespace(stdin=io.StringIO(), poll=lambda: None, wait=lambda timeout=None: None)
            eng.gen, eng.batch, eng.slot_q, eng.slot_busy, eng.slot_held = 2, 0, [], [], []
            return orig_batched(*a, **kw)

        with mock.patch.object(eng, "generate_batched", side_effect=restart_then_batched):
            with self.assertRaises(server.EngineDied):
                list(eng.generate([80, 1], 1, {}, threading.Event()))

        # Part B: restart to batch=0 while request is waiting on ctl inside _take_control()
        eng2 = self._bare_batched_engine(2)
        eng2.ctl.acquire()
        err = []

        def run():
            try:
                list(eng2.generate_batched([80, 1], 1, {}, threading.Event()))
            except BaseException as exc:  # noqa: BLE001
                err.append(exc)

        th = threading.Thread(target=run, daemon=True)
        th.start()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with eng2.slot_cv:
                if eng2.waiting >= 1:
                    break
            time.sleep(0.01)
        self.assertGreaterEqual(eng2.waiting, 1)
        # Successor comes up with 0 batch slots while request waits for ctl
        eng2.proc = SimpleNamespace(stdin=io.StringIO(), poll=lambda: None, wait=lambda timeout=None: None)
        eng2.gen, eng2.batch, eng2.slot_q, eng2.slot_busy, eng2.slot_held = 2, 0, [], [], []
        eng2.ctl.release()
        with eng2.slot_cv:
            eng2.slot_cv.notify_all()
        th.join(5.0)
        self.assertFalse(th.is_alive(), "batched request stranded waiting for slots after restart to batch=0")
        self.assertEqual(len(err), 1)
        self.assertIsInstance(err[0], server.EngineDied)
        self.assertFalse(eng2.ctl.locked())

    def test_batched_bdone_going_solo_restart_during_ctl_wait_raises_engine_died(self):
        eng = self._bare_batched_engine(2)
        eng.info = {"slot_cache": 1}
        eng.slot_busy[1] = True  # force slot 0 admission
        eng.lines.put("T 81\n")
        eng.lines.put("DONE 1 2 1.0 1.0 stop 0 0 0\n")
        eng.lines.put("BADM 0 1\n")
        gen = eng.generate_batched([81, 1], 64, {}, threading.Event())
        self.assertEqual(next(gen), 81)  # admission token
        # Neighbor finishes so slot 0 triggers going_solo on its next BT
        eng.slot_busy[1] = False
        eng.slot_q[0].put("BT 0 81\n")
        eng.slot_q[0].put("BDONE 0 2 cancel 1.0\n")
        self.assertEqual(next(gen), 81)  # slot BT triggers BSTOP -> going_solo
        succ_stdin = io.StringIO()
        succ_proc = SimpleNamespace(stdin=succ_stdin, poll=lambda: None, wait=lambda timeout=None: None)
        orig_take = eng._take_control
        hook_called = [False]

        def restart_during_take(*a, **kw):
            hook_called[0] = True
            eng.proc = succ_proc
            eng.gen = 2
            eng.lines = queue.Queue()
            eng.slot_q = [queue.Queue(), queue.Queue()]
            eng.slot_busy = [False, False]
            eng.slot_held = [[], []]
            eng.slot_prompt = [[], []]
            eng.slot_live = [None, None]
            eng.slot_used = [0.0, 0.0]
            return (yield from orig_take(*a, **kw))

        with mock.patch.object(eng, "_take_control", side_effect=restart_during_take):
            with self.assertRaises(server.EngineDied):
                list(gen)
        self.assertTrue(hook_called[0])
        self.assertEqual(succ_stdin.getvalue(), "")
        self.assertFalse(eng.ctl.locked())

    def test_control_fatal_gpu_error_during_replacement_startup_preserves_last_err(self):
        eng = self._bare_batched_engine(2)
        old_lines = eng.lines
        old_lines.put("T 80\n")
        old_lines.put("ERR fatal GPU error: predecessor card fault\n")
        gen = eng.generate_batched([80, 1], 8, {}, threading.Event())
        self.assertEqual(next(gen), 80)
        # Replacement process is starting (gen still 1 before READY, proc already swapped, last_err cleared)
        eng.proc = SimpleNamespace(stdin=io.StringIO(), poll=lambda: None, wait=lambda timeout=None: None)
        eng.last_err = None
        eng.ended = True
        with self.assertRaises(server.EngineDied):
            list(gen)
        self.assertIsNone(eng.last_err)
        self.assertFalse(eng.ctl.locked())

    def test_batched_restart_to_zero_slots_after_slot_claim_raises_engine_died_not_index_error(self):
        eng = self._bare_batched_engine(2)
        succ_stdin = io.StringIO()
        succ_proc = SimpleNamespace(stdin=succ_stdin, poll=lambda: None, wait=lambda timeout=None: None)

        def restart_after_claim(*_a, **_kw):
            eng.proc = succ_proc
            eng.gen = 2
            eng.batch = 0
            eng.slot_q = []
            eng.slot_busy = []
            eng.slot_live = []
            eng.slot_held = []
            eng.slot_prompt = []
            return ""

        with mock.patch.object(eng, "pen_from_key", side_effect=restart_after_claim):
            with self.assertRaises(server.EngineDied):
                list(eng.generate_batched([80, 1], 1, {}, threading.Event()))
        self.assertEqual(succ_stdin.getvalue(), "")
        self.assertFalse(eng.ctl.locked())

    def test_cancel_stop_and_slot_timeout_bstop_never_reach_pre_ready_replacement(self):
        # Part A: _control() cancel while replacement is starting (gen still 1, lines still same queue, proc swapped)
        eng = self._bare_batched_engine(2)
        old_proc = eng.proc
        starting_stdin = io.StringIO()
        starting_proc = SimpleNamespace(stdin=starting_stdin, poll=lambda: None, wait=lambda timeout=None: None)
        cancel = threading.Event()
        cancel.set()

        class EmptyOnceThenEof(queue.Queue):
            def __init__(self):
                super().__init__()
                self._step = 0

            def get(self, block=True, timeout=None):
                self._step += 1
                if self._step == 1:
                    raise queue.Empty
                return None

        eng.lines = EmptyOnceThenEof()
        eng.proc = starting_proc  # pre-READY replacement installed; gen still 1 and eng.lines still same object
        with self.assertRaises(server.EngineDied):
            list(eng._control(cancel, lambda _t: None, lines_q=eng.lines, born=1, proc=old_proc))
        self.assertEqual(starting_stdin.getvalue(), "")

        # Part B: slot timeout path in generate_batched() with cancel set after pre-READY replacement
        eng2 = self._bare_batched_engine(2)
        eng2.slot_busy[1] = True  # force slot 0 admission
        eng2.lines.put("T 81\n")
        eng2.lines.put("DONE 1 2 1.0 1.0 stop 0 0 0\n")
        eng2.lines.put("BADM 0 1\n")
        cancel2 = threading.Event()
        gen2 = eng2.generate_batched([81, 1], 8, {}, cancel2)
        self.assertEqual(next(gen2), 81)  # admitted into slot 0
        starting_stdin2 = io.StringIO()
        eng2.proc = SimpleNamespace(stdin=starting_stdin2, poll=lambda: None, wait=lambda timeout=None: None)
        cancel2.set()
        with mock.patch.object(eng2.slot_q[0], "get", side_effect=queue.Empty):
            with self.assertRaises(server.EngineDied):
                list(gen2)
        self.assertEqual(starting_stdin2.getvalue(), "")

    def test_send_for_rechecks_proc_under_wlock_never_writes_replacement(self):
        eng = self._bare_batched_engine(2)
        old_proc = eng.proc
        succ_stdin = io.StringIO()
        succ_proc = SimpleNamespace(stdin=succ_stdin, poll=lambda: None, wait=lambda timeout=None: None)

        class SwapOnEnterLock:
            def __enter__(self):
                eng.proc = succ_proc
                return self

            def __exit__(self, *args):
                return False

        eng.wlock = SwapOnEnterLock()
        with self.assertRaises(server.EngineDied):
            eng._send_for(1, "BSTOP 0", proc=old_proc)
        self.assertEqual(succ_stdin.getvalue(), "")

    def test_restart_during_pick_slot_rejects_continuation_and_zero_slot_replacement(self):
        # Part A: continuation (out=[81] from solo leg) restarted during pick_slot() onto a 2-slot replacement
        eng = self._bare_batched_engine(2)
        eng.lines.put("T 81\n")
        eng.lines.put("DONE 1 2 1.0 1.0 cancel 0 0 0\n")
        gen = eng.generate_batched([81, 1], 8, {}, threading.Event())
        self.assertEqual(next(gen), 81)
        succ_stdin = io.StringIO()
        succ_proc = SimpleNamespace(stdin=succ_stdin, poll=lambda: None, wait=lambda timeout=None: None)
        orig_pick = eng.pick_slot

        def pick_then_restart(*a, **kw):
            s = orig_pick(*a, **kw)
            eng.proc = succ_proc
            eng.gen = 2
            eng.lines = queue.Queue()
            eng.slot_q = [queue.Queue(), queue.Queue()]
            eng.slot_busy = [False, False]
            eng.slot_live = [None, None]
            eng.slot_held = [[], []]
            eng.slot_prompt = [[], []]
            return s

        with mock.patch.object(eng, "pick_slot", side_effect=pick_then_restart):
            with self.assertRaises(server.EngineDied):
                list(gen)
        self.assertEqual(succ_stdin.getvalue(), "")
        self.assertFalse(eng.ctl.locked())

        # Part B: restart during pick_slot() onto a 0-slot replacement must raise EngineDied, not IndexError
        eng2 = self._bare_batched_engine(2)
        succ_stdin2 = io.StringIO()
        succ_proc2 = SimpleNamespace(stdin=succ_stdin2, poll=lambda: None, wait=lambda timeout=None: None)
        orig_pick2 = eng2.pick_slot

        def pick_then_zero_slots(*a, **kw):
            s = orig_pick2(*a, **kw)
            eng2.proc = succ_proc2
            eng2.gen = 2
            eng2.batch = 0
            eng2.slot_q = []
            eng2.slot_busy = []
            eng2.slot_live = []
            eng2.slot_held = []
            eng2.slot_prompt = []
            return s

        with mock.patch.object(eng2, "pick_slot", side_effect=pick_then_zero_slots):
            with self.assertRaises(server.EngineDied):
                list(eng2.generate_batched([80, 1], 1, {}, threading.Event()))
        self.assertEqual(succ_stdin2.getvalue(), "")
        self.assertFalse(eng2.ctl.locked())

    def test_quarantine_control_never_sends_bstop_to_pre_ready_replacement(self):
        eng = self._bare_batched_engine(2)
        old_proc = eng.proc
        eng.slot_busy[0] = True
        eng.slot_claims.add(0)
        starting_stdin = io.StringIO()
        starting_proc = SimpleNamespace(stdin=starting_stdin, poll=lambda: None, wait=lambda timeout=None: None)

        class SyncThread:
            def __init__(self, target, daemon=True):
                self._target = target

            def start(self):
                self._target()

        def alive_then_swap():
            eng.proc = starting_proc  # pre-READY replacement; eng.gen is still 1
            return True

        with mock.patch.object(server.threading, "Thread", SyncThread), \
                mock.patch.object(eng, "_drain_control", return_value="BADM 0 1\n"), \
                mock.patch.object(eng, "alive", side_effect=alive_then_swap):
            eng._quarantine_control("BADM", 1, eng.lines, 0, False, proc=old_proc)
        self.assertEqual(starting_stdin.getvalue(), "")

    def test_release_slot_when_done_zero_slot_replacement_during_wlock_no_index_error(self):
        eng = self._bare_batched_engine(2)
        old_proc = eng.proc
        succ_stdin = io.StringIO()
        succ_proc = SimpleNamespace(stdin=succ_stdin, poll=lambda: None, wait=lambda timeout=None: None)

        class ZeroSlotSwapLock:
            def __enter__(self):
                eng.proc = succ_proc
                eng.gen = 2
                eng.batch = 0
                eng.slot_q = []
                eng.slot_busy = []
                eng.slot_held = []
                eng.slot_live = []
                return self

            def __exit__(self, *args):
                return False

        eng.wlock = ZeroSlotSwapLock()
        eng._release_slot_when_done(0, None, born=1, proc=old_proc)
        self.assertEqual(succ_stdin.getvalue(), "")

    def test_pick_slot_restart_to_empty_slot_held_mid_call_no_index_error(self):
        eng = self._bare_batched_engine(2)
        orig_prefix = StrataEngine._slot_prefix

        def swap_mid_pick(b, prompt, agreed, slot_held=None, slot_prompt=None):
            eng.batch = 0
            eng.slot_busy = []
            eng.slot_held = []
            eng.slot_prompt = []
            eng.slot_used = []
            return orig_prefix(eng, b, prompt, agreed, slot_held=slot_held, slot_prompt=slot_prompt)

        with mock.patch.object(eng, "_slot_prefix", side_effect=swap_mid_pick):
            picked = eng.pick_slot([80, 1])
        self.assertIn(picked, (0, 1))

    def test_continuation_swap_after_pick_validation_never_sends_bgen_to_replacement(self):
        # Swap happens right after the identity checks (on `self.multi` read), BEFORE born/proc0/slot_live0 assignment,
        # so any post-validation read from `self.*` would adopt the replacement and send BGEN to it.
        swap_armed = [False]
        succ_stdin = io.StringIO()
        succ_proc = SimpleNamespace(stdin=succ_stdin, poll=lambda: None, wait=lambda timeout=None: None)

        class SwapAfterValidationEngine(StrataEngine):
            @property
            def multi(self):
                if swap_armed[0]:
                    swap_armed[0] = False
                    self.proc = succ_proc
                    self.gen = 2
                    self.lines = queue.Queue()
                    self.slot_q = [queue.Queue(), queue.Queue()]
                    self.slot_busy = [False, False]
                    self.slot_live = [None, None]
                    self.slot_held = [[], []]
                    self.slot_prompt = [[], []]
                    self.slot_claims = set()
                return 0

            @multi.setter
            def multi(self, _v):
                pass

        eng = self._bare_batched_engine(2)
        eng.__class__ = SwapAfterValidationEngine
        eng.lines.put("T 81\n")
        eng.lines.put("DONE 1 2 1.0 1.0 cancel 0 0 0\n")
        gen = eng.generate_batched([81, 1], 8, {}, threading.Event())
        self.assertEqual(next(gen), 81)
        orig_pick = eng.pick_slot

        def arm_on_pick(*a, **kw):
            s = orig_pick(*a, **kw)
            swap_armed[0] = True
            return s

        with mock.patch.object(eng, "pick_slot", side_effect=arm_on_pick):
            with self.assertRaises(server.EngineDied):
                list(gen)
        self.assertFalse(swap_armed[0])
        self.assertEqual(succ_stdin.getvalue(), "")
        self.assertEqual(eng.slot_busy, [False, False])
        self.assertEqual(eng.slot_claims, set())
        self.assertFalse(eng.ctl.locked())

    def test_give_way_restart_during_pick_slot_leaves_replacement_clean(self):
        for repl_slots in (0, 2):
            with self.subTest(repl_slots=repl_slots):
                eng = self._bare_batched_engine(2)
                eng.lines.put("PP 32 100 10.0 3200.0\n")
                eng.lines.put(None)
                succ_stdin = io.StringIO()
                succ_proc = SimpleNamespace(stdin=succ_stdin, poll=lambda: None, wait=lambda timeout=None: None)
                orig_pick = eng.pick_slot

                def pick_then_restart(*a, **kw):
                    s = orig_pick(*a, **kw)
                    eng.proc = succ_proc
                    eng.gen = 2
                    eng.batch = repl_slots
                    eng.slot_q = [queue.Queue() for _ in range(repl_slots)]
                    eng.slot_busy = [False] * repl_slots
                    eng.slot_held = [[] for _ in range(repl_slots)]
                    eng.slot_live = [None] * repl_slots
                    eng.slot_prompt = [[] for _ in range(repl_slots)]
                    eng.slot_claims = set()
                    return s

                with mock.patch.object(eng, "_shorter_waiting", return_value=True), \
                        mock.patch.object(eng, "pick_slot", side_effect=pick_then_restart):
                    with self.assertRaises(server.EngineDied):
                        list(eng.generate_batched([80] * 100, 16, {}, threading.Event()))
                self.assertEqual(succ_stdin.getvalue(), "")
                self.assertEqual(eng.slot_busy, [False] * repl_slots)
                self.assertEqual(eng.slot_claims, set())
                self.assertFalse(eng.ctl.locked())

    def test_coalesce_restart_during_pick_slot_never_sends_bco_to_replacement(self):
        eng = self._bare_batched_engine(2)
        old_proc = eng.proc
        follower_cancel = threading.Event()
        follower_prompt = [90] * 64
        eng.wait_lens.append([len(follower_prompt), time.monotonic(), True, follower_prompt, follower_cancel])
        succ_stdin = io.StringIO()
        succ_proc = SimpleNamespace(stdin=succ_stdin, poll=lambda: None, wait=lambda timeout=None: None)
        orig_pick = eng.pick_slot

        def pick_then_restart(*a, **kw):
            s = orig_pick(*a, **kw)
            eng.proc = succ_proc
            eng.gen = 2
            eng.slot_q = [queue.Queue(), queue.Queue()]
            eng.slot_busy = [False, False]
            eng.slot_held = [[], []]
            eng.slot_live = [None, None]
            eng.slot_claims = set()
            return s

        with mock.patch.object(server, "COALESCE_PREFILL", 2), \
                mock.patch.object(server, "COALESCE_MIN_REQS", 1), \
                mock.patch.object(server, "COALESCE_WAIT_MS", 0), \
                mock.patch.object(eng, "pick_slot", side_effect=pick_then_restart):
            eng._coalesce(threading.Event(), [80] * 64, born=1, proc=old_proc)
        self.assertEqual(succ_stdin.getvalue(), "")
        self.assertEqual(eng.slot_busy, [False, False])
        self.assertEqual(eng.slot_claims, set())
        self.assertIsNone(getattr(follower_cancel, "_strata_preslot", None))

    def test_release_preslot_zero_slot_swap_after_len_check_no_index_error(self):
        eng = self._bare_batched_engine(2)
        eng.slot_busy[0] = True
        eng.slot_claims.add(0)
        cancel = threading.Event()
        cancel._strata_preslot = 0
        cancel._strata_preslot_gen = 1
        cancel._strata_preslot_proc = eng.proc

        class SwapOnLenList(list):
            def __len__(self):
                n = super().__len__()
                eng.gen = 2
                eng.batch = 0
                eng.slot_busy = []
                eng.slot_claims = set()
                return n

        old_busy = SwapOnLenList([True, False])
        old_claims = {0}
        eng.slot_busy = old_busy
        eng.slot_claims = old_claims
        eng._release_preslot(cancel)
        self.assertFalse(old_busy[0])
        self.assertEqual(old_claims, set())
        self.assertEqual(eng.slot_busy, [])

    def test_solo_reserved_cleanup_zero_slot_swap_no_index_error(self):
        # Solo leg reserves slot 0 in give_way(), finishes normally without yielding, and a restart to 0 slots
        # occurs right as cleanup enters slot_cv; must clean the captured old tables without IndexError.
        eng = self._bare_batched_engine(2)
        eng.lines.put("PP 32 100 10.0 3200.0\n")
        eng.lines.put("T 81\n")
        eng.lines.put("DONE 1 100 10.0 1.0 stop 0 0 0\n")
        old_busy = eng.slot_busy
        old_claims = eng.slot_claims
        swap_armed = [False]

        class SwapOnCleanupCv(threading.Condition):
            def __enter__(self):
                res = super().__enter__()
                if swap_armed[0]:
                    swap_armed[0] = False
                    eng.gen = 2
                    eng.batch = 0
                    eng.slot_busy = []
                    eng.slot_claims = set()
                return res

        eng.slot_cv = SwapOnCleanupCv()
        gen = eng.generate_batched([80] * 100, 16, {}, threading.Event())
        with mock.patch.object(eng, "_shorter_waiting", return_value=True):
            self.assertIsNone(next(gen))  # PP heartbeat runs give_way() -> reserves slot 0
            self.assertTrue(old_busy[0])
            self.assertIn(0, old_claims)
            self.assertEqual(next(gen), 81)
            swap_armed[0] = True
            self.assertEqual(list(gen), [])
        self.assertFalse(swap_armed[0])
        self.assertFalse(old_busy[0])
        self.assertEqual(old_claims, set())
        self.assertEqual(eng.slot_busy, [])
        self.assertFalse(eng.ctl.locked())


if __name__ == "__main__":
    unittest.main()
