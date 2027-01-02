"""Exercise both request-id protocols through the real READY, pump and generate paths."""
import subprocess
import sys
import threading
import unittest
from unittest import mock

from serve import server


# A solo engine acknowledges a request exactly once. A pack tags every
# record, even when INFO advertises the same capability as the solo engine.
# Tokens 10..17 park eight live requests after PP until the second is stopped.
_FAKE = r"""
import sys

pack, ack = map(int, sys.argv[1:3])
print("INFO engine=0.2.49" + (" rid=1" if ack else ""))
print("READY 4096 stop" + (" multi=8" if pack else ""))
pending = {}
waiting = None

def done(rid, reason="stop"):
    generated = 0 if reason == "cancel" else 1
    print(f"DONE{rid} {generated} 1 1.0 1.0 {reason} 0 0 0 0 0")

for line in sys.stdin:
    if line.strip() in ("STOP", "QUIT"):
        if line.strip() == "QUIT":
            break
        if not pack:
            if waiting is not None:
                done("")
                print("RID", waiting, -1)
                waiting = None
            done("", "cancel")
        continue
    f = line.split()
    if f[0] == "STOP":
        assert pack and f == ["STOP", "2"] and len(pending) == 8
        done(" 2", "cancel")
        for r, tok in reversed(list(pending.items())):
            if r == 2:
                continue
            if r == 3:
                print("ERR 3 synthetic failure")
            else:
                print("T", r, tok)
            done(f" {r}")
        pending.clear()
        continue
    assert f[:2] == ["GEN", "8"]
    assert len(f) == (4 if pack or ack else 3)
    if pack or ack:
        assert f[2].startswith("rid=")
        r = int(f[2][4:])
    token = int(f[-1])
    if token == 53 and not pack and ack:
        waiting = r
        continue
    if not pack and ack:
        print("RID", r + 10, -1)
        print("ERR stale")
        print("PP 99 99 1 1")
        print("T 99")
        done("")
        print("RID", r, -1)
    tag = f" {r}" if pack else ""
    if pack and 10 <= token < 18:
        assert r == token - 9
        pending[r] = token
        print("PP", r, "1 1 1 1")
        continue
    if token == 50:
        print("ERR" + tag + " synthetic failure")
    else:
        print("T" + tag, token)
    if token == 51:
        continue
    if token == 52:
        break
    done(tag)
"""


class RequestIdMerge(unittest.TestCase):
    def start(self, pack=False, ack=True):
        self.ack = ack

        def spawn(_what, command, **kwargs):
            if pack:
                self.assertIn("--pack", command)
                self.assertEqual(command[command.index("--parallel") + 1], "8")
            kwargs.setdefault("creationflags", getattr(subprocess, "CREATE_NO_WINDOW", 0))
            return subprocess.Popen([sys.executable, "-u", "-c", _FAKE, str(int(pack)),
                                     str(int(self.ack))], **kwargs)

        for patch in (mock.patch.object(server, "popen", spawn),
                      mock.patch.object(server, "end_leftover_engines"),
                      mock.patch.object(server.oomd_pacer, "make_room")):
            patch.start()
            self.addCleanup(patch.stop)
        args = ["--pack", ".", "--parallel", "8"] if pack else []
        engine = server.StrataEngine("strata-dsv41" if pack else "strata", args)
        self.addCleanup(engine.unload)
        engine.silence_s = 2
        self.assertEqual(engine.info.get("rid"), 1 if ack else None)
        self.assertEqual((engine.multi, engine.dsv41_multi), (8 if pack else 0, 0))
        return engine

    @staticmethod
    def request(engine, token):
        return engine.generate([token], 8, {}, threading.Event())

    def test_solo_skips_leftovers_before_each_ack_and_drains_stop(self):
        e = self.start()
        self.assertEqual(list(self.request(e, 40)), [40])
        self.assertIsNone(getattr(e, "_rid_want", None))
        with self.assertRaisesRegex(ValueError, "synthetic failure"):
            list(self.request(e, 50))
        self.assertIsNone(getattr(e, "_rid_want", None))
        req = self.request(e, 51)
        self.assertEqual(next(req), 51)
        req.close()
        self.assertEqual(e.last["finish"], "cancel")
        self.assertIsNone(getattr(e, "_rid_want", None))
        self.assertEqual(list(self.request(e, 41)), [41])
        self.assertEqual(e._rid_last, 4)
        self.assertEqual((e.rid_n, e.rid_q), (0, {}))

    def test_control_consumes_ack_once(self):
        e = self.start()
        e._ctl_mode = "solo"
        e._send(e._with_rid("GEN 8") + " 41")
        with self.assertRaisesRegex(RuntimeError, "callback"):
            list(e._control(threading.Event(), mock.Mock(side_effect=RuntimeError("callback"))))
        self.assertIsNone(getattr(e, "_rid_want", None))
        # The old DONE remains queued when the callback exits early.
        e._send(e._with_rid("GEN 8") + " 42")
        got = []
        self.assertEqual(list(e._control(threading.Event(), got.append)), [False])
        self.assertEqual(got, [42])
        self.assertIsNone(getattr(e, "_rid_want", None))

    def test_cancel_before_ack_drain_skips_previous_done(self):
        e = self.start()
        cancel = threading.Event()
        cancel.set()
        self.assertEqual(list(e.generate([53], 8, {}, cancel)), [])
        self.assertEqual(e.last["finish"], "cancel")
        self.assertEqual(list(self.request(e, 40)), [40])
        self.assertIsNone(getattr(e, "_rid_want", None))

    def test_restart_forgets_capability_if_new_process_omits_it(self):
        e = self.start()
        self.assertEqual(list(self.request(e, 40)), [40])
        e._with_rid("GEN 8")  # restart between command construction and send
        self.ack = False
        e.restart()
        self.assertIsNone(getattr(e, "_rid_want", None))
        self.assertFalse(e.info.get("rid"))
        self.assertEqual(list(self.request(e, 41)), [41])

    def test_pack_eight_live_queues_stop_and_error_are_local(self):
        e = self.start(pack=True)
        with mock.patch.object(e, "_with_rid", side_effect=AssertionError("solo handshake in pack")):
            requests = [self.request(e, t) for t in range(10, 18)]
            for req in requests:
                self.assertIsNone(next(req))
            self.assertEqual(set(e.rid_q), set(range(1, 9)))
            requests[1].close()
            self.assertEqual(e.last["finish"], "cancel")
            self.assertNotIn(2, e.rid_q)
            with self.assertRaisesRegex(ValueError, "synthetic failure"):
                list(requests[2])
            self.assertNotIn(3, e.rid_q)
            for i in (0, 3, 4, 5, 6, 7):
                self.assertEqual(list(requests[i]), [10 + i])
                self.assertEqual(e.last["finish"], "stop")
            self.assertEqual(e.rid_q, {})
            self.assertEqual(list(self.request(e, 42)), [42])
            self.assertEqual((e.rid_n, e.rid_q), (9, {}))

    def test_pack_eof_and_restart_cleanup_belong_to_old_process(self):
        e = self.start(pack=True, ack=False)
        old = e.rid_q
        paused = self.request(e, 51)
        self.assertEqual(next(paused), 51)
        with self.assertRaises(server.EngineDied):
            list(self.request(e, 52))
        self.assertEqual(set(old), {1})
        e.restart()
        current = self.request(e, 43)
        self.assertEqual(next(current), 43)
        self.assertIsNot(old, e.rid_q)
        paused.close()
        self.assertEqual(old, {})
        self.assertEqual(set(e.rid_q), {3})
        self.assertEqual(list(current), [])
        self.assertEqual(e.rid_q, {})


if __name__ == "__main__":
    unittest.main()
