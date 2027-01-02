"""Synthetic SSE with deterministic thread handoffs, no sockets or credentials.

python3 -B tools/test_mi50_tail_turn17.py
"""
import contextlib
import copy
import io
import json
import threading
import unittest
from unittest.mock import patch

import mi50_tail_turn17 as turn
import mi50_saturated17 as sat


class Fake:
    def __init__(self, args, miss=False, prefill=False, fail=None):
        self.args = args
        self.miss, self.prefill, self.fail = miss, prefill, fail
        self.waves = 0
        self.inflight = 0
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        self.ready = set()
        self.first = threading.Event()
        self.second = threading.Event()
        self.done = threading.Event()

    def get(self, path):
        if path == "/metrics":
            return {"engine": {"gen": 7}}
        assert path == "/v1/models"
        return {"data": [{"id": sat.MODEL}]}

    def idle(self, drain=False):
        assert self.inflight == 0
        if drain:
            self.reset()

    def post(self, body, limit, progress, deadline):
        doc = json.loads(body)
        messages = doc["messages"]
        i = int(messages[-1]["content"].split(":")[0].split()[1])-1
        assert doc["max_tokens"] == limit and doc["temperature"] == 0 and doc["seed"] == 42
        assert body == sat.request(i, limit, 0, system=i >= 8, words=36 if i >= 8 else 0)[0]
        if limit != 16:
            assert limit == ([self.args.tokens]*7 + [self.args.release, 32, 32])[i]
        with self.lock:
            self.inflight += 1
        try:
            if i == 8:
                assert self.ready == set(range(8))
                self.waves += 1
                if self.prefill:
                    self.first.set()
                    assert self.second.wait(3)
            if i == 9:
                assert self.done.is_set() and self.first.is_set()
                self.second.set()

            def tick(k):
                if limit != 16 and i < 8 and k == self.args.after:
                    with self.lock:
                        self.ready.add(i)
                    progress(k)
                    if i == 7:
                        assert self.first.wait(3)
                    else:
                        assert self.second.wait(3)
                elif i == 8 and k == 1 and not self.miss and not self.prefill:
                    progress(k)
                    self.first.set()
                    assert self.second.wait(3)
                else:
                    progress(k)

            def event(**kw):
                return b"data: " + json.dumps(kw).encode() + b"\n\n"
            cache = self.waves if i >= 8 else 0
            prompt = (100 if self.fail == "size" else 84) if i >= 8 else 38
            usage = dict(prompt_tokens=prompt, completion_tokens=limit, total_tokens=prompt+limit,
                         prompt_tokens_details=dict(cached_tokens=cache), extra="do_not_print")
            if self.fail == "usage" and i == 9:
                usage["total_tokens"] += 1
            timing = dict(cache_n=cache, prompt_n=prompt-cache, predicted_n=limit)
            packet = event(choices=[dict(delta={"content":"do_not_print"})])*16
            packet += event(choices=[dict(finish_reason="length")])
            packet += event(usage=usage, timings=timing)
            if self.fail != "truncated" or i != 9:
                packet += b"data: [DONE]\n"
            if i == 9 and self.fail == "secret":
                raise ValueError("do_not_print")
            result = sat.receive(io.BytesIO(packet), limit, tick, deadline)
            if i == 7:
                self.done.set()
            if i == 8 and self.miss:
                self.first.set()
            return result
        finally:
            with self.lock:
                self.inflight -= 1


class TurnTest(unittest.TestCase):
    def test_schedule(self):
        for prefill in (False, True):
            a = turn.parse(["--release","104","--tokens","512","--after","8"])
            result = turn.wave(Fake(a, prefill=prefill), a, 0)
            self.assertTrue(result["window_ok"])
            self.assertEqual(result["first_fragments_at_second"], 0 if prefill else 1)
            self.assertEqual(result["release_fragments_at_first"], 8)
            self.assertEqual(result["long_gaps"]["count"], 105)
            self.assertAlmostEqual(result["long_aggregate"]*result["long_wall"], 3584)
            self.assertGreaterEqual(result["second_start_minus_release"], 0)
            self.assertAlmostEqual(result["second_first_minus_release"],
                                   result["second_start_minus_release"]+result["tail_ttft"][1])
            self.assertEqual(len({r["input_hash"] for r in result["rows"]}), 10)
            self.assertNotIn("do_not_print", json.dumps(result))
            self.assertNotIn(sat.TOPICS[0], json.dumps(result))

    def test_gap_trace(self):
        for enabled in (False, True):
            a = turn.parse(["--release", "72"] + (["--gap-trace"] if enabled else []))
            result = turn.wave(Fake(a, prefill=True), a, 0)
            self.assertEqual("monotonic_start" in result, enabled)
            for row in result["rows"]:
                self.assertEqual("chunks_us" in row, enabled)
                if enabled:
                    times = row["chunks_us"]
                    self.assertEqual(len(times), row["chunks"])
                    self.assertEqual(times, sorted(times))
                    self.assertAlmostEqual(times[0]/1e6, row["first"], delta=0.51e-6)
                    self.assertAlmostEqual(times[-1]/1e6, row["last"], delta=0.51e-6)
                    self.assertAlmostEqual(max(y-x for x,y in zip(times,times[1:]))/1e6,
                                           row["gaps"]["max"], delta=1.01e-6)

    def test_repeats_and_reference(self):
        a = turn.parse(["--repeat", "3", "--warm"])
        out = io.StringIO()
        with patch.object(sat,"Local",Fake), contextlib.redirect_stdout(out):
            turn.run(a)
        rows = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(len(rows), 3)
        self.assertTrue(rows[2]["wave0_match"])
        self.assertEqual(rows[2]["wave0_cache_delta"], [0]*8+[2,2])
        result, ref = rows[1], copy.deepcopy(rows[1])
        ref["rows"][9]["usage"]["prompt_tokens_details"]["cached_tokens"] = 0
        ref["rows"][9]["timings"].update(cache_n=0,prompt_n=84)
        self.assertTrue(turn.audit(result,rows[0],ref))
        self.assertEqual(result["reference_cache_delta"], [0]*9+[2])
        for key in ("input_hash","sha256"):
            bad = copy.deepcopy(ref)
            bad["rows"][9][key] = "0"*64
            self.assertFalse(turn.audit(result,rows[0],bad))
        for key in ("prompt_tokens","completion_tokens","total_tokens"):
            bad = copy.deepcopy(ref)
            bad["rows"][8]["usage"][key] += 1
            self.assertFalse(turn.audit(result,bad,None))

    def test_missed_and_invalid(self):
        a = turn.parse([])
        result = turn.wave(Fake(a,miss=True),a,0)
        self.assertFalse(result["window_ok"])
        self.assertIn("first_tail_already_finished",result["missed"])
        for failure in ("truncated","usage","size","secret"):
            with self.assertRaises(sat.Failure) as raised:
                turn.wave(Fake(a,fail=failure),a,0)
            self.assertNotIn("do_not_print",str(raised.exception))

    def test_finished_exit(self):
        for release in (64, 72, 80, 96, 104):
            a = turn.parse(["--release", str(release), "--record-finished"])
            self.assertEqual(a.release, release)
        self.assertEqual(turn.parse([]).release, 96)
        a = turn.parse(["--release", "72", "--record-finished"])
        complete = turn.wave(Fake(a, miss=True), a, 0)
        # The fake signals on its last fragment before the worker records DONE.
        complete["rows"][8]["end"] = complete["rows"][8]["last"]
        overlap = turn.wave(Fake(a), a, 0)
        self.assertEqual(turn.window(complete, a), "finished")
        self.assertEqual(turn.window(overlap, a), "overlap")

        def status(waves):
            out, err = io.StringIO(), io.StringIO()
            with patch.object(turn, "parse", return_value=a), patch.object(sat, "Local", Fake), \
                    patch.object(turn, "wave", side_effect=[dict(copy.deepcopy(g), repeat=i)
                                                          for i, g in enumerate(waves)]), \
                    contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = turn.main()
            if code == 3:
                self.assertEqual(json.loads(err.getvalue())["exit_code"], 3)
                self.assertEqual([json.loads(l)["window_ok"] for l in out.getvalue().splitlines()], [False]*2)
            return code

        self.assertEqual(status([complete]*2), 3)
        self.assertEqual(status([overlap]*2), 0)
        self.assertEqual(status([overlap, complete]), 1)
        for key, value in (("missed", ["first_tail_already_finished", "long_already_finished"]),
                           ("window_ok", True), ("first_fragments_at_second", 0), ("release", 64)):
            self.assertEqual(status([dict(complete, **{key: value})]*2), 1)
        for i, key, value in ((8, "end", complete["rows"][9]["start"]+1),
                              (7, "end", complete["rows"][9]["start"]+1), (7, "sha256", "0"*64)):
            bad = copy.deepcopy(complete)
            bad["rows"][i][key] = value
            self.assertEqual(status([complete, bad]), 1)
        a.record_finished = False
        self.assertEqual(status([complete]*2), 1)

    def test_limits(self):
        for flag,value in (("--repeat","4"),("--tokens","1024"),("--release","32"),
                           ("--after","13"),("--timeout","301"),("--port","0"),("--budget","1801")):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                turn.parse([flag,value])


if __name__ == "__main__":
    unittest.main()
