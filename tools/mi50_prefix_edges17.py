#!/usr/bin/env python3
"""Loopback HTTP parity test. Launch after the server is idle.

python3 -B mi50_prefix_edges17.py --quick --warm --repeat 2 >base.jsonl
python3 -B mi50_prefix_edges17.py --quick --warm --repeat 2 --reference base.jsonl >width2.jsonl

Repeat with width 4; omit --quick in all runs for the full suite. Same server
config except PREFIX17 off/2/4. Requires eight slots, short rounds >=32,
PICK_MIN >=96, PAIR17, SHORT17, SIDE17 and four continuous pipeline slots.
HTTP overlap and zero tail cache cannot by themselves prove model dispatch.
Correlate the run with server counters. No prompt, response or key is printed.
"""
import argparse
import hashlib
import http.client
import json
from pathlib import Path
import queue
import sys
import threading

if __package__:
    from . import mi50_saturated17 as sat
else:
    import mi50_saturated17 as sat

check = sat.check
TAIL = 32
FAST = [(92,), (93,), (94, 94), (95, 95), (95, 92)]
FULL = FAST + [(b+i, b+i+1) for b in range(16, 96, 16) for i in (-1, 1)] + [(63,), (64,), (65,), (66,)]
# Single-word tokens appended after the final period. Actual usage is mandatory.
WORDS = ("Use simple words and give a clear reason for each item in the list "
         "with a short note on where it is found and what it does "
         "and how it can be used in the real world "
         "and make sure to give each part a number and a name "
         "and include more than one example of each type in the answer").split()


def digest(b):
    return hashlib.sha256(b).hexdigest()


def tail(i, length, base):
    body = json.loads(sat.request(i, TAIL, 0)[0])
    short = length < 38
    msg = body["messages"][-1]
    if short:
        msg["content"] = "List 100 " + ("animals." if i == 8 else "cities.")
    pad = length - base[i, short]
    check(0 <= pad <= len(WORDS), "padding")
    msg["content"] += "".join(" "+word for word in WORDS[:pad])
    return json.dumps(body).encode(), digest(json.dumps(body["messages"]).encode())


class Capture:
    def __init__(self, stream):
        self.stream = stream
        self.data = bytearray()

    def readline(self, limit):
        line = self.stream.readline(limit)
        if line.startswith(b"data:") and line[5:].strip() != b"[DONE]":
            for ch in json.loads(line[5:]).get("choices", []):
                d = ch.get("delta") or {}
                self.data.extend(((d.get("reasoning_content") or "") + (d.get("content") or "")).encode())
        return line


class Client(sat.Local):
    def stream(self, body, limit, tick, deadline):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=max(.01, deadline-sat.clock()))
        try:
            conn.request("POST", "/v1/chat/completions", body=body, headers=self.headers)
            with conn.getresponse() as r:
                check(r.status == 200, f"http_{r.status}")
                cap = Capture(r)
                stamps, row = sat.receive(cap, limit, tick, deadline)
                check(row["sha256"] == digest(cap.data), "stream_capture")
                return stamps, row, bytes(cap.data)
        finally:
            conn.close()

    def cut(self, body, limit):
        req = json.loads(body)
        req.pop("stream_options", None)
        req.update(stream=False, max_tokens=limit)
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            conn.request("POST", "/v1/chat/completions", body=json.dumps(req), headers=self.headers)
            with conn.getresponse() as r:
                check(r.status == 200, f"cut_http_{r.status}")
                data = r.read(1 << 20)
                check(len(data) < 1 << 20, "cut_size")
                obj = json.loads(data)
            choice, = obj["choices"]
            usage = obj["usage"]
            check(choice["finish_reason"] == "length" and usage["completion_tokens"] == limit
                  and usage["total_tokens"] == usage["prompt_tokens"] + limit, "cut_usage")
            msg = choice["message"]
            return usage["prompt_tokens"], ((msg.get("reasoning_content") or "") + (msg.get("content") or "")).encode()
        finally:
            conn.close()


def calibration(client, cases):
    base = {}
    for case in cases:
        for i, size in enumerate(case, 8):
            key = i, size < 38
            if key not in base:
                body, _ = tail(i, size, {key: size})
                base[key] = client.cut(body, 4)[0]
                client.idle(drain=True)
    return base


def wave(client, args, case, rep, base, captures):
    inputs = [sat.request(i, args.tokens, 0) for i in range(8)]
    inputs.extend(tail(i, n, base) for i, n in enumerate(case, 8))
    count = len(inputs)
    check(len({h for _, h in inputs}) == count, "duplicate")
    ready = threading.Barrier(count)
    cancelled = threading.Event()
    results = queue.Queue()
    deadline = sat.clock() + args.timeout

    def wait(b):
        b.wait(timeout=max(.01, deadline-sat.clock()))

    def worker(i):
        try:
            def tick(k):
                check(not cancelled.is_set(), "cancelled")
                if i < 8 and k == args.after:
                    # Do not stop reading initial SSE streams to enforce the gate.
                    seen[i].set()
            body, h = inputs[i]
            wait(ready)
            if i >= 8:
                for e in seen:
                    check(e.wait(max(0, deadline-sat.clock())), "gate_timeout")
                wait(gate)
            check(not cancelled.is_set(), "cancelled")
            start = sat.clock()
            stamps, row, data = client.stream(body, args.tokens if i < 8 else TAIL, tick, deadline)
            end = sat.clock()
            check(end <= deadline, "deadline")
            row.update(i=i, input_hash=h, start=start, end=end, ttft=stamps[0]-start,
                       first=stamps[0], last=stamps[-1], chunks=len(stamps),
                       gaps=sat.gaps([b-a for a, b in zip(stamps, stamps[1:])]))
            results.put((row, stamps, data))
        except Exception as exc:
            code = str(exc) if isinstance(exc, sat.Failure) else type(exc).__name__
            results.put((None, f"row_{i}_{code}", None))

    seen = [threading.Event() for _ in range(8)]
    gate = threading.Barrier(len(case))
    for i in range(count):
        threading.Thread(target=worker, args=(i,), daemon=True).start()
    pairs = []
    try:
        for _ in range(count):
            try:
                row, stamps, data = results.get(timeout=max(0, deadline-sat.clock()))
            except queue.Empty:
                raise sat.Failure("wave_timeout") from None
            if row is None:
                raise sat.Failure(stamps)
            pairs.append((row, stamps, data))
    finally:
        cancelled.set()
        ready.abort()
        gate.abort()
        for e in seen:
            e.set()
    pairs.sort(key=lambda p: p[0]["i"])
    rows = [r for r, _, _ in pairs]
    check(all(len(s) > args.after for _, s, _ in pairs[:8]), "short_initial")
    start = min(r["start"] for r in rows)
    trigger = max(s[args.after-1] for _, s, _ in pairs[:8])
    earliest_end = min(r["last"] for r in rows[:8])
    for i, (row, stamps, data) in enumerate(pairs):
        p = row["usage"]["prompt_tokens"]
        cached = row["timings"]["cache_n"]
        if i >= 8:
            check(trigger <= row["start"] < row["first"] < earliest_end, "missed_window")
            check(p == case[i-8], f"tail_{i}_expected_{case[i-8]}_got_{p}")
            check(cached == 0, "tail_cached")
            h = row["input_hash"]
            check(h not in captures or captures[h][1] == data, "tail_drift")
            captures[h] = (inputs[i][0], data, p)
        else:
            check(cached == p-1, f"initial_{i}_cache_{cached}_expected_{p-1}")
            row["at_gate"] = stamps[args.after-1]-start
        for key in ("start", "end", "first", "last"):
            row[key] -= start
    result = dict(model=sat.MODEL, case=list(case), repeat=rep, tokens=args.tokens, after=args.after,
                  rows=rows, trigger=trigger-start, overlap=earliest_end-start-max(r["first"] for r in rows[8:]),
                  tail_ttft=[r["ttft"] for r in rows[8:]], submit_skew=abs(rows[-1]["start"]-rows[8]["start"]))
    if getattr(args, "gap_trace", False):
        # Record times only after all streams finish. The receive loop and the
        # exact reply signature stay the same as in an untraced reference.
        result["monotonic_start"] = start
        for row, stamps, _ in pairs:
            row["chunks_us"] = [round((t - start) * 1_000_000) for t in stamps]
    return result


def signature(w):
    return (w["model"], w["case"], w["tokens"], w["after"],
            [(r["i"], r["input_hash"], r["sha256"], r["finish"], r["usage"], r["timings"]) for r in w["rows"]])


def boundaries(client, captures):
    # Outside measured waves. Ordinary 1/31-token runs define byte cuts, independent
    # of SSE fragment grouping. These cuts are not tokenizer IDs or timing samples.
    for h, (body, data, p) in captures.items():
        a, first = client.cut(body, 1)
        client.idle(drain=True)
        b, before = client.cut(body, TAIL-1)
        client.idle(drain=True)
        check(a == b == p and 0 < len(first) < len(before) < len(data) and before.startswith(first)
              and data.startswith(before), "answer_cut_mismatch_"+h[:10])
        yield dict(input_hash=h, sha256=digest(data), first=digest(first), last=digest(data[len(before):]),
                   before_last=digest(before), first_bytes=len(first), last_bytes=len(data)-len(before))


def run(args, client, emit):
    cases = FAST if args.quick else FULL
    refs = None
    if args.reference:
        check(args.reference.stat().st_size <= 4 << 20, "reference_size")
        refs = [json.loads(s) for s in args.reference.read_text(encoding="utf-8").splitlines()]
        check(len(refs) == args.repeat*len(cases)+1 and refs[-1].get("complete"), "reference_incomplete")
    client.idle()
    check(sat.MODEL in [r["id"] for r in client.get("/v1/models")["data"]], "model")
    gen = client.get("/metrics")["engine"]["gen"]

    def stable():
        client.idle(drain=True)
        check(gen == client.get("/metrics")["engine"]["gen"], "restart")

    base = calibration(client, cases)
    if args.warm:
        sat.group(client, args, "warm", 8, 16, 0)
    stable()
    captures = {}
    seen = {}
    initial = None
    for rep in range(args.repeat):
        for j, case in enumerate(cases):
            w = wave(client, args, case, rep, base, captures)
            stable()
            sig = signature(w)
            w["repeat_match"] = sig == seen.setdefault(case, sig)
            if initial is None:
                initial = sig[-1][:8]
            w["initial_match"] = initial == sig[-1][:8]
            w["reference_match"] = None
            if refs is not None:
                ref = refs[rep*len(cases)+j]
                w["reference_match"] = (ref["repeat"] == rep and ref["overlap"] > 0 and
                                        ref["initial_match"] and ref["repeat_match"] and signature(ref) == sig)
            emit(w)
            check(w["initial_match"] and w["repeat_match"] and w["reference_match"] is not False,
                  "hash_cache_or_usage_mismatch")
    cuts = list(boundaries(client, captures)) if args.cuts else None
    stable()
    done = dict(complete=True, waves=len(cases)*args.repeat, warm=args.warm,
                base=[[i, short, p] for (i, short), p in sorted(base.items())], cuts=cuts)
    if refs:
        check(done == refs[-1], "cut_or_calibration_mismatch")
    emit(done)


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=Path.home()/"strata-data/config/dsv41.json")
    p.add_argument("--port", type=int, default=8095)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--warm", action="store_true", help="Prime the eight initial prompts before wave 1")
    p.add_argument("--repeat", type=int, choices=(1, 2, 3), default=2)
    p.add_argument("--tokens", type=int, choices=(224, 256, 384, 512), default=256)
    p.add_argument("--after", type=int, default=12)
    p.add_argument("--timeout", type=int, default=90)
    p.add_argument("--budget", type=int, default=900)
    p.add_argument("--reference", type=Path)
    p.add_argument("--skip-cuts", dest="cuts", action="store_false")
    p.add_argument("--gap-trace", action="store_true",
                   help="Record each content chunk arrival in microseconds since the wave started")
    a = p.parse_args()
    if not (1 <= a.port <= 65535 and 8 <= a.after <= 16 and 1 <= a.timeout <= 300 and 1 <= a.budget <= 1800):
        p.error("invalid limits")
    return a


def main():
    args = parse()
    status = queue.Queue()

    def task():
        try:
            run(args, Client(args), lambda r: print(json.dumps(r, separators=(",", ":"), allow_nan=False), flush=True))
            status.put(None)
        except Exception as exc:
            status.put(str(exc) if isinstance(exc, sat.Failure) else type(exc).__name__)

    threading.Thread(target=task, daemon=True).start()
    try:
        error = status.get(timeout=args.budget)
    except queue.Empty:
        error = "suite_timeout"
    except KeyboardInterrupt:
        error = "interrupted"
    if error:
        print(json.dumps(dict(error=error)), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
