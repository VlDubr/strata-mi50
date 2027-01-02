#!/usr/bin/env python3
"""Standalone MI50 loopback SSE benchmark. Emits only measurements and hashes.

python3 tools/mi50_saturated17.py --warm --repeat 3 >sat.jsonl
python3 tools/mi50_saturated17.py --mode series --levels 1 8 --length 512 --warm --repeat 3 >long.jsonl
python3 tools/mi50_saturated17.py --mode series --levels 2 4 8 --length 1024 --repeat 2 >waves.jsonl
python3 tools/mi50_saturated17.py --warm --repeat 3 --reference sat.jsonl >candidate.jsonl

Each serial wave drains before the next. Default synthetic inputs match
mi50_gaps17 and decode13. --records 96/208 selects perf4-style longer inputs
for the initial eight in saturated mode only. Tails arrive during decode,
after every initial client sees --after nonempty SSE events (not tokens).
Times are client seconds. Per-row start/end relative to earliest group send.
Gap quantiles use nearest rank and exclude TTFT and the trailer.
"""
import argparse
import hashlib
import http.client
import json
import math
from pathlib import Path
import queue
import statistics
import sys
import threading
import time

MODEL = "deepseek-v4.1-flash-1214-uncensored-iq2_xs"
TOPICS = ("wind turbines", "mechanical watches", "diesel engines", "suspension bridges",
          "liquid cooling systems", "lithography", "rotary pumps", "rocket engines",
          "flywheels", "high speed rail", "lead batteries")
clock = time.monotonic


class Failure(Exception):
    pass


def check(ok, code):
    if not ok:
        raise Failure(code)


def prompt(i, records=0):
    text = (f"Task {i+1}: describe {TOPICS[i]} in detail. "
            "Write a numbered technical handbook of 40 sections with 3 complete sentences per section. Start at 1.")
    if records:
        text = (f"{TOPICS[i+3].title()} data sheet. Inspect the records.\n"
                + "Temperature, pressure, flow and torque were recorded every second.\n" * records + text)
    return text


def request(i, limit, records):
    messages = [dict(role="user", content=prompt(i, records))]
    body = json.dumps(dict(model=MODEL, messages=messages, max_tokens=limit, stream=True,
                           temperature=0, seed=42, reasoning_effort="none",
                           stream_options={"include_usage": True})).encode()
    return body, hashlib.sha256(json.dumps(messages).encode()).hexdigest()


def gaps(values):
    v = sorted(values)
    def pct(q):
        return v[math.ceil(q * len(v)) - 1]
    return dict(count=len(v), p50=pct(.5), p95=pct(.95), p99=pct(.99), max=v[-1])


def receive(stream, limit, progress, deadline):
    stamps, usage, timing, finish = [], {}, {}, None
    h = hashlib.sha256()
    size = 0
    for _ in range(8192):
        line = stream.readline(65537)
        now = clock()
        check(now < deadline, "deadline")
        check(line, "missing_done")
        size += len(line)
        check(len(line) <= 65536 and size <= 4 << 20, "oversize_sse")
        if not line.startswith(b"data:"):
            check(not line.strip() or line.startswith(b":"), "unexpected_sse")
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        event = json.loads(data)
        check("error" not in event, "api_error")
        usage = event.get("usage") or usage
        timing = event.get("timings") or timing
        choices = event.get("choices", [])
        check(len(choices) <= 1, "choices")
        for choice in choices:
            check(choice.get("index", 0) == 0, "choice_index")
            delta = choice.get("delta") or {}
            text = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
            if text:
                check(finish is None, "content_after_finish")
                stamps.append(now)
                progress(len(stamps))
                h.update(text.encode())
            if choice.get("finish_reason"):
                check(finish is None, "duplicate_finish")
                finish = choice["finish_reason"]
    else:
        raise Failure("too_many_events")
    check(finish == "length" and len(stamps) >= 2 and stamps[-1] > stamps[0], "incomplete")
    # Allowlist numeric metrics, never echo server text, error bodies or headers.
    u = {k: usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
    t = {k: timing[k] for k in ("cache_n", "prompt_n", "predicted_n")}
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    check(all(type(x) is int and 0 <= x <= 262144 for x in [*u.values(), *t.values(), cached]), "counts")
    check(t["predicted_n"] == u["completion_tokens"] == limit and t["cache_n"] == cached
          and cached + t["prompt_n"] == u["prompt_tokens"] == u["total_tokens"] - limit, "usage")
    u["prompt_tokens_details"] = dict(cached_tokens=cached)
    return stamps, dict(finish=finish, usage=u, timings=t, sha256=h.hexdigest())


class Local:
    def __init__(self, args):
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
        check(cfg["model_name"] == MODEL, "config_model")
        key = cfg["api_key"]
        check(isinstance(key, str) and key and key.isascii() and key.isprintable(), "config_key")
        self.headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
        self.port = args.port

    def get(self, path):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=8)
        try:
            conn.request("GET", path, headers=self.headers)
            with conn.getresponse() as r:
                check(r.status == 200, f"get_http_{r.status}")
                data = r.read(1048577)
                check(len(data) <= 1048576, "oversize_get")
                return json.loads(data)
        finally:
            conn.close()

    def post(self, body, limit, progress, deadline):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=max(.01, deadline-clock()))
        try:
            conn.request("POST", "/v1/chat/completions", body=body, headers=self.headers)
            with conn.getresponse() as r:
                check(r.status == 200, f"post_http_{r.status}")
                return receive(r, limit, progress, deadline)
        finally:
            conn.close()

    def idle(self, drain=False):
        until = clock() + 10
        while True:
            status = self.get("/v1/status")
            check(status["loaded"] and status["concurrency"]["serving"] == 8, "capacity")
            if status["activity"]["in_flight"] == 0:
                return
            check(drain and clock() < until, "busy")
            time.sleep(.1)


def group(client, args, case, n, limit, repeat):
    sat = case == "saturated"
    count = n + 2 if sat else n
    barrier = threading.Barrier(count)
    progress = [threading.Event() for _ in range(n)]
    stop = threading.Event()
    q = queue.Queue()
    deadline = clock() + args.timeout

    def worker(i):
        try:
            tail = i >= n
            tokens = args.tail if tail else limit
            body, input_hash = request(i, tokens, args.records if sat and not tail else 0)
            def tick(k):
                if stop.is_set():
                    raise Failure("cancelled")
                if sat and not tail and k == args.after:
                    progress[i].set()
            barrier.wait(timeout=min(10, args.timeout))
            if tail:
                for event in progress:
                    check(event.wait(max(0, deadline-clock())), "trigger_timeout")
            check(not stop.is_set() and clock() < deadline, "cancelled")
            start = clock()
            stamps, row = client.post(body, tokens, tick, deadline)
            end = clock()
            check(end <= deadline, "deadline")
            if sat and not tail:
                check(len(stamps) > args.after, "too_few_fragments")
            row.update(i=i, input_hash=input_hash, start=start, end=end, ttft=stamps[0]-start,
                       seconds=end-start, decode=(tokens-1)/(stamps[-1]-stamps[0]),
                       role="tail" if tail else "initial", chunks=len(stamps))
            q.put((row, stamps))
        except Exception as exc:
            code = str(exc) if isinstance(exc, Failure) else type(exc).__name__
            q.put((None, f"row_{i}_{code}"))

    for i in range(count):
        threading.Thread(target=worker, args=(i,), daemon=True).start()
    pairs = []
    try:
        for _ in range(count):
            try:
                row, stamps = q.get(timeout=max(0, deadline-clock()))
            except queue.Empty:
                raise Failure("group_timeout") from None
            if row is None:
                raise Failure(stamps)
            pairs.append((row, stamps))
    finally:
        stop.set()
        for event in progress:
            event.set()
    pairs.sort(key=lambda pair: pair[0]["i"])
    rows = [r for r, _ in pairs]
    t0 = min(r["start"] for r in rows)
    all_gaps = []
    for r, stamps in pairs:
        r["start"] -= t0
        r["end"] -= t0
        intervals = [b-a for a, b in zip(stamps, stamps[1:])]
        r["gaps"] = dict(gaps(intervals), chunks=len(stamps))
        all_gaps.extend(intervals)
    wall = max(r["end"] for r in rows)
    total = sum(r["usage"]["completion_tokens"] for r in rows)
    out = dict(model=MODEL, case=case, n=count, initial=n, repeat=repeat, tokens=limit,
               wall=wall, total=total, aggregate=total/wall, gaps=gaps(all_gaps),
               ttft_max=max(r["ttft"] for r in rows),
               median_decode=statistics.median(r["decode"] for r in rows), rows=rows)
    if sat:
        trigger = max(s[args.after-1] for _, s in pairs[:n])-t0
        first_last = min(s[-1] for _, s in pairs[:n])-t0
        tails = rows[n:]
        check(all(trigger <= r["start"] < first_last for r in tails), "no_overlap")
        primary_wall = max(r["end"] for r in rows[:n])
        out.update(after=args.after, trigger=trigger, initial_wall=primary_wall,
                   initial_aggregate=n*limit/primary_wall,
                   initial_median_decode=statistics.median(r["decode"] for r in rows[:n]),
                   tail_ttft=[r["ttft"] for r in tails], tail_ttft_max=max(r["ttft"] for r in tails),
                   tail_submit_skew=abs(tails[0]["start"]-tails[1]["start"]),
                   remaining_overlap=first_last-max(r["start"] for r in tails))
    return out


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=Path.home() / "strata-data/config/dsv41.json")
    p.add_argument("--port", type=int, default=8095)
    p.add_argument("--mode", choices=("saturated", "series", "all"), default="saturated")
    p.add_argument("--tokens", type=int, default=512, help="Initial eight, 384..512")
    p.add_argument("--tail", type=int, default=32, help="Each late client, 24..32")
    p.add_argument("--after", type=int, default=12)
    p.add_argument("--records", type=int, choices=(0, 96, 208), default=0)
    p.add_argument("--length", type=int, default=512, help="Series output, 512..1024")
    p.add_argument("--levels", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--timeout", type=int, default=180, help="Seconds per group, 1..300")
    p.add_argument("--budget", type=int, default=900, help="Seconds for all operations, 1..1800")
    p.add_argument("--warm", action="store_true", help="Unmeasured 8x16 short-prompt warmup")
    p.add_argument("--reference", type=Path, help="JSONL from this script, same ordered scenarios")
    a = p.parse_args(argv)
    if not (1 <= a.port <= 65535 and 384 <= a.tokens <= 512 and 24 <= a.tail <= 32
            and 1 <= a.after <= a.tokens//2 and 512 <= a.length <= 1024
            and 1 <= a.repeat <= 5 and 1 <= a.timeout <= 300 and 1 <= a.budget <= 1800
            and len(set(a.levels)) == len(a.levels) and set(a.levels) <= {1, 2, 4, 8}):
        p.error("Invalid level, duplicate level or limit outside allowed bounds")
    return a


def schedule(a):
    if a.warm:
        yield "warm", 8, 16, 0
    if a.mode != "series":
        for rep in range(a.repeat):
            yield "saturated", 8, a.tokens, rep
    if a.mode != "saturated":
        for n in a.levels:
            for rep in range(a.repeat):
                yield "series", n, a.length, rep


def signature(result):
    return (result["model"], result["case"], result["n"], result["repeat"], result.get("after"),
            [(r["i"], r["input_hash"], r["usage"]["prompt_tokens"], r["usage"]["completion_tokens"], r["sha256"])
             for r in result["rows"]])


def audit(result, seen, ref):
    mismatches = []
    for row in result["rows"]:
        key = (row["input_hash"], row["usage"]["completion_tokens"])
        if seen.setdefault(key, row["sha256"]) != row["sha256"]:
            mismatches.append(row["i"])
    result["hash_mismatch_rows"] = mismatches
    result["reference_match"] = None if ref is None else signature(result) == signature(ref)
    return not mismatches and result["reference_match"] is not False


def run(a):
    plan = list(schedule(a))
    refs = None
    if a.reference:
        check(a.reference.stat().st_size <= 2 << 20, "reference_size")
        refs = [json.loads(line) for line in a.reference.read_text(encoding="utf-8").splitlines()]
        check(len(refs) == len(plan)-int(a.warm), "reference_count")
    client = Local(a)
    check(MODEL in [r["id"] for r in client.get("/v1/models")["data"]], "model")
    gen = client.get("/metrics")["engine"]["gen"]
    seen = {}
    for case, n, limit, rep in plan:
        client.idle()
        result = group(client, a, case, n, limit, rep)
        client.idle(drain=True)
        check(gen == client.get("/metrics")["engine"]["gen"], "restart")
        if case == "warm":
            continue
        ok = audit(result, seen, refs.pop(0) if refs is not None else None)
        print(json.dumps(result, allow_nan=False, separators=(",", ":")), flush=True)
        check(ok, "hash_or_reference_mismatch")


def main():
    a = parse()
    status = queue.Queue()
    def task():
        try:
            run(a)
            status.put(None)
        except Exception as exc:
            status.put(str(exc) if isinstance(exc, Failure) else type(exc).__name__)
    threading.Thread(target=task, daemon=True).start()
    try:
        error = status.get(timeout=a.budget)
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
