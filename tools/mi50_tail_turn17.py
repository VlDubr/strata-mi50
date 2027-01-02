#!/usr/bin/env python3
"""Loopback-only late compact-row SSE test. Times in seconds, waves drain serially.

python3 -B mi50_tail_turn17.py --warm --repeat 3 >base.jsonl
python3 -B mi50_tail_turn17.py --warm --repeat 3 --reference base.jsonl >trial.jsonl

Seven long clients and client 7 start together. Client 8 starts after all
eight reach --after nonempty SSE fragments. Client 9 starts on 7's DONE.
The 96-token release at fragment 12 leaves about 84 ordinary steps versus
roughly 84 prompt + 32 generated compact steps. SSE fragments need not be
tokens. A client overlap is necessary but cannot prove engine admission.
The first tail can still be ingesting its prompt when the second arrives.
Exit 0 requires overlap in every wave. --record-finished also distinguishes
a complete series where 8 finished through DONE before 9 started every time.
It writes the original window_ok=false records and returns 3 for this separate
category. Mixed windows and other misses fail with 1. References must overlap
and use the same release and trigger. Use --release 72 for a fresh pair of runs.
Cache counts are reported separately from input, answer and token parity.
"""
import argparse
from bisect import bisect_right
import json
from pathlib import Path
import queue
import statistics
import sys
import threading

import mi50_saturated17 as sat


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=Path.home() / "strata-data/config/dsv41.json")
    p.add_argument("--port", type=int, default=8095)
    p.add_argument("--tokens", type=int, choices=(384, 512), default=384)
    p.add_argument("--release", type=int, choices=(64, 72, 80, 96, 104), default=96)
    p.add_argument("--after", type=int, choices=range(8, 13), default=12)
    p.add_argument("--repeat", type=int, choices=(2, 3), default=2)
    p.add_argument("--timeout", type=int, default=180)
    p.add_argument("--budget", type=int, default=900)
    p.add_argument("--warm", action="store_true")
    p.add_argument("--gap-trace", action="store_true",
                   help="Record each content chunk arrival in microseconds since the wave started")
    p.add_argument("--reference", type=Path)
    p.add_argument("--record-finished", action="store_true", help="exit 3 for a uniform completed-first series")
    args = p.parse_args(argv)
    if not (1 <= args.port <= 65535 and 1 <= args.timeout <= 300 and 1 <= args.budget <= 1800):
        p.error("port or time limit out of range")
    return args


def summarize(args, rep, pairs):
    pairs.sort(key=lambda pair: pair[0]["i"])
    rows = [r for r, _ in pairs]
    times = [s for _, s in pairs]
    t0 = min(r["start"] for r in rows)
    first, second = rows[8]["start"], rows[9]["start"]
    release = rows[7]["end"]
    trigger = max(ts[args.after-1] for ts in times[:8])
    long_end = min(ts[-1] for ts in times[:7])
    sat.check(trigger <= first <= second and release <= second, "trigger_order")
    missed = []
    if first >= times[7][-1]:
        missed.append("release_already_finished")
    if second >= times[8][-1]:
        missed.append("first_tail_already_finished")
    if second >= long_end:
        missed.append("long_already_finished")
    long_gaps = []
    for r, ts in pairs:
        intervals = [y-x for x, y in zip(ts, ts[1:])]
        r.update(start=r["start"]-t0, end=r["end"]-t0, first=ts[0]-t0, last=ts[-1]-t0,
                 gaps=dict(sat.gaps(intervals), chunks=len(ts)))
        if getattr(args, "gap_trace", False):
            r["chunks_us"] = [round((t-t0)*1_000_000) for t in ts]
        if r["i"] < 7:
            long_gaps.extend(intervals)
    long_wall = max(r["end"] for r in rows[:7])
    wave = dict(model=sat.MODEL, case="tail_turn17", repeat=rep, n=10, after=args.after,
                tokens=args.tokens, release=args.release, rows=rows,
                window_ok=not missed, missed=missed, trigger=trigger-t0,
                release_fragments_at_first=bisect_right(times[7], first),
                first_fragments_at_second=bisect_right(times[8], second),
                first_last_minus_second_start=times[8][-1]-second,
                long_last_minus_second_start=long_end-second,
                second_start_minus_release=second-release, second_first_minus_release=times[9][0]-release,
                second_first_minus_first_done=times[9][0]-rows[8]["end"]-t0,
                tail_ttft=[rows[i]["ttft"] for i in (8, 9)], long_wall=long_wall,
                long_aggregate=7*args.tokens/long_wall, long_gaps=sat.gaps(long_gaps),
                long_median_decode=statistics.median(r["decode"] for r in rows[:7]))
    if getattr(args, "gap_trace", False):
        wave["monotonic_start"] = t0
    return wave


def wave(client, args, rep):
    limits = [args.tokens]*7 + [args.release, 32, 32]
    inputs = [sat.request(i, limit, 0, system=i >= 8, words=36 if i >= 8 else 0)
              for i, limit in enumerate(limits)]
    sat.check(len({h for _, h in inputs}) == 10, "duplicate_input")
    ready = [threading.Event() for _ in range(8)]
    started = threading.Event()
    released = threading.Event()
    cancelled = threading.Event()
    barrier = threading.Barrier(10)
    results = queue.Queue()
    deadline = sat.clock() + args.timeout

    def worker(i):
        try:
            def tick(k):
                sat.check(not cancelled.is_set(), "cancelled")
                if i < 8 and k == args.after:
                    ready[i].set()

            body, input_hash = inputs[i]
            barrier.wait(timeout=min(10, args.timeout))
            if i >= 8:
                for event in (ready if i == 8 else (started, released)):
                    sat.check(event.wait(max(0, deadline-sat.clock())), "trigger_timeout")
            sat.check(not cancelled.is_set() and sat.clock() < deadline, "cancelled")
            start = sat.clock()
            if i == 8:
                started.set()
            stamps, row = client.post(body, limits[i], tick, deadline)
            end = sat.clock()
            if i == 7:
                released.set()
            sat.check(end <= deadline, "deadline")
            if i < 8:
                sat.check(len(stamps) >= args.after, "too_few_fragments")
            else:
                sat.check(68 <= row["usage"]["prompt_tokens"] <= 94, "tail_prompt_tokens")
            row.update(i=i, input_hash=input_hash, start=start, end=end, ttft=stamps[0]-start,
                       seconds=end-start, decode=(limits[i]-1)/(stamps[-1]-stamps[0]), chunks=len(stamps))
            results.put((row, stamps))
        except Exception as exc:
            code = str(exc) if isinstance(exc, sat.Failure) else type(exc).__name__
            results.put((None, f"row_{i}_{code}"))

    for i in range(10):
        threading.Thread(target=worker, args=(i,), daemon=True).start()
    pairs = []
    try:
        for _ in range(10):
            try:
                row, stamps = results.get(timeout=max(0, deadline-sat.clock()))
            except queue.Empty:
                raise sat.Failure("wave_timeout") from None
            if row is None:
                raise sat.Failure(stamps)
            pairs.append((row, stamps))
    finally:
        cancelled.set()
        barrier.abort()
        for event in [*ready, started, released]:
            event.set()
    return summarize(args, rep, pairs)


def cache(result):
    return [r["usage"]["prompt_tokens_details"]["cached_tokens"] for r in result["rows"]]


def audit(result, first, reference):
    current = cache(result)
    result["cache_n"] = current
    for label, other in (("wave0", first), ("reference", reference)):
        result[label+"_match"] = None
        result[label+"_cache_delta"] = None
        if other is None:
            continue
        sat.check(len(other["rows"]) == 10, "comparison_size")
        # sat.signature checks the input/output SHA and all three usage totals.
        # Only the cached share of the same prompt can change between runs.
        result[label+"_match"] = sat.signature(result) == sat.signature(dict(other, repeat=result["repeat"])
                                                                        if label == "wave0" else other)
        result[label+"_cache_delta"] = [x-y for x, y in zip(current, cache(other))]
    return result["wave0_match"] is not False and result["reference_match"] is not False


def window(result, args):
    rows = result["rows"]
    sat.check(len(rows) == 10 and result["release"] == args.release and result["tokens"] == args.tokens and
              result["after"] == args.after, "scenario")
    r, a, b = rows[7:]
    if not (result["trigger"] <= a["start"] < r["last"] <= r["end"] <= b["start"] <
            min(row["last"] for row in rows[:7]) and
            args.after <= result["release_fragments_at_first"] < r["chunks"]):
        return "invalid"
    n = result["first_fragments_at_second"]
    if result["window_ok"] is True and result["missed"] == [] and b["start"] < a["last"] and 0 <= n < a["chunks"]:
        return "overlap"
    if (result["window_ok"] is False and result["missed"] == ["first_tail_already_finished"] and
            a["last"] <= a["end"] <= b["start"] and n == a["chunks"]):
        return "finished"
    return "invalid"


def run(args):
    refs = [None]*args.repeat
    if args.reference:
        sat.check(args.reference.stat().st_size <= 2 << 20, "reference_size")
        refs = [json.loads(line) for line in args.reference.read_text(encoding="utf-8").splitlines()]
        sat.check(len(refs) == args.repeat and all(window(r, args) == "overlap" for r in refs), "reference_waves")
    client = sat.Local(args)
    sat.check(sat.MODEL in [r["id"] for r in client.get("/v1/models")["data"]], "model")
    gen = client.get("/metrics")["engine"]["gen"]
    if args.warm:
        client.idle()
        sat.group(client, args, "warm", 8, 16, 0)
        client.idle(drain=True)
        sat.check(gen == client.get("/metrics")["engine"]["gen"], "restart")
    first = None
    windows = set()
    for rep, ref in enumerate(refs):
        client.idle()
        result = wave(client, args, rep)
        client.idle(drain=True)
        sat.check(gen == client.get("/metrics")["engine"]["gen"], "restart")
        ok = audit(result, first, ref)
        print(json.dumps(result, allow_nan=False, separators=(",", ":")), flush=True)
        sat.check(ok, "hash_usage_or_reference_mismatch")
        windows.add(window(result, args))
        if first is None:
            first = result
    if args.record_finished and windows == {"finished"}:
        return 3
    sat.check(windows == {"overlap"}, "missed_turn_window")
    return 0


def main():
    args = parse()
    status = queue.Queue()

    def task():
        try:
            status.put(run(args))
        except Exception as exc:
            status.put(str(exc) if isinstance(exc, sat.Failure) else type(exc).__name__)

    threading.Thread(target=task, daemon=True).start()
    try:
        error = status.get(timeout=args.budget)
    except queue.Empty:
        error = "suite_timeout"
    except KeyboardInterrupt:
        error = "interrupted"
    if error == 3:
        print(json.dumps(dict(category="first_tail_already_finished", exit_code=3)), file=sys.stderr)
        return 3
    if error:
        print(json.dumps(dict(error=error)), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
