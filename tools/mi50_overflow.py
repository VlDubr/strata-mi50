#!/usr/bin/env python3
"""Send two short prompts once eight long reads occupy the MI50 service.

    python3 tools/mi50_overflow.py >baseline.jsonl
    python3 tools/mi50_overflow.py --reference baseline.jsonl >candidate.jsonl
    python3 tools/mi50_overflow.py --stagger >stagger.jsonl
    python3 tools/mi50_overflow.py --stagger --reference stagger.jsonl >candidate-stagger.jsonl
    python3 tools/mi50_overflow.py --seed 1 >fresh.jsonl
    python3 tools/mi50_overflow.py --seed 2 --long-tokens 128 >sustained.jsonl
    python3 tools/mi50_overflow.py --seed 3 --compact --long-tokens 128 >compact.jsonl
    python3 tools/mi50_overflow.py --compare baseline.jsonl candidate.jsonl

Use the same --prefix and --seed on both builds with independent empty test
stores. Each new seed changes the beginning of every prompt. The prefix and
seed are public test labels stored in the output. To keep timings even on a
hash mismatch, capture both sides without --reference and run --compare
offline. The two JSONL files may contain several pairs in the same order.
All timestamps are client seconds from the first send except ttft and seconds,
which start at each request's own send. TTFT uses the first nonempty fragment.
short_done_first and short_done_last rank the two complete HTTP durations
independently of TTFT. This includes any pauses after the first fragment.
first_long_end and long_wall time the first and last completed long HTTP
streams. release is a sampled observation, not the GPU release time.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
from statistics import median
import threading
import time

if __package__:
    from .mi50_prompt_batch import Bench, digest, perf4_prompt, require
else:
    from mi50_prompt_batch import Bench, digest, perf4_prompt, require


MODEL = "deepseek-v4.1-flash-1214-uncensored-iq2_xs"
LONG = ("Brass", "Bronze", "Bell", "Bay", "Cave", "Birch", "Barrel", "Banana")
LEAD = .7
LONG_LIMITS = (32, 128)


def prompts(prefix, seed=None, compact=False):
    records = 96 if compact else 208
    texts = [f"{name} {prefix} " + perf4_prompt(8, i, records=records) for i, name in enumerate(LONG)] + [
        f"{name} {prefix} component check. Give a numbered list of 40 technical details. Start at 1."
        for name in ("Prism", "Linen")]
    if seed is None:
        return texts
    require(type(seed) is int and seed >= 0, "Invalid prompt seed")
    return [f"{10 * seed + i:03d} {text}" for i, text in enumerate(texts)]


def default_prefix(stagger):
    return "Fjord" if stagger else "Ridge"


def long_metrics(rows):
    return dict(long_ttft=sorted(r["ttft"] for r in rows[:8]),
                long_wall=max(r["end"] for r in rows[:8]),
                long_decode=median(r["decode"] for r in rows[:8]))


def long_size(n, compact):
    return 1150 <= n <= 1250 if compact else 2500 <= n <= 2600


def snapshot(b, generation):
    metrics = b.get("metrics")
    require(metrics["engine"]["gen"] == generation, "Engine restarted")
    live = metrics["live"]
    slots = [s for s in live["slots"] if s["state"] != "idle"]
    # Keep only counters. The full response may include private request data.
    state = {k: live[k] for k in ("state", "running", "queued", "waiting", "admitting",
                                   "outside_slots", "generated", "parallel")}
    state.update(active=b.active(), at=time.perf_counter(), occupied=len(slots),
                 long_reads=sum(s["state"] == "reading" and not s["generated"]
                                and long_size(s["prompt_tokens"], getattr(b.args, "compact", False)) for s in slots),
                 short_slots=sum(s["prompt_tokens"] < 96 for s in slots))
    return state


def full(state, n):
    # Some service builds expose only aggregate counts for the native engine.
    visible = state["occupied"] == state["long_reads"] == 8
    hidden = state["occupied"] == 0 and state["outside_slots"] == state["running"]
    return (state["parallel"] == 8 and state["running"] == state["active"] == n
            and state["state"] == "reading" and state["generated"] == 0
            and state["queued"] == 0 and state["waiting"] + state["admitting"] <= n - 8
            and state["outside_slots"] == n - state["occupied"] and (visible or hidden))


def validate(run, messages):
    rows = run["rows"]
    long_tokens = run.get("long_tokens", 32)
    compact = run.get("compact", False)
    require(type(compact) is bool, "Invalid compact flag")
    require(type(long_tokens) is int and long_tokens in LONG_LIMITS, "Invalid long token limit")
    require(run["model"] == MODEL and run["case"] in ("overflow", "stagger") and run["mode"] == "parallel"
            and not run["errors"] and run["stable"] and run["pending"] == 0
            and run["n"] == len(rows) == len(messages) == 10, "Incomplete overflow group")
    require(full(run["full"], 8) and full(run["overflow"], 10), "Missing saturation evidence")
    first = min(r["start"] + r["ttft"] for r in rows)
    stagger = run["case"] == "stagger"
    if stagger:
        starts = [r["start"] for r in rows[1:8]]
        require(rows[0]["start"] == 0 and LEAD - .05 <= min(starts) <= max(starts) < LEAD + .1
                and max(starts) - min(starts) < .1, "Missing stagger before seven long prompts")
    require(0 == min(r["start"] for r in rows) and (stagger or max(r["start"] for r in rows[:8]) < .1)
            and run["full"]["at"] >= 1 + (LEAD if stagger else 0)
            and run["full"]["at"] <= min(r["start"] for r in rows[8:])
            and abs(rows[8]["start"] - rows[9]["start"]) < .1
            and max(r["start"] for r in rows[8:]) <= run["overflow"]["at"] < first,
            "Requests did not overlap before first content")
    require(run["first_long_end"] == min(r["end"] for r in rows[:8])
            and run["wall"] == max(r["end"] for r in rows)
            and run["median_decode"] == median(r["decode"] for r in rows)
            and run["short_ttft"] == sorted(r["ttft"] for r in rows[8:]), "Invalid group durations")
    # Older captures have only the individual rows.
    metrics = long_metrics(rows)
    if any(key in run for key in metrics):
        require(all(run.get(k) == v for k, v in metrics.items()), "Invalid long request metrics")
    release = run["release"]
    require(release["at"] >= run["overflow"]["at"] and (release["short_slots"] or release["active"] < 10),
            "Missing release observation")
    for i, (row, msg) in enumerate(zip(rows, messages)):
        u, t = row["usage"], row["timings"]
        require(row["i"] == i and row["input_hash"] == digest(json.dumps(msg))
                and len(row["sha256"]) == 64 and all(c in "0123456789abcdef" for c in row["sha256"])
                and row["finish"] == "length" and u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"]
                and u["completion_tokens"] == t["predicted_n"] == (long_tokens if i < 8 else 32),
                f"Incomplete row {i}")
        require(t["cache_n"] == u["prompt_tokens_details"]["cached_tokens"] == 0
                and t["prompt_n"] == u["prompt_tokens"]
                and (long_size(t["prompt_n"], compact) if i < 8 else 12 <= t["prompt_n"] < 96),
                f"Cached or unexpected prompt {i}")
        require(0 < row["ttft"] < row["seconds"] and math.isfinite(row["seconds"])
                and 0 < row["decode"] < math.inf
                and row["ttft"] + (u["completion_tokens"] - 1) / row["decode"] <= row["seconds"] + 1e-6
                and math.isclose(row["seconds"], row["end"] - row["start"], abs_tol=1e-6),
                f"Invalid timing on row {i}")


def check_rows(before, after):
    for i, (old, new) in enumerate(zip(before["rows"], after["rows"])):
        for field in ("input_hash", "sha256", "usage"):
            require(old[field] == new[field], f"Different {field} on row {i}")


def report_metrics(run):
    m = long_metrics(run["rows"])
    times = m["long_ttft"]
    done = sorted(r["seconds"] for r in run["rows"][8:])
    return dict(short_send=min(r["start"] for r in run["rows"][8:]),
                short_first=run["short_ttft"][0], short_last=run["short_ttft"][-1],
                short_done_first=done[0], short_done_last=done[-1],
                long_first=times[0], long_median=median(times), long_penultimate=times[-2],
                long_last=times[-1], long_wall=m["long_wall"], long_decode=m["long_decode"],
                wall=run["wall"])


def compare(before, after, prefix=None):
    require(before and len(before) == len(after), "Empty or unpaired runs")
    lines = []
    for k, (old, new) in enumerate(zip(before, after), 1):
        require(old["case"] == new["case"], f"Different case in pair {k}")
        long_tokens = old.get("long_tokens", 32)
        require(long_tokens == new.get("long_tokens", 32), f"Different long token limits in pair {k}")
        fallback = default_prefix(old["case"] == "stagger") if prefix is None else prefix
        for run in (old, new):
            texts = prompts(run.get("prefix", fallback), run.get("seed"), run.get("compact", False))
            validate(run, [[dict(role="user", content=t)] for t in texts])
        check_rows(old, new)
        a, b = report_metrics(old), report_metrics(new)
        lines.append(f"{k} {old['case']}  8 x {long_tokens} + 2 x 32  TTFT by rank, wall and median decode")
        for key, value in a.items():
            unit = "tok/s" if key == "long_decode" else "s"
            lines.append(f"  {key:16} {value:.3f} -> {b[key]:.3f} {unit} ({100*(b[key]/value-1):+.2f}%)")
    return "\n".join(lines)


def measure(b, texts):
    messages = [[dict(role="user", content=t)] for t in texts]
    stagger = getattr(b.args, "stagger", False)
    long_tokens = getattr(b.args, "long_tokens", 32)
    require(long_tokens in LONG_LIMITS, "Invalid long token limit")
    case = "stagger" if stagger else "overflow"
    ref = b.reference.get((case, 10))
    if b.args.reference:
        require(ref and len(b.reference) == 1, f"Expected one {case} reference")
        require(ref.get("long_tokens", 32) == long_tokens, "Different long token limits")
        validate(ref, messages)
    require(b.model == MODEL and b.get("status")["concurrency"]["serving"] == 8, "Wrong model or slots")
    require(not b.active(), "Server busy")
    generation = b.get("metrics")["engine"]["gen"]
    deadline = time.perf_counter() + b.args.timeout

    def wait_for(predicate, interval, saturating=True):
        while time.perf_counter() < deadline:
            state = snapshot(b, generation)
            if predicate(state):
                return state
            if saturating:
                require(not any(f.done() for f in futures), "Request ended before saturation")
            time.sleep(interval)
        raise RuntimeError("Timed out waiting for live counters")

    with ThreadPoolExecutor(max_workers=10) as pool:
        def submit(i, barrier):
            return pool.submit(b.ask, i, messages[i], barrier, False, max_tokens=long_tokens if i < 8 else 32)

        futures = []
        samples = {}
        if stagger:
            # Start the lead interval at the first worker's send barrier.
            ready = threading.Barrier(2)
            futures.append(submit(0, ready))
            ready.wait(timeout=10)
            time.sleep(LEAD)
        for start, n, name in ((len(futures), 8, "full"), (8, 10, "overflow")):
            barrier = threading.Barrier(n - start)
            futures.extend(submit(i, barrier) for i in range(start, n))
            samples[name] = wait_for(lambda s: full(s, n), .05)
            if n == 8:
                # HTTP counters can fill before all GEN lines reach the
                # engine. Let prefill start and check occupancy again.
                time.sleep(1.25)
                samples[name] = snapshot(b, generation)
                require(full(samples[name], 8), "Could not sustain eight reads")
        samples["release"] = wait_for(lambda s: s["short_slots"] or s["active"] < 10, .2, False)
        rows = [f.result()[0] for f in futures]
    start = min(r["start"] for r in rows)
    for row in rows:
        row["start"] -= start
        row["end"] -= start
    for sample in samples.values():
        sample["at"] -= start
    while b.active() and time.perf_counter() < deadline:
        time.sleep(.1)
    run = dict(case=case, mode="parallel", model=b.model, n=10, repeat=0, rows=rows, errors=[], long_tokens=long_tokens,
               first_long_end=min(r["end"] for r in rows[:8]), wall=max(r["end"] for r in rows),
               short_ttft=sorted(r["ttft"] for r in rows[8:]), median_decode=median(r["decode"] for r in rows),
               pending=b.active(), stable=generation == b.get("metrics")["engine"]["gen"], **long_metrics(rows), **samples)
    run["compact"] = getattr(b.args, "compact", False)
    validate(run, messages)
    if ref:
        check_rows(ref, run)
    return run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path.home() / "strata-data/config/dsv41.json")
    parser.add_argument("--port", type=int, default=8095)
    parser.add_argument("--timeout", type=float, default=240)
    parser.add_argument("--stagger", action="store_true", help="Send one long prompt 0.7 s before the other seven")
    parser.add_argument("--compact", action="store_true", help="Use 96 records per long prompt (~1,200 tokens).")
    parser.add_argument("--prefix", help="Prompt tag (default Ridge, or Fjord with --stagger). Also for legacy files.")
    parser.add_argument("--seed", type=int, help="Prepend a distinct number to each prompt. Does not change sampling.")
    parser.add_argument("--long-tokens", type=int, choices=LONG_LIMITS,
                        help="Output tokens for the eight long prompts (default 32). Short answers always use 32.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--reference", type=Path)
    group.add_argument("--compare", type=Path, nargs=2, metavar=("BASELINE", "CANDIDATE"),
                       help="Validate and compare JSONL files offline in record order")
    args = parser.parse_args()
    if args.compare:
        if args.stagger or args.compact or args.seed is not None or args.long_tokens is not None:
            parser.error("--compare reads the case, seed and output limits from the captures")
        try:
            files = [[json.loads(s) for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
                     for path in args.compare]
            print(compare(*files, prefix=args.prefix))
        except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
            parser.error(str(error))
        raise SystemExit(0)
    if args.prefix is None:
        args.prefix = default_prefix(args.stagger)
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.long_tokens is None:
        args.long_tokens = 32
    result = measure(Bench(args), prompts(args.prefix, args.seed, args.compact))
    result.update(prefix=args.prefix, seed=args.seed)
    print(json.dumps(result), flush=True)
