#!/usr/bin/env python3
"""Send two short prompts once eight long reads occupy the MI50 service.

    python3 tools/mi50_overflow.py >baseline.jsonl
    python3 tools/mi50_overflow.py --reference baseline.jsonl >candidate.jsonl
    python3 tools/mi50_overflow.py --stagger >stagger.jsonl
    python3 tools/mi50_overflow.py --stagger --reference stagger.jsonl >candidate-stagger.jsonl

Use the same fresh --prefix on both builds with independent empty test stores.
All timestamps are client seconds from the first send except ttft and seconds,
which start at each request's own send. first_long_end is the first completed
long HTTP stream. release is a sampled observation, not the GPU release time.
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


def prompts(prefix):
    return [f"{name} {prefix} " + perf4_prompt(8, i) for i, name in enumerate(LONG)] + [
        f"{name} {prefix} component check. Give a numbered list of 40 technical details. Start at 1."
        for name in ("Prism", "Linen")]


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
                                and 2500 <= s["prompt_tokens"] <= 2600 for s in slots),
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
    require(run["model"] == MODEL and run["case"] in ("overflow", "stagger") and run["mode"] == "parallel"
            and not run["errors"] and run["stable"] and run["pending"] == 0
            and run["n"] == len(rows) == len(messages) == 10, "Incomplete overflow group")
    require(full(run["full"], 8) and full(run["overflow"], 10), "Missing saturation evidence")
    first = min(r["start"] + r["ttft"] for r in rows[:8])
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
            and run["short_ttft"] == sorted(r["ttft"] for r in rows[8:]), "Invalid group durations")
    release = run["release"]
    require(release["at"] >= run["overflow"]["at"] and (release["short_slots"] or release["active"] < 10),
            "Missing release observation")
    for i, (row, msg) in enumerate(zip(rows, messages)):
        u, t = row["usage"], row["timings"]
        require(row["i"] == i and row["input_hash"] == digest(json.dumps(msg))
                and len(row["sha256"]) == 64 and row["finish"] == "length"
                and u["completion_tokens"] == t["predicted_n"] == 32, f"Incomplete row {i}")
        require(t["cache_n"] == u["prompt_tokens_details"]["cached_tokens"] == 0
                and t["prompt_n"] == u["prompt_tokens"]
                and (2500 <= t["prompt_n"] <= 2600 if i < 8 else 12 <= t["prompt_n"] < 96),
                f"Cached or unexpected prompt {i}")
        require(0 < row["ttft"] < row["seconds"] and math.isfinite(row["seconds"])
                and math.isclose(row["seconds"], row["end"] - row["start"], abs_tol=1e-6),
                f"Invalid timing on row {i}")


def measure(b, texts):
    messages = [[dict(role="user", content=t)] for t in texts]
    stagger = getattr(b.args, "stagger", False)
    case = "stagger" if stagger else "overflow"
    ref = b.reference.get((case, 10))
    if b.args.reference:
        require(ref and len(b.reference) == 1, f"Expected one {case} reference")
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
        futures = []
        samples = {}
        if stagger:
            # Start the lead interval at the first worker's send barrier.
            ready = threading.Barrier(2)
            futures.append(pool.submit(b.ask, 0, messages[0], ready, False))
            ready.wait(timeout=10)
            time.sleep(LEAD)
        for start, n, name in ((len(futures), 8, "full"), (8, 10, "overflow")):
            barrier = threading.Barrier(n - start)
            futures.extend(pool.submit(b.ask, i, messages[i], barrier, False) for i in range(start, n))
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
    run = dict(case=case, mode="parallel", model=b.model, n=10, repeat=0, rows=rows, errors=[],
               first_long_end=min(r["end"] for r in rows[:8]), wall=max(r["end"] for r in rows),
               short_ttft=sorted(r["ttft"] for r in rows[8:]), median_decode=median(r["decode"] for r in rows),
               pending=b.active(), stable=generation == b.get("metrics")["engine"]["gen"], **samples)
    validate(run, messages)
    if ref:
        for i, (old, new) in enumerate(zip(ref["rows"], rows)):
            for field in ("input_hash", "sha256", "usage"):
                require(old[field] == new[field], f"Different {field} on row {i}")
    return run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path.home() / "strata-data/config/dsv41.json")
    parser.add_argument("--port", type=int, default=8095)
    parser.add_argument("--timeout", type=float, default=240)
    parser.add_argument("--stagger", action="store_true", help="Send one long prompt 0.7 s before the other seven")
    parser.add_argument("--prefix", help="Prompt tag (default Ridge, or Fjord with --stagger)")
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.prefix is None:
        args.prefix = "Fjord" if args.stagger else "Ridge"
    print(json.dumps(measure(Bench(args), prompts(args.prefix))), flush=True)
