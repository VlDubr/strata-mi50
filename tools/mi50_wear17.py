#!/usr/bin/env python3
"""Measure repeated short MI50 prompts across RAM slot eviction.

Send 24 independent ~1152-1408-token conversations in groups of eight,
then repeat the same prompts to exercise prefix restore past sixteen
cached sessions. A fresh prompt must have a minimum length and no cached
tokens. Repeat passes may restore a cached prefix. Print one JSONL
record per group with timings, cache counts, input and answer hashes,
usage and monotonic start/end times. No prompt text, answer text or
credentials are emitted.

    python3 tools/mi50_wear17.py --namespace run1 >wear.jsonl
    python3 tools/mi50_wear17.py --namespace run1 --reprobe --ids 0 8 16 >reprobe.jsonl

Keep the same --seed and --namespace when re-probing the same prompt IDs.
Prompt 3 always has the same content for the same --seed and --namespace,
so selected IDs are reproducible across restarts and do not depend on the
--prompts count. This tool does not delete or modify any slots.
"""
import argparse
import concurrent.futures
import hashlib
import http.client
import json
import math
from pathlib import Path
import statistics
import threading
import time

if __package__:
    from .mi50_gaps17 import content_events
    from .mi50_prompt_batch import Bench, digest, receive, require
    from .mi50_prompt_sizes import SizeBench
else:
    from mi50_gaps17 import content_events
    from mi50_prompt_batch import Bench, digest, receive, require
    from mi50_prompt_sizes import SizeBench


MIN_PROMPT = 1024
TARGETS = (1152, 1280, 1408)
DEVICES = ("pump", "turbine", "compressor", "valve", "sensor", "bearing", "gearbox", "actuator")


def seed_bytes(namespace, seed, pid):
    return hashlib.sha256(f"{namespace}\0{seed}\0{pid}".encode()).digest()


def first_word(namespace, seed, pid):
    raw = seed_bytes(namespace, seed, pid)
    # A long alphabetic word keeps the initial token distinct across sessions
    # and across namespaces.
    return "".join(chr(ord("a") + raw[i] % 26) for i in range(4, 20)).capitalize()


def target_tokens(namespace, seed, pid):
    return TARGETS[seed_bytes(namespace, seed, pid)[0] % len(TARGETS)]


def make_prompt(bench, namespace, seed, pid):
    raw = seed_bytes(namespace, seed, pid)
    word = first_word(namespace, seed, pid)
    target = target_tokens(namespace, seed, pid)
    device = DEVICES[raw[1] % len(DEVICES)]
    temperature = 40 + raw[2] % 60
    pressure = 90 + raw[3] % 50
    flow = 3 + raw[4] % 90
    torque = raw[5] % 60

    def render(lines, extra):
        return (f"{word} field notes for the {device} session.\n"
                + (f"The {device} recorded temperature {temperature}, pressure {pressure}, "
                   f"flow {flow} and torque {torque}.\n" * lines)
                + "Readings: normal" + " normal" * extra + ".\n"
                + "Write a numbered technical handbook of 40 sections with 3 complete sentences per section. Start at 1.")

    base = bench.count(render(0, 0))
    stride = bench.count(render(1, 0)) - base
    require(0 < stride and base <= target, "Cannot fit prompt in target tokens")
    lines, extra = divmod(target - base, stride)
    for _ in range(4):
        prompt = render(lines, extra)
        delta = target - bench.count(prompt)
        if delta == 0:
            require(target >= MIN_PROMPT, "Prompt below minimum length")
            return prompt, target
        lines, extra = divmod(lines * stride + extra + delta, stride)
        require(lines >= 0 and extra >= 0, "Prompt sizing failed")
    raise RuntimeError("Prompt sizing failed")


def validate_row(row, limit, *, fresh, target=None):
    usage, timing = row["usage"], row["timings"]
    count = usage["completion_tokens"]
    require(row["finish"] == "length" and count == timing["predicted_n"] == limit,
            f"Row {row['id']} incomplete generation")
    require(timing["cache_n"] == usage["prompt_tokens_details"]["cached_tokens"] and
            timing["cache_n"] + timing["prompt_n"] == usage["prompt_tokens"],
            f"Row {row['id']} inconsistent token or cache counts")
    prompt = usage["prompt_tokens"]
    require(prompt >= MIN_PROMPT and (target is None or prompt == target),
            f"Row {row['id']} invalid prompt length")
    if fresh:
        require(timing["cache_n"] == 0 and timing["prompt_n"] == prompt,
                f"Row {row['id']} reused a fresh prompt")
    else:
        require(0 <= timing["cache_n"] < prompt,
                f"Row {row['id']} invalid restored prefix")


class WearBench(Bench):
    count = SizeBench.count

    def ask(self, i, messages, barrier, cancel=False, *, max_tokens=None, fresh=False, target=None):
        limit = self.args.tokens if max_tokens is None else max_tokens
        body = json.dumps(dict(model=self.model, messages=messages, max_tokens=limit, stream=True,
                               temperature=0, seed=42, reasoning_effort="none",
                               stream_options={"include_usage": True})).encode()
        stamps = []
        c = http.client.HTTPConnection("127.0.0.1", self.args.port, timeout=self.args.timeout)
        try:
            if barrier is not None:
                barrier.wait(timeout=10)
            start = time.monotonic()
            try:
                c.request("POST", "/v1/chat/completions", body=body, headers=self.headers)
                with c.getresponse() as stream:
                    require(stream.status == 200, f"Row {i} HTTP {stream.status}")
                    text, _, _, finish, timing, usage = receive(
                        content_events(stream, stamps, time.monotonic))
            except TimeoutError:
                raise RuntimeError("Request timed out") from None
            end = time.monotonic()
        finally:
            c.close()
        first, last = stamps[0], stamps[-1]
        row = dict(id=i, start=start, end=end, ttft=first - start, seconds=end - start,
                   decode=(usage["completion_tokens"] - 1) / max(1e-6, last - first),
                   finish=finish, cache_n=timing["cache_n"], usage=usage, timings=timing,
                   input_hash=digest(json.dumps(messages)), sha256=digest(text))
        validate_row(row, limit, fresh=fresh, target=target)
        return row, text


def make_group(model, pass_index, group_index, ids, rows):
    start = min(row["start"] for row in rows)
    end = max(row["end"] for row in rows)
    wall = end - start
    total = sum(row["usage"]["completion_tokens"] for row in rows)
    return dict(model=model, pass_index=pass_index, group=group_index, ids=list(ids),
                n=len(rows), wall=wall, total=total,
                aggregate=total / wall if wall > 0 else 0.0,
                median_decode=statistics.median(row["decode"] for row in rows),
                ttft_max=max(row["ttft"] for row in rows), rows=rows)


def run_group(bench, pass_index, group_index, ids, prompts, *, fresh):
    require(not bench.active(), "Server busy")
    barrier = threading.Barrier(len(ids))
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(ids)) as pool:
        results = list(pool.map(
            lambda pid: bench.ask(
                pid, [dict(role="user", content=prompts[pid][0])], barrier, False,
                max_tokens=bench.args.tokens, fresh=fresh, target=prompts[pid][1]),
            ids))
    return make_group(bench.model, pass_index, group_index, ids, [row for row, _ in results])


def drain(bench, timeout):
    deadline = time.monotonic() + timeout
    while bench.active():
        require(time.monotonic() < deadline, "Engine did not drain after group")
        time.sleep(.1)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path.home() / "strata-data/config/dsv41.json")
    parser.add_argument("--port", type=int, default=8095)
    parser.add_argument("--seed", type=int, default=0,
                        help="Deterministic prompt content seed; keep it to re-probe the same IDs")
    parser.add_argument("--namespace", default="wear17",
                        help="Deterministic prompt namespace; change it or --seed for a new run")
    parser.add_argument("--prompts", type=int, default=24,
                        help="Number of distinct prompt IDs available (default 24)")
    parser.add_argument("--group", type=int, default=8,
                        help="Concurrent requests per group, at most the 8 serving slots")
    parser.add_argument("--repeat", type=int, default=3,
                        help="Passes over the same prompt IDs (default 3)")
    parser.add_argument("--tokens", type=int, default=8, help="Greedy output tokens per request")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--ids", type=int, nargs="+",
                        help="Prompt IDs to send; reuses those exact deterministic inputs")
    parser.add_argument("--reprobe", action="store_true",
                        help="One pass over the selected IDs, allowing restored prefixes")
    parser.set_defaults(mode="parallel", reference=None, suite="wear")
    return parser


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not (math.isfinite(args.timeout) and args.timeout > 0):
        parser.error("Use a positive finite timeout")
    if args.prompts < 1:
        parser.error("Use at least one prompt")
    if not 1 <= args.group <= 8:
        parser.error("Use a group size between 1 and 8")
    if args.repeat < 1:
        parser.error("Use at least one pass")
    if args.tokens < 1:
        parser.error("Use at least one output token")
    if args.ids is not None:
        if len(set(args.ids)) != len(args.ids):
            parser.error("Use unique prompt IDs")
        if any(i < 0 or i >= args.prompts for i in args.ids):
            parser.error("Prompt IDs must be between 0 and --prompts - 1")
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        bench = WearBench(args)
        require(bench.model in [d["id"] for d in bench.get("models")["data"]], "Model mismatch")
        ids = list(args.ids) if args.ids is not None else list(range(args.prompts))
        require(len({first_word(args.namespace, args.seed, pid) for pid in ids}) == len(ids),
                "Duplicate initial words")
        prompts = {pid: make_prompt(bench, args.namespace, args.seed, pid) for pid in ids}
        passes = 1 if args.reprobe else args.repeat
        for pass_index in range(passes):
            fresh = not args.reprobe and pass_index == 0
            for group_index, offset in enumerate(range(0, len(ids), args.group)):
                chunk = ids[offset:offset + args.group]
                group = run_group(bench, pass_index, group_index, chunk, prompts, fresh=fresh)
                drain(bench, args.timeout)
                print(json.dumps(group), flush=True)
    except RuntimeError as error:
        raise SystemExit(str(error)) from None
    except Exception as error:
        raise SystemExit(f"Wear measurement failed ({type(error).__name__})") from None


if __name__ == "__main__":
    main()
