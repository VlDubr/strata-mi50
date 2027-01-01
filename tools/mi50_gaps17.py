#!/usr/bin/env python3
"""Measure inter-content SSE gaps during short MI50 generations.

Reproduce the prompts, parameters, request order and JSONL group format of
docs/gfx906-results/20261230-mi50x4-v0247-dsv41/bench.py. Percentiles use
nearest rank over consecutive nonempty content-event intervals. Gaps at or
above --gap-threshold keep their absolute monotonic timestamps for correlation
with host logs. No response text, credentials or prompt content is printed.

    python3 tools/mi50_gaps17.py --warm --levels 1 2 4 8 --repeat 5 --tokens 128 >gaps.jsonl
    python3 tools/mi50_decode_compare.py baseline.jsonl gaps.jsonl
"""
import argparse
import concurrent.futures
import http.client
import json
import math
from pathlib import Path
import statistics
import threading
import time

if __package__:
    from .mi50_prompt_batch import Bench, digest, receive, require
else:
    from mi50_prompt_batch import Bench, digest, receive, require


TOPICS = ("wind turbines", "mechanical watches", "diesel engines", "suspension bridges",
          "liquid cooling systems", "lithography", "rotary pumps", "rocket engines",
          "flywheels", "high speed rail", "lead batteries", "steam turbines",
          "planetary gears", "speed sensors", "gas turbines", "marine diesels")


def prompt(i, long=0):
    text = (f"Task {i+1}: describe {TOPICS[i]} in detail. " +
            "Write a numbered technical handbook of 40 sections with 3 complete sentences per section. Start at 1.")
    if long:
        text = ("Read the entire notebook.\n" +
                "Temperature, pressure, flow and torque were recorded every second.\n" * long + text)
    return text


def content_events(stream, stamps, clock=None):
    clock = clock or time.monotonic
    for line in stream:
        if line.startswith(b"data:"):
            data = line[5:].strip()
            if data != b"[DONE]":
                event = json.loads(data)
                if any((choice.get("delta") or {}).get(k)
                       for choice in event.get("choices", [])
                       for k in ("content", "reasoning_content")):
                    stamps.append(clock())
        yield line


def percentile(sorted_values, q):
    return sorted_values[math.ceil(q * len(sorted_values)) - 1] if sorted_values else 0.0


def gap_metrics(stamps, threshold):
    intervals = list(zip(stamps, stamps[1:]))
    values = sorted(end - start for start, end in intervals)
    return dict(count=len(values), chunks=len(stamps), threshold=threshold,
                p50=percentile(values, .50), p95=percentile(values, .95),
                p99=percentile(values, .99), max=values[-1] if values else 0.0,
                events=[dict(start=start, end=end, gap=end - start)
                        for start, end in intervals if end - start >= threshold])


def validate_row(row, limit):
    usage, timing = row["usage"], row["timings"]
    count = usage["completion_tokens"]
    require(row["finish"] == "length" and count == timing["predicted_n"] == limit,
            f"Row {row['i']} incomplete generation")
    require(timing["cache_n"] == usage["prompt_tokens_details"]["cached_tokens"] and
            timing["cache_n"] + timing["prompt_n"] == usage["prompt_tokens"],
            f"Row {row['i']} inconsistent token or cache counts")


class GapBench(Bench):
    def __init__(self, args):
        super().__init__(args)
        self.clock = time.monotonic

    def ask(self, i, messages, barrier, cancel=False, *, max_tokens=None):
        limit = self.args.tokens if max_tokens is None else max_tokens
        body = json.dumps(dict(model=self.model, messages=messages, max_tokens=limit,
                               stream=True, temperature=0, seed=42, reasoning_effort="none",
                               stream_options={"include_usage": True})).encode()
        stamps = []
        c = http.client.HTTPConnection("127.0.0.1", self.args.port, timeout=self.args.timeout)
        try:
            if barrier is not None:
                barrier.wait(timeout=10)
            start = time.perf_counter()
            try:
                c.request("POST", "/v1/chat/completions", body=body, headers=self.headers)
                with c.getresponse() as stream:
                    require(stream.status == 200, f"Row {i} HTTP {stream.status}")
                    text, first, last, finish, timing, usage = receive(
                        content_events(stream, stamps, getattr(self, "clock", time.monotonic)))
            except TimeoutError:
                raise RuntimeError("Request timed out") from None
            end = time.perf_counter()
        finally:
            c.close()
        row = dict(i=i, start=start, end=end, ttft=first-start, seconds=end-start,
                   decode=(usage["completion_tokens"]-1)/max(1e-6, last-first),
                   finish=finish, usage=usage, timings=timing, sha256=digest(text),
                   gaps=gap_metrics(stamps, self.args.gap_threshold))
        validate_row(row, limit)
        return row, text


def make_group(model, n, repeat, rows):
    wall = max(row["end"] for row in rows)
    total = sum(row["usage"]["completion_tokens"] for row in rows)
    return dict(model=model, n=n, repeat=repeat, wall=wall, total=total,
                aggregate=total/wall,
                median_decode=statistics.median(row["decode"] for row in rows),
                ttft_max=max(row["ttft"] for row in rows), rows=rows)


def run_group(bench, n, repeat, prompts, max_tokens=None):
    require(not bench.active(), "Server busy")
    barrier = threading.Barrier(n)
    extra = {} if max_tokens is None else {"max_tokens": max_tokens}
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
        rows = [row for row, _ in pool.map(
            lambda i: bench.ask(i, [dict(role="user", content=prompts[i])], barrier, False, **extra),
            range(n))]
    t0 = min(row["start"] for row in rows)
    for row in rows:
        row["start"] -= t0
        row["end"] -= t0
    return make_group(bench.model, n, repeat, rows)


def drain(bench, timeout):
    deadline = time.monotonic() + timeout
    while bench.active():
        require(time.monotonic() < deadline, "Engine did not drain after warm-up")
        time.sleep(.1)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path.home() / "strata-data/config/dsv41.json")
    parser.add_argument("--port", type=int, default=8095)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--long", type=int, default=0)
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--gap-threshold", type=float, default=0.25,
                        help="Record inter-content gaps at or above this many seconds")
    parser.add_argument("--warm", action="store_true",
                        help="Prime the requested topics with one 16-token group first")
    parser.set_defaults(mode="parallel", reference=None)
    return parser


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not (math.isfinite(args.timeout) and args.timeout > 0):
        parser.error("Use a positive finite timeout")
    if not (math.isfinite(args.gap_threshold) and args.gap_threshold > 0):
        parser.error("Use a positive finite gap threshold")
    if args.tokens < 2:
        parser.error("Use at least two output tokens")
    if args.repeat < 1:
        parser.error("Use at least one repeat")
    if args.long < 0:
        parser.error("Use a nonnegative long length")
    if len(set(args.levels)) != len(args.levels) or any(n < 1 or n > len(TOPICS) for n in args.levels):
        parser.error("Use unique levels between 1 and 16")
    return args


def main(argv=None):
    args = parse_args(argv)
    bench = GapBench(args)
    require(bench.model in [d["id"] for d in bench.get("models")["data"]], "Model mismatch")
    prompts = [prompt(i, args.long) for i in range(len(TOPICS))]
    if args.warm:
        run_group(bench, max(args.levels), 0, prompts, max_tokens=16)
        drain(bench, args.timeout)
    for n in args.levels:
        for r in range(args.repeat):
            print(json.dumps(run_group(bench, n, r, prompts)), flush=True)


if __name__ == "__main__":
    main()
