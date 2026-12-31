#!/usr/bin/env python3
"""Measure pauses in streamed replies during another request's prefill.

Use prompts absent from both KV stores and identical inputs on both builds.
Run on the service host with mi50_prompt_batch.py and mi50_prompt_latency.py.

    python3 mi50_stream_overlap.py --prefix Orbit >control.jsonl
    python3 mi50_stream_overlap.py --prefix Orbit --reference control.jsonl >candidate.jsonl
    python3 mi50_stream_overlap.py --prefix North --cases sustain full two_reads

The streamNN cases submit both requests together. In long_late, two_streams
and long_long, row 0 starts after event 12 on every other stream. In long_long
the initial stream also has a long prompt. Times are client seconds. start
and end are relative to the group start. event_s, ttft and seconds are
relative to each request's own send. Gaps exclude TTFT and the SSE trailer.
The 95th percentile uses nearest rank over nonempty content-event intervals.
"""
import argparse
import http.client
import json
import math
from pathlib import Path
import threading
import time

if __package__:
    from .mi50_prompt_batch import Bench, digest, receive, require
    from .mi50_prompt_latency import prompts, timed_events
else:
    from mi50_prompt_batch import Bench, digest, receive, require
    from mi50_prompt_latency import prompts, timed_events


# The first row is the competing prefill. Other rows produce long answers.
# Each tuple specifies the first word, prompt length class and output limit.
CASES = {
    "stream64": (("Velocity", "long", 32), ("Wicker", "tiny", 64)),
    "stream128": (("Falcon", "long", 32), ("Magnet", "tiny", 128)),
    "stream256": (("Delta", "long", 32), ("Timber", "tiny", 256)),
    "long_late": (("Beacon", "long", 32), ("Copper", "tiny", 128)),
    "two_streams": (("Valley", "long", 32), ("Jet", "tiny", 128), ("Island", "tiny", 128)),
    "long_long": (("Rocket", "long", 32), ("Silver", "long", 128)),
}
DEFAULT_CASES = tuple(CASES)
CASES.update({
    "sustain": (("Voyage", "long", 32), ("Neptune", "tiny", 768)),
    "full": (("Willow", "long", 32), ("Magnolia", "tiny", 64), ("Clover", "tiny", 80),
             ("Walnut", "tiny", 96), ("Spruce", "tiny", 112), ("Pine", "tiny", 128),
             ("Hickory", "tiny", 144), ("Maple", "tiny", 160)),
    "two_reads": (("Spring", "long", 32), ("Autumn", "long", 32), ("Winter", "tiny", 512)),
})
LATE = {"long_late", "two_streams", "long_long", "sustain", "full", "two_reads"}
TRIGGER = 12


def inputs(case, prefix):
    long, tiny = prompts("stream64", prefix)
    bodies = {"long": long.partition(" ")[2], "tiny": tiny.partition(" ")[2]}
    return [name + " " + bodies[kind] for name, kind, _ in CASES[case]]


class OverlapBench(Bench):
    def measure(self, case, prefix):
        texts = inputs(case, prefix)
        self.specs = CASES[case]
        self.readers = 2 if case == "two_reads" else 1
        self.ready = {i: threading.Event() for i in range(self.readers, len(texts))} if case in LATE else {}
        self.arrival = None
        if self.args.reference:
            ref = self.reference.get((case, len(texts)))
            require(ref and not ref["errors"] and ref["mode"] == "parallel", f"Invalid {case} reference")
            require(len(ref["rows"]) == len(texts), "Wrong reference size")
            for i, (row, text) in enumerate(zip(ref["rows"], texts)):
                expected = digest(json.dumps([dict(role="user", content=text)]))
                require(row["i"] == i and row["input_hash"] == expected, "Reference prompts differ. Check --prefix.")
                require(row["timings"]["cache_n"] == 0 and row["usage"]["completion_tokens"] == self.specs[i][2]
                        and row["after_events"] == (TRIGGER if self.ready and i < self.readers else 0)
                        and row["sha256"] and row["finish"] == "length", f"Invalid reference row {i}")
        self.run(case, texts)

    def ask(self, i, messages, barrier, cancel):
        _, kind, limit = self.specs[i]
        after = TRIGGER if self.ready and i < self.readers else 0
        body = json.dumps(dict(model=self.model, messages=messages, temperature=0, seed=42, max_tokens=limit,
                               reasoning_effort="none", stream=True, stream_options={"include_usage": True})).encode()
        stamps = []

        def watch(stream):
            for line in timed_events(stream, stamps):
                if i in self.ready and len(stamps) == TRIGGER:
                    self.ready[i].set()
                yield line

        c = http.client.HTTPConnection("127.0.0.1", self.args.port, timeout=self.args.timeout)
        try:
            barrier.wait(timeout=10)
            if after:
                for event in self.ready.values():
                    require(event.wait(self.args.timeout), "Timed out waiting for initial streams")
            start = time.perf_counter()
            if after:
                self.arrival = start
            c.request("POST", "/v1/chat/completions", body=body, headers=self.headers)
            with c.getresponse() as stream:
                require(stream.status == 200, f"Row {i} HTTP {stream.status}")
                text, _, _, finish, timing, usage = receive(watch(stream))
            end = time.perf_counter()
        finally:
            c.close()
            if i in self.ready:
                self.ready[i].set()  # Release the waiting thread on a broken stream too.
        if i in self.ready:
            require(len(stamps) > TRIGGER and self.arrival is not None
                    and stamps[TRIGGER-1] <= self.arrival < stamps[-1], f"No overlap on row {i}")
        tokens = usage["prompt_tokens"]
        require((3000 <= tokens <= 3500) if kind == "long" else (12 <= tokens < 96), f"Unexpected prompt {tokens}")
        require(usage["completion_tokens"] == limit and finish == "length", f"Row {i} stopped before {limit} tokens")
        require(len(stamps) >= 2, f"Too few content events on row {i}")
        gaps = sorted(b-a for a, b in zip(stamps, stamps[1:]))
        row = dict(i=i, kind=kind, after_events=after, start=start, end=end, ttft=stamps[0]-start, seconds=end-start,
                   events=len(stamps), event_s=[t-start for t in stamps], max_gap=gaps[-1],
                   p95_gap=gaps[math.ceil(0.95 * len(gaps))-1], decode=(limit-1)/max(1e-6, stamps[-1]-stamps[0]),
                   finish=finish, usage=usage, timings=timing, input_hash=digest(json.dumps(messages)), sha256=digest(text))
        return row, text


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path.home() / "strata-data/config/dsv41.json")
    parser.add_argument("--port", type=int, default=8095)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--prefix", default="", help="Short label after each distinct first word")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=DEFAULT_CASES)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.set_defaults(mode="parallel")
    args = parser.parse_args()
    if args.timeout <= 0 or len(set(args.cases)) != len(args.cases):
        parser.error("Use a positive timeout and unique cases")
    bench = OverlapBench(args)
    require(bench.model in [m["id"] for m in bench.get("models")["data"]], "Model mismatch")
    prefix = args.prefix.strip() + " " if args.prefix.strip() else ""
    for case in args.cases:
        bench.measure(case, prefix)
    if bench.errors:
        raise SystemExit("\n".join(bench.errors))


if __name__ == "__main__":
    main()
