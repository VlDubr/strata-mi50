#!/usr/bin/env python3
"""Time short requests beside fresh long prompts on the MI50 service.

Run once per build with independent slot stores and the same --prefix.
Use a different prefix for a new workload on an already measured service.

    python3 mi50_prompt_latency.py >control.jsonl
    python3 mi50_prompt_latency.py --reference control.jsonl >candidate.jsonl

All times are client seconds. TTFT and seconds start at the actual send
of each request. The group wall clock includes any deliberate stagger.
max_gap measures the largest gap between nonempty SSE content events.
Use --cases late_mixed stream16 stream32 stream64 for a mid-read interruption of
two long prompts and three checks around a 32-round priority budget.
Use --cases late_seven for seven long prompts and one late request
that takes the last free slot.
"""
import argparse
import http.client
import json
from pathlib import Path
import time

if __package__:
    from .mi50_prompt_batch import Bench, digest, receive, require
else:
    from mi50_prompt_batch import Bench, digest, receive, require


# Long rows come first. The two short lengths exercise both sides of the
# 96-token threshold. Each request starts with a distinct subject.
CASES = {
    "tiny": (0, ("Arctic",), (("Bamboo", 0, "73821"),)),
    "short": (0, ("Canyon",), (("Dolphin", 15, "48167"),)),
    "late_tiny": (450, ("Emerald",), (("Fountain", 0, "25749"),)),
    "late_short": (450, ("Glacier",), (("Harbor", 15, "96412"),)),
    "mixed": (0, ("Indigo", "Jasmine"), (("Kestrel", 0, "83654"), ("Lantern", 15, "51238"))),
    "late_mixed": (450, ("Muse", "Nickel"), (("Omega", 0, "58320"), ("Panda", 15, "42916"))),
    "late_seven": (450, ("Limestone", "Elm", "Piston", "Topaz", "Mirage", "Oxygen", "Cedar"),
                   (("Pavilion", 0, "76215"),)),
    "stream16": (0, ("Quarry",), (("Robin", 0, None),)),
    "stream32": (0, ("Savanna",), (("Tulip", 0, None),)),
    "stream64": (0, ("Velocity",), (("Wicker", 0, None),)),
}
DEFAULT_CASES = ["tiny", "short", "late_tiny", "late_short", "mixed"]


def prompts(case, prefix):
    _, long, short = CASES[case]
    return [
        f"{name} {prefix}turbine inspection log.\n"
        + "Temperature, pressure, flow and torque were recorded every second.\n" * 263
        + "Write a numbered handbook for the maintenance team. Give 40 sections with "
          "three complete sentences per section. Start at 1."
        for name in long
    ] + [
        f"{name} {prefix}component check.\n"
        + "The sample passed the vibration and pressure tests.\n" * lines
        + (f"Return only the five digits {code} with no other text." if code else
           "Give a numbered list of 40 technical details for this device. Start at 1.")
        for name, lines, code in short
    ]


def timed_events(stream, timestamps):
    for line in stream:
        if line.startswith(b"data:") and line[5:].strip() != b"[DONE]":
            choices = json.loads(line[5:]).get("choices", [])
            if any((c.get("delta") or {}).get(k) for c in choices for k in ("content", "reasoning_content")):
                timestamps.append(time.perf_counter())
        yield line


class LatencyBench(Bench):
    def ask(self, i, messages, barrier, cancel):
        delay, long, short = CASES[self.case]
        small = i >= len(long)
        stagger = delay if small else 0
        limit = int(self.case[6:]) if small and self.case.startswith("stream") else 32
        body = json.dumps(dict(model=self.model, messages=messages, temperature=0, seed=42, max_tokens=limit,
                               reasoning_effort="none", stream=True, stream_options={"include_usage": True})).encode()
        stamps = []
        c = http.client.HTTPConnection("127.0.0.1", self.args.port, timeout=self.args.timeout)
        try:
            barrier.wait(timeout=10)
            if stagger:
                time.sleep(stagger / 1000)
            start = time.perf_counter()
            c.request("POST", "/v1/chat/completions", body=body, headers=self.headers)
            with c.getresponse() as stream:
                require(stream.status == 200, f"Row {i} HTTP {stream.status}")
                text, first, last, finish, timing, usage = receive(timed_events(stream, stamps))
            end = time.perf_counter()
        finally:
            c.close()
        tokens = usage["prompt_tokens"]
        count = usage["completion_tokens"]
        if small:
            _, lines, code = short[i-len(long)]
            kind = "short" if lines else "tiny"
            if code is None:
                require(count == limit, f"Short row {i} stopped before {limit} tokens")
            else:
                require(text.strip() == code, f"Row {i} did not return its own code")
            require((136 <= tokens <= 200) if lines else (12 <= tokens < 96), f"Unexpected {kind} size {tokens}")
        else:
            kind = "long"
            require(3000 <= tokens <= 3500 and count == 32, f"Unexpected long size {tokens} or output {count}")
        row = dict(i=i, kind=kind, delay_ms=stagger, start=start, end=end, ttft=first-start, seconds=end-start,
                   max_gap=max((b-a for a, b in zip(stamps, stamps[1:])), default=0.0), events=len(stamps),
                   decode=(count-1)/max(1e-6, last-first), finish=finish, usage=usage, timings=timing,
                   input_hash=digest(json.dumps(messages)), sha256=digest(text))
        return row, text


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path.home() / "strata-data/config/dsv41.json")
    parser.add_argument("--port", type=int, default=8095)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--prefix", default="", help="Optional short label after each distinct first word")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=DEFAULT_CASES)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.set_defaults(mode="parallel")
    args = parser.parse_args()
    if args.timeout <= 0 or len(set(args.cases)) != len(args.cases):
        parser.error("Use a positive timeout and unique cases")
    bench = LatencyBench(args)
    require(bench.model in [m["id"] for m in bench.get("models")["data"]], "Model mismatch")
    prefix = args.prefix.strip() + " " if args.prefix.strip() else ""
    for case in args.cases:
        texts = prompts(case, prefix)
        if args.reference:
            ref = bench.reference.get((case, len(texts)))
            require(ref and not ref["errors"] and ref["mode"] == "parallel", f"Missing or invalid {case} reference")
            expected = [digest(json.dumps([dict(role="user", content=t)])) for t in texts]
            require(expected == [r["input_hash"] for r in ref["rows"]], "Reference prompts differ. Check --prefix.")
        bench.case = case
        bench.run(case, texts)
    if bench.errors:
        raise SystemExit("\n".join(bench.errors))


if __name__ == "__main__":
    main()
