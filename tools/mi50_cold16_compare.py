#!/usr/bin/env python3
"""Compare streaming responses for equal uncached inputs at the MI50 context limit."""
import argparse
import json
from pathlib import Path
from math import isclose, isfinite

if __package__:
    from .mi50_context15_compare import diff, read
    from .mi50_cold16 import MEASURE, OUTPUT, check_row, require
else:
    from mi50_context15_compare import diff, read
    from mi50_cold16 import MEASURE, OUTPUT, check_row, require


def read_cold(prefix, n):
    group, = read(prefix, n, [n], 1, OUTPUT)
    require(group["case"] == "context", "expected a cold prompt")
    row, = group["rows"]
    check_row(row, n)
    require(isclose(group["median_decode"], row["decode"]), "inconsistent decode")
    info = json.loads(Path(f"{prefix}-{n}-thermal.json").read_bytes())
    require(info["size"] == n and len(info["peak"]) == 3 and
            all(isfinite(x) and 0 < x < cap for x, cap in zip(info["peak"], [90, 99, 93])),
            "temperature record missing or outside the test limits")
    require(all(isfinite(d) and d > 0 for d in info["pauses"]), "invalid pauses")
    delay = sum(info["pauses"])
    require(isfinite(info["seconds"]) and info["seconds"] >= row["seconds"] and
            delay < row["ttft"], "invalid thermal timings")
    return dict(model=group["model"], input_hash=row["input_hash"], answer=row["sha256"],
                ttft=row["ttft"], prefill=1000 * n / row["timings"]["prompt_ms"],
                prompt_ms=row["timings"]["prompt_ms"], decode=row["decode"],
                pauses=len(info["pauses"]), pause_seconds=delay, peak=info["peak"])


def compare_cold(control, trial, sizes=MEASURE):
    for n in sizes:
        a, b = [read_cold(p, n) for p in (control, trial)]
        require(a["model"] == b["model"] and a["input_hash"] == b["input_hash"], "different workload")
        require(a["answer"] == b["answer"], f"changed response at {n}")
        yield dict(size=n, **{k: diff(a[k], b[k]) for k in ("ttft", "prefill", "prompt_ms", "decode")},
                   pauses=[v["pauses"] for v in (a, b)], pause_seconds=[v["pause_seconds"] for v in (a, b)],
                   peak=[v["peak"] for v in (a, b)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("trial", type=Path)
    args = parser.parse_args()
    for result in compare_cold(args.control, args.trial):
        print(json.dumps(result))
