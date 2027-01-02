#!/usr/bin/env python3
"""Check matching SSE runs and show rates, pauses and service-thread wait.

python3 decode.py p17base p17b p17b-repeat
python3 decode.py --pins
The first tag supplies response and cache references. Rates use the median
across groups (never pool concurrent requests into a single stream).
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tools"))
from mi50_decode_compare import compare, parse, require  # noqa: E402


def verify_gaps(row, tag):
    g = row["gaps"]
    require(g["count"] + 1 == g["chunks"] and g["count"] > 0, f"{tag}: bad SSE counts")
    require(0 <= g["p50"] <= g["p95"] <= g["p99"] <= g["max"], f"{tag}: bad SSE intervals")
    require(0 < g["threshold"] == 0.1 and bool(g["events"]) == (g["max"] >= g["threshold"]),
            f"{tag}: unexpected gap threshold or events")
    return g


def report(root, reference, tag, levels=None):
    control, trial = [parse(root / (key+"-decode.jsonl")) for key in (reference, tag)]
    if levels:
        control = {k: group for k, group in control.items() if k[0] in levels}
    checked = list(compare(control, trial))
    out = {"tag": tag, "levels": []}
    for result in checked:
        n = result["n"]
        groups = [trial[k] for k in sorted(trial) if k[0] == n]
        gaps = [verify_gaps(x, tag) for g in groups for x in g["rows"]]
        out["levels"].append({
            "n": n, "equal": result["checked"],
            "per_stream": result["median_decode"]["after"],
            "aggregate": result["aggregate"]["after"],
            "group_rates": [g["aggregate"] for g in groups],
            "median_p95_ms": 1000 * median(g["p95"] for g in gaps),
            "worst_ms": 1000 * max(g["max"] for g in gaps),
            "ge_100ms": sum(len(g["events"]) for g in gaps),
        })
    # Sampled for the whole wall-clock interval, including warm-up and gaps.
    host = root / (tag+"-host.json")
    if host.exists():
        data = json.loads(host.read_text(encoding="utf-8"))
        require(len(data) > 1 and all(a[0] < b[0] and a[1] <= b[1] and a[2] <= b[2]
                                    for a, b in zip(data, data[1:])), "bad schedstat series")
        out["wait_ms"] = (data[-1][2]-data[0][2])/1e6
        out["run_s"] = (data[-1][1]-data[0][1])/1e9
        out["core_samples"] = dict(Counter(x[3] for x in data))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE)
    p.add_argument("--pins", action="store_true")
    p.add_argument("tags", nargs="*")
    o = p.parse_args()
    if o.pins:
        require(not o.tags, "--pins selects its own tags")
        for code in ("a0", "b0", "b1", "a1", "d3", "a2c", "b2c", "d4c"):
            tag = "p17bpin" + code
            if code.endswith("c"):
                row = report(o.root, "p17bpina2c", tag)
            else:
                row = report(o.root, "p17base", tag, {1, 8})
            require("wait_ms" in row, f"missing schedstat data for {tag}")
            print(json.dumps(row, allow_nan=False))
    else:
        require(o.tags, "provide reference and optionally candidate tags")
        for key in o.tags:
            print(json.dumps(report(o.root, o.tags[0], key), allow_nan=False))
