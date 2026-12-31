#!/usr/bin/env python3
"""Compare two cold parallel prompt runs in JSONL record order, including repeats.

    python3 tools/mi50_tail_compare.py p8bgroupnew.jsonl candidate.jsonl

TTFT ranks use each request's own send time. Rank order can differ between
runs. Wall time includes all trailers. Decode is the median stream rate.
"""
import argparse
import json
import math
from pathlib import Path
import statistics


def load(path):
    with Path(path).open(encoding="utf-8-sig") as src:
        return [json.loads(line) for line in src if line.strip()]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def metrics(run, label):
    rows = run["rows"]
    require(run["mode"] == "parallel" and not run["errors"] and len(rows) == run["n"] > 0,
            f"{label} failed or incomplete group")
    for i, row in enumerate(rows):
        desc = f"{label} row {i}"
        usage, timing = row["usage"], row["timings"]
        count = usage["completion_tokens"]
        require(row["i"] == i and row["finish"] == "length" and row["input_hash"] and row["sha256"],
                f"{desc} incomplete or out of order")
        require(timing["cache_n"] == usage["prompt_tokens_details"]["cached_tokens"] == 0
                and timing["prompt_n"] == usage["prompt_tokens"] > 0
                and timing["predicted_n"] == count > 1
                and usage["total_tokens"] == usage["prompt_tokens"] + count,
                f"{desc} cached or inconsistent usage")
        require(0 <= row["start"] and math.isfinite(row["end"])
                and math.isclose(row["end"] - row["start"], row["seconds"], abs_tol=1e-6)
                and 0 < row["ttft"] < row["seconds"] and 0 < row["decode"] < math.inf
                and row["ttft"] + (count - 1) / row["decode"] <= row["seconds"] + 1e-6,
                f"{desc} invalid duration or decode")

    times = sorted(r["ttft"] for r in rows)
    wall = max(r["end"] for r in rows)
    rate = statistics.median(r["decode"] for r in rows)
    require(min(r["start"] for r in rows) == 0 and math.isclose(run["wall"], wall)
            and math.isclose(run["ttft_max"], times[-1]) and math.isclose(run["median_decode"], rate)
            and run["total"] == sum(r["usage"]["completion_tokens"] for r in rows)
            and run["prompt_tokens"] == sum(r["usage"]["prompt_tokens"] for r in rows),
            f"{label} inconsistent group totals")
    result = {"first": times[0], "median": statistics.median(times)}
    if len(times) > 1:
        result["penultimate"] = times[-2]
    return dict(result, last=times[-1], wall=wall, decode=rate)


def compare(before, after):
    require(before and len(before) == len(after), "Empty or unpaired runs")
    lines = []
    for k, (old, new) in enumerate(zip(before, after), 1):
        label = f"{k} {old['case']} N={old['n']}"
        require(all(old[key] == new[key] for key in ("case", "repeat", "model", "n")),
                f"{label} different case, repeat, model or size")
        a, b = metrics(old, label + " baseline"), metrics(new, label + " candidate")
        for i, (x, y) in enumerate(zip(old["rows"], new["rows"])):
            for key in ("input_hash", "sha256", "usage"):
                require(x[key] == y[key], f"{label} row {i} different {key}")
        lines.append(f"{label}  TTFT by rank, wall and median decode")
        for key, value in a.items():
            unit = "tok/s" if key == "decode" else "s"
            lines.append(f"  {key:11} {value:.3f} -> {b[key]:.3f} {unit} ({100*(b[key]/value-1):+.2f}%)")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    args = parser.parse_args()
    try:
        print(compare(load(args.baseline), load(args.candidate)))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
