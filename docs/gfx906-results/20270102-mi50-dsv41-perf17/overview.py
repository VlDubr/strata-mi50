#!/usr/bin/env python3
"""Check all 128-output waves, pool their group medians and compare cold runs.

python3 overview.py p17a p17b p17c p17d p17e p17f p17g p17h
python3 overview.py --reject-changes --full p17h
The answer column covers cold runs only. See answers.py and saturation.py for
other workloads, including numerical regressions outside this matrix.
"""
import argparse
import json
from statistics import median

from decode import HERE, compare, parse, require, verify_gaps
from mi50_cold16_compare import MEASURE, read_cold


REF = "p17base"
COLD = HERE.parent / "20270101-mi50-dsv41-cold16" / "p16e"
LEVELS = (1, 2, 4, 8)


def decode(tag):
    control = parse(HERE / (REF + "-decode.jsonl"))
    require(set(control) == {(n, i) for n in LEVELS for i in range(5)}, "invalid reference")
    require(all(row["usage"]["completion_tokens"] == 128
                for group in control.values() for row in group["rows"]), "invalid output length")
    observations = {n: [] for n in LEVELS}
    intervals = []
    matches = 0
    for key in ([tag] if tag == REF else [tag, tag + "-repeat"]):
        trial = parse(HERE / (key + "-decode.jsonl"))
        matches += sum(result["checked"] for result in compare(control, trial))
        for (n, _), group in trial.items():
            observations[n].append(group)
            intervals.extend(verify_gaps(row, key) for row in group["rows"])
    return {
        "tag": tag, "matches": matches, "groups_per_level": len(observations[1]),
        "per_stream": {n: median(g["median_decode"] for g in groups)
                       for n, groups in observations.items()},
        "aggregate": {n: median(g["aggregate"] for g in groups)
                      for n, groups in observations.items()},
        "max_gap_ms": max(g["max"] for g in intervals) * 1000,
        "gaps_100ms": sum(len(g["events"]) for g in intervals),
    }


def cold(tag, size, strict):
    base = read_cold(COLD, size)
    run = base if tag == REF else read_cold(HERE / tag, size)
    require((run["model"], run["input_hash"]) == (base["model"], base["input_hash"]),
            f"{tag}:{size}: cold input changed")
    same = run["answer"] == base["answer"]
    require(same or not strict, f"{tag}:{size}: cold answer changed")
    return {"size": size, "same": same, **run}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="require all three lengths")
    parser.add_argument("--reject-changes", action="store_true", help="fail on changed cold answer")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("tags", nargs="+")
    args = parser.parse_args()
    require(REF not in args.tags and len(set(args.tags)) == len(args.tags), "duplicate tags")
    if not args.json:
        print("tag     checked    N1    sum2   sum4   sum8   gap_ms >=100ms"
              "   cold     TTFT_s prefill decode pause_s answer")
    for tag in [REF] + args.tags:
        result = decode(tag)
        result["cold"] = [cold(tag, n, args.reject_changes)
                          for n in (MEASURE if args.full else (131072,))]
        if args.json:
            print(json.dumps(result, allow_nan=False))
            continue
        sums = " ".join(f"{result['aggregate'][n]:6.2f}" for n in LEVELS[1:])
        line = (f"{tag:8} {result['matches']:4}  {result['per_stream'][1]:5.2f} {sums}"
                f" {result['max_gap_ms']:8.2f} {result['gaps_100ms']:7}")
        for rec in result["cold"]:
            print(line, f" {rec['size']:6} {rec['ttft']:9.3f} {rec['prefill']:7.2f}"
                  f" {rec['decode']:6.2f} {rec['pause_seconds']:7.2f}",
                  "same" if rec["same"] else "CHANGED")
            line = " " * len(line)


if __name__ == "__main__":
    main()
