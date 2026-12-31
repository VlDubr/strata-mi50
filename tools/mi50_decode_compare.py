#!/usr/bin/env python3
"""Compare matched perf4/bench.py runs, including prompt reuse and output hashes."""
from argparse import ArgumentParser
import json
from math import isclose, isfinite
from pathlib import Path
import re
from statistics import median


def require(ok, message):
    if not ok:
        raise ValueError(message)


def parse(path):
    runs = {}
    for line in path.read_bytes().splitlines():
        run = json.loads(line)
        n, r = key = run["n"], run["repeat"]
        rows = run["rows"]
        require(key not in runs and n > 0 and r >= 0 and len(rows) == n, f"invalid group {key}")
        require([row["i"] for row in rows] == list(range(n)), f"invalid clients {key}")
        total = 0
        for row in rows:
            usage, timing = row["usage"], row["timings"]
            count = usage["completion_tokens"]
            require(row["finish"] == "length" and count >= 2 and count == timing["predicted_n"],
                    f"incomplete output {key}")
            require(timing["cache_n"] == usage["prompt_tokens_details"]["cached_tokens"] and
                    timing["cache_n"] + timing["prompt_n"] == usage["prompt_tokens"],
                    f"invalid cache counts {key}")
            require(isfinite(row["decode"]) and row["decode"] > 0 and
                    0 <= row["start"] <= row["start"] + row["ttft"] < row["end"] and
                    isclose(row["end"] - row["start"], row["seconds"]) and
                    re.fullmatch("[0-9a-f]{64}", row["sha256"]), f"invalid response {key}")
            total += count
        wall = max(row["end"] for row in rows)
        require(min(row["start"] for row in rows) == 0 and isfinite(wall) and
                isclose(wall, run["wall"]) and run["total"] == total and
                isclose(run["aggregate"], total / wall) and
                isclose(run["median_decode"], median(row["decode"] for row in rows)) and
                isclose(run["ttft_max"], max(row["ttft"] for row in rows)), f"invalid timing {key}")
        runs[key] = run
    require(runs and len({run["model"] for run in runs.values()}) == 1, "empty or mixed-model run")
    return runs


def compare(control, candidate):
    require(control.keys() == candidate.keys(), "different concurrency or repeat coverage")
    for key, a in control.items():
        b = candidate[key]
        require(a["model"] == b["model"], f"different model {key}")
        for u, v in zip(a["rows"], b["rows"]):
            require(u["usage"] == v["usage"], f"different tokens or cache state {key} client {u['i']}")
            require(u["sha256"] == v["sha256"], f"different answer {key} client {u['i']}")
    for n in sorted({k for k, _ in control}):
        repeats = sorted(r for k, r in control if k == n)
        require(len(repeats) >= 3 and repeats == list(range(len(repeats))), f"missing samples at N={n}")
        result = {"n": n, "checked": n * len(repeats)}
        for name in ("median_decode", "aggregate", "ttft_max"):
            a, b = [median(group[n, r][name] for r in repeats) for group in (control, candidate)]
            require(a > 0, f"invalid baseline {name}")
            result[name] = dict(before=a, after=b, change_pct=100 * (b / a - 1))
        yield result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    try:
        results = list(compare(parse(args.control), parse(args.candidate)))
    except (ValueError, KeyError, TypeError) as err:
        parser.error(str(err))
    for result in results:
        print(json.dumps(result))
