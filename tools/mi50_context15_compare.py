#!/usr/bin/env python3
"""Compare long-context appends, identical-work controls and cached decodes."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
import re
from statistics import median

if __package__:
    from .mi50_context15 import DEPTHS, MEASURE, OUTPUT, require
else:
    from mi50_context15 import DEPTHS, MEASURE, OUTPUT, require


def read(prefix, label, sizes, count, generated):
    lines = Path(f"{prefix}-{label}.jsonl").read_bytes().splitlines()
    require(len(lines) == count, f"incomplete case {prefix} {label}")
    groups = [json.loads(line) for line in lines]
    for g in groups:
        rows = g["rows"]
        require(not g["errors"] and g["n"] == len(rows) == len(sizes) and
                g["mode"] == "parallel" and g["total"] == len(rows) * generated, "invalid response group")
        for i, (n, r) in enumerate(zip(sizes, rows)):
            u, t = r["usage"], r["timings"]
            require(i == r["i"] and r["finish"] == "length" and u["prompt_tokens"] == n and
                    t["predicted_n"] == u["completion_tokens"] == generated, "incomplete response")
            require(t["cache_n"] == u["prompt_tokens_details"]["cached_tokens"] and
                    t["cache_n"] + t["prompt_n"] == n and t["prompt_n"] > 0, "cache accounting")
            require(all(re.fullmatch("[0-9a-f]{64}", r[k]) for k in ("input_hash", "sha256")), "invalid digest")
            require(all(isfinite(x) and x > 0 for x in (t["prompt_ms"], r["ttft"], r["decode"], r["seconds"]))
                    and r["start"] >= 0 and r["ttft"] < r["seconds"] and
                    isclose(r["end"] - r["start"], r["seconds"]), "invalid timings")
        require(g["prompt_tokens"] == sum(x["timings"]["prompt_n"] for x in rows) and
                min(x["start"] for x in rows) == 0 and isclose(g["wall"], max(x["end"] for x in rows)) and
                isclose(g["aggregate"], g["total"] / g["wall"]) and
                isclose(g["ttft_max"], max(x["ttft"] for x in rows)), "invalid group totals")
    return groups


def diff(a, b):
    return {"before": a, "after": b, "change_pct": (b / a - 1) * 100}


def match(pair):
    (a, b) = pair
    matched = 0
    for ga, gb in zip(a, b):
        require((ga["model"], ga["case"]) == (gb["model"], gb["case"]), "different workload")
        for u, v in zip(ga["rows"], gb["rows"]):
            require(u["input_hash"] == v["input_hash"], "different input")
            matched += u["sha256"] == v["sha256"]
    return matched


def compare_long(control, candidate, candidate_tail=512):
    require(candidate_tail in (32, 512), "unsupported tail")
    prefixes = (control, candidate)
    for size in MEASURE:
        i = DEPTHS.index(size)
        for k in (i - 1, i):
            n, prev = DEPTHS[k], DEPTHS[k - 1]
            main = n == size
            groups = [read(p, n, [n], 4 if main else 1, OUTPUT if main else 16) for p in prefixes]
            rows = [[g["rows"][0] for g in side] for side in groups]
            for j, side in enumerate(groups):
                require([g["case"] for g in side] == ["followup"] + (["replay"] * 3 if main else []),
                        "unexpected request order")
                require(all(g["prompt_tokens"] == 1 for g in side[1:]), "not a cached replay")
                require(len({x["input_hash"] for x in rows[j]}) == 1, "changed prompt")
                tail = candidate_tail if j and main else 512
                require(side[0]["prompt_tokens"] == n - prev + tail, f"unexpected tail at {n}")
            result = dict(size=n, case="append" if main else "equal", matched=match(groups), checked=len(groups[0]),
                          fresh=[g[0]["prompt_tokens"] for g in groups],
                          prompt_ms=diff(*(s[0]["timings"]["prompt_ms"] for s in rows)),
                          ttft=diff(*(s[0]["ttft"] for s in rows)),
                          prefill=diff(*(s[0]["timings"]["prompt_n"] * 1000 / s[0]["timings"]["prompt_ms"]
                                         for s in rows)))
            if main:
                result["decode"] = diff(*(median(x["decode"] for x in s[1:]) for s in rows))
                result["replay_ttft"] = diff(*(median(x["ttft"] for x in s[1:]) for s in rows))
            yield result
    groups = [read(p, "concurrent", MEASURE, 6, OUTPUT) for p in prefixes]
    for side, prefix in zip(groups, prefixes):
        expected = [read(prefix, n, [n], 4, OUTPUT)[0]["rows"][0]["input_hash"] for n in MEASURE]
        require(all(g["case"] == "replay" and g["prompt_tokens"] == len(MEASURE) and
                    [r["input_hash"] for r in g["rows"]] == expected for g in side), "invalid concurrent replay")
    # Round zero includes binding the three histories to their slots.
    yield dict(case="concurrent", matched=match(groups), checked=6 * len(MEASURE),
               aggregate=diff(*(median(g["aggregate"] for g in side[1:]) for side in groups)),
               ttft=diff(*(median(g["ttft_max"] for g in side[1:]) for side in groups)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--candidate-tail", choices=(32, 512), type=int, default=512)
    args = parser.parse_args()
    for row in compare_long(args.control, args.candidate, args.candidate_tail):
        print(json.dumps(row))
