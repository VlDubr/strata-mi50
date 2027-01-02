#!/usr/bin/env python3
"""Replay three matched MI50 SSE waves per level, using the first tag as reference.

python3 -B saturation.py p17d p17e p17f
python3 -B saturation.py --series p17f

Rates are medians of wave rates. Client intervals exclude TTFT and the
trailer. Only per-stream and all-client quantiles survive, so initial p95
is a median of stream p95s, never a pooled percentile. Cold tails have
zero cached prompt tokens. Host counters also include warmup and idle time.
"""
import argparse
from collections import Counter
import json
from math import isclose, isfinite
from pathlib import Path
import re
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tools"))
from mi50_saturated17 import MODEL, request  # noqa: E402

# Tokenized lengths of the default (records=0) prompts for this pack.
PROMPTS = (36, 36, 36, 36, 37, 36, 36, 36, 38, 37)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(value):
    require(type(value) in (float, int) and isfinite(value) and value >= 0, "invalid measurement")
    return value


def count(value):
    require(type(value) is int and value >= 0, "invalid count")
    return value


def close(value, expected, what):
    require(isclose(number(value), expected, rel_tol=1e-8, abs_tol=1e-7), f"inconsistent {what}")


def gaps(data, size):
    q = [number(data[k]) for k in ("p50", "p95", "p99", "max")]
    require(count(data["count"]) == size > 0 and q == sorted(q) and q[-1] > 0, "bad SSE gaps")


def check_group(g, series, level, rep, hashes):
    n = level if series else level + 2
    rows = g["rows"]
    require(g["model"] == MODEL and g["case"] == ("series" if series else "saturated") and
            count(g["repeat"]) == rep and count(g["initial"]) == level and
            count(g["n"]) == len(rows) == n and count(g["tokens"]) == 512, "unexpected scenario")
    ends = []
    for i, row in enumerate(rows):
        initial = i < level
        limit = 512 if initial else 32
        u, t = row["usage"], row["timings"]
        require(count(row["i"]) == i and row["role"] == ("initial" if initial else "tail")
                and row["finish"] == "length", f"row {i}: identity or finish")
        require(count(u["completion_tokens"]) == count(t["predicted_n"]) == limit and
                count(t["cache_n"]) == count(u["prompt_tokens_details"]["cached_tokens"]) and
                count(t["prompt_n"]) + t["cache_n"] == count(u["prompt_tokens"]) == PROMPTS[i] and
                count(u["total_tokens"]) == PROMPTS[i] + limit, f"row {i}: token accounting")
        # Rebuild the input independently. Never infer output parity from reference_match.
        digest = request(i, limit, 0)[1]
        require(row["input_hash"] == digest, f"row {i}: unexpected input")
        output = row["sha256"]
        require(re.fullmatch("[0-9a-f]{64}", output) and
                hashes.setdefault((digest, limit), output) == output, f"row {i}: output mismatch")

        start, end = number(row["start"]), number(row["end"])
        close(row["seconds"], end-start, "request duration")
        first = start + number(row["ttft"])
        require(number(row["decode"]) > 0 and start < first < end, f"row {i}: invalid stream")
        span = (limit-1) / row["decode"]
        ends.append(first + span)
        intervals = count(row["chunks"]) - 1
        gap = row["gaps"]
        require(count(gap["chunks"]) == row["chunks"] and intervals > 0 and
                (series or not initial or intervals >= 12), f"row {i}: invalid chunk count")
        gaps(gap, intervals)
        require(ends[-1] <= end + 1e-7 and gap["max"] <= span + 1e-7 and
                span <= intervals * gap["max"] + 1e-7, f"row {i}: impossible SSE duration")

    primary = rows[:level]
    wall = max(r["end"] for r in rows)
    primary_wall = max(r["end"] for r in primary)
    total = sum(r["usage"]["completion_tokens"] for r in rows)
    require(min(r["start"] for r in rows) == 0 and count(g["total"]) == total, "group origin or total")
    gaps(g["gaps"], sum(r["gaps"]["count"] for r in rows))
    close(g["gaps"]["max"], max(r["gaps"]["max"] for r in rows), "group gap")
    close(g["wall"], wall, "wall time")
    close(g["aggregate"], total / wall, "aggregate")
    close(g["ttft_max"], max(r["ttft"] for r in rows), "TTFT")
    close(g["median_decode"], median(r["decode"] for r in rows), "decode rate")
    rate = level*512 / primary_wall
    decode = median(r["decode"] for r in primary)
    latest_first = max(r["start"] + r["ttft"] for r in primary)
    first_last = min(ends[:level])
    require(latest_first < first_last, "initial streams did not overlap")
    if not series:
        tails = rows[level:]
        trigger = number(g["trigger"])
        starts = [r["start"] for r in tails]
        latest_possible = max(r["start"] + r["ttft"] + 11*r["gaps"]["max"] for r in primary)
        # The twelfth event itself is not retained. The overlap can be
        # reconstructed from decode span, rather than HTTP response end.
        require(count(g["after"]) == 12 and latest_first <= trigger <= min(starts)
                and trigger <= latest_possible + 1e-7
                and max(starts) < first_last, "tails not submitted during all eight streams")
        close(g["remaining_overlap"], first_last - max(starts), "remaining overlap")
        close(g["tail_submit_skew"], max(starts) - min(starts), "submit skew")
        require(g["tail_ttft"] == [r["ttft"] for r in tails], "tail TTFT list")
        close(g["tail_ttft_max"], max(g["tail_ttft"]), "tail TTFT")
        close(g["initial_wall"], primary_wall, "primary wall time")
        close(g["initial_aggregate"], rate, "primary aggregate")
        close(g["initial_median_decode"], decode, "primary decode")
    return rate, decode, total / wall


def summarize(groups, rates, level, series):
    primary = [r for g in groups for r in g["rows"][:level]]
    cache = [[r["timings"]["cache_n"] for r in g["rows"][:level]] for g in groups]
    out = dict(initial=level, checked=len(groups)*groups[0]["n"],
               initial_aggregate=median(x[0] for x in rates),
               initial_median_decode=median(x[1] for x in rates),
               aggregate=median(x[2] for x in rates),
               initial_cache_n=cache,
               initial_cached_rows=[sum(c > 0 for c in wave) for wave in cache],
               initial_median_p95_ms=1000*median(r["gaps"]["p95"] for r in primary),
               initial_max_p95_ms=1000*max(r["gaps"]["p95"] for r in primary),
               initial_max_gap_ms=1000*max(r["gaps"]["max"] for r in primary))
    if not series:
        tails = [r for g in groups for r in g["rows"][level:]]
        cold = [r["ttft"] for r in tails if r["timings"]["cache_n"] == 0]
        out.update(tails=len(tails), cold_tails=len(cold),
                   cold_tail_ttft_max_s=max(cold, default=None),
                   cold_tail_ttft_median_s=median(cold) if cold else None,
                   min_overlap_s=min(g["remaining_overlap"] for g in groups))
    return out


def host_stats(root, stem):
    path = root / (stem + "-host.json")
    diag = root / (stem + "-diag.jsonl")
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
    elif diag.exists():
        rows = [json.loads(line) for line in diag.read_text(encoding="utf-8").splitlines()]
        data = [[r["time"], *r["leader"][:2], r["core"]] for r in rows]
    else:
        return None
    require(len(data) > 1 and all(len(r) == 4 and number(r[0]) >= 0 and
            all(count(x) >= 0 for x in r[1:]) for r in data) and
            all(a[0] < b[0] and a[1] <= b[1] and a[2] <= b[2] for a, b in zip(data, data[1:])),
            "bad schedstat series")
    return dict(wait_ms=(data[-1][2]-data[0][2])/1e6, run_s=(data[-1][1]-data[0][1])/1e9,
                sample_s=data[-1][0]-data[0][0], core_samples=dict(Counter(r[3] for r in data)))


def report(root, tag, series, hashes):
    stem = tag + ("-series" if series else "-sat")
    groups = [json.loads(line) for line in (root / (stem + ".jsonl")).read_text(encoding="utf-8").splitlines()]
    levels = (1, 8) if series else (8,)
    require(len(groups) == 3*len(levels), "expected exactly three waves per level")
    out = dict(tag=tag, levels=[])
    for j, level in enumerate(levels):
        waves = groups[3*j:3*j+3]
        rates = [check_group(g, series, level, rep, hashes) for rep, g in enumerate(waves)]
        out["levels"].append(summarize(waves, rates, level, series))
    host = host_stats(root, stem)
    if host:
        out["host"] = host
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE)
    p.add_argument("--series", action="store_true")
    p.add_argument("tags", nargs="+")
    args = p.parse_args()
    seen = {}
    reports = []
    for tag in args.tags:
        try:
            reports.append(report(args.root, tag, args.series, seen))
        except (ValueError, KeyError, TypeError, IndexError, OSError, ArithmeticError) as err:
            p.error(f"{tag}: {err}")
    for result in reports:
        print(json.dumps(result, allow_nan=False))
