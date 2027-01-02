#!/usr/bin/env python3
"""Audit client SSE arrival traces. See tracechunks17.md for examples and units."""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import edges
import tail
from saturation import count, number, require

US = 1_000_000
THRESHOLDS = (100, 200, 500, 1000)


def us(seconds):
    return round(number(seconds) * US)


def read(path):
    with path.open(encoding="utf-8-sig") as src:
        return [json.loads(line, object_pairs_hook=edges.unique) for line in src]


def quantiles(gaps, stats):
    values = sorted(gaps)
    require(len(values) == count(stats["count"]) > 0, "gap count")
    for field, p in (("p50", 50), ("p95", 95), ("p99", 99), ("max", 100)):
        # Rounding both endpoints can change a difference by one microsecond.
        q = values[(p * len(values) - 1) // 100]
        require(abs(number(stats[field])*US - q) <= 1.001, "trace gap " + field)


def check_trace(w, main):
    rows, after = w["rows"], w["after"]
    pooled = []
    for i, row in enumerate(rows):
        t = row["chunks_us"]
        require(isinstance(t, list) and len(t) == row["chunks"], "chunk count")
        for value in t:
            count(value)
        require(t[0] == us(row["first"]) and t[-1] == us(row["last"]), "trace endpoints")
        gaps = [b-a for a, b in zip(t, t[1:])]
        require(min(gaps) >= 0, "backwards chunk")
        quantiles(gaps, row["gaps"])
        if i < main:
            pooled.extend(gaps)
        if i < 8 and main == 8:
            require(t[after-1] == us(row["at_gate"]), "edge gate")
    require(max(r["chunks_us"][after-1] for r in rows[:8]) == us(w["trigger"]), "trigger")
    if main == 7:
        quantiles(pooled, w["long_gaps"])
        for i, key in ((7, "release_fragments_at_first"), (8, "first_fragments_at_second")):
            t, send = rows[i]["chunks_us"], us(rows[i+1]["start"])
            # Exact send/arrival order is ambiguous within a rounded tick.
            require(bisect_left(t, send) <= w[key] <= bisect_right(t, send), "send count")


def validate(records, edge, repeat):
    require(records and repeat in ((1, 2, 3) if edge else (2, 3)), "empty trace or invalid repeat count")
    waves = records[:-1] if edge else records
    require(len(waves) == repeat * (len(edges.client.FULL) if edge else 1), "wave count")
    flag = waves[0]["reference_match"]
    require((flag is None or flag is True) and all(w["reference_match"] is flag for w in waves),
            "reference flag")
    if edge:
        # Validate a single log as a standalone baseline. No external reference
        # was supplied here. Check the original client flags separately above.
        single = [dict(w, reference_match=None) for w in waves] + [records[-1]]
        edges.validate(single, edges.client.FULL, repeat)
    seen = {}
    previous = None
    for j, w in enumerate(waves):
        require("monotonic_start" in w and all("chunks_us" in r for r in w["rows"]),
                f"wave {j+1} needs --gap-trace")
        origin = number(w["monotonic_start"])
        require(previous is None or origin >= previous, "overlapping wave clocks")
        if not edge:
            tail.check_wave(w, j, None, seen, waves[0]["cache_n"], finished=w["window_ok"] is False)
            require(all(r["timings"]["cache_n"] == 0 for r in w["rows"][8:]), "cached arrival")
        check_trace(w, 8 if edge else 7)
        previous = origin + max(r["end"] for r in w["rows"])
    return waves


def common(spans, n):
    # A row's consecutive intervals never overlap. End before start keeps
    # adjacent pauses separate when a fragment arrives at a shared endpoint.
    active = 0
    start = None
    result = []
    for stamp, step in sorted((x, d) for a, b in spans for x, d in ((a, 1), (b, -1))):
        if active == n:
            result.append((start, stamp))
        active += step
        if active == n:
            start = stamp
    return result


def scale(gaps):
    return {f"ge_{k}_ms": sum(g >= k*1000 for g in gaps) for k in THRESHOLDS}


def analyze(w, main):
    rows = w["rows"]
    events = {"gate": us(w["trigger"])}
    for label, row in zip(("R", "A", "B") if main == 7 else ("A", "B"), rows[main:]):
        for key in ("start", "first", "last", "end"):
            events[label+"_"+key] = us(row[key])

    def interval(a, b):
        return dict(start_ms=a/1000, end_ms=b/1000, duration_ms=(b-a)/1000,
                    contains=[key for key, t in events.items() if a <= t < b],
                    start_minus_ms={key: (a-t)/1000 for key, t in events.items()
                                    if key != "gate" and not key.endswith("_last")})

    streams, spans, gaps = [], [], []
    for i, row in enumerate(rows):
        t = row["chunks_us"]
        pauses = []
        for j, (a, b) in enumerate(zip(t, t[1:]), 1):
            if i < main:
                gaps.append(b-a)
            if b-a >= 100_000:
                pauses.append(dict(after_chunk=j, **interval(a, b)))
                if i < main:
                    spans.append((a, b))
        streams.append(dict(i=i, cache_n=row["timings"]["cache_n"], chunks=len(t),
                            start_ms=us(row["start"])/1000, first_ms=t[0]/1000,
                            ttft_ms=us(row["ttft"])/1000, end_ms=us(row["end"])/1000,
                            max_gap_ms=max(b-a for a, b in zip(t, t[1:]))/1000,
                            pauses=pauses))
    shared = common(spans, main)
    windows = {}
    for key in ("A", "B"):
        if key+"_start" in events:
            windows[key+"_ttft"] = (events[key+"_start"], events[key+"_first"])
    if main == 7:
        for src, dst in (("R", "A"), ("R", "B"), ("A", "B")):
            windows[src+"_end_to_"+dst+"_first"] = (events[src+"_end"], events[dst+"_first"])
    windows_ms = {}
    for key, (a, b) in windows.items():
        durations = [max(0, min(b, r)-max(a, l)) for l, r in shared]
        windows_ms[key] = dict(signed_ms=(b-a)/1000,
                               shared_ms=sum(durations)/1000 if b > a else None,
                               longest_shared_ms=max(durations, default=0)/1000 if b > a else None)
    if main == 8:
        phase = "solo" if len(rows) == 9 else "pair"
    elif not w["window_ok"]:
        phase = "A_finished"
    else:
        phase = "A_streaming" if w["first_fragments_at_second"] else "A_waiting"
    return dict(repeat=w["repeat"], case=w.get("release", w["case"]), phase=phase,
                cache_n=[s["cache_n"] for s in streams],
                first_at_second=w.get("first_fragments_at_second"),
                monotonic_start=w["monotonic_start"], events_ms={k: t/1000 for k, t in events.items()},
                windows=windows_ms, streams=streams,
                continuing=dict(intervals=len(gaps), max_ms=max(gaps)/1000, **scale(gaps),
                                affected=sum(bool(s["pauses"]) for s in streams[:main]),
                                shared=[interval(a, b) for a, b in shared]))


def summarize(waves, main):
    counts = Counter(w["phase"] for w in waves)
    series = [w["continuing"] for w in waves]
    return dict(waves=len(waves), phases=dict(counts), continuing_streams=main*len(waves),
                affected=sum(x["affected"] for x in series), intervals=sum(x["intervals"] for x in series),
                **{k: sum(x[k] for x in series) for k in scale([])},
                shared_ge_100_ms=sum(p["duration_ms"] >= 100 for x in series for p in x["shared"]),
                max_gap_ms=max(x["max_ms"] for x in series),
                max_shared_ms=max((s["duration_ms"] for x in series for s in x["shared"]), default=0),
                median_wave_peak_ms=median(x["max_ms"] for x in series))


def report(records, edge=False, repeat=None):
    if repeat is None:
        repeat = 2 if edge else 3
    source = validate(records, edge, repeat)
    main = 8 if edge else 7
    waves = [analyze(w, main) for w in source]
    groups = {name: summarize(group, main) for name, group in (
        ("all", waves), ("first_pass", [w for w in waves if w["repeat"] == 0]),
        ("later_passes", [w for w in waves if w["repeat"] > 0])) if group}
    return dict(mode="edges" if edge else "turn", tokens=source[0]["tokens"], after=source[0]["after"],
                release=source[0].get("release"), client_reference_match=source[0]["reference_match"],
                groups=groups, waves=waves)


def brief(w):
    return dict(repeat=w["repeat"], case=w["case"], phase=w["phase"], cache_n=w["cache_n"],
                ttft_ms=[s["ttft_ms"] for s in w["streams"][8:]],
                max_ms=w["continuing"]["max_ms"], affected=w["continuing"]["affected"],
                max_shared_ms=max((s["duration_ms"] for s in w["continuing"]["shared"]), default=0),
                windows=w["windows"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--edges", action="store_true")
    parser.add_argument("--repeat", type=int, choices=(1, 2, 3))
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    output = []
    for path in args.logs:
        try:
            result = report(read(path), args.edges, args.repeat)
            if args.summary:
                result["waves"] = [brief(w) for w in result["waves"]]
            output.append(json.dumps(dict(file=path.name, **result), allow_nan=False))
        except (ValueError, KeyError, TypeError, IndexError, AttributeError, OSError, OverflowError) as err:
            parser.error(f"{path.name} failed validation ({err})")
    print("\n".join(output))


if __name__ == "__main__":
    main()
