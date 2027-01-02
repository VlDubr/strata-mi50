#!/usr/bin/env python3
"""Check prefix edge waves, including the independent 1/31-token byte cuts.

python -B edges.py p17h p17i
python -B edges.py --suffix edge --quick --repeat 2 --root /path/to/records p17h

Read TAG-edge105.jsonl and TAG-edge105-thermal.json together. --suffix edge
selects legacy TAG-edge.jsonl with optional matching thermal report. The name
identifies the run, without independently proving its power cap. Pauses can
affect latency and remain in the measured times. No wave-level pause stamps
are available. Use --warm on the client and --reference for subsequent
tags. All times are seconds from the first initial send or durations in seconds.
Each case lists late streams in input order (8, then 9). Rates and times are
medians over waves. Gap quantiles are medians of per-stream SSE quantiles,
maxima are absolute. No pooled quantiles can be reconstructed. Require
individual gate stamps and gap quantiles in all series. Overlap does
not prove a particular device dispatch. Cut hashes compare bytes reported
by the client, not tokenizer IDs. No response bytes are needed here.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from statistics import median

from saturation import MODEL, PROMPTS, close, count, gaps, number, request, require
import mi50_prefix_edges17 as client  # saturation adds the checkout's tools directory

HERE = Path(__file__).resolve().parent


def digest(s):
    require(isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s), "invalid SHA-256")
    return s


def unique(items):
    result = {}
    for k, v in items:
        require(k not in result, "duplicate JSON key")
        result[k] = v
    return result


def stream(r, i, limit, length, h, after):
    require(count(r["i"]) == i and r["finish"] == "length", f"stream {i} identity or finish")
    require(digest(r["input_hash"]) == h, f"stream {i} input hash")
    sha = digest(r["sha256"])
    u, t = r["usage"], r["timings"]
    require(count(u["prompt_tokens"]) == length and
            count(u["completion_tokens"]) == count(t["predicted_n"]) == limit and
            count(u["total_tokens"]) == length + limit, f"stream {i} token count")
    cached = count(u["prompt_tokens_details"]["cached_tokens"])
    require(count(t["cache_n"]) == cached and count(t["prompt_n"]) + cached == length,
            f"stream {i} cache accounting")
    require(cached == (length - 1 if i < 8 else 0), f"stream {i} wrong cache regime ({cached}/{length})")
    start, first, last, end = (number(r[k]) for k in ("start", "first", "last", "end"))
    require(start < first < last <= end, f"stream {i} timestamp order")
    close(r["ttft"], first - start, "TTFT")
    n = count(r["chunks"])
    require(n > (after if i < 8 else 1), f"stream {i} short SSE")
    g = r["gaps"]
    gaps(g, n-1)
    require(g["max"] <= last-first+1e-7 and last-first <= (n-1)*g["max"]+1e-7,
            f"stream {i} impossible gaps")
    return sha, u, t


def validate(records, cases, repeat, reference=None):
    require(len(records) == repeat*len(cases)+1, "wrong number of records")
    *waves, done = records
    require(done["complete"] is True and done["warm"] is True and count(done["waves"]) == len(waves),
            "expected complete warmed series")
    keys = sorted({(i, n < 38) for case in cases for i, n in enumerate(case, 8)})
    base = {}
    require(len(keys) == len(done["base"]), "incomplete calibration")
    for key, (i, short, n) in zip(keys, done["base"]):
        require(type(short) is bool and (count(i), short) == key and 0 < count(n) <= 38,
                "invalid calibration")
        require(short or n == PROMPTS[i], "unexpected long calibration")
        base[key] = n
    hashes, tails = {}, {}
    tokens, after = count(waves[0]["tokens"]), count(waves[0]["after"])
    require(tokens in (224, 256, 384, 512) and 8 <= after <= 16, "unsupported scenario")
    for j, w in enumerate(waves):
        rep, case = divmod(j, len(cases))
        case = cases[case]
        require(w["model"] == MODEL and count(w["repeat"]) == rep and
                tuple(map(count, w["case"])) == case and count(w["tokens"]) == tokens and
                count(w["after"]) == after, f"wave {j} unexpected scenario")
        rows = w["rows"]
        require(len(rows) == 8+len(case) and len(w["tail_ttft"]) == len(case), "stream count")
        trigger = number(w["trigger"])
        for i, r in enumerate(rows):
            if i < 8:
                n, limit, h = PROMPTS[i], tokens, request(i, tokens, 0)[1]
            else:
                n, limit = case[i-8], 32
                require(0 <= n-base[i, n < 38] <= len(client.WORDS), "impossible calibration")
                h = client.tail(i, n, base)[1]
            sig = stream(r, i, limit, n, h, after)
            require(hashes.setdefault(h, sig) == sig, f"wave {j} stream {i} changed answer or usage")
            if i < 8:
                require(r["first"] <= number(r["at_gate"]) <= trigger <= r["last"], "gate timestamp")
            else:
                close(w["tail_ttft"][i-8], r["ttft"], "late TTFT")
                require(trigger <= r["start"], "early submission")
                tails[h] = sig[0]
        close(trigger, max(r["at_gate"] for r in rows[:8]), "trigger")
        close(min(r["start"] for r in rows), 0, "time origin")
        close(w["submit_skew"], abs(rows[-1]["start"] - rows[8]["start"]), "submission skew")
        overlap = min(r["last"] for r in rows[:8]) - max(r["first"] for r in rows[8:])
        require(overlap > 0, "missed late window")
        close(w["overlap"], overlap, "overlap")
        require(w["initial_match"] is True and w["repeat_match"] is True and
                w["reference_match"] is (True if reference else None), "client parity flags")
    require(isinstance(done["cuts"], list) and len(done["cuts"]) == len(tails), "incomplete cuts")
    for c, (h, answer) in zip(done["cuts"], tails.items()):
        require(c["input_hash"] == h and c["sha256"] == answer, "cut identity")
        for field in ("first", "before_last", "last"):
            digest(c[field])
        require(count(c["first_bytes"]) > 0 and count(c["last_bytes"]) > 0, "empty cut")
    if reference:
        require((tokens, after) == (reference["tokens"], reference["after"]), "changed limits")
        require(reference["base"] == base, "changed calibration")
        require(reference["hashes"] == hashes, "answer or usage mismatch against first tag")
        require(reference["cuts"] == done["cuts"], "1/31-token or last-byte cut mismatch")
    return dict(waves=waves, hashes=hashes, base=base, tokens=tokens, after=after, cuts=done["cuts"])


def gap_summary(rows):
    return {k: (max if k == "max" else median)(r["gaps"][k] for r in rows)
            for k in ("p50", "p95", "p99", "max")}


def summarize(waves):
    initial = [w["rows"][:8] for w in waves]
    late = [w["rows"][8:] for w in waves]
    all_main = [r for rows in initial for r in rows]
    main_wall = [max(r["end"] for r in rows) for rows in initial]
    n = waves[0]["tokens"]
    main = dict(wall=median(main_wall), aggregate=median(8*n/s for s in main_wall),
                duration=median(r["end"]-r["start"] for r in all_main),
                decode=median((n-1)/(r["last"]-r["first"]) for r in all_main),
                gaps=gap_summary(all_main))
    return dict(waves=len(waves), trigger=median(w["trigger"] for w in waves),
                overlap_min=min(w["overlap"] for w in waves),
                submit_skew_max=max(w["submit_skew"] for w in waves),
                main=main, late_gaps=gap_summary([r for rows in late for r in rows]))


def report(tag, data, cases, first):
    waves = data["waves"]
    summary = dict(tag=tag, reference=first, tokens=data["tokens"], after=data["after"],
                   inputs_checked=len(data["hashes"]), cuts_checked=len(data["cuts"]),
                   main_cache_n=[n-1 for n in PROMPTS[:8]], late_cache_n=0,
                   **summarize(waves))
    yield summary
    strata = defaultdict(list)
    for case in cases:
        runs = [w for w in waves if tuple(w["case"]) == case]
        late = []
        for i, size in enumerate(case, 8):
            rows = [w["rows"][i] for w in runs]
            kind = ("solo" if len(case) == 1 else "pair") + str(i) + ("_odd" if size % 2 else "_even")
            strata[kind].extend(r["ttft"] for r in rows)
            late.append(dict(i=i, prompt=size, mod4=size % 4, start=median(r["start"] for r in rows),
                             lag=median(r["start"]-w["trigger"] for r, w in zip(rows, runs)),
                             first=median(r["first"] for r in rows), ttft=median(r["ttft"] for r in rows),
                             ttft_max=max(r["ttft"] for r in rows)))
        yield dict(tag=tag, case=case, late=late, **summarize(runs))
    yield dict(tag=tag, ttft_by_position_parity={
        key: dict(n=len(v), median=median(v), worst=max(v)) for key, v in sorted(strata.items())})


def thermal(path, waves):
    require(path.stat().st_size <= 1 << 20, "oversized thermal report")
    d = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    require(count(d["size"]) == len(waves), "wrong thermal wave count")
    require(isinstance(d["peak"], list) and len(d["peak"]) == 3, "bad thermal peaks")
    edge, hot, mem = map(number, d["peak"])
    require(0 < edge <= hot < 99 and 0 < mem < 93 and count(d["nvme_peak_mc"]) > 0,
            "invalid peaks or thermal abort")
    duration = number(d["seconds"])
    require(isinstance(d["pauses"], list) and all(number(t) > 0 for t in d["pauses"])
            and sum(d["pauses"]) < duration, "invalid cooling pauses")
    require(sum(max(r["end"] for r in w["rows"]) for w in waves) <= duration + .001,
            "thermal interval shorter than sequential waves")
    return dict(seconds=duration, edge_c=edge, hotspot_c=hot, memory_c=mem,
                nvme_peak_mc=d["nvme_peak_mc"], nvme_read_mib=number(d["nvme_read_mib"]),
                pauses=len(d["pauses"]), pause_s=round(sum(d["pauses"]), 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+")
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--repeat", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--suffix", choices=("edge105", "edge"), default="edge105")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    cases = client.FAST if args.quick else client.FULL
    reference = None
    reports = []
    for tag in args.tags:
        name = f"{tag}-{args.suffix}"
        path = args.root / (name + ".jsonl")
        monitor = args.root / (name + "-thermal.json")
        try:
            require(path.stat().st_size <= 4 << 20, "oversized series")
            records = [json.loads(line, object_pairs_hook=unique)
                       for line in path.read_text(encoding="utf-8").splitlines()]
            data = validate(records, cases, args.repeat, reference)
            series = list(report(tag, data, cases, args.tags[0]))
            readings = thermal(monitor, data["waves"]) if args.suffix == "edge105" or monitor.exists() else None
            series[0].update(suffix=args.suffix, thermal=readings)
            if reference is not None:
                series[0]["both_pause_free"] = all(d is not None and d["pauses"] == 0
                                                   for d in (reports[0]["thermal"], readings))
                for old, new in zip(reports[:len(cases)+1], series[:-1]):
                    new["delta_vs_first"] = {
                        "ttft": [b["ttft"] - a["ttft"] for a, b in zip(old.get("late", []), new.get("late", []))],
                        "aggregate": new["main"]["aggregate"] - old["main"]["aggregate"],
                        "main_wall": new["main"]["wall"] - old["main"]["wall"],
                        "main_max_gap": new["main"]["gaps"]["max"] - old["main"]["gaps"]["max"],
                    }
            reports.extend(series)
            if reference is None:
                reference = data
        except (ValueError, KeyError, TypeError, OSError, IndexError, OverflowError) as error:
            parser.error(f"{path.name}: {error}")
    for row in reports:
        print(json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    main()
