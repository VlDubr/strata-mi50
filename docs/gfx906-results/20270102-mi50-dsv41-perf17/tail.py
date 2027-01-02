#!/usr/bin/env python3
"""Check late arrivals against the first tag, one JSON report per series.

python -B tail.py p17g p17h
python -B tail.py p17g p17h --delay 0 50 200 --waves 2

python -B tail.py --finished --overlap-reference p17g p17i

By default row 9 must start after 7's DONE and before 8's last fragment.
--finished requires all waves to show 8's DONE by 9's start and exactly
first_tail_already_finished. Both require 8 to start while 7 emits and
9 to start before all seven long streams finish emitting. An optional
overlap reference checks content and cache deltas across categories.
Keep timings separate. Use matching release tokens for every comparison.

Times in seconds. Starts are relative to the first initial send. Initial-eight
throughput includes client 7, even when it exits early. Long rates exclude
that release client in a turn test. Gap p95 is the median of stream p95s.
Cache deltas compare corresponding waves with the first tag at each delay.
A client overlap cannot establish which engine path ran. Different cached
prompt shares are reported separately and do not break content parity.
"""
import argparse
import json
from math import isclose
from pathlib import Path
import re
from statistics import median

from saturation import MODEL, PROMPTS, close, count, gaps, number, request, require

HERE = Path(__file__).resolve().parent


def check_stream(row, i, limit, seen):
    u, t = row["usage"], row["timings"]
    require(count(row["i"]) == i and row["finish"] == "length", f"row {i}: identity or finish")
    prompt = count(u["prompt_tokens"])
    require((prompt == PROMPTS[i] if i < 8 else 68 <= prompt <= 94) and
            count(u["completion_tokens"]) == count(t["predicted_n"]) == limit and
            count(u["total_tokens"]) == prompt + limit, f"row {i}: usage")
    cached = count(u["prompt_tokens_details"]["cached_tokens"])
    require(count(t["cache_n"]) == cached and count(t["prompt_n"]) + cached == prompt,
            f"row {i}: inconsistent cache accounting")
    digest = request(i, limit, 0, system=i >= 8, words=36 if i >= 8 else 0)[1]
    require(digest == row["input_hash"], f"row {i}: input hash")
    sha = row["sha256"]
    require(re.fullmatch("[0-9a-f]{64}", sha), f"row {i}: bad output hash")
    p, h = seen.setdefault((digest, limit), (prompt, sha))
    require(p == prompt, f"row {i}: prompt usage mismatch")
    require(h == sha, f"row {i}: output hash mismatch")
    start, end = number(row["start"]), number(row["end"])
    close(row["seconds"], end-start, "duration")
    first = start + number(row["ttft"])
    require(start < first < end and number(row["decode"]) > 0, "invalid stream")
    span = (limit-1)/row["decode"]
    gap, chunks = row["gaps"], count(row["chunks"])
    gaps(gap, chunks-1)
    require(count(gap["chunks"]) == chunks and first+span <= end+1e-7 and
            gap["max"] <= span+1e-7 and span <= (chunks-1)*gap["max"]+1e-7, "impossible SSE span")
    return first, first+span


def rate(rows):
    return sum(r["usage"]["completion_tokens"] for r in rows)/max(r["end"] for r in rows)


def pooled(data, rows):
    gaps(data, sum(r["chunks"]-1 for r in rows))
    close(data["max"], max(r["gaps"]["max"] for r in rows), "max gap")


def check_wave(g, rep, delay, seen, first_cache, finished=False):
    turn = delay is None
    rows, tokens, after = g["rows"], count(g["tokens"]), count(g["after"])
    release = count(g["release"]) if turn else tokens
    require(g["model"] == MODEL and g["case"] == ("tail_turn17" if turn else "saturated") and
            count(g["repeat"]) == rep and count(g["n"]) == len(rows) == 10 and tokens in (384, 512) and
            8 <= after <= 12 and (not turn or release in (64, 72, 80, 96, 104)), "unexpected scenario")
    scenario = (tokens, release, after)
    require(seen.setdefault("scenario", scenario) == scenario, "incomparable scenarios")
    limits = [tokens]*7 + [release, 32, 32]
    first, last = [], []
    for i, row in enumerate(rows):
        f, l = check_stream(row, i, limits[i], seen)
        first.append(f)
        last.append(l)
        if turn:
            close(row["first"], f, "first fragment")
            close(row["last"], l, "last fragment")
        else:
            require(row["role"] == ("initial" if i < 8 else "tail"), "role mismatch")
    cache = [r["timings"]["cache_n"] for r in rows]
    initial, a, b = rows[:8], rows[8]["start"], rows[9]["start"]
    trigger = number(g["trigger"])
    require(min(r["start"] for r in initial) == 0 and all(r["chunks"] > after for r in initial) and
            max(first[:8]) <= trigger+1e-7 and trigger <= a <= b and
            trigger <= max(first[i]+(after-1)*r["gaps"]["max"] for i, r in enumerate(initial))+1e-7,
            "invalid first trigger")
    require(all(number(x) > 0 for x in g["tail_ttft"]), "invalid TTFT")
    require(g["tail_ttft"] == [r["ttft"] for r in rows[8:]], "tail TTFT mismatch")
    require(a < min(last[:8]) and b < min(last[:7]), "initial streams did not overlap")
    long = initial[:7] if turn else initial
    out = dict(ttft=g["tail_ttft"], start=[a, b], from_trigger=[a-trigger, b-trigger], skew=b-a,
               initial_rate=rate(initial), cache_n=cache)
    if turn:
        done = initial[7]["end"]
        require(done <= b, "second send before release DONE")
        if finished:
            require(g["window_ok"] is False and g["missed"] == ["first_tail_already_finished"] and
                    rows[8]["last"] <= rows[8]["end"] <= b, "expected completed first tail")
        else:
            require(g["window_ok"] is True and g["missed"] == [] and b < last[8], "missed turn")
        r7, r8 = count(g["release_fragments_at_first"]), count(g["first_fragments_at_second"])
        require(after <= r7 < initial[7]["chunks"] and
                (r8 == rows[8]["chunks"] if finished else r8 < rows[8]["chunks"]) and
                (r8 > 0) == (first[8] <= b), "bad overlap counts")
        overlap = g["first_last_minus_second_start"]
        require(type(overlap) in (float, int) and (overlap <= 0 if finished else overlap > 0) and
                isclose(overlap, last[8]-b, abs_tol=1e-7), "first tail overlap")
        close(g["long_last_minus_second_start"], min(last[:7])-b, "long overlap")
        close(g["second_start_minus_release"], b-done, "release to send")
        close(g["second_first_minus_release"], first[9]-done, "release to first fragment")
        require(isclose(g["second_first_minus_first_done"], first[9]-rows[8]["end"], abs_tol=1e-7),
                "bad second response offset")
        require(g["cache_n"] == cache and g["wave0_cache_delta"] ==
                ([x-y for x, y in zip(cache, first_cache)] if rep else None), "cache delta mismatch")
        require(g["wave0_match"] is (True if rep else None) and (g["reference_match"] is True or g["reference_match"] is None),
                "client parity failure")
        delta = g["reference_cache_delta"]
        if g["reference_match"] is None:
            require(delta is None, "cache delta without a reference")
        else:
            require(isinstance(delta, list) and len(delta) == 10 and
                    all(type(x) is int and 0 <= cache[i]-x <= rows[i]["usage"]["prompt_tokens"]
                        for i, x in enumerate(delta)), "invalid reference cache delta")
        pooled(g["long_gaps"], long)
        out.update(overlap=last[8]-b, second_start_minus_first_done=b-rows[8]["end"], release_to_send=b-done, release_to_first=first[9]-done,
                   first_fragments_at_second=r8, release_fragments_at_first=r7)
    else:
        require(count(g["initial"]) == 8 and g["tail_system"] is True and count(g["tail_words"]) == 36 and
                count(g["tail_tokens"]) == 32 and count(g["tail_delay_ms"]) == delay and
                g["hash_mismatch_rows"] == [] and (g["reference_match"] is True or g["reference_match"] is None), "delay configuration")
        require(b-a+1e-7 >= delay/1000 and b < min(last[:8]), "missed delay window")
        close(g["remaining_overlap"], min(last[:8])-b, "initial overlap")
        close(g["tail_submit_skew"], b-a, "skew")
        close(g["tail_ttft_max"], max(g["tail_ttft"]), "tail TTFT max")
        close(g["ttft_max"], max(r["ttft"] for r in rows), "TTFT max")
        close(g["wall"], max(r["end"] for r in rows), "wall")
        close(g["aggregate"], rate(rows), "aggregate")
        close(g["median_decode"], median(r["decode"] for r in rows), "decode")
        require(count(g["total"]) == sum(limits), "token total")
        pooled(g["gaps"], rows)
        out["overlap"] = min(last[:8])-b
    prefix = "long" if turn else "initial"
    close(g[prefix+"_wall"], max(r["end"] for r in long), "primary wall")
    close(g[prefix+"_aggregate"], rate(long), "primary rate")
    close(g[prefix+"_median_decode"], median(r["decode"] for r in long), "primary decode")
    out.update(long_rate=rate(long), long_decode=g[prefix+"_median_decode"])
    return out


def report(root, tag, delay, waves, seen, finished=False):
    require(not finished or delay is None, "finished requires a turn test")
    stem = tag + ("-tail" if delay is None else f"-delay{delay}")
    data = [json.loads(s) for s in (root/(stem+".jsonl")).read_text(encoding="utf-8").splitlines()]
    require(len(data) == waves, f"expected {waves} waves")
    checked = []
    for i, g in enumerate(data):
        checked.append(check_wave(g, i, delay, seen, checked[0]["cache_n"] if i else None, finished))
    baseline = seen.setdefault(("cache", delay), [wave["cache_n"] for wave in checked])
    for wave, ref in zip(checked, baseline):
        wave["cache_delta"] = [a-b for a, b in zip(wave["cache_n"], ref)]
    primary = [r for g in data for r in g["rows"][:8]]
    category = "delay" if delay is not None else ("finished" if finished else "overlap")
    return dict(tag=stem, category=category, checked=waves*10, tokens=seen["scenario"][0], after=seen["scenario"][2],
                release=seen["scenario"][1], waves=checked,
                median_ttft=[median(w["ttft"][i] for w in checked) for i in range(2)],
                median_from_trigger=[median(w["from_trigger"][i] for w in checked) for i in range(2)],
                median_skew=median(w["skew"] for w in checked),
                initial8_aggregate=median(w["initial_rate"] for w in checked),
                initial8_decode=median(median(r["decode"] for r in g["rows"][:8]) for g in data),
                initial8_median_p95_ms=1000*median(r["gaps"]["p95"] for r in primary),
                initial8_max_gap_ms=1000*max(r["gaps"]["max"] for r in primary),
                long_aggregate=median(w["long_rate"] for w in checked),
                long_max_gap_ms=1000*max(g["long_gaps"]["max"] for g in data) if delay is None else None,
                min_overlap=min(w["overlap"] for w in checked))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE)
    p.add_argument("--waves", type=int, choices=(2, 3), default=3)
    p.add_argument("--delay", type=int, choices=(0, 50, 200), nargs="+")
    p.add_argument("--finished", action="store_true", help="require completion of the first tail before the second send")
    p.add_argument("--overlap-reference", help="check a separate strict reference with --finished")
    p.add_argument("tags", nargs="+")
    args = p.parse_args()
    if args.finished and args.delay or args.overlap_reference and not args.finished:
        p.error("use --finished only for turn tests and --overlap-reference only with --finished")
    seen, reports = {}, []
    if args.overlap_reference:
        try:
            reports.append(report(args.root, args.overlap_reference, None, args.waves, seen))
        except (ValueError, KeyError, TypeError, IndexError, OSError, ArithmeticError) as err:
            p.error(f"reference {args.overlap_reference}: {err}")
    for tag in args.tags:
        for delay in args.delay or [None]:
            try:
                reports.append(report(args.root, tag, delay, args.waves, seen, args.finished))
            except (ValueError, KeyError, TypeError, IndexError, OSError, ArithmeticError) as err:
                p.error(f"{tag} delay={delay}: {err}")
    for result in reports:
        print(json.dumps(result, allow_nan=False))
