#!/usr/bin/env python3
"""Replay cold many17 waves at 105 W. Run python3 -B many.py p17i p17j.

Each shape has its own prompts and output budget. Compare only the same
shape across builds. All times start at the earliest client send. Input
tok/s uses the last first content. Decode uses 63 tokens per client over
the interval from earliest first to latest last content, including skew
and any overlapping prefill. Both wall rates include HTTP completion.
Thermal pauses cover the whole run and stay in the measured intervals.
"""
import argparse
import json
from pathlib import Path
import re

if __package__:
    from .saturation import MODEL, close, count, gaps, number, require
else:
    from saturation import MODEL, close, count, gaps, number, require


def wave(g):
    n, total, rows = count(g["n"]), count(g["total_input"]), g["rows"]
    require(g["case"] == "many17" and g["model"] == MODEL and total in (32768, 65536)
            and n in (2, 4, 8) and len(rows) == n, "unexpected model or shape")
    signatures = []
    for i, row in enumerate(rows):
        u, t = row["usage"], row["timings"]
        require(count(row["i"]) == i and row["finish"] == "length" and
                count(u["prompt_tokens"]) == count(t["prompt_n"]) == total//n and
                count(u["completion_tokens"]) == count(t["predicted_n"]) == 64 and
                count(u["total_tokens"]) == total//n + 64 and
                count(u["prompt_tokens_details"]["cached_tokens"]) == count(t["cache_n"]) == 0,
                f"n={n} row={i} incomplete or cached")
        pair = row["input_hash"], row["sha256"]
        require(all(re.fullmatch("[0-9a-f]{64}", s) for s in pair), "bad SHA-256")
        signatures.append(pair)
        a, b, c, d = (number(row[k]) for k in ("start", "first", "last", "end"))
        require(a < b < c <= d, "bad request interval")
        close(row["ttft"], b-a, "TTFT")
        close(row["seconds"], d-a, "request duration")
        close(row["decode"], 63/(c-b), "client decode")
        intervals = count(row["chunks"])-1
        gaps(row["gaps"], intervals)
        peak = row["gaps"]["max"]
        require(peak <= c-b+1e-7 and c-b <= peak*intervals+1e-7, "impossible gap span")
    require(len({x for x, _ in signatures}) == n, "duplicate prompt")
    skew = max(r["start"] for r in rows)
    first, ready = min(r["first"] for r in rows), max(r["first"] for r in rows)
    last, wall = max(r["last"] for r in rows), max(r["end"] for r in rows)
    require(min(r["start"] for r in rows) == 0 and skew < first, "unsynchronized sends")
    gaps(g["gaps"], sum(r["chunks"]-1 for r in rows))
    close(g["gaps"]["max"], max(r["gaps"]["max"] for r in rows), "wave max gap")
    v = dict(send_skew=skew, first=first, last_first=ready, wall=wall,
             ttft_min=min(r["ttft"] for r in rows), ttft_max=max(r["ttft"] for r in rows),
             prefill_tps=total/ready, decode_tps=63*n/(last-first),
             input_wall_tps=total/wall, output_wall_tps=64*n/wall)
    for k, x in v.items():
        close(g[k], x, k)
    v.update(span=last-first, gap_ms=g["gaps"]["max"]*1000)
    return (n, total//n), signatures, v


def load(root, tag, total):
    stem = tag + ("-many105" if total == 32768 else "-many64x105")
    waves = [wave(json.loads(line)) for line in (root/(stem+".jsonl")).read_text(encoding="utf-8").splitlines()]
    require([shape for shape, _, _ in waves] == [(n, total//n) for n in (2, 4, 8)],
            f"{tag} expected 2, 4 and 8 clients with {total} input tokens per wave")
    heat = json.loads((root/(stem+"-thermal.json")).read_text(encoding="utf-8"))
    peaks, pauses = heat["peak"], heat["pauses"]
    require(count(heat["size"]) == total and isinstance(peaks, list) and len(peaks) == 3 and all(number(x) > 0 for x in peaks)
            and isinstance(pauses, list), "bad thermal data")
    duration, paused = number(heat["seconds"]), sum(number(p) for p in pauses)
    require(paused <= duration and duration+0.001 >= sum(v["wall"] for _, _, v in waves),
            "thermal monitor shorter than waves or pauses")
    return waves, f"{tag} edge/junction/memory_C={'/'.join(map(str, peaks))} pauses={len(pauses)} pause_s={paused:.3f}"


def isolated_retry(root, first):
    stem = "p17j-pairretry"
    item = json.loads((root/(stem+".jsonl")).read_text(encoding="utf-8"))
    counts = json.loads((root/(stem+"-counts.json")).read_text(encoding="utf-8"))
    heat = json.loads((root/(stem+"-thermal.json")).read_text(encoding="utf-8"))
    shape, pairs, v = wave(item)
    require(shape == first[0] == (2, 16384) and
            all(a != b for (a, _), (b, _) in zip(first[1], pairs)), "expected two new prompts")
    matches = [a == b for (_, a), (_, b) in zip(first[1], pairs)]
    require(count(counts["requests"]) == 2 and count(counts["prompt_tokens"]) == 32768
            and counts["words"] == ["Brass", "Cedar"] and counts["match"] == matches
            and all(type(ok) is bool for ok in counts["match"]), "retry traffic or output mismatch")
    require(count(heat["size"]) == 32768 and number(heat["seconds"]) + .001 >= v["wall"]
            and heat["pauses"] == [], "bad isolated retry thermal data")
    print(f"J separate 2 x 16384 with new opening words, no matched timing delta. "
          f"First {v['first']:.3f} s, ready {v['last_first']:.3f} s, wall {v['wall']:.3f} s. "
          f"Outputs matching old prompts {sum(matches)}/2.")


def report(root, tags, total=32768):
    require(len(set(tags)) == len(tags), "duplicate tag")
    data = [load(root, tag, total) for tag in tags]
    ref = data[0][0]
    for tag, (waves, _) in zip(tags, data):
        for (shape, signatures, _), (expected, base, _) in zip(waves, ref):
            require(shape == expected, f"{tag} workload or order changed")
            for i, ((x, y), (a, b)) in enumerate(zip(signatures, base)):
                require(x == a, f"{tag} {shape} row={i} input mismatch")
                require(y == b, f"{tag} {shape} row={i} output mismatch")
    for _, heat in data:
        print(heat)
    if len(tags) > 1:
        print("All 14 inputs, outputs and usage match the first build.")
    print("Cold 64 outputs/client. Rates in tokens/s. Deltas vs first build within each shape.")
    print("clients x input  build   first_s ready_s  wall_s   prefill  d%   decode_s decode  wall_in wall_out gap_max_ms")
    for j, ((n, k), _, base) in enumerate(ref):
        blocked = total == 32768 and n == 2
        for tag, (waves, _) in zip(tags, data):
            if blocked and tag == "p17j":
                print("J 2 x 16384 excluded from timing comparisons. Concurrent external activity.")
                isolated_retry(root, waves[j])
                continue
            v = waves[j][2]
            delta = "    -" if blocked and tags[0] == "p17j" else f"{100*(v['prefill_tps']/base['prefill_tps']-1):+5.1f}"
            print(f"{n:7} x {k:<6} {tag:6} {v['first']:8.3f} {v['last_first']:7.3f} {v['wall']:7.3f}"
                  f" {v['prefill_tps']:8.2f} {delta}"
                  f" {v['span']:9.3f} {v['decode_tps']:6.2f} {v['input_wall_tps']:8.2f}"
                  f" {v['output_wall_tps']:8.2f} {v['gap_ms']:10.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--total", type=int, choices=(32768, 65536), default=32768)
    parser.add_argument("tags", nargs="+")
    args = parser.parse_args()
    try:
        report(args.root, args.tags, args.total)
    except (ValueError, KeyError, TypeError, OSError, OverflowError) as e:
        parser.error(str(e))
