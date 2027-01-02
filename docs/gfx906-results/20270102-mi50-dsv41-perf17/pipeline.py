#!/usr/bin/env python3
"""Check the first standalone 131072-row prefill in chronological counter logs.

python -B pipeline.py p17d p17e p17f
python -B pipeline.py --contexts p17h
The latter checks 131072, 196608 and 262040 cold clients against transfers.
Bounds are omitted after the first group because they span multiple requests.
python -B pipeline.py --root /path/to/res17 p17f-cold
Use a complete prefix starting before sample 1. Later mixed runs can also
have 43 chunks and one request. Never select by chunk count alone. GPU events
cover 41 interior chunks per layer. wall_gpu_ms is the host middle interval of
that GPU worker. event_sum_ms adds the five layer phases on one GPU only.
Bounds readings are cumulative per worker. Missing optional metrics are null.
"""
import argparse
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
GPUS = range(4)
STAGES = "prep index output shared moe".split()
SLAB = "q qrope attn finish woa wob".split()
WARNING = ("GPU workers overlap. Handoff is inside each worker's wall interval. "
           "Never add worker times, handoff, GPU events or bounds waits to infer savings. "
           "First-slab events are part of output.")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def fields(line):
    row = {}
    for item in line.split()[2:]:
        key, sep, value = item.partition("=")
        require(sep and key not in row and value, "bad or repeated field")
        if re.fullmatch(r"\d+", value):
            value = int(value)
        elif re.fullmatch(r"\d+\.\d+", value):
            value = float(value)
        row[key] = value
    return row


def bounds(samples):
    require([r["calls"] for r in samples] == [1, 128, 256, 384], "bounds series must start at call 1")
    names = ["cpu_ms", "wall_ms", "polls", "drained"]
    if "sleeps" in samples[0]:
        names.append("sleeps")
    for i, d in enumerate(samples):
        require(d["rows"] == d["calls"] * 3049 and d["drained"] <= min(d["polls"], d["calls"]),
                "bad bounds coverage")
        require(("sleeps" in d) == ("sleeps" in names) and d.get("sleeps", 0) <= d["polls"], "bad sleep count")
        for k in names:
            require(d[k] >= (samples[i-1][k] if i else 0), "reset bounds counter")
    last = samples[-1]
    return {k: last.get(k) for k in ("mode", "calls", "rows", "cpu_ms", "wall_ms", "polls", "drained", "sleeps")}


def analyze(lines, tag, rows=131072):
    # Later groups arrive preselected by transfers.contexts with exact
    # coverage, cumulative prompt deltas and limited meta16 samples checked.
    later = rows != 131072
    chunks = (rows + 3071) // 3072
    meta, stages, prompts, layers, slabs = {}, {}, {}, {}, {}
    samples = [[] for _ in GPUS]
    batches, modes = [], set()
    header = decoded = later
    for line in lines:
        if line.startswith("ds4: MI50 cold prompts "):
            require(not header and "use chunks up to 3072 " in line, "missing or repeated 3072 header")
            header = True
        if line.startswith("ds4 batch transfers,"):
            m = re.match(r"ds4 batch transfers, CUDA(\d+): requests 1, ", line)
            require(m and int(m[1]) == len(batches) and len(layers) == 40, "not the first standalone batch")
            batches.append(int(m[1]))
        if batches and line.startswith("ds4 index15 check phase=decode "):
            require(batches == list(GPUS) and " pos=131072 " in line and " T=1 " in line, "wrong decode boundary")
            decoded = True
            break
        if not line.startswith(("ds4 meta16 ", "ds4 stage17 ", "ds4 layer17 ", "ds4 slab17 ",
                                "ds4 submit17 ", "ds4 simslots17 ", "ds4 simheat17 ")):
            continue
        kind = line.split()[1]
        if kind == "submit17" and (later or re.search(r" scope=win[12] ", line)):
            continue
        require(header and not batches, "out-of-order sample or missing decode boundary")
        d = fields(line)
        g = d["device"] if kind == "meta16" else d["gpu"]
        require(g in GPUS, "bad GPU")
        if kind == "meta16":
            require(g not in meta and (later or d["sample"] == 1) and d["chunks"] == chunks, "bad meta16")
            meta[g] = d
        elif kind == "stage17":
            require((later or g in meta) and g not in stages and d["chunks"] == chunks and d["invalid"] == 0, "bad stage")
            require(0 <= d["handoff_ms"] <= d["middle_ms"] and d["middle_ms"] > 0, "bad stage times")
            stages[g] = d
        elif kind in ("layer17", "slab17"):
            j = d["layer"]
            table, keys = (layers, STAGES) if kind == "layer17" else (slabs, SLAB)
            require(g in stages and g not in prompts and j in range(10*g, 10*g+10) and j not in table
                    and (j == 10*g or j-1 in table) and d["n"] == chunks - 2,
                    "bad layer ownership, repetition or count")
            require(all(d[k] >= 0 for k in keys), "negative GPU time")
            if table is slabs:
                require(j in layers and sum(d[k] for k in keys) <= layers[j]["output"] + .04, "bad first slab")
            table[j] = d
        elif kind == "submit17":
            require(d["scope"] in ("prompt", "bounds"), "unexpected submit scope")
            modes.add(d["mode"])
            if d["scope"] == "bounds":
                require(g not in stages, "bounds after worker exit")
                samples[g].append(d)
            else:
                require(g in stages and g not in prompts and d["calls"] == 1 and d["rows"] == 131072
                        and 10*g+9 in layers, "not the first prompt")
                prompts[g] = d
        else:
            require(d["rows"] == 131072 and d["chunks"] == 43 and len(layers) == 40, "wrong replay size")
    require(decoded and len(stages) == 4 and len(slabs) in (0, 40), "incomplete first cold series")
    if modes:
        require(len(modes) == 1 and modes <= {1, 2, 3, 4} and len(prompts) == 4, "inconsistent submit modes")
        require(len({"sleeps" in r for group in samples for r in group}) == 1, "mixed submit versions")
    cards = []
    for g in GPUS:
        ids = range(10*g, 10*g+10)

        def totals(data, keys):
            return {k: round(sum(data[j][k] for j in ids), 2) for k in keys}

        costs = {j: round(sum(layers[j][k] for k in STAGES), 2) for j in ids}
        peak = max(costs, key=costs.get)
        cards.append({"gpu": g, "wall_gpu_ms": stages[g]["middle_ms"], "handoff_ms": stages[g]["handoff_ms"],
                      "gpu_ms": totals(layers, STAGES), "event_sum_ms": round(sum(costs.values()), 2),
                      "heaviest_layer": peak, "heaviest_gpu_ms": costs[peak],
                      "first_slab_ms": totals(slabs, SLAB) if slabs else None,
                      "bounds": bounds(samples[g]) if modes else None})
    hottest = max(cards, key=lambda card: card["heaviest_gpu_ms"])
    return {"tag": tag, "rows": rows, "chunks": chunks, "interior": chunks - 2, "warning": WARNING,
            "heaviest_layer": hottest["heaviest_layer"], "cards": cards}


def contexts(root, tag, expect_evict):
    import transfers

    results = []
    for group, samples in transfers.contexts(root, tag, expect_evict):
        rows = group["rows"]
        if rows == 131072:
            with (root / (tag+"-counters.log")).open(encoding="utf-8") as source:
                out = analyze(source, tag)
        else:
            out = analyze((line for _, line in samples), tag, rows)
        out.update(group=group["group"], ttft_s=group["ttft_s"],
                   eviction_enabled=group["eviction_enabled"])
        for card, payload in zip(out["cards"], group["H2D_by_gpu"]):
            card["H2D_full_bytes"] = payload
            card["handoff_pct"] = round(100 * card["handoff_ms"] / card["wall_gpu_ms"], 2)
        results.append(out)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE)
    p.add_argument("--contexts", action="store_true")
    p.add_argument("--expect-evict", action="store_true", help="require evict17 in --contexts mode")
    p.add_argument("tags", nargs="+")
    args = p.parse_args()
    if args.expect_evict and not args.contexts:
        p.error("--expect-evict requires --contexts")
    for tag in args.tags:
        try:
            if args.contexts:
                for result in contexts(args.root, tag, args.expect_evict):
                    print(json.dumps(result, allow_nan=False))
                continue
            with (args.root / (tag+"-counters.log")).open(encoding="utf-8") as source:
                print(json.dumps(analyze(source, tag), allow_nan=False))
        except (ValueError, KeyError, TypeError, OSError) as exc:
            p.error(f"{tag}: {exc}")
