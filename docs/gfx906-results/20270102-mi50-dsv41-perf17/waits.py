#!/usr/bin/env python3
"""Check the first complete standalone cold prefill at each selected length.

python -B waits.py p17i p17j
python -B waits.py --detail p17j:196608
python -B waits.py --allow-unmeasured p17f p17g

Keep chronological startup, stage, transfer, eviction and next decode lines.
I reports waitcost17 by GPU. With the optional J waitmore17 + dma17 probe,
--detail includes each of ten layers by thirds of the interior chunk indices.
The first and last chunk are excluded from stage samples. H2D includes both,
plus restores and speculation. No division by a worker wall gives DMA bandwidth.
A wait sample brackets a compute-stream dependency or an empty control pair.
The control has a different work mix. Never sum or extrapolate these intervals
as end-to-end delay. Effective GB/s uses sampled bytes divided by copy-stream
event time for same-layer H2D items only, excluding restores and ring waits.
"""
import argparse
import json
import math
from pathlib import Path
import re

import pipeline
import transfers
import allocation

HERE = Path(__file__).resolve().parent
require = transfers.require
GPUS = transfers.GPUS
TIMES = ("count", "samples", "invalid", "us", "max", "ge10", "ge100", "ge1000", "ge5000")
DMA = ("count", "total", "samples", "invalid", "bytes", "us")
KINDS = ("ds4 waitcost17", "ds4 waitmore17", "ds4 dma17")


def draws(n, dma=False):
    # The generator advances once per eligible item across both dependency types.
    require(0 <= n <= 10_000_000, "implausible event count")
    seed, mul, add, shift = ((0x5ea01b31, 1664525, 1013904223, 26) if dma else
                             (0x9eb01b1d, 1103515245, 12345, 30))
    hits = 0
    for _ in range(n):
        seed = (seed*mul + add) & 0xffffffff
        hits += (seed >> shift) == 1
    return hits


def validate(d, dma):
    fields = DMA if dma else TIMES
    require(all((isinstance(d[k], (float, int)) and math.isfinite(d[k]) and d[k] >= 0)
                if k in ("us", "max") else (type(d[k]) is int and d[k] >= 0) for k in fields),
            "bad event fields")
    n = d["samples"]
    require(not d["invalid"] and n <= d["count"] and (n or d["us"] == 0),
            "invalid or missing event measurement")
    if dma:
        require(d["bytes"] <= d["total"] and bool(d["total"]) == bool(d["count"]) and
                bool(d["bytes"]) == bool(n) == bool(d["us"]), "invalid H2D byte/time sample")
        return
    require(d["max"] <= d["us"] and d["us"] <= (d["max"]+.005)*n+.005,
            "inconsistent wait duration")
    last, floor, prev = n, 0, 0
    for limit in (10, 100, 1000, 5000):
        v = d[f"ge{limit}"]
        require(v <= last and (d["max"] >= limit-.005 if v else d["max"] <= limit),
                "inconsistent threshold")
        floor += (limit-prev)*v
        last, prev = v, limit
    require(d["us"]+.005 >= floor, "impossible bucket total")


def total(items, dma=False):
    return {k: (max if k == "max" else sum)(d[k] for d in items) for k in (DMA if dma else TIMES)}


def stats(d):
    n = d["samples"]
    return dict(**{k: d[k] for k in TIMES}, mean_us=d["us"]/n if n else None,
                fraction=n/d["count"] if d["count"] else None)


def describe(groups, dma=None):
    control, dep = map(stats, groups)
    diff = dep["mean_us"]-control["mean_us"] if dep["samples"] and control["samples"] else None
    out = dict(control=control, dependency=dep, mean_delta_us=diff)
    if dma is not None:
        out["dma"] = dict(**{k: dma[k] for k in DMA},
                          sampled_GB_s=dma["bytes"]/dma["us"]/1000 if dma["us"] else None)
    return out


def events(lines, actual, detail, optional):
    waits, parts, copies, stages, layers = {}, {}, {}, set(), set()
    for line in lines:
        if line.startswith("ds4 stage17 "):
            stages.add(pipeline.fields(line)["gpu"])
        if line.startswith("ds4 layer17 "):
            layers.add(pipeline.fields(line)["gpu"])
        if not line.startswith(KINDS):
            continue
        d = pipeline.fields(line)
        kind, g = line.split()[1], d["gpu"]
        require(kind in ("waitcost17", "waitmore17", "dma17") and g in stages-layers,
                "unexpected event record or order")
        dma = kind == "dma17"
        expected = set(DMA if dma else TIMES) | {"gpu"}
        key = (g,)
        table = waits
        if kind != "waitcost17":
            expected.update(("layer", "third"))
            require(d["layer"] in range(10*g, 10*g+10) and d["third"] in range(3), "wrong layer or third")
            key += (d["layer"], d["third"])
            table = copies if dma else parts
        if not dma:
            expected.add("dep")
            require(d["dep"] in (0, 1), "unexpected dependency")
            key += (d["dep"],)
        require(set(d) == expected and key not in table and all(type(x) is int for x in key), "event schema")
        validate(d, dma)
        table[key] = d
    if optional and not (waits or parts or copies):
        return [None]*4
    require(len(waits) == 8 and ((not parts and not copies) or
            (len(parts) == 240 and len(copies) == 120)), "incomplete event series")
    result = []
    for g in GPUS:
        by_dep = [waits[g, h] for h in range(2)]
        count = sum(x["count"] for x in by_dep)
        require(count and sum(x["samples"] for x in by_dep) == draws(count), f"GPU{g} wait sample count")
        if not parts:
            result.append(describe(by_dep))
            continue
        keys = [k for k in sorted(copies) if k[0] == g]
        def summarize(ks):
            return describe([total([parts[k+(h,)] for k in ks]) for h in range(2)],
                            total([copies[k] for k in ks], True))
        dma = total([copies[k] for k in keys], True)
        require(dma["total"] <= actual[g]["H2D"] and dma["samples"] == draws(dma["count"], True),
                f"GPU{g} DMA coverage")
        for h in range(2):
            sub = total([parts[k+(h,)] for k in keys])
            for name in TIMES:
                tol = .0051*(1+len(keys)) if name == "us" else 0
                require(abs(sub[name]-by_dep[h][name]) <= tol, f"GPU{g} inconsistent {name}")
        row = describe(by_dep, dma)
        row["thirds"] = [summarize([k for k in keys if k[2] == j]) for j in range(3)]
        if detail:
            row["layers"] = {i: [summarize([(g, i, j)]) for j in range(3)] for i in range(10*g, 10*g+10)}
        result.append(row)
    return result


def report(root, selector, detail=False, optional=False, expect_evict=False):
    tag, _, length = selector.partition(":")
    rows = int(length or 131072)
    require(65536 <= rows <= 262144, "expected a long prefill")
    path = root / (tag+"-counters.log")
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    first = start = 0
    for mode, count, actual, evicted, size, capacity, _, boundary in transfers.groups(path):
        while first < len(lines) and not lines[first].startswith(("ds4 batch transfers,", "ds4 prompt transfers,")):
            first += 1
        segment = lines[start:first]
        end, matched = first, 0
        while end < len(lines) and matched < 4:
            matched += lines[end].startswith(("ds4 batch transfers,", "ds4 prompt transfers,"))
            end += 1
        require(matched == 4, "incomplete transfer block")
        start = first = end
        if mode != "batch" or count != 1:
            continue
        spans = [pipeline.fields(line) for line in segment if line.startswith("ds4 waitspan17 ")]
        if spans or any(line.startswith(KINDS[1:]) for line in segment):
            require(len(spans) == 4 and {s["gpu"] for s in spans} == set(GPUS) and
                    len({(s["pos"], s["rows"]) for s in spans}) == 1, "inconsistent J span")
        decode = boundary and f" pos={rows} " in boundary and " T=1 " in boundary
        if rows != 131072 and not decode:
            if spans:
                if spans[0]["pos"] or spans[0]["rows"] != rows:
                    continue
            elif any(line.startswith("ds4 alloc17 ") and f" rows={rows} " in line for line in segment):
                current = allocation.read(root, selector)
                require(all(sum(current["records"][i, 48]["H2D"] for i in range(g*10, g*10+10))
                            == actual[g]["H2D"] for g in GPUS), "allocation run mismatch")
            else:
                continue
        elif not decode:
            continue
        require(not spans or (spans[0]["pos"] == 0 and spans[0]["rows"] == rows), "wrong J window")
        require(size == 3072 and (capacity or optional), "bad cold chunk size")
        require(not (expect_evict or isinstance(capacity, tuple) or tag.split("-")[0] in ("p17i", "p17j", "p17k"))
                or len(evicted) == 4, "missing evictions")
        chunks = (rows+size-1)//size
        stages, layers = {}, {}
        for line in segment:
            if not line.startswith(("ds4 stage17 ", "ds4 layer17 ")):
                continue
            d = pipeline.fields(line)
            g = d["gpu"]
            if line.startswith("ds4 stage17 "):
                require(g in GPUS and g not in stages and d["chunks"] == chunks and d["invalid"] == 0 and
                        0 <= d["handoff_ms"] <= d["middle_ms"] and d["middle_ms"] > 0, "bad stage")
                stages[g] = d
            else:
                i = d["layer"]
                require(g in stages and i in range(10*g, 10*g+10) and i not in layers and d["n"] == chunks-2 and
                        all(d[k] >= 0 for k in pipeline.STAGES), "bad layer")
                layers[i] = d
        require(len(layers) == 40, "incomplete stages")
        if rows == 131072:
            pipeline.analyze(lines, tag)
            transfers.series(path, expect_evict)
        costs = events(segment, actual, detail, optional)
        cards = []
        for g in GPUS:
            stage = stages[g]
            # A layered shadow reports ten live counts in layer order.
            card = dict(gpu=g, slots=capacity[g] if isinstance(capacity, tuple) else capacity,
                        middle_ms=stage["middle_ms"], handoff_ms=stage["handoff_ms"],
                        moe_ms=sum(layers[i]["moe"] for i in range(10*g, 10*g+10)),
                        transfer=dict(**actual[g], evictions=evicted.get(g)), wait=costs[g])
            cards.append(card)
        return dict(tag=tag, rows=rows, interior=chunks-2, cards=cards,
                    warning=pipeline.WARNING+" Sample means are conditional. DMA GB/s covers sampled items only.")
    raise ValueError(f"{selector}: no standalone prefill with verified length")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE)
    p.add_argument("--detail", action="store_true")
    p.add_argument("--allow-unmeasured", action="store_true", help="accept older logs with no wait instrumentation")
    p.add_argument("--expect-evict", action="store_true")
    p.add_argument("selectors", nargs="+", metavar="TAG[:ROWS]")
    a = p.parse_args()
    for name in a.selectors:
        try:
            print(json.dumps(report(a.root, name, a.detail, a.allow_unmeasured, a.expect_evict), allow_nan=False))
        except (ValueError, KeyError, TypeError, OSError) as exc:
            p.error(f"{name}: {exc}")
