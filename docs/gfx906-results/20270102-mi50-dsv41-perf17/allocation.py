#!/usr/bin/env python3
"""Check live idle1 counters and optimize one static shadow layout on training runs.

python -B allocation.py p17i:131072 --test p17i:196608 p17i:262040
python -B allocation.py p17i-cold --narrow --middle-weight 2 --protect-edges --layers
python -B allocation.py p17i --groups --mem-gib 25 --test p17i:196608
Select the first matching standalone prefill in TAG-counters.log (default 131072).
Keep the startup headers, alloc17, batch/prompt transfers and evict17 in order.
Only training H2D enters the objective. Each training run contributes its bytes
once. --middle-weight weights GPU1/2 and --gpu1-weight overrides GPU1 alone.
Both are sensitivity parameters independent of timings. --protect-edges caps aggregate
training H2D separately on GPU0 and GPU3 at live uniform-48 traffic.
By default both slots and pinned bytes must fit each uniform budget.
--count-budget uses the mean count with a separate --mem-gib ceiling for
groups, capped at the engine limit of uniform 64 bytes. Example for J
python -B allocation.py p17i --groups --count-budget --mem-gib 24 --protect-edges --middle-weight 2 --gpu1-weight 3
Minimize weighted bytes, then pinned RAM, then slots. Wire bytes include restores
and speculation. A lower wire count does not establish a wall-time improvement.
--groups uses deployable counts repeated over each contiguous ten-layer group.
--mem-gib caps the complete pinned shadow payload, excluding the allocator's
64-byte pad. It is not free host RAM. For example, with 23 GiB free under
uniform 48, a 12 GiB floor and 5 GiB other growth, allow at most another
6 GiB above the measured uniform-48 allocation. Recheck cgroup limits.
"""
import argparse
from decimal import Decimal
from itertools import product
import json
from pathlib import Path
import re

import transfers

HERE = Path(__file__).resolve().parent
SIZES = tuple(range(24, 81, 8))
LAYERS = range(40)
BUDGETS = (48, 56, 60, 64)
UNIFORM = (40, 48, 56, 64)
FIELDS = ("gpu", "layer", "slots", "rows", "chunks", "ok", "valid", "bytes", "H2D", "copies",
          "hits", "hitB", "fills", "evictions", "restores", "restB", "specB", "plan_ns")
COUNTS = transfers.ACTUAL + ("evictions",)
require = transfers.require


def row(line, where):
    data = {}
    for item in line.split()[2:]:
        key, sep, value = item.partition("=")
        require(sep and key not in data and re.fullmatch("[0-9]+", value), f"{where}: bad field")
        data[key] = int(value)
    require(set(data) == set(FIELDS) and data["layer"] in LAYERS and data["slots"] in SIZES and
            data["gpu"] == data["layer"] // 10, f"{where}: bad alloc17 schema or layer")
    require(data["ok"] == 1 and data["valid"] in (0, 1), f"{where}: ok=0 or invalid status")
    return data


def read(root, selector):
    tag, _, length = selector.partition(":")
    rows = int(length or 131072)
    path = root / (tag + "-counters.log")
    batches = transfers.groups(path)
    records, pinned, left = {}, None, 0
    with path.open(encoding="utf-8") as source:
        for i, line in enumerate(source, 1):
            line = line.strip()
            where = f"{path.name}:{i}"
            if line.startswith((transfers.REUSE, transfers.HEADER)):
                require(not left and not records, f"{where}: interrupted group")
                if line.startswith(transfers.REUSE):
                    m = re.match(r"ds4: prompt reuse 48 slots per layer, (\d+) bytes pinned\b", line)
                    require(m, f"{where}: expected live 48-slot pool")
                    pinned = int(m[1])
            elif line.startswith("ds4 alloc17"):
                require(not left and line.startswith("ds4 alloc17 "), f"{where}: interleaved alloc17")
                d = row(line, where)
                key = d["layer"], d["slots"]
                require(key not in records, f"{where}: repeated layer/size")
                records[key] = d
            elif line.startswith(("ds4 batch transfers,", "ds4 prompt transfers,")):
                if left:
                    left -= 1
                    continue
                left = 3
                mode, count, actual, evicted, size, capacity, _, _ = next(batches)
                if not records:
                    continue
                require(len(records) == 40 * len(SIZES) and len({d["rows"] for d in records.values()}) == 1,
                        f"{where}: incomplete or mixed replay")
                if records[0, 48]["rows"] == rows and (count == 1 if mode == "batch" else count == rows):
                    require(size and capacity == 48 and len(evicted) == 4, f"{where}: no live 48 verification")
                    return validate(f"{tag}:{rows}", records, actual, evicted, rows, size, pinned)
                records = {}
    raise ValueError(f"{path.name}: no complete standalone {rows}-row series")


def validate(name, records, actual, evicted, rows, size, pinned):
    chunks = (rows + size - 1) // size
    require(rows >= 65536, f"{name}: not a long cold request")
    widths, invalid = [], []
    for layer in LAYERS:
        live = records[layer, 48]
        width = live["bytes"] // 48
        require(width and live["valid"], f"{name}: invalid baseline layer {layer}")
        widths.append(width)
        for slots in SIZES:
            d = records[layer, slots]
            where = f"{name} layer {layer} slots {slots}"
            require(d["chunks"] == chunks and d["bytes"] == slots * width and
                    d["specB"] == live["specB"] and d["plan_ns"] == live["plan_ns"],
                    f"{where}: inconsistent coverage, RAM or speculation")
            if not d["valid"]:
                invalid.append((layer, slots))
                continue
            require(d["fills"] == d["restores"] + d["evictions"] and
                    d["copies"] >= d["fills"] + d["restores"] and d["restB"] == width * d["restores"] and
                    d["H2D"] >= d["specB"] + d["restB"] and bool(d["hits"]) == bool(d["hitB"]) and
                    d["H2D"] + d["hitB"] - d["restB"] == live["H2D"] + live["hitB"] - live["restB"],
                    f"{where}: unbalanced transfers")
    require(sum(widths) * 48 == pinned, f"{name}: pinned bytes differ")
    for g in transfers.GPUS:
        for key in COUNTS:
            target = evicted[g] if key == "evictions" else actual[g][key]
            require(sum(records[l, 48][key] for l in LAYERS if l // 10 == g) == target,
                    f"{name}: GPU{g} live {key} mismatch")
    return dict(name=name, rows=rows, chunks=chunks, ok=True, invalid=invalid,
                records=records, widths=widths)


def prune(states):
    # At equal slot count a cheaper state using no more RAM dominates
    # every suffix of the more expensive one. No RAM quantization.
    best = {}
    kept = {}
    for key in sorted(states):
        cost = states[key][0]
        if key[0] not in best or cost < best[key[0]]:
            best[key[0]] = cost
            kept[key] = states[key]
    return kept


def extend(states, options, max_slots, max_bytes):
    result = {}
    for (used, ram), (value, path) in states.items():
        for n, b, cost, suffix in options:
            if used+n > max_slots or ram+b > max_bytes:
                continue
            key = used+n, ram+b
            if key not in result or value+cost < result[key][0]:
                result[key] = value+cost, path+suffix
    return prune(result)


def multiplier(g, weight, gpu1):
    if g == 1 and gpu1 is not None:
        return gpu1
    return weight if g in (1, 2) else 1


def solve(train, sizes, weight, protect, cap=None, gpu1=None):
    widths = train[0]["widths"]
    max_slots, max_bytes = max(BUDGETS)*40, max(BUDGETS)*sum(widths)
    if cap is not None:
        max_bytes = min(max_bytes, cap)
    empty = {(0, 0): (0, ())}
    states = empty
    # Combine the two constrained cards before the frontier grows to 30 layers.
    order = (0, 3, 1, 2) if protect else transfers.GPUS
    for g in order:
        edge = protect and g in (0, 3)
        table = empty if edge else states
        bound = 0
        for layer in range(10*g, 10*g+10):
            choices = []
            for n in sizes:
                samples = [run["records"][layer, n] for run in train]
                if not all(d["valid"] for d in samples):
                    continue
                cost = sum(d["H2D"] for d in samples)
                if n == 48:
                    bound += cost
                choices.append((n, widths[layer]*n, cost*multiplier(g, weight, gpu1), (n,)))
            table = extend(table, choices, max_slots, max_bytes)
        if edge:
            options = [(n, ram, cost, path) for (n, ram), (cost, path) in table.items() if cost <= bound]
            states = extend(states, options, max_slots, max_bytes)
        else:
            states = table
    for b in BUDGETS:
        cost, ram, slots, layout = min((v, ram, n, p) for (n, ram), (v, p) in states.items()
                                        if n <= 40*b and ram <= sum(widths)*b)
        if protect:
            layout = layout[:10] + layout[20:] + layout[10:20]
        yield dict(budget=b, limit_bytes=min(max_bytes, sum(widths)*b), bytes=ram, slots=slots,
                   train_weighted_H2D=cost, layout=layout)


def grouped(train, sizes, weight, protect, cap, gpu1=None, count_budget=False):
    widths = train[0]["widths"]
    choices = []
    for g in transfers.GPUS:
        indices = range(10*g, 10*g+10)
        costs = {}
        for n in sizes:
            data = [run["records"][i, n] for run in train for i in indices]
            if all(d["valid"] for d in data):
                costs[n] = sum(d["H2D"] for d in data)
        choices.append([(n, n*sum(widths[i] for i in indices), c*multiplier(g, weight, gpu1))
                        for n, c in costs.items() if not protect or g in (1, 2) or c <= costs[48]])
    candidates = []
    for group in product(*choices):
        counts, ram, costs = zip(*group)
        candidates.append((sum(costs), sum(ram), 10*sum(counts), counts))
    for b in BUDGETS:
        limit = sum(widths)*(64 if count_budget else b)
        if cap is not None:
            limit = min(limit, cap)
        cost, ram, slots, counts = min(c for c in candidates if c[1] <= limit and c[2] <= 40*b)
        yield dict(budget=b, limit_bytes=limit, bytes=ram, slots=slots, groups=counts,
                   train_weighted_H2D=cost, layout=tuple(n for n in counts for _ in range(10)))


def evaluate(run, layout):
    data = [run["records"][i, n] for i, n in enumerate(layout)]
    out = dict(valid=all(d["valid"] for d in data), bytes=sum(d["bytes"] for d in data))
    if not out["valid"]:
        return out
    out.update({k: sum(d[k] for d in data) for k in ("restB", "specB", "hitB")})
    by_gpu = [sum(d["H2D"] for d in data if d["gpu"] == g) for g in transfers.GPUS]
    live = [sum(run["records"][i, 48]["H2D"] for i in LAYERS if i//10 == g) for g in transfers.GPUS]
    out.update({k: sum(d[k] for d in data) for k in COUNTS})
    out.update(gpu_H2D=by_gpu, gpu_delta48=[a-b for a, b in zip(by_gpu, live)],
               delta48=sum(by_gpu)-sum(live), peak_gpu_H2D=max(by_gpu))
    return out


def report(train, test, narrow=False, weight=1, protect=False, layers=False, groups=False, cap=None, gpu1=None, count_budget=False):
    runs = train + test
    require(train and weight > 0 and (gpu1 is None or gpu1 > 0) and
            len({r["name"] for r in runs}) == len(runs),
            "expected unique training and test samples and a positive weight")
    require(all(r["widths"] == train[0]["widths"] for r in runs), "incompatible expert layouts")
    sizes = UNIFORM if narrow else SIZES
    require(cap is None or cap >= 48*sum(train[0]["widths"]), "RAM cap below live uniform 48")
    require(not count_budget or (groups and cap is not None), "--count-budget requires --groups and --mem-gib")
    plans = list(grouped(train, sizes, weight, protect, cap, gpu1, count_budget) if groups
                 else solve(train, sizes, weight, protect, cap, gpu1))
    results = []
    for i, r in enumerate(runs):
        summary = {k: r[k] for k in ("name", "rows", "chunks", "ok", "invalid")}
        summary["split"] = "train" if i < len(train) else "test"
        summary["uniform"] = {n: evaluate(r, (n,)*40) for n in UNIFORM}
        summary["allocated"] = {p["budget"]: evaluate(r, p["layout"]) for p in plans}
        if layers:
            summary["layers"] = [r["records"][layer, n] for layer in LAYERS for n in SIZES]
        results.append(summary)
    return dict(sizes=sizes, middle_weight=weight, gpu1_weight=gpu1 or weight, protect_edges=protect, groups=groups,
                shadow_limit_bytes=cap, count_budget=count_budget, plans=plans, runs=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("train", nargs="+", metavar="TAG[:ROWS]")
    parser.add_argument("--test", nargs="+", default=[], metavar="TAG[:ROWS]")
    parser.add_argument("--middle-weight", type=int, default=1)
    parser.add_argument("--gpu1-weight", type=int, help="override middle weight on GPU1")
    parser.add_argument("--protect-edges", action="store_true")
    parser.add_argument("--narrow", action="store_true", help="limit optimization to 40/48/56/64")
    parser.add_argument("--layers", action="store_true", help="include validated layer counters")
    parser.add_argument("--groups", action="store_true", help="repeat one measured capacity per GPU")
    parser.add_argument("--mem-gib", help="absolute pinned shadow budget in GiB, including the live pool")
    parser.add_argument("--count-budget", action="store_true", help="use a separate byte limit for group plans")
    args = parser.parse_args()
    try:
        cap = None
        if args.mem_gib is not None:
            require(re.fullmatch(r"\d{1,4}(?:\.\d{1,9})?", args.mem_gib), "invalid --mem-gib")
            cap = int(Decimal(args.mem_gib)*(1 << 30))
        data = report([read(args.root, t) for t in args.train], [read(args.root, t) for t in args.test],
                      args.narrow, args.middle_weight, args.protect_edges, args.layers, args.groups, cap, args.gpu1_weight, args.count_budget)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(data, allow_nan=False))
