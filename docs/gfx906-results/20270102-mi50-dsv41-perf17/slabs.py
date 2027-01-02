#!/usr/bin/env python3
"""Read chronological perf17 logs, one process per file. Python 3.9+, no packages.

python -B slabs.py p17f p17g-cold
python -B slabs.py --root /path/to/res17 p17f-cold p17g-cold
python -B slabs.py --require egcost17 eghead17 fcost17 -- p17h-cold
python -B slabs.py --json p17g-cold

Each CUDA0..3 transfer report closes a batch or prompt. Only single long requests with
complete Stage17 data are reported. Do not equate equal lengths with equal
inputs. Use the input hashes to pair workloads. Assumes the 4 x 10-layer
profile, balanced chunks up to 3072 and 1024-row expert pieces. The log does
not give the attention slab width. See mi50_stage17_probe.py and fatcost17.py.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
GPUS = range(4)
EG = {0: 1, 1: 14}
SLAB = "q qrope attn finish woa wob".split()
EGTIME = "arrange copy input gemm gate more".split()
FAT = "expand gather gateup act unpack down".split()
BOUNDS = (0, 64, 95, 128, 192, 256, 512, 1024, 8192)
OPTIONAL = ("egcost17", "eghead17", "fcost17")
NOTES = (
    "GPU event means exclude first/last chunks. Do not sum GPUs or infer wall time.",
    "First attention slab only. finish and woa include casts. remainder = output minus first slab, including other work.",
    "Engram copy covers the chunk. input/gemm/gate cover the first projection slab, more covers all later work.",
    "eghead17 includes edges. Saved slabs are projected rows avoided, not measured time or a count of coalesced calls.",
    "fcost17 samples at most one expert per interior layer call, skipping 0..87 candidates. No population extrapolation.",
    "gather/gateup cover the first GU piece. act+ includes later GU pieces for >1024 rows. down covers all rows.",
    "The interval from GU completion to down unpack is excluded. Type counts cannot separate timings by format.",
)


def check(test, why):
    if not test:
        raise ValueError(why)


def parse(parts):
    row = {}
    for token in parts:
        key, sep, val = token.partition("=")
        check(sep and key and val and key not in row, f"invalid field {token}")
        if re.fullmatch(r"-?\d+", val):
            val = int(val)
        elif re.fullmatch(r"\d+\.\d+", val):
            val = float(val)
        row[key] = val
    return row


def counts(r, *keys):
    for k in keys:
        check(type(r[k]) is int and r[k] >= 0, f"bad count {k}")


def times(r, keys):
    for k in keys:
        check(isinstance(r[k], (int, float)) and math.isfinite(r[k]) and r[k] >= 0, f"bad time {k}")


def means(records, keys):
    n = sum(r["n"] for r in records)
    return {k: round(sum(r[k] for r in records)/n, 6) for k in keys} if n else None


def new_card():
    return dict(layer17={}, slab17={}, eghead17=[], egunique17=[], fcost17={}, whole17={}, fat17={},
                lengths=set(), prompts=[])


def fat_report(c, interior, step):
    # The overlay buckets by whole expert n, never by GU piece size.
    whole, pieces = c["whole17"], c["fat17"]
    split = Counter()
    for size, freq in whole.items():
        check(1 <= size <= step, "whole expert outside chunk")
        q, r = divmod(size, 1024)
        if q:
            split[1024] += freq*q
        if r:
            split[r] += freq
    check(whole and split == pieces, "expected 1024-row pieces from whole17")
    rows = c["fcost17"]
    check(0 in rows and set(rows) <= set(range(8)), "missing bucket 0 or unknown fcost bucket")
    samples = sum(r["n"] for r in rows.values())
    check(samples <= 10*interior, "too many sampled experts")
    result = []
    for h in range(8):
        lo, hi = BOUNDS[h]+1, BOUNDS[h+1]
        pop = Counter({k: v for k, v in whole.items() if lo <= k <= hi})
        total = sum(pop.values())
        r = rows.get(h)
        if r is None and not total:
            continue
        d = dict(bucket=h, band=f"{lo}-{hi}" if h != 7 else ">1024", population=total, n=0)
        result.append(d)
        if not r:
            continue
        counts(r, "n", "rows", "invalid", "xxs", "xs", "iq2s")
        times(r, FAT)
        n = r["n"]
        # invalid is repeated per device. It is not a bucket count.
        check(not r["invalid"] and (n or h == 0) and n <= total, "invalid fcost samples")
        other = n-r["xxs"]-r["xs"]-r["iq2s"]
        check(other >= 0, "fcost type counts exceed samples")
        # Bounds from the observed histogram, not a reconstruction of selected identities.
        def bound(desc):
            left, value = n, 0
            for k in sorted(pop, reverse=desc):
                take = min(left, pop[k])
                value += take*k
                left -= take
            return value
        check(bound(False) <= r["rows"] <= bound(True), "fcost sampled rows outside histogram")
        check(n or not any(r[k] for k in FAT), "time in empty bucket")
        d.update(n=n, rows=r["rows"], xxs=r["xxs"], xs=r["xs"], iq2s=r["iq2s"], other=other,
                 mean_us=means([r], FAT), act_includes_later_pieces=h == 7)
    return result


def engram(c, g, lengths):
    layer = EG.get(g)
    head, unique, cost = c["eghead17"], c["egunique17"], c.get("egcost17")
    for r in head + unique + ([cost] if cost else []):
        counts(r, "rows", "layer")
        check(r["layer"] == layer, "wrong Engram layer")
    report = {}
    if head:
        check([r["rows"] for r in head] == lengths, "eghead chunk order or coverage")
        projections = []
        eligible = 0
        skipped = Counter()
        for r in head:
            counts(r, "head", "projected", "fmt", "slab", "compact", "candidate")
            t, p = r["head"], r["projected"]
            check(t == r["rows"]//768*768 and p % 768 == 0, "bad prefix or projection")
            check(max(r[k] for k in ("slab", "compact", "candidate")) <= 1 and
                  type(r["yoco"]) is int and r["yoco"] >= -1 and r["fmt"] <= 3, "bad eghead flags")
            ok = r["slab"] and r["compact"] and r["fmt"] == 2 and r["candidate"] and r["yoco"] < 0
            check(not r["candidate"] or 2304 <= t and r["rows"] <= 4096, "short prefix")
            eligible += int(ok)
            if not p:
                reason = next(key for key, reject in (
                    ("candidate", not r["candidate"]), ("slab", not r["slab"]), ("format", r["fmt"] != 2),
                    ("compact", not r["compact"]), ("yoco", r["yoco"] >= 0), ("planner", True)) if reject)
                skipped[reason] += 1
            if p:
                check(ok and p <= t-768, "ineligible or unprofitable projection")
                projections.append((r["rows"], p))
        if unique:
            check(projections == [(r["rows"], r["projected"]) for r in unique], "egunique and eghead disagree")
        def saved(rows):
            return sum((r["head"]-r["projected"])//768 for r in rows if r["projected"])
        report["prefix"] = dict(eligible=eligible, used=len(projections), saved_all=saved(head),
                                saved_interior=saved(head[1:-1]), tail_rows=sum(r["rows"]-r["head"] for r in head),
                                projected_counts=dict(Counter(r["projected"] for r in head)), skipped=dict(skipped))
    elif unique:
        check(not Counter(r["rows"] for r in unique)-Counter(lengths), "excess legacy projections")
        for r in unique:
            counts(r, "projected")
            check(r["rows"] % 256 == r["projected"] % 256 == 0 and 0 < r["projected"] < r["rows"],
                  "legacy projection mismatch or missing eghead17")
        report["legacy_successes"] = len(unique)
    if cost:
        counts(cost, "n")
        times(cost, EGTIME)
        n = cost["n"]
        check(n == len(lengths)-2 and 0 < cost["rows"] <= n*768 and
              sum(cost[k] for k in EGTIME) <= c["layer17"][layer]["prep"]+.04, "bad egcost coverage or timing")
        if head:
            check(all(r["slab"] for r in head[1:-1]) and cost["rows"] == n*768, "first Engram slab mismatch")
        elif unique:
            # Successful legacy projections lack indices. Drop the first and last
            # chunk only if their first-slab reductions permit the recorded row sum.
            step = lengths[0]
            losses = Counter(768-min(768, r["projected"]) for r in unique if r["rows"] == step)
            losses[0] += lengths.count(step)-sum(losses.values())
            edges = sum(k*v for k,v in losses.items())-(768*n-cost["rows"])
            if lengths[-1] != step:
                check(losses[edges] > 0, "impossible first Engram slab")
            else:
                check(any(v and losses[edges-k] > int(2*k == edges) for k,v in losses.items()),
                      "impossible first Engram slabs")
        report.update(n=n, first_rows=cost["rows"], mean_ms=means([cost], EGTIME))
    return report or None


def report(cards, batch, required, mode, count):
    nc = cards[0]["stage17"]["chunks"]
    check(nc >= 4, "short window")
    sizes = {(count, nc)} if mode == "prompt" else set()
    for c in cards:
        st = c["stage17"]
        counts(st, "chunks", "invalid")
        times(st, ("middle_ms", "handoff_ms"))
        check(st["chunks"] == nc and not st["invalid"] and st["middle_ms"] > 0 and
              st["handoff_ms"] <= st["middle_ms"], "invalid or interrupted stage")
        sizes.update(c["lengths"])
        check(c["prompts"] == cards[0]["prompts"] and len(c["prompts"]) <= 1, "ambiguous submit history")
        sizes.update((n, nc) for n in c["prompts"])
    check(len(sizes) == 1, "missing or conflicting prompt sizes")
    total, chunks = sizes.pop()
    check(nc == chunks == (total+3071)//3072, "unexpected chunk policy")
    step = (total+nc-1)//nc
    last = total-(nc-1)*step
    check(0 < last <= step, "invalid last chunk")
    lengths = [step]*(nc-1)+[last]
    present = []
    for key in OPTIONAL:
        found = {g for g in GPUS if cards[g].get(key)}
        check(not found or found == (set(GPUS) if key == "fcost17" else set(EG)), f"partial {key}")
        check(found or key not in required, f"missing {key}")
        if found:
            present.append(key)
    out = []
    for g, c in enumerate(cards):
        ids = range(g*10, g*10+10)
        check(set(c["layer17"]) == set(c["slab17"]) == set(ids), "wrong layers or missing slab")
        slabs = []
        for j in ids:
            layer, slab = c["layer17"][j], c["slab17"][j]
            counts(layer, "n")
            counts(slab, "n")
            times(layer, ("prep", "output"))
            times(slab, SLAB)
            check(slab["n"] == layer["n"] == nc-2, "wrong middle window coverage")
            rem = layer["output"]-sum(slab[k] for k in SLAB)
            check(rem >= -.04, "first slab exceeds all output work")
            slabs.append(dict(slab, remainder=rem, output=layer["output"]))
        keys = SLAB+["remainder", "output"]
        out.append(dict(gpu=g, n=10*(nc-2), mean_ms=means(slabs, keys),
                        layers={r["layer"]: means([r], keys) for r in slabs},
                        engram=engram(c, g, lengths),
                        experts=fat_report(c, nc-2, step) if "fcost17" in present else None))
    return dict(batch=batch, mode=mode, rows=total, chunks=nc, interior=nc-2, step=step, last=last, optional=present, cards=out)


def analyze(lines, required=()):
    cards = [new_card() for _ in GPUS]
    history = [(0, 0)]*4
    batches, runs = [], []
    sequence = 0
    for i, line in enumerate(lines, 1):
        if line.startswith(("ds4 batch transfers,", "ds4 prompt transfers,")):
            match = re.match(r"ds4 (batch|prompt) transfers, CUDA(\d+): (requests|tokens) (\d+),", line)
            check(match and int(match[2]) == len(batches), f"transfer order at {i}")
            mode, count = match[1], int(match[4])
            check(match[3] == ("tokens" if mode == "prompt" else "requests") and count > 0, "bad transfer")
            batches.append((mode, count))
            if len(batches) < 4:
                continue
            sequence += 1
            check(len(set(batches)) == 1, "inconsistent transfer reports")
            if any("stage17" in c or c["layer17"] or c["slab17"] or c["fcost17"] or c.get("egcost17")
                   for c in cards):
                check((mode == "prompt" or count == 1) and all("stage17" in c for c in cards), "mixed requests or missing stage")
                runs.append(report(cards, sequence, required, mode, count))
            # Edge-only or short batches cannot be paired with interior timings.
            batches, cards = [], [new_card() for _ in GPUS]
            continue
        if not line.startswith("ds4 "):
            continue
        fields = line.split()
        kind = fields[1]
        if kind not in ("stage17", "slab17", "layer17", "submit17", "simslots17", "simheat17", "simcap17",
                        "egunique17", "fat17", "whole17", *OPTIONAL):
            continue
        if kind == "submit17" and "scope=prompt" not in fields:
            continue
        if kind == "simheat17" and "tag=base" not in fields:
            continue
        hist = kind in ("whole17", "fat17")
        r = parse(fields[2:3] if hist else fields[2:])
        counts(r, "gpu")
        g = r["gpu"]
        check(g in GPUS, f"invalid gpu at {i}")
        c = cards[g]
        if hist:
            for field in fields[3:]:
                size, freq = map(int, field.split(":"))
                check(size not in c[kind] and size > 0 and freq > 0, "bad histogram")
                c[kind][size] = freq
        elif kind == "submit17":
            counts(r, "rows", "calls")
            calls, rows = history[g]
            check(r["calls"] == calls+1 and r["rows"] > rows, "broken cumulative submit counters")
            c["prompts"].append(r["rows"]-rows)
            history[g] = (r["calls"], r["rows"])
        elif kind in ("simslots17", "simheat17", "simcap17"):
            counts(r, "rows", "chunks")
            c["lengths"].add((r["rows"], r["chunks"]))
        elif kind in ("eghead17", "egunique17"):
            c[kind].append(r)
        elif kind in ("slab17", "layer17", "fcost17"):
            key = "bucket" if kind == "fcost17" else "layer"
            counts(r, key)
            check(r[key] not in c[kind], f"duplicate {kind} at {i}")
            c[kind][r[key]] = r
        else:
            check(kind not in c, f"duplicate {kind} at {i}")
            c[kind] = r
    check(not batches and all(c == new_card() for c in cards), "truncated batch")
    check(runs, "no complete long runs")
    return runs


def summary(tag, runs, layers):
    for run in runs:
        print(f"{tag} batch={run['batch']} mode={run['mode']} rows={run['rows']} split={run['chunks']-1}x{run['step']}+{run['last']}"
              f" interior={run['interior']} optional={','.join(run['optional']) or 'none'}")
        print("  GPU layer means ms    q   qrope    attn  finish     woa     wob  remainder   output")
        for card in run["cards"]:
            def show(label, row):
                print(f"  G{card['gpu']} {label:>10}"+''.join(f"{row[k]:8.3f}" for k in SLAB)
                      + f" {row['remainder']:10.3f} {row['output']:8.3f}")
            show(f"n={card['n']}", card["mean_ms"])
            if layers:
                for j, row in card["layers"].items():
                    show(j, row)
        for card in run["cards"]:
            gpu, eg = card["gpu"], card["engram"]
            if eg:
                if eg.get("mean_ms"):
                    print(f"  G{gpu} EG L{EG[gpu]} first_rows={eg['first_rows']}/{eg['n']} chunks  ms/chunk "
                          + " ".join(f"{k}={v:.4f}" for k,v in eg["mean_ms"].items()))
                if "prefix" in eg:
                    print(f"  G{gpu} EG " + " ".join(f"{k}={v}" for k,v in eg["prefix"].items()))
                if "legacy_successes" in eg:
                    print(f"  G{gpu} EG legacy_successes={eg['legacy_successes']} including edges")
        if "fcost17" in run["optional"]:
            print("  GPU rows     samples/pop  xxs/xs/iq2s/other     expand  gather  gateup    act+  unpack    down  us/sample")
            for c in run["cards"]:
                total = sum(b["population"] for b in c["experts"])
                sampled = sum(b["n"] for b in c["experts"])
                print(f"  G{c['gpu']} sampled={sampled}/{total} experts over {c['n']} interior layer calls")
                for b in c["experts"]:
                    label = f"  G{c['gpu']} {b['band']:>8} {b['n']:5}/{b['population']:<6}"
                    if not b["n"]:
                        print(label, "no samples")
                        continue
                    kinds = "/".join(str(b[k]) for k in ("xxs","xs","iq2s","other"))
                    print(label + f"{kinds:>17}  " + "".join(f"{b['mean_us'][k]:8.2f}" for k in FAT))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--layers", action="store_true", help="also print per-layer means")
    parser.add_argument("--require", nargs="+", choices=OPTIONAL, default=[])
    parser.add_argument("tags", nargs="+", help="prefixes or explicit .log paths")
    args = parser.parse_args()
    reports = []
    for tag in args.tags:
        path = args.root / (tag if tag.endswith(".log") else tag+"-counters.log")
        try:
            with path.open(encoding="utf-8") as source:
                reports.append(dict(file=path.name, runs=analyze(source, args.require)))
        except (ValueError, KeyError, TypeError, OSError, IndexError, OverflowError) as err:
            parser.error(f"{path}: {err}")
    if args.json:
        print(json.dumps(dict(notes=NOTES, reports=reports), allow_nan=False, indent=2))
    else:
        for report in reports:
            summary(report["file"], report["runs"], args.layers)
        print(*NOTES, sep="\n")


if __name__ == "__main__":
    main()
