#!/usr/bin/env python3
"""Fit the MI50 shadow plan on three I samples and verify measured transfer counters.

python -B layerbudget17.py --table
python -B layerbudget17.py --live p17ka
"""
import argparse
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
import re

import allocation as alloc
import transfers as tr

HERE = Path(__file__).resolve().parent
require = tr.require
G = tuple(tr.GPUS)
J = (48, 64, 64, 48)
BASE = tuple((n,)*10 for n in J)
NAMES = ("cold131072", "mix131072", "stress65536", "cold196608", "cold262040")
FILES = ("-131072", "mix-131072", "stress-65536", "-196608", "-262040")
ROWS = (131072, 131072, 65536, 196608, 262040)
TRAIN = 3
WIDTH = tuple(tr.shadow_bytes(i//10, (0,)*(i%10)+(1,)) for i in range(40))
PICKS = tuple(product(range(40), alloc.SIZES))
EARLY = re.compile(r"ds4 early_restore17 gpu=([0-3]) copies=(\d+) bytes=(\d+) first=(\d+) later=(\d+)"
                   r" gate=(\d+) flow=(\d+) outer=(\d+) spec=(\d+) cursor=(\d+) shape=(\d+) no_wait=(\d+)")


def solve(train, g):
    """Meet in the middle on two five-layer halves. Exact integer chunk weights."""
    require(len(train) == TRAIN and [r[0, 24]["chunks"] for r in train] == [43, 43, 22],
            "expected cold131, mix131 and stress65 only")
    old = J[g]
    choices = [n for n in alloc.SIZES if abs(n-old) <= 16]
    gains = {(i, n): tuple(r[i, old][k]-r[i, n][k] for r in train for k in ("H2D", "restB"))
             for i in range(10*g, 10*g+10) for n in choices}

    def half(start):
        candidates = defaultdict(list)
        for plan in product(choices, repeat=5):
            cells = list(enumerate(plan, start))
            delta = sum((n-old)*WIDTH[i] for i, n in cells)
            v = tuple(map(sum, zip(*(gains[cell] for cell in cells))))
            score = 22*sum(v[:4]) + 43*sum(v[4:])  # common denominator 43*22
            candidates[sum(plan), delta].append((score, -sum(abs(n-old) for n in plan), plan, v))
        for values in candidates.values():
            values.sort(reverse=True)
        return candidates

    left, right = half(10*g), half(10*g+5)
    best = None
    for (n, b), xs in left.items():
        for (m, c), ys in right.items():
            if n+m > 10*old or b+c > 0:
                continue
            for sa, ma, a, va in xs:
                if best and sa+ys[0][0] < best[0]:
                    break
                for sb, mb, bplan, vb in ys:
                    if best and sa+sb < best[0]:
                        break
                    if all(x+y >= 0 for x, y in zip(va, vb)):
                        best = max(best or (), (sa+sb, ma+mb, -b-c, a+bplan))
    return best[3]


def replay(samples, actual, evicted, index):
    name, rows = NAMES[index], ROWS[index]
    rec = {}
    for where, line in samples:
        if not line.startswith("ds4 alloc17"):
            continue
        d = alloc.row(line, where)
        key = i, n = d["layer"], d["slots"]
        require(key not in rec and d["valid"] and d["rows"] == rows and d["bytes"] == WIDTH[i]*n and
                d["copies"]*WIDTH[i] == d["H2D"] and d["hits"]*WIDTH[i] == d["hitB"],
                f"{where} inconsistent layer replay")
        rec[key] = d
    require(rec.keys() == set(PICKS), f"{name} incomplete layer replay")
    alloc.validate(name, rec, actual, evicted, rows, 3072, 48*sum(WIDTH))
    return rec


def source_info(path):
    """Attach the separately printed early subset to each four-card transfer block."""
    active = fallback = False
    groups = []
    current = None
    for no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        where = f"{path.name}:{no}"
        line = raw.strip()
        if line.startswith(tr.REUSE):
            require(line.startswith(f"{tr.REUSE}48 slots per layer, {48*sum(WIDTH)} bytes pinned "),
                    f"{where} wrong uniform budget")
        if line.startswith("ds4 filepin17 active"):
            m = re.fullmatch(r"ds4 filepin17 active=1 pinned_bytes=([1-9]\d*) spans=([1-9]\d*) register_ms=\d+(?:\.\d+)?", line)
            require(m and not active and not fallback and not groups, f"{where} invalid FILEPIN activation")
            active = True
        elif line.startswith("ds4 filepin17 fallback"):
            require(not active and not fallback and not groups and line == "ds4 filepin17 fallback=1",
                    f"{where} conflicting FILEPIN fallback")
            fallback = True
        elif line.startswith(("ds4 batch transfers,", "ds4 prompt transfers,")):
            match = tr.TRANSFER.fullmatch(line)
            require(match, f"{where} invalid transfer")
            if not groups or len(groups[-1]) == 4:
                groups.append({})
            current = int(match[2])
            require(current in G and current not in groups[-1], f"{where} bad GPU")
            groups[-1][current] = None
        elif line.startswith("ds4 early_restore17"):
            m = EARLY.fullmatch(line)
            require(m and current == int(m[1]) and groups[-1][current] is None,
                    f"{where} orphan or repeated early counter")
            groups[-1][current] = tuple(map(int, m.groups()[1:]))
    return active, groups


def possible_bytes(items, size, available):
    base, step = 11151360, 737280
    units, remainder = divmod(size-base*items, step)
    return not remainder and any(0 <= units-2*z <= available[base+step] and
                                 0 <= items-units+z <= available[base]
                                 for z in range(min(items, available[base+2*step])+1))


def early_subset(meta, layers, actual, exact):
    # A restore moves exactly one blob. All widths are in a three-value
    # progression. Check that the observed bytes can come from these restores.
    if meta is None:
        return None
    copies, size, first, later, *skips = meta
    available = Counter()
    for i, row in layers:
        available[WIDTH[i]] += row["restores"] if exact else actual["restores"]
    require(copies == first+later and copies+sum(skips) <= actual["restores"] and size <= actual["H2D"],
            "inconsistent early restore reasons")
    require(possible_bytes(copies, size, available),
            "early bytes cannot be a subset of restores")
    return dict(copies=copies, bytes=size, first=first, later=later)


def predict(records, g, plan, active):
    layers = [(i, records[i, n]) for i, n in enumerate(plan, g*10)]
    out = {k: sum(row[k] for _, row in layers) for k in alloc.COUNTS+("restB",)}
    out["logical"] = out["copies"]
    if active:
        out["copies"] += 2*(out["logical"]-out["restores"])
    return out, layers


def verify(records, g, plan, active, observed, evictions, early, where, strict=True):
    expected, layers = predict(records, g, plan, active)
    actual = dict(observed, evictions=evictions)
    delta = {k: actual[k]-expected[k] for k in alloc.COUNTS}
    exact = not any(delta.values())
    require(exact or not strict, f"{where} GPU{g} observed minus predicted {delta}")
    # Reconstruct the measured logical count even on an interrupted trace.
    # The activation marker selects the divisor before looking at counters.
    nonrestore, rem = divmod(actual["copies"]-actual["restores"], 3 if active else 1)
    logical = nonrestore + actual["restores"]
    require(not rem and nonrestore >= actual["fills"] == actual["restores"]+evictions and
            nonrestore+actual["hits"] == expected["logical"]-expected["restores"]+expected["hits"],
            f"{where} GPU{g} inconsistent underlying requests")
    subset = early_subset(early, layers, actual, exact)
    if not exact:
        # Even with different interruption points, all remaining transfers
        # must represent whole experts of the recorded ten layers.
        rest = logical - (subset["copies"] if subset else 0)
        wire = actual["H2D"] - (subset["bytes"] if subset else 0)
        require(possible_bytes(rest, wire, Counter({WIDTH[i]: rest for i, _ in layers})),
                f"{where} GPU{g} inconsistent byte count")
    return dict(**actual, logical=logical, delta=delta, exact=exact, early=subset)


def client(root, tag, j):
    path = root / (tag+FILES[j]+".jsonl")
    case = json.loads(path.read_text(encoding="utf-8"))
    row = case["long"] if j == 2 else case["rows"][0]
    if j in (1, 2):
        require(case["correct"] and row["correct"] and row["cache_n"] == 0 and
                row["prompt_tokens"] == ROWS[j] and row["completion_tokens"] == 10 and row["finish"] == "stop",
                f"{path.name} bad long client")
    else:
        tr.cold_client(root, tag, ROWS[j])
    key = row["input_hash"], row["sha256"]
    require(all(re.fullmatch("[0-9a-f]{64}", s) for s in key), f"{path.name} bad digest")
    return key


def submitted(samples, prior, n):
    batch = [[] for _ in G]
    for where, line in samples:
        if not line.startswith("ds4 submit17 ") or " scope=prompt " not in line:
            continue
        m = re.match(r"ds4 submit17 gpu=([0-3]) mode=[1-4] scope=prompt calls=(\d+) rows=(\d+) ", line)
        require(m, f"{where} invalid submission")
        g, calls, rows = map(int, m.groups())
        last, before = prior[g]
        require(calls == last+1 and rows > before, f"{where} discontinuous submissions")
        prior[g] = calls, rows
        batch[g].append(rows-before)
    require(len(batch[0]) == n and all(values == batch[0] for values in batch), "unmatched submissions")
    return batch[0]


def check(root, tag, capacity, records, clients, flags, strict_mixed):
    path = root / f"{tag}-counters.log"
    active, blocks = source_info(path)
    require(not active or flags.get("DS4_MI50_FILEPIN17") == "1", f"{tag} unrequested FILEPIN")
    early = flags.get("DS4_MI50_EARLY_RESTORE17") == "1" and flags.get("DS4_FLOW_STATS") == "1"
    fit = tag == "p17i"
    plans = ((48,)*10,)*4 if fit else BASE if capacity == J else capacity
    prior = [(0, 0)]*4
    want = 1 if tag.endswith("-cold") else len(NAMES)
    cases = {}
    group = 0
    for group, values in enumerate(tr.groups(path, ("ds4 alloc17", "ds4 submit17 ")), 1):
        mode, n, actual, ev, size, cap, samples, boundary = values
        require(mode == "batch" and size == 3072 and cap == capacity, f"{tag} incorrect live plan")
        deltas = submitted(samples, prior, n)
        subset = blocks[group-1]
        if n != 1:
            require(not ev and not any(subset.values()) and max(deltas) < 65536 and
                    not any(l.startswith(("ds4 alloc17", "ds4 stage17", "ds4 layer17", "ds4 meta16")) for _, l in samples)
                    and all(not (d["hits"] or d["fills"] or d["restores"]) for d in actual.values()),
                    f"{tag} unexpected intervening group")
            continue
        j = len(cases)
        require(j < want and deltas == [ROWS[j]] and set(ev) == set(G), f"{tag} wrong long group {group}")
        require(j or (boundary and " pos=131072 " in boundary and " T=1 " in boundary), f"{tag} missing decode")
        tr.coverage(samples, (ROWS[j]+3071)//3072, j+1)
        key = client(root, tag.split("-")[0], j)
        if fit:
            records.append(replay(samples, actual, ev, j))
            clients.append(key)
        require(clients[j] == key, f"{tag} input or output mismatch {NAMES[j]}")
        require(all((subset[g] is not None) == early for g in G), f"{tag} inconsistent early telemetry")
        cards = [verify(records[j], g, plans[g], active, actual[g], ev[g], subset[g],
                        f"{tag} {NAMES[j]}", strict=fit or strict_mixed or j not in (1, 2)) for g in G]
        cases[NAMES[j]] = dict(group=group, cards=cards)
    require(len(cases) == want and group == len(blocks), f"{tag} incomplete transfer groups")
    return dict(active=active, cases=cases)


def report(root, live=("p17ka-cold",), strict_mixed=False):
    profiles = json.loads((root/"profiles.json").read_text(encoding="utf-8"))
    data, clients = [], []
    def run(tag, cap):
        return check(root, tag, cap, data, clients, profiles[tag.split("-")[0]]["changes_from_perf16e"], strict_mixed)
    observed = {"p17i": run("p17i", 48)}
    plan = tuple(solve(data[:TRAIN], g) for g in G)
    observed["p17j"] = run("p17j", J)
    for tag in live:
        require(re.fullmatch("p17[a-z0-9]+(-cold)?", tag) and tag not in observed, "invalid target")
        observed[tag] = run(tag, plan)
    forecast = {name: [predict(rec, g, plan[g], False)[0] for g in G]
                for name, rec in zip(NAMES, data)}
    baseline = {name: [predict(rec, g, BASE[g], False)[0] for g in G]
                for name, rec in zip(NAMES, data)}
    return dict(train=NAMES[:TRAIN], held_out=NAMES[TRAIN:], slots=plan,
                pinned=[tr.shadow_bytes(g, plan[g]) for g in G], group_replay=baseline, forecast=forecast, live=observed)


def table(out):
    print("| GPU | Layer slots | J bytes | Layer bytes |")
    print("|---|---|---:|---:|")
    for g, plan in enumerate(out["slots"]):
        print(f"| {g} | {' '.join(map(str, plan))} | {tr.shadow_bytes(g, BASE[g])} | {out['pinned'][g]} |")
    print("\n| Run | Case | H2D B | Logical | Physical | Hits | Fills | Restores | Evictions | Early |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for tag, item in out["live"].items():
        for name, case in item["cases"].items():
            cards = case["cards"]
            total = [sum(c[k] for c in cards) for k in ("H2D", "logical", "copies", "hits", "fills", "restores", "evictions")]
            early = sum(c["early"]["copies"] for c in cards) if cards[0]["early"] else "-"
            print(f"| {tag} | {name} | " + " | ".join(map(str, total)) + f" | {early} |")
    print("\nObserved minus predicted for cards with differences\n")
    print("| Run | Case | GPU | H2D B | Physical | Hits | Fills | Restores | Evictions |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for tag, item in out["live"].items():
        for name, case in item["cases"].items():
            for g, card in enumerate(case["cards"]):
                if not card["exact"]:
                    print(f"| {tag} | {name} | {g} | " + " | ".join(str(card["delta"][k]) for k in alloc.COUNTS) + " |")
    print("\n| I replay | Split | J H2D B | Layer H2D B | Savings B | Layer restore B |")
    print("|---|---|---:|---:|---:|---:|")
    for name, cards in out["forecast"].items():
        old = sum(c["H2D"] for c in out["group_replay"][name])
        new = sum(c["H2D"] for c in cards)
        rest = sum(c["restB"] for c in cards)
        split = "fit" if name in out["train"] else "held out"
        print(f"| {name} | {split} | {old} | {new} | {old-new} | {rest} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--live", nargs="+", default=["p17ka-cold"])
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--strict-mixed", action="store_true", help="reject differences on side-traffic runs too")
    args = parser.parse_args()
    try:
        result = report(args.root, args.live, args.strict_mixed)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    if args.table:
        table(result)
    else:
        print(json.dumps(result, indent=2, allow_nan=False))
