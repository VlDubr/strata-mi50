#!/usr/bin/env python3
"""Replay FAT17=4/5 against FAT17=3. Units are synthetic GPU packet seconds."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
from statistics import mean, median

if __package__:
    from . import tiles
else:
    import tiles

HERE = Path(__file__).resolve().parent
require = tiles.require
TYPES = ("IQ2_XXS", "IQ2_XS", "IQ2_S")
SEEDS = {1: 1214, 2: 5417}
PACKETS = (
    (77, 78, 79, 80), (81, 82, 83, 84), (85, 86, 87, 88),
    (89, 90, 91, 92), (92, 93, 94, 95),
    (482, 488, 505, 512), (577, 599, 624, 640), (673, 682, 693, 704),
    (705, 714, 740, 768), (769, 833, 920, 1023),
)
BANDS = (range(5), range(5, 10))
PCTS = ("median_pct", "abba_pct", "baab_pct", "min_pct")
TIMES = ("base_packet_ms", "candidate_packet_ms")


def probe(lines, gpu):
    """Read the exact two-pass archive. Each type is timed only on pass two."""
    require(gpu in SEEDS, "no packet probe on this GPU")
    it = iter(lines)

    def take(kind, expected, extra=()):
        row = next(it, "").split()
        require(row and row[0] == kind, f"missing {kind}")
        fields = tiles.fields(row[1:])
        require(set(fields) == set(expected).union(extra) and
                all(type(fields[k]) is type(v) and fields[k] == v for k, v in expected.items()), f"wrong {kind} fields")
        return fields

    seed = SEEDS[gpu]
    seeds = (seed, seed ^ 0x9e3779b9)
    take("fat17l", dict(device=gpu, arch="gfx906", rocblas="5.6.0.8d1ae90eff7",
                        hipblas="3.6.0", seed=seed, seed2=seeds[1], limit=10, FAT17=5, packet=4))
    result = {}
    for typ in TYPES:
        for key in seeds:
            for i, packet in enumerate(PACKETS):
                solution = -605559662 if i < 5 else -605559682 if i == 8 else -605559681
                common = dict(type=typ, ns=",".join(map(str, packet)), id=str(solution), guards=0)
                take("parity", dict(common, seed=key, rows=0, down=0, exact=1))
                if key == seed:
                    continue
                r = take("trial", dict(common, phase="gu", mode="id", rounds=4, seeds=2), TIMES + PCTS)
                require(all(type(r[k]) is float and 0 < r[k] < 1000 for k in TIMES), "bad time")
                for k in PCTS:
                    require(re.fullmatch(r"[+-]\d+\.\d{3}", str(r[k])), "bad paired percentage")
                    r[k] = float(r[k])
                    require(math.isfinite(r[k]) and r[k] <= 100, "bad percentage")
                # Four round ratios. Two per order and the middle two define the median.
                m, a, b, low = (r[k] for k in PCTS)
                high = 2*(a+b-m) - low
                require(low <= min(m, a, b) and max(m, a, b) <= high + .005 and high <= 100.005,
                        "inconsistent paired summaries")
                result[i, typ] = r
    done = take("done", {}, ("elapsed_s",))
    require(type(done["elapsed_s"]) is float and done["elapsed_s"] > 0 and
            next(it, None) is None, "incomplete or repeated probe")
    return result


def pieces(whole):
    split = Counter()
    for n, count in whole.items():
        q, r = divmod(n, 1024)
        if q:
            split[1024] += q*count
        if r:
            split[r] += count
    return split


def baseline(root):
    profiles = json.loads((root / "profiles.json").read_text(encoding="utf-8"))
    reference = None
    for tag in ("p17i", "p17j", "p17ka"):
        changes = profiles[tag]["changes_from_perf16e"]
        require(changes["DS4_MI50_FAT17"] == "3", "wrong baseline")
        raw = (root / f"{tag}-131072.jsonl").read_text(encoding="utf-8").splitlines()
        require(len(raw) == 1, "ambiguous request")
        req = json.loads(raw[0])
        require(req["n"] == len(req["rows"]) == 1 and req["prompt_tokens"] == 131072 and
                not req["errors"], "bad request")
        row = req["rows"][0]
        usage = row["usage"]
        require(all(re.fullmatch(r"[a-f0-9]{64}", row[k]) for k in ("input_hash", "sha256")) and
                usage["prompt_tokens"] == 131072 and usage["completion_tokens"] == 96 and
                usage["total_tokens"] == 131168 and usage["prompt_tokens_details"]["cached_tokens"] == 0,
                "wrong request identity or cache coverage")
        files = (root / f"{tag}-cold-counters.log").read_text(encoding="utf-8").splitlines()
        runs = tiles.analyze(files)
        require(len(runs) == 1 and runs[0][:4] == (131072, 43, 3049, 3014), "wrong cold run")
        hist = []
        for card in runs[0][4]:
            whole, h = card["whole17"], card["fat17"]
            require(whole and pieces(whole) == h, "whole and piece counts disagree")
            hist.append((whole, h))
        signature = (row["input_hash"], row["sha256"], row["usage"], hist)
        if reference is not None:
            require(signature == reference, "I/J/KA workload or histogram drift")
        reference = signature
    return hist


def packings(whole, group):
    """Maximum complete packets. Only N=92 competes for two slots."""
    counts = {i: min(whole.get(n, 0) for n in PACKETS[i]) for i in group}
    if 3 not in counts or 4 not in counts:
        return [counts]
    total = min(whole.get(92, 0), counts[3] + counts[4])
    left, right = max(0, total-counts[4]), min(counts[3], total)
    # A linear sum is extremal at one endpoint.
    return [{**counts, 3: x, 4: total-x} for x in sorted({left, right})]


def eligible(h, group):
    selected = {n: [i for i in group if PACKETS[i][0] <= n <= PACKETS[i][-1]] for n in h}
    return {n: ids for n, ids in selected.items() if ids}


def estimate(whole, h, trials, group):
    require(pieces(whole) == h, "bad histogram")
    selected = eligible(h, group)
    target = sum(h[n] for n in selected)
    full = sum(whole.get(n, 0) for n in selected)
    direct = sum(whole.get(n, 0) for n in selected if any(n in PACKETS[i] for i in selected[n]))
    plans = packings(whole, group)
    covered = 4*sum(plans[0].values())

    def scale(i, typ, key):
        trial = trials[i, typ]
        if key == "separate":
            return (trial[TIMES[0]] - trial[TIMES[1]]) / 1000
        return trial[TIMES[0]] * trial[key] / 100000

    def central(i, key):
        return median(scale(i, typ, key) for typ in TYPES)

    def nominal(key):
        return mean(sum(count * central(i, key) for i, count in plan.items()) for plan in plans)

    def bound(fn):
        return fn(sum(count * fn(scale(i, typ, key) for typ in TYPES for key in PCTS[1:3])
                      for i, count in plan.items()) for plan in plans)

    # Sensitivity only. Split one packet delta equally over four calls,
    # including unmeasured N within its band and suffix pieces after 1024.
    mapped = sum(h[n] * mean(central(i, PCTS[0]) for i in ids) / 4 for n, ids in selected.items())
    return dict(target=target, suffix=target-full, direct=direct, covered=covered,
                paired=nominal(PCTS[0]), low=bound(min), high=bound(max),
                separate=nominal("separate"), mapped=mapped)


def isolated(root, hist):
    """Diagnostic only. Original single-GEMM sweeps run on different GPU pairs."""
    if __package__:
        from . import fatcost
    else:
        import fatcost
    print("Isolated GEMM seconds. GPU change probes grouped target")
    for group, devices in zip(BANDS, ((0, 2), (1, 3))):
        probes = [fatcost.isolated(root, g, group == BANDS[0]) for g in devices]
        for g in SEEDS:
            whole, h = hist[g]
            plans = packings(whole, group)
            ns = {n for i in group for n in range(PACKETS[i][0], PACKETS[i][-1]+1)}
            grouped, target = [], []
            for p in probes:
                grouped.append(mean(sum(count * sum(p[n][0] for n in PACKETS[i])
                                        for i, count in plan.items()) for plan in plans) / 1000)
                target.append(sum(h.get(n, 0) * p[n][0] for n in sorted(ns)) / 1000)
            label = "3->4" if group == BANDS[0] else "4->5"
            print(f"{g} {label} {devices[0]}/{devices[1]} {grouped[0]:.4f}/{grouped[1]:.4f} "
                  f"{target[0]:.4f}/{target[1]:.4f}")


def report(root, compare=False):
    hist = baseline(root)
    print("I/J/KA 131072, 41 interior chunks. Counts and synthetic packet seconds per GPU.")
    print("GPU change all target suffix exactN grouped share paired order/type-range meddiff mapped")
    for g, (whole, h) in enumerate(hist):
        if g not in SEEDS:
            continue
        data = probe((root / f"p17-fat17l-{g}.log").read_text(encoding="utf-8").splitlines(), g)
        for label, group in zip(("3->4", "4->5", "3->5"), (*BANDS, range(10))):
            a = estimate(whole, h, data, group)
            share = 100*a["covered"]/a["target"] if a["target"] else 0
            print(f"{g} {label} {sum(h.values())} {a['target']} {a['suffix']} {a['direct']} "
                  f"{a['covered']} {share:.1f}% {a['paired']:.4f} [{a['low']:.4f},{a['high']:.4f}] "
                  f"{a['separate']:.4f} {a['mapped']:.4f}")
    print("Grouping and format are modeled. Mapped includes unmatched shapes.")
    for g in (0, 3):
        h = hist[g][1]
        targets = [sum(h[n] for n in eligible(h, band)) for band in BANDS]
        print(f"GPU{g} 3->4 {targets[0]} and 4->5 {targets[1]} pieces without same-GPU packet timing.")
    if compare:
        isolated(root, hist)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--isolated", action="store_true", help="compare separate single-GEMM sweeps")
    args = parser.parse_args()
    report(args.root, args.isolated)
