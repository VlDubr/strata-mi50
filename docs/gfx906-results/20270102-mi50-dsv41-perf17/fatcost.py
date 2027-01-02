#!/usr/bin/env python3
"""Replay interior-layer FAT samples and paired full-expert HIP probes.

python3 -B fatcost.py p17i-cold --study --path2 1 3
python3 -B fatcost.py --hist p17g-cold p17h-cold

Stage17 skips the outer two chunks. For each interior layer the same
deterministic generator skips 0..87 busy experts, then takes at most one.
Late experts can have zero inclusion probability. Times are sums of HIP
event intervals, excluding the gap between activation and down unpack.
They include stream starvation. Never extrapolate these means to wall time.
Above 1024 rows, gather and GU cover the first piece only and act also
includes later pieces. Down always uses the whole expert.

The standalone probe tests resident synthetic weights and no inter-expert
traffic. Both timed paths use the same BLAS policy. Positive % saves time.
The 12 points represent G's whole-expert histogram through 1024 rows.
Counts pool formats. They do not measure each format's frequency.
"""
import argparse
from collections import Counter
import math
from pathlib import Path
from statistics import median

if __package__:
    from . import tiles
else:
    import tiles

require = tiles.require
TIMES = "expand gather gateup act unpack down".split()
COUNTS = "gpu bucket n rows invalid xxs xs iq2s".split()
BANDS = ((24, 64), (65, 95), (96, 128), (129, 192), (193, 256),
         (257, 512), (513, 1024), (1025, 8192))
BINS = {24: (24, 31, 12745), 39: (32, 48, 17391), 56: (49, 64, 10458),
        78: (65, 95, 13757), 110: (96, 127, 9443), 152: (128, 191, 15064),
        247: (192, 319, 12845), 457: (320, 481, 8373), 610: (482, 639, 5058),
        762: (640, 895, 4668), 920: (896, 1023, 948), 1024: (1024, 1024, 2)}
TYPES = ("IQ2_XXS", "IQ2_XS", "IQ2_S")


def ids(n, profile):
    gu = -605559681 if n == 1024 else -605559662 if profile == 2 and 24 <= n <= 64 else 0
    use = 24 <= n <= 481 if profile == 2 else 33 <= n <= 48 or 65 <= n <= 128 or 193 <= n <= 384
    return gu, -605559675 if use else 0


def sample(line):
    r = tiles.fields(line.split()[2:])
    require(set(r) == set(COUNTS + TIMES), "wrong fcost17 schema")
    tiles.counts(r, *COUNTS)
    require(r["gpu"] in range(4) and r["bucket"] < len(BANDS) and not r["invalid"], "bad sample or GPU")
    n = r["n"]
    lo, hi = BANDS[r["bucket"]]
    require((n or lo == 24) and lo*n <= r["rows"] <= hi*n, "wrong sample bucket")
    require(r["xxs"] + r["xs"] + r["iq2s"] == n, "unexpected GU type")
    for k in TIMES:
        v = r[k]
        require(type(v) in (float, int) and (v > 0 if n else v == 0), f"bad {k} time")
    return r


def isolated(root, gpu, small):
    """Read only the preselected GU trials, keeping losing points."""
    name = "next" if small else "gu"
    lines = (root/f"p17-fat17{name}-{gpu}.log").read_text(encoding="utf-8").splitlines()
    header = tiles.fields(lines[0].split()[1:])
    require(header["gpu" if small else "device"] == gpu and header["arch"] == "gfx906"
            and header["hipblas"] == "3.6.0" and header["rocblas"] == "5.6.0.8d1ae90eff7"
            and lines[-1].startswith("done "), "unexpected or incomplete isolated probe")
    if small:
        require(header["mode"] == "gu", "wrong next mode")
    else:
        require(header["shapes"] == "gateup" and header["prod_api"] == "hipblas"
                and lines[-1] == "done cases=976 exact=946 mismatch=30 missing=0 guards=0",
                "wrong GU sweep or guard failure")
    parity, results = set(), {}
    for line in lines[1:-1]:
        if not line.startswith(("trial ", "parity ")):
            continue
        r = tiles.fields(line.split()[1:])
        n = r["n"]
        if small:
            require(r["shape"] == "gateup", "wrong product")
            if line.startswith("parity "):
                key = n, r["seed"]
                require(key not in parity and r["tested"] == r["exact"] == 3 and not r["guards"],
                        "missing or duplicate GU parity")
                parity.add(key)
                continue
            if int(r["id"]) != -605559662:
                continue
            a, b = r["hip_ms"], r["sol_ms"]
            win = min(float(r[k]) for k in ("abba_pct", "baab_pct")) > 0
        else:
            if not 482 <= n <= 1023:
                continue
            require(int(r["id"]) == (-605559682 if 705 <= n <= 768 else -605559681), "wrong GU ID")
            a, b = r["base"], r["ms"]
            win = b < a
        require(r["status"] == "exact" and n not in results and 0 < min(a, b) <= max(a, b) < 100,
                "bad isolated GU measurement")
        results[n] = (a-b, win)
    expected = range(65, 96) if small else range(482, 1024)
    require(set(results) == set(expected), "missing isolated GU trials")
    if small:
        seed = header["seed"]
        require(parity == {(n, k) for n in expected for k in (seed, seed ^ 0x9e3779b9)}, "wrong GU seeds")
    return results


def study(card, rows, sweeps):
    middle = card["stage17"]["middle_ms"]
    moe = sum(r["moe"] for r in card["layers"].values())
    total = sum(sum(r[k] for k in TIMES) for r in rows.values())
    require(total > 0 and moe > 0, "missing layer or sample timings")
    samples = " ".join(f"{k}={100*sum(r[k] for r in rows.values())/total:.1f}%" for k in TIMES)
    print(f"  middle_ms={middle:.0f} moe_ms={moe:.0f} sampled intervals {samples}")
    for b in (0, 1, 2):
        r = rows.get(b)
        if r and r["n"]:
            lo, hi = BANDS[b]
            pop = sum(v for n, v in card["whole17"].items() if lo <= n <= hi)
            print(f"  whole={lo}-{hi} sampled={r['n']}/{pop} GU_us={r['gateup']/r['n']:.1f}")
    for lo, hi in ((65, 67), (68, 95), (482, 1023)):
        pair = sweeps[lo < 96]
        ns = range(lo, hi+1)
        hits = card["fat17"]
        wins = sum(all(run[n][1] for run in pair) for n in ns)
        estimates = [sum(hits.get(n, 0)*run[n][0] for n in ns) for run in pair]
        print(f"  GU={lo}-{hi} pieces={sum(hits.get(n, 0) for n in ns)} both={wins}/{len(ns)}"
              + " isolated_ms=" + "/".join(f"{v:.0f}" for v in estimates)
              + " %middle=" + "/".join(f"{100*v/middle:.3f}" for v in estimates))


def counters(path, hist_only, profile, sweeps=None):
    lines = path.read_text(encoding="utf-8").splitlines()
    runs = tiles.analyze(lines)
    records = {g: [] for g in tiles.GPUS}
    previous, hits_by_run, pending = {}, [], {}
    active = set()
    for line in lines:
        if line.startswith("ds4 stage17 "):
            active.add(tiles.fields(line.split()[2:])["gpu"])
        if line.startswith("ds4 fat_blas17 "):
            r = tiles.fields(line.split()[2:])
            tiles.counts(r, "gpu", "gate", "down", "refused")
            g = r["gpu"]
            require(g in tiles.GPUS and g not in pending and not r["refused"], "invalid FAT17 snapshot or refusal")
            current = (r["gate"], r["down"])
            diff = tuple(a-b for a, b in zip(current, previous.get(g, (0, 0))))
            require(min(diff) >= 0, "FAT17 counters reset")
            pending[g] = ("delta" if g in previous else "cumulative", *diff)
            previous[g] = current
        if line.startswith("ds4 batch transfers, CUDA3:"):
            if active:
                require(set(pending) == set(tiles.GPUS), "incomplete FAT17 snapshot")
                hits_by_run.append(pending)
            active, pending = set(), {}
        if line.startswith("ds4 fcost17 "):
            r = sample(line)
            blocks = records[r["gpu"]]
            require(r["gpu"] in active, "sample outside active run")
            if not r["bucket"]:
                require(len(blocks) == len(hits_by_run), "duplicate bucket 0 or missing sample run")
                blocks.append({})
            require(blocks and r["bucket"] not in blocks[-1], "duplicate or misplaced sample")
            blocks[-1][r["bucket"]] = r
    require(len(hits_by_run) == len(runs) and not pending, "unfinished report")
    sampled = any(records.values())
    require(sampled or hist_only, "no ds4 fcost17 rows, use --hist for earlier runs")
    require(not sampled or all(len(b) == len(runs) for b in records.values()), "incomplete sample series")
    for i, (total, chunks, _, _, cards) in enumerate(runs):
        data = [Counter() for _ in BANDS]
        print(f"{path.stem} run={i+1} prompt={total} interior={chunks-2} policy=FAT17:{profile}")
        for g, card in enumerate(cards):
            whole, pieces = card["whole17"], card["fat17"]
            split = Counter()
            for n, count in whole.items():
                full, rem = divmod(n, 1024)
                split[1024] += full*count
                if rem:
                    split[rem] += count
            require(whole and split == pieces, "inconsistent whole/piece counts")
            hits = [sum(v for n, v in h.items() if ids(n, profile)[j]) for j, h in enumerate((pieces, whole))]
            rows = records[g][i] if sampled else {}
            taken = sum(r["n"] for r in rows.values())
            cap = 10*(chunks-2)
            require(taken <= cap, "too many sampled experts")
            label, gate, down = hits_by_run[i][g]
            print(f" gpu={g} eligible GU={hits[0]}/{sum(pieces.values())} down={hits[1]}/{sum(whole.values())}"
                  f" BLAS_{label}(GU/down)={gate}/{down}"
                  + (f" sampled/layers={taken}/{cap}" if sampled else ""))
            if sweeps:
                study(card, rows, sweeps)
            for b, (lo, hi) in enumerate(BANDS):
                pop = Counter({n: v for n, v in whole.items() if lo <= n <= hi})
                r = rows.get(b, {})
                require(r.get("n", 0) <= sum(pop.values()), "sample larger than population")
                data[b].update(r)
                data[b].update(pop=sum(pop.values()),
                               gu=sum(v for n, v in pop.items() if ids(min(n, 1024), profile)[0]),
                               dn=sum(v for n, v in pop.items() if ids(n, profile)[1]))
        require(not sampled or sum(a["n"] for a in data), "empty sampling run")
        print(" rows       pop  GU1* down*   samples  XXS/XS/S    meanN   expand gather     GU    act unpack   down   us/sample")
        for (lo, hi), a in zip(BANDS, data):
            n = a["n"]
            print(f" {str(lo)+'-'+str(hi):9} {a['pop']:5} {a['gu']:5} {a['dn']:5} {n:8}", end="")
            if n:
                print(f"  {a['xxs']:3}/{a['xs']:3}/{a['iq2s']:3} {a['rows']/n:7.1f} "
                      + " ".join(f"{a[k]/n:6.1f}" for k in TIMES)
                      + f" {sum(a[k] for k in TIMES)/n:9.1f}")
            else:
                print("  no sample")
    print("BLAS counts include boundary chunks. First snapshot can include earlier work."
          "\n* Eligible in population, first GU piece and whole down. No per-sample dispatch IDs."
          "\nAt most one of first 88 per interior layer. Above 1024, act includes later GU pieces.")


def probe(path, gpu):
    checks, trials, reports = set(), {}, []
    header = None
    done = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        require(not done, "data after trailer")
        report = line.startswith("ds4 fat_blas17 ")
        words = line.split()
        kind = words[1] if report else words[0]
        require(kind in ("fat17path2", "trial", "parity", "fat_blas17", "done"), line[:180])
        r = tiles.fields(words[2 if report else 1:])
        if not header:
            require(kind == "fat17path2" and r["device"] == gpu and r["mode"] == "all"
                    and r["FAT17"] in (2, 3) and r["rounds"] == 4 and 0 <= r["seed"] < 2**31
                    and r["seed2"] == r["seed"] ^ 0x9e3779b9 and r["limit"] == 10, "bad probe header")
            header = r
        elif kind == "done":
            require(r["elapsed_s"] > 0, "bad elapsed time")
            done = True
        elif report:
            # 3 non-reference checks per seed plus 2 modes x (2 warmup + 16 timed).
            gate, down = [42*sum(bool(ids(n, header["FAT17"])[j]) for n in BINS) for j in range(2)]
            require(r == dict(gpu=gpu, gate=gate, down=down, refused=0), "BLAS hits or refusal")
            reports.append(r)
        else:
            t, n = r["type"], r["n"]
            require(t in TYPES and n in BINS and r["guards"] == 0, "bad shape or guard violation")
            if kind == "parity":
                key = (t, n, r["seed"])
                require(key not in checks and key[2] in (header["seed"], header["seed2"])
                        and r["exact"] == 3, "bad parity")
                checks.add(key)
            else:
                key = (t, n, r["mode"])
                lo, hi, count = BINS[n]
                require(kind == "trial" and key not in trials and key[2] in ("rows", "pair")
                        and r["bin"] == f"{lo}-{hi}" and r["alltypes_count"] == count
                        and r["exact"] == 2, "bad trial")
                # path2 prints solution(..., true) even for profile 3. Its product()
                # checks the filtered ID on each call and aborts on disagreement.
                require((int(r["gate"]), int(r["down"])) == ids(n, 2), "bad raw IDs")
                pct = [float(r[k+"_pct"]) for k in ("median", "abba", "baab", "min")]
                require(all(math.isfinite(x) and x < 100 for x in pct) and pct[3] <= min(pct[:3])
                        and r["base_ms"] > 0 and r["candidate_ms"] > 0, "bad timing")
                trials[key] = pct
    require(done and len(checks) == len(trials) == 2*len(TYPES)*len(BINS)
            and len(reports) in (0, len(TYPES)), "incomplete probe")
    return header, trials, len(reports)


def paired(root, devices, detail):
    (a, x, rx), (b, y, ry) = [probe(root/f"p17-fat17path2-{g}.log", g) for g in devices]
    require(all(g in tiles.GPUS for g in devices) and devices[0] != devices[1] and a["seed"] != b["seed"] and a["FAT17"] == b["FAT17"],
            "need different GPUs and seeds with matching policy")
    print(f"path2 GPUs={devices} FAT17={a['FAT17']} BLAS reports={rx},{ry} (stderr optional)"
          "\nRaw gate/down are profile 2 IDs. Both timed paths use the header policy."
          "\nPositive saves time. A win needs positive ABBA and BAAB means and median on both GPUs.")
    for t in TYPES:
        for mode in ("rows", "pair"):
            med, wins = [], []
            for n in BINS:
                left, right = x[t, n, mode], y[t, n, mode]
                med.append((left[0], right[0]))
                if detail:
                    gate, down = ids(n, a["FAT17"])
                    print(f" {t} {mode} n={n} GU={gate} down={down} median%={left[0]:+.2f}/{right[0]:+.2f}"
                          f" min_order%={min(*left[1:3], *right[1:3]):+.2f}")
                if min(*left[:3], *right[:3]) > 0:
                    wins.append(n)
            print(f" {t:8} {mode} median of point medians %"
                  + "".join(f" {median(v):+.2f}" for v in zip(*med))
                  + f"  both={len(wins)}/12 n={','.join(map(str, wins)) or '-'}")
    print("Synthetic resident chains, two parity seeds, timing on second seed only."
          "\nPair requires adjacent same-format GU weights. No untested n or model speedup inferred.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tags", nargs="*")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--hist", action="store_true", help="allow missing fcost17 for earlier builds")
    parser.add_argument("--profile", type=int, choices=(2, 3), default=3, help="predict eligibility from histograms")
    parser.add_argument("--detail", action="store_true", help="print per-point IDs and timing deltas")
    parser.add_argument("--study", action="store_true", help="weight isolated GU trials by FAT17=3 piece counts")
    parser.add_argument("--path2", nargs=2, type=int, metavar=("GPU_A", "GPU_B"))
    args = parser.parse_args()
    if not (args.tags or args.path2):
        parser.error("provide a counter tag or --path2 GPU_A GPU_B")
    try:
        sweeps = None
        if args.study:
            require(args.tags and args.profile == 3 and not args.hist, "--study needs FAT17=3 and sampled tags")
            sweeps = {small: [isolated(args.root, gpu, small) for gpu in devices]
                      for small, devices in ((True, (0, 2)), (False, (1, 3)))}
            print("Isolated GU time deltas weighted by interior piece counts, including losses."
                  "\n65-95 GPU0/2 both orders. 482-1023 GPU1/3 medians only. No wall-time forecast.")
        for tag in args.tags:
            counters(args.root/f"{tag}-counters.log", args.hist, args.profile, sweeps)
        if args.path2:
            paired(args.root, args.path2, args.detail)
    except (OSError, KeyError, TypeError, ValueError, IndexError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
