#!/usr/bin/env python3
"""Check archived CPU operator trials. No GPU, model, or service required."""
from collections import defaultdict
from pathlib import Path
import re
from statistics import median


ROOT = Path(__file__).resolve().parent
ORDER = [0, 1, 1, 0, 1, 0, 0, 1]


def require(test, name):
    if not test:
        raise ValueError(name)


def read(name):
    txt = (ROOT / ("p11-" + name + ".log")).read_text(encoding="utf-8")
    require("DIFFERENT" not in txt and "not used" not in txt, name)
    return txt


def pool(name, threads, size, repeats):
    text = read(name)
    results = defaultdict(list)
    order = defaultdict(list)
    switch = None
    for line in text.splitlines():
        if line.startswith("switch="):
            switch = int(line.split("=")[1])
        if not line.startswith("lane="):
            continue
        m = re.fullmatch(r"lane=(\d+) nt=(\d+) threads=(\d+) groups=(\d+) reps=(\d+) "
                         r"split=([\d.]+) us pipeline=([\d.]+) us bit-identical", line)
        require(m and switch in (0, 1), line)
        n, nt, th, groups, reps = map(int, m.groups()[:5])
        require((th, groups, reps) == (threads, size // n, repeats), line)
        order[nt, n].append(switch)
        for k in (0, 1):
            t = float(m[6 + k])
            require(t > 0, line)
            results[nt, n, switch, k].append(t)
        switch = None
    lanes = (1, 2) if threads == 1 else (1, 2, 4, 8)
    require(set(order) == {(t, n) for t in (1, 2) for n in lanes}, name)
    require(text.count("Zen2 IQ2_XXS rows verified") == len(lanes) * 8, name)
    for (nt, n), seq in sorted(order.items()):
        require(seq == ORDER, name)
        a = median(results[nt, n, 0, 0])
        b = median(results[nt, n, 1, 0])
        c = median(results[nt, n, 1, int(n > 1)])
        print(f"threads {threads} nt {nt} entries {n}: split {a:.3f}, XXS {b:.3f}, "
              f"selected schedule {c:.3f} us ({100 * (c/a-1):+.2f}%)")


def bulk(name, experts):
    text = read(name)
    require(text.count("bit-identical") == 48, name)
    rates = defaultdict(list)
    order = defaultdict(list)
    for line in text.splitlines():
        if line.startswith("switch="):
            flag, threads = map(int, re.findall(r"\d+", line))
            order[threads].append(flag)
        if "mode own" in line:
            require(f"threads {threads}: {experts} experts" in line, name)
            rates[threads, flag].append(float(line.split(" = ")[1].split()[0]))
    for threads in (1, 8):
        require(order[threads] == ORDER, name)
        require(all(len(rates[threads, v]) == 4 for v in (0, 1)), name)
        a, b = [median(rates[threads, v]) for v in (0, 1)]
        print(f"{name} threads {threads}: {a:.2f} -> {b:.2f} GB/s ({100 * (b/a-1):+.2f}%)")


def reduction():
    text = read("lanesum")
    require(read("lanesum-check").count("exact 384 mixed windows") == 10, "host correctness")
    groups = defaultdict(list)
    for line in text.splitlines():
        if line.endswith("%"):
            t, n, it, a, b, delta = line.split()
            change = 100 * (float(b) / float(a) - 1)
            require(int(it) > 0 and abs(float(delta[:-1]) - change) < .1, line)
            groups[int(t), int(n)].append(change)
    require(set(groups) == {(t, n) for t in (1, 2, 8, 16) for n in range(1, 9)}, "sum shapes")
    require(all(len(v) == 4 for v in groups.values()), "sum build matrix")
    changes = [x for group in groups.values() for x in group]
    print(f"RAM reduction time, 128 cases: median {median(changes):+.2f}% "
          f"(range {min(changes):+.2f}% to {max(changes):+.2f}%)")



def check_xs():
    sizes = {1, 2, 3, 4, 5, 6, 7, 8, 16, 33, 64}
    for suffix in ("", "-clang"):
        data = read("xs-check" + suffix)
        require(data.count("bit-identical") == 58 and "DIFFERENT" not in data, suffix)
        require(set(re.findall(r"^rows=(\S+) type=(\d+)$", data, re.M)) ==
                {(mode, ty) for mode in ("0", "1", "11", "16", "17", "16,17")
                 for ty in ("16", "17")}, suffix)
        require(set(re.findall(r"^integrated=(\d+) nt=(\d+)$", data, re.M)) ==
                {(ty, str(nt)) for ty in ("16", "17") for nt in sizes}, suffix)
        for case in data.split("integrated=")[1:]:
            ty, nt = map(int, re.findall(r"\d+", case.splitlines()[0]))
            require(f"lane=2 nt={nt} threads=8" in case and "bit-identical" in case, case)
            kernel = "Zen2 IQ2_XXS" if ty == 16 and nt <= 2 else "strata_quant"
            active = f"CPU lane type {ty}: {kernel} rows verified" in case
            require(active == (ty == 16 or nt <= 6), case)
    for run in ("xs", "xs-confirm", "xs-wide"):
        for workers in (1, 8):
            name = f"{run}-{workers}"
            data = read(name)
            times = defaultdict(list)
            order = defaultdict(list)
            require(data.count("bit-identical") == 32 and "DIFFERENT" not in data, name)
            for line in data.splitlines():
                if line.startswith("rows="):
                    enabled = int(line == "rows=16,17")
                if line.startswith("lane="):
                    n, nt, threads = map(int, re.findall(r"\d+", line)[:3])
                    require(threads == workers, line)
                    order[n, nt].append(enabled)
                    times[n, nt, enabled].append(float(line.split("split=")[1].split()[0]))
            cases = ([(2, nt) for nt in (3, 4, 5, 6)] if run == "xs-wide" else
                     [(n, nt) for nt in (1, 2) for n in (1, 2)])
            deltas = []
            for n, nt in cases:
                require(order[n, nt] == ORDER, name)
                a, b = [median(times[n, nt, f]) for f in (0, 1)]
                deltas.append(round(100 * (b/a - 1), 2))
            print(name, "split time change (%)", deltas)


if __name__ == "__main__":
    check_xs()
    for log in ("host-check", "clang-check"):
        text = read(log)
        require(text.count("bit-identical") == 65 and text.count("lane=") == 32, log)
    pool("lane-one", 1, 17, 13)
    pool("lane-final", 8, 34, 31)
    for log, n in (("host-performance", 22), ("host-large", 68), ("256-final", 22), ("768-final", 68)):
        bulk(log, n)
    reduction()
    print("All CPU records checked")
