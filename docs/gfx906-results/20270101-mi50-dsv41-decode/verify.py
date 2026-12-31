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


if __name__ == "__main__":
    for log in ("host-check", "clang-check"):
        text = read(log)
        require(text.count("bit-identical") == 65 and text.count("lane=") == 32, log)
    pool("lane-one", 1, 17, 13)
    pool("lane-final", 8, 34, 31)
    for log, n in (("host-performance", 22), ("host-large", 68), ("256-final", 22), ("768-final", 68)):
        bulk(log, n)
    reduction()
    print("All CPU records checked")
