#!/usr/bin/env python3
"""Check a captured mi50_cpu12.sh run and report median complete-group times."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import re
from statistics import median


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def report(path):
    data = Path(path).read_text(encoding="utf-8")
    require("DIFFERENT" not in data and "not used" not in data, "ggml check failed")
    marker = "CPU lane type 11: AVX2 Q3_K pair rows verified"
    bulk, *runs = re.split(r"^pair=", data, flags=re.M)
    direct = list(re.finditer(r"^type 11 nt (\d+) threads (\d+): .*?\((\d+) rows\)\n"
                              r".*?\n  results: 0 of (\d+) differ in bits, .*?\n.*?\nOK$",
                              bulk, re.M))
    require(len(direct) == 3, "missing direct Q3_K result")
    threads = int(direct[0][2])
    last = 0
    for nt, case in enumerate(direct, 1):
        require(int(case[1]) == nt and int(case[2]) == threads and
                int(case[3]) > 0 and int(case[4]) == nt * int(case[3]), "direct Q3_K coverage")
        require(bulk[last:case.start()].count(marker) == int(nt == 2), "unexpected Q3_K selection")
        last = case.end()

    times = defaultdict(list)
    cases = [(sw, ty, n) for sw in (0, 1, 1, 0, 1, 0, 0, 1) for ty in (16, 17) for n in (1, 2, 4)]
    require(len(runs) == len(cases), "incomplete expert sweep")
    counts = {}
    repeats = set()
    for trial, (sw, ty, n) in zip(runs, cases):
        require(trial.startswith(f"{sw} type={ty}\n"), "incorrect switch order")
        require(trial.count(marker) == sw and f"CPU lane type {ty}: " in trial, "wrong CPU kernels")
        timing = re.findall(r"^lane=(\d+) nt=2 threads=(\d+) groups=(\d+) reps=(\d+) "
                            r"split=([\d.]+) us pipeline=([\d.]+) us bit-identical$", trial, re.M)
        require(len(timing) == 1, "missing or duplicate sample")
        lane, workers, groups, reps, split, pipeline = timing[0]
        require(int(lane) == n and int(workers) == threads and int(groups) > 0 and int(reps) > 0,
                "unexpected expert geometry")
        require(counts.setdefault((ty, n), groups) == groups, "different groups per pass")
        repeats.add(reps)
        # Match the production schedule, including the single-entry fallback.
        elapsed = float(split if n == 1 else pipeline)
        require(elapsed > 0, "invalid elapsed time")
        times[ty, n, sw].append(elapsed)
    require(len(repeats) == 1, "different repetition counts")
    for ty in (16, 17):
        for n in (1, 2, 4):
            old, new = (median(times[ty, n, sw]) for sw in (0, 1))
            print(f"threads={threads} type={ty} entries={n} {old:.3f} -> {new:.3f} us "
                  f"({100 * (new / old - 1):+.2f}%)")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    for path in parser.parse_args().logs:
        report(path)
