#!/usr/bin/env python3
"""Check one complete nine-process cpufuse17s server run, preserving paired series."""
import argparse
from dataclasses import dataclass
from decimal import Decimal as D
from pathlib import Path
from statistics import median
import re
import sys

DEFAULT = Path(__file__).with_name("p17-cpufuse17s.log")
SEEDS = (1214, 5417, 8003)
# Recorded chronological order. Each seed has all three profiles.
RUNS = ((1214,16,0), (1214,1,0), (1214,16,300),
        (5417,16,300), (5417,1,0), (5417,16,0),
        (8003,1,0), (8003,16,0), (8003,16,300))
PROFILES = ((1, 0), (16, 0), (16, 300))
MODES = ("batch", "pipeline")
CELLS = [(f, t, mode) for f in (16, 17) for t in (1, 2) for mode in MODES]
TIME = r"([0-9]{1,10}\.[0-9]{4})"
PCT = r"(-?[0-9]{1,20}\.[0-9]{3})"
TRIAL = re.compile(
    rf"trial format=(16|17) T=([12]) mode=(batch|pipeline) parity=(4|34) "
    rf"base_us={TIME} alt_us={TIME} saved_pct={PCT} abba_pct={PCT} baab_pct={PCT} "
    rf"wins=(10|[0-9])/10 base_p95={TIME} alt_p95={TIME}")


@dataclass(frozen=True)
class Trial:
    a: D
    b: D
    saved: D
    abba: D
    baab: D
    wins: int
    pa: D
    pb: D

    def valid(self):
        if min(self.a, self.b, self.pa, self.pb) <= 0 or max(self.saved, self.abba, self.baab) > 100:
            return False
        # The printed means and percentage are independently rounded.
        u, q = D("0.00005"), D("0.0005")
        low = 100 * (1 - (self.b + u) / (self.a - u))
        high = 100 * (1 - (self.b - u) / (self.a + u))
        # Each order has five rounds. Its median fixes at least three signs.
        minimum = 3 * sum(p > 0 for p in (self.abba, self.baab))
        maximum = 10 - 3 * sum(p < 0 for p in (self.abba, self.baab))
        return low-q <= self.saved <= high+q and minimum <= self.wins <= maximum

    def issues(self, copies):
        if copies == 1:
            return [k for k, bad in (("hot_median", self.saved < -1),
                                      ("hot_tail", self.pb > D("1.05") * self.pa)) if bad]
        return [k for k, bad in (("orders", min(self.abba, self.baab) < 1),
                                  ("median", self.saved <= 0), ("wins", self.wins < 6),
                                  ("tail", self.pb > self.pa)) if bad]


def parse(text):
    lines = text.splitlines()
    n = 0
    def take(pattern):
        nonlocal n
        n += 1
        line = next(source, "")
        m = re.fullmatch(pattern, line)
        if not m:
            raise ValueError(f"line {n}: missing or unexpected record")
        return m.groups()
    source = iter(lines)
    result = {}
    controls = set()
    for seed, copies, gap in RUNS:
        mx, = take(r"cpufuse17s threads=16 available=16 rounds=10 calls=32 "
                   rf"copies={copies} seed={seed} spin_us=20000 mxcsr=([0-9a-f]{{1,4}}) gap_us={gap}")
        controls.add(int(mx,16) & 0xffc0)
        for cell in CELLS:
            f, t, mode, parity, a, b, saved, abba, baab, wins, pa, pb = take(TRIAL)
            r = Trial(*map(D, (a, b, saved, abba, baab)), int(wins), D(pa), D(pb))
            if (int(f), int(t), mode) != cell or int(parity) != 2*(copies+1) or not r.valid():
                raise ValueError(f"line {n}: inconsistent trial")
            result[copies, gap, *cell, seed] = r
        take(r"PASS cpufuse17s cases=8")
    if n != len(lines):
        raise ValueError("unexpected data after final PASS")
    if len(controls) != 1 or next(iter(controls)) & 0x6000:
        raise ValueError("inconsistent FP controls or non-nearest rounding")
    return result, next(iter(controls))


def report(rows, ctrl, rc):
    print(f"VALID 9 processes, 72 trials, MXCSR control=0x{ctrl:x}, shell_rc={rc}")
    print("A/B us = medians of 20 block means per arm; savings in %; wins per 10 rounds")
    print("p95 A/B us = 608th of 640 single calls per arm (nearest rank)")
    print("copies gap format T mode seed A/B saved ABBA BAAB wins p95_A/B check")
    decisions = {}
    for mode in MODES:
        failed = []
        for copies, gap in PROFILES:
            for f, t, which in CELLS:
                if mode != which:
                    continue
                series = [rows[copies, gap, f, t, mode, seed] for seed in SEEDS]
                for seed, r in zip(SEEDS, series):
                    issues = r.issues(copies)
                    if issues:
                        failed.append((copies,gap,f,t,seed))
                    print(copies,gap,f,t,mode,seed,f"{r.a}/{r.b}",r.saved,r.abba,r.baab,
                          f"{r.wins}/10",f"{r.pa}/{r.pb}",",".join(issues) or "ok")
                print("summary",mode,copies,gap,f,t,"seed medians: saved_pct",
                      median(r.saved for r in series),"delta_us",median(r.a-r.b for r in series),
                      "ABBA",median(r.abba for r in series),"BAAB",median(r.baab for r in series),
                      "p95 worse",sum(r.pb>r.pa for r in series),"/3")
        rotating = [v for k,v in rows.items() if k[0]==16 and k[4]==mode]
        print(mode, "worst rotating order %", min(min(r.abba,r.baab) for r in rotating),
              "worst rotating p95 change %", f"{max(100*(r.pb/r.pa-1) for r in rotating):+.3f}",
              "flagged rows",len(failed),"/36", "rotating positive",sum(r.saved>0 for r in rotating),"/24",
              "rotating both orders positive",sum(min(r.abba,r.baab)>0 for r in rotating),"/24",
              "rotating p95 worse",sum(r.pb>r.pa for r in rotating),"/24")
        decisions[mode] = not failed and rc == 0
    print("CPU_FUSE17 batch:", "ENGINE_AB_ONLY" if decisions["batch"] else "HOLD")
    print("pipeline comparator:", "MEETS_SCREEN" if decisions["pipeline"] else "HOLD")
    return decisions["batch"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=DEFAULT)
    parser.add_argument("--exit-code", type=int, help="combined status, use 0 only if all nine processes succeeded")
    parser.add_argument("--report-only", action="store_true", help="Treat a valid HOLD verdict as success")
    args = parser.parse_args()
    try:
        rows, ctrl = parse(args.file.read_text(encoding="utf-8-sig"))
    except (ValueError, OSError) as exc:
        print("INVALID", str(exc) if type(exc) is ValueError else "input unavailable", file=sys.stderr)
        return 2
    promote = report(rows, ctrl, args.exit_code)
    return 0 if promote or (args.report_only and args.exit_code == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
