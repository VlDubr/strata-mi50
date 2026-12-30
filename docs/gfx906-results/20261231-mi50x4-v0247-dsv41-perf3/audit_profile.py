#!/usr/bin/env python3
"""Estimate placement drift from private 1214 snapshots. No server access or writes."""
import argparse
from pathlib import Path
from calibrate import E, LAYERS, PACK, diff, misses, norm, read


def residents(profile, sizes):
    from calibrate import BUDGET, WIDTH

    result = set()
    for g, room in enumerate(BUDGET):
        lo = g * WIDTH * E
        for k in sorted(range(lo, lo + WIDTH * E), key=lambda k: -profile[k] / sizes[k // E]):
            if sizes[k // E] <= room:
                room -= sizes[k // E]
                result.add(k)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current", type=Path, default=PACK / "expert-profile-perf3.bin")
    parser.add_argument("--initial", type=Path, default=Path("profile-balanced.bin"))
    parser.add_argument("--history", type=Path, default=Path("profile-v1.bin"))
    parser.add_argument("--after-control", type=Path, default=Path("profile-beforetrain.bin"))
    args = parser.parse_args()
    rows = [line.split() for line in Path("types.txt").read_text().splitlines()]
    if [int(r[0]) for r in rows] != list(range(LAYERS)):
        raise ValueError("Wrong layer layout")
    sizes = [2 * int(r[2]) + int(r[4]) for r in rows]
    history, initial, current = (read(p) for p in (args.history, args.initial, args.current))
    control = diff(read(args.after_control), history)
    delta = diff(current, initial)
    print("Routed tokens since initial snapshot:", sum(delta[:E]) // 5)
    print("Estimated CPU picks per 200 at rounded budgets. Last column uses the same data as the updated profile.")
    print("placement     historical  control  since-start")
    for name, profile in (("original", history), ("initial", initial), ("on-restart", current)):
        p = norm(profile)
        estimates = [misses(p, norm(test), sizes) for test in (history, control, delta)]
        print(f"{name:12s}", *(f"{v:9.3f}" for v in estimates))
    old, new = (residents(norm(c), sizes) for c in (initial, current))
    print("Estimated changes on restart:", len(old - new), "evictions,", len(new - old), "additions")


if __name__ == "__main__":
    main()
