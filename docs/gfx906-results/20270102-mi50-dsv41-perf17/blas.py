#!/usr/bin/env python3
"""Audit mi50_fat17 GEMM logs for the three ds4_fat17.hpp dispatch ranges.

python3 blas.py [--root DIR] [--repeat]
The four e logs are always required. --repeat also requires all three v logs.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import re
from statistics import median
import sys


DOWN, GATE, LARGE = -605559675, -605559662, -605559681
SWEEP = (24, 27, 32, 40, 47, 48, 53, 64, 96, 112, 127, 128, 152, 153, 154, 192,
         256, 320, 457, 480, 500, 511, 512, 762, 768, 1024)
# suffix, GPU, input seed, timed launches, warmups, shapes, n, requested solution
PRIMARY = (
    ("e", 0, 37, 0, 0, "down", range(24, 512), DOWN),
    ("e", 1, 139, 9, 2, "gateup", range(24, 49), GATE),
    ("e", 2, 211, 11, 2, "gateup", (1024,), LARGE),
    ("e", 3, 15, 7, 1, "gateup,down", SWEEP, None),
)
REPEAT = (
    ("v", 0, 719, 7, 3, "gateup", range(24, 65), GATE),
    ("v", 1, 57, 15, 3, "gateup", (1024,), LARGE),
    ("v", 2, 2909, 0, 0, "down", range(24, 482), DOWN),
)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def dispatched(shape, n):
    if shape == "down" and 24 <= n <= 481:
        return DOWN
    if shape == "gateup" and 24 <= n <= 48:
        return GATE
    if shape == "gateup" and n == 1024:
        return LARGE
    return None


def timing(text, decimals=6):
    require(re.fullmatch(r"[0-9]{1,10}\.[0-9]{%d}" % decimals, text) and float(text) > 0,
            f"invalid timing or gain {text!r}")
    return float(text)


def solution_count(shape, n):
    # Counts in this archived build, only for the n values in the manifest.
    # The gate/up sweep jumps directly from 256 to 320 and then to 457.
    if n == 1024:
        return 59
    if n in (762, 768):
        return 61
    if shape == "down":
        return 93 if n < 235 else 83 if n < 328 else 73
    return 93 if n <= 256 else 83 if n == 320 else 73


def audit(lines, suffix, gpu, seed, reps, warmups, shapes, rows, requested):
    # Consume the exact sequence. A duplicate case, missing candidate or
    # unexpected warning must not be hidden by overwriting a dictionary entry.
    cursor = 0

    def read(kind, extra="", **expected):
        nonlocal cursor
        require(cursor < len(lines), f"truncated before {kind}")
        words = lines[cursor].split()
        cursor += 1
        require(words and words[0] == kind, f"line {cursor} expected {kind}")
        fields = {}
        for token in words[1:]:
            key, eq, value = token.partition("=")
            require(eq and value and key not in fields, f"line {cursor} bad or repeated {key}")
            fields[key] = value
        for k, v in expected.items():
            require(fields.pop(k, None) == str(v), f"line {cursor} unexpected {k}")
        if extra is not None:
            require(set(fields) == set(extra.split()), f"line {cursor} expected fields {extra!r}")
        return fields

    read("meta", device=gpu, arch="gfx906", prod_api="hipblas", hipblas="3.6.0",
         rocblas="5.6.0.8d1ae90eff7", hip_runtime=71526333, hip_driver=71526333,
         reps=reps, warmups=warmups, shapes=shapes, n=",".join(map(str, rows)),
         seed=seed, check_only=int(not reps))
    cases = exact = mismatch = with_exact = 0
    gains = defaultdict(list)
    enumerations = {}
    extension = []
    for shape in shapes.split(","):
        m, k = (5120, 2304) if shape == "down" else (4608, 5120)
        for n in rows:
            cases += 1
            tag = f"{shape} n={n}"
            row = read("case", "solutions selected" + (" default_ms" if reps else ""),
                       shape=shape, m=m, k=k, n=n, dispatch_match=1 if reps else "skipped")
            count = solution_count(shape, n)
            selected = 1 if requested is not None else count
            require(row["solutions"] == str(count) and row["selected"] == str(selected), f"{tag} incomplete selection")
            baseline = timing(row["default_ms"]) if reps else None
            ids, valid = set(), {}
            for _ in range(selected):
                result = read("solution", None, shape=shape, n=n)
                ident = int(result["id"])
                require(-(1 << 31) <= ident < 0 and str(ident) == result["id"] and ident not in ids,
                        f"{tag} invalid or duplicate signed ID {ident}")
                require(requested is None or requested == ident, f"{tag} unexpected solution {ident}")
                ids.add(ident)
                if result["status"] == "mismatch":
                    require(set(result) == {"id", "status", "first_diff"} and
                            0 <= int(result["first_diff"]) < m*n, f"{tag} invalid mismatch")
                    mismatch += 1
                    continue
                keys = {"id", "status", "ms", "gain"} if reps else {"id", "status"}
                require(result["status"] == "exact" and set(result) == keys, f"{tag} rejected solution {ident}")
                exact += 1
                if reps:
                    ms, gain = timing(result["ms"]), timing(result["gain"], 3)
                    # default_ms and ms are rounded to 1e-6 ms, gain to 1e-3.
                    tol = 0.0000005*(1+gain) + 0.0005*(ms+0.0000005)
                    require(abs(baseline - gain*ms) <= tol, f"{tag} inconsistent gain for {ident}")
                    if dispatched(shape, n) == ident:
                        gains[ident].append(baseline/ms)
                valid[ident] = result

            if requested is None:
                require(enumerations.setdefault(count, ids) == ids, f"{tag} inconsistent enumeration")
            target = dispatched(shape, n)
            if target is not None:
                require(target in valid, f"{tag} expected exact solution {target}")
            if shape == "down" and 482 <= n <= 511:
                require(DOWN in ids and DOWN not in valid, f"{tag} expected mismatch for {DOWN}")
            if suffix == "v" and gpu == 0 and n > 48:
                extension.append(GATE in valid)
            with_exact += bool(valid)
            if not reps:
                read("check", shape=shape, n=n, exact=len(valid), missing=0,
                     status="pass" if valid else "reject")
            elif valid:
                best = read("best", "solution ms gain", shape=shape, n=n, default_ms=row["default_ms"])
                winner = valid[int(best["solution"])]
                require(best["solution"] == winner["id"] and best["gain"] == winner["gain"]
                        and best["ms"] == winner["ms"]
                        and float(best["ms"]) == min(float(v["ms"]) for v in valid.values()),
                        f"{tag} incorrect best solution")
            else:
                read("best", shape=shape, n=n, solution="none", default_ms=row["default_ms"])

    read("summary", cases=cases, solutions=exact+mismatch, exact=exact, mismatch=mismatch,
         guard_rejected=0, errors=0, cases_with_exact=with_exact)
    require(cursor == len(lines), "extra records after summary")
    if requested is None:
        require((cases, exact, mismatch, with_exact) == (52, 418, 3992, 52), "incomplete exploratory sweep")
    span = str(rows[0]) if len(rows) == 1 else f"{rows[0]}..{rows[-1]}"
    scope = "exploratory" if requested is None else f"{shapes} n={span} id={requested}"
    report = [f"GPU{gpu} seed={seed} {scope}  exact={exact}/{exact+mismatch} mismatch={mismatch}"]
    if not reps:
        report[0] += "  untimed"
    if mismatch and requested == DOWN:
        report[0] += "  482..511 rejected as expected"
    if extension:
        report[0] += f"  49..64 exploratory exact={sum(extension)}/16"
    for ident, ratios in gains.items():
        stat = (f"{ratios[0]:.3f}x" if len(ratios) == 1 else
                f"min/median/max {min(ratios):.3f}/{median(ratios):.3f}/{max(ratios):.3f}x")
        report.append(f"  dispatched id={ident} timed_n={len(ratios)} default/candidate {stat}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--repeat", action="store_true", help="also check independent GPU/seed repeats")
    args = parser.parse_args()
    report = []
    for spec in PRIMARY + (REPEAT if args.repeat else ()):
        file = args.root / f"p17-fat17{spec[0]}-{spec[1]}.log"
        try:
            report.extend(audit(file.read_text(encoding="utf-8").splitlines(), *spec))
        except (OSError, ValueError, KeyError) as exc:
            print(f"FAIL {file.name} ({exc})", file=sys.stderr)
            return 1
    print("GEMM microbenchmarks only. End-to-end performance was not measured here.")
    print(*report, sep="\n")
    print("PASS gfx906 rocBLAS 5.6.0.8d1ae90eff7, zero guard rejections and API errors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
