#!/usr/bin/env python3
"""Audit the archived MI50 kernel probes. Positive percentages save time."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
from statistics import median

HERE = Path(__file__).resolve().parent
TYPES = ("IQ2_XXS", "IQ2_XS", "IQ2_S")
PACKETS = ((77, 78, 79, 80), (81, 82, 83, 84), (85, 86, 87, 88), (89, 90, 91, 92), (92, 93, 94, 95),
           (482, 488, 505, 512), (577, 599, 624, 640), (673, 682, 693, 704),
           (705, 714, 740, 768), (769, 833, 920, 1023))
MODES = ("att17_4", "qk11", "qkp4")
SLABS = {(131072, 0, 768, 1), (258968, 0, 768, 2), (258968, 2304, 768, 2)}
SLABS.update((131072 if t in (745, 710) else 258968, 2304, t, r) for t in (745, 710, 743, 741) for r in (1, 2))
GROUPS = ((24, 25), (24, 33, 39, 48, 56, 64, 78, 95), (96, 110, 128, 152, 193, 247, 319, 384),
          (24, 39, 110, 152, 247, 457, 610, 762), (481, 482, 610, 762), (1024, 1024, 1024),
          (25, 95, 247, 762, 1024))
DELAYS = (15, 40, 60, 100, 250, 500)
BIG = ((0, 0, 768, 1), (0, 0, 768, 2), (8192, 0, 768, 1), (14000, 0, 768, 2),
       (5120, 0, 768, 0), (16000, 1, 753, 1), (131072, 0, 3072, 1), (131072, 0, 3072, 2),
       (196608, 0, 3047, 2), (258968, 0, 3072, 2), (131072, 0, 3072, 0))
BIG_MODES = ("att14", "att17", "g8_t512_b2_s16", "g8_t512_b2_p4", "g8_t256_b2_s15",
             "g8_t256_b4_s15", "g16_t512_b2_s15", "g4_t256_b2_s15")
NUM = r"([+-]?\d+\.\d+)"
SCORES = rf" median_pct={NUM} abba_pct={NUM} baab_pct={NUM} min_pct={NUM}"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def stats(values):
    xs = list(values)
    return dict(n=len(xs), median=median(xs), minimum=min(xs), maximum=max(xs),
                positive=sum(x > 0 for x in xs))


class Log:
    def __init__(self, path):
        self.lines = path.read_text(encoding="utf-8").splitlines()
        self.pos = 0

    def take(self, pattern):
        self.pos += 1
        check(self.pos <= len(self.lines), f"missing line {self.pos}")
        m = re.fullmatch(pattern, self.lines[self.pos-1])
        check(m, f"unexpected record at line {self.pos}")
        return m.groups()

    def literal(self, text):
        self.take(re.escape(text))

    def trial(self, pattern):
        return self.scores(self.take(pattern))

    def scores(self, values):
        base, alt, *scores = map(float, values)
        check(all(map(math.isfinite, (base, alt, *scores))) and min(base, alt) > 0 and
              max(scores) < 100 and (len(scores) == 2 or scores[-1] == min(scores)),
              f"invalid timing or paired minimum at line {self.pos}")
        ratio = 100*(1-alt/base)
        check(math.isfinite(ratio), "invalid median ratio")
        return (*scores, ratio)


def paired(rows):
    return dict(saved_pct=stats(x[0] for x in rows), median_ratio_pct=stats(x[4] for x in rows),
                abba_pct=stats(x[1] for x in rows),
                baab_pct=stats(x[2] for x in rows), both_positive=sum(min(x[1:3]) > 0 for x in rows),
                worst_round_pct=min(x[3] for x in rows))


def fat(log, gpu):
    seed = {1: 1214, 2: 5417}[gpu]
    seed2 = seed ^ 0x9e3779b9
    log.literal(f"fat17l device={gpu} arch=gfx906 rocblas=5.6.0.8d1ae90eff7 hipblas=3.6.0 "
                f"seed={seed} seed2={seed2} limit=10 FAT17=5 packet=4")
    rows = defaultdict(list)
    for typ in TYPES:
        for key in (seed, seed2):
            for j, packet in enumerate(PACKETS):
                ns = ",".join(map(str, packet))
                solution = -605559662 if j < 5 else (-605559682 if j == 8 else -605559681)
                log.literal(f"parity type={typ} ns={ns} seed={key} id={solution} rows=0 down=0 exact=1 guards=0")
                if key == seed2:
                    v = log.trial(rf"trial type={typ} phase=gu ns={ns} mode=id id={solution} rounds=4 seeds=2 "
                                  rf"guards=0 base_packet_ms={NUM} candidate_packet_ms={NUM}" + SCORES)
                    # Four round savings have a known sum, middle pair and minimum.
                    mid, a, b, low, _ = v
                    high = 2*(a+b)-2*mid-low
                    check(mid-.004 <= high < 100.004, "inconsistent four-round summary")
                    size = "77-95" if j < 5 else "wide"
                    for name in (size, f"{size}/{typ}", f"solution {solution}"):
                        rows[name].append(v)
    seconds = float(log.take("done elapsed_s="+NUM)[0])
    check(math.isfinite(seconds) and seconds > 0, "invalid elapsed time")
    return dict(packets=10, distinct_n=len(set().union(*PACKETS)), parity_packets=60, timed=30,
                groups={k: paired(v) for k, v in rows.items()})


def att(log, gpu):
    log.literal(f"gfx906:sramecc+:xnack- GPU{gpu} sm=60, att17l ABBA/BAAB x 3, "
                "microseconds per slab, slab=768 bytes=297665152")
    for mode, vgpr, blocks in (("att17_3", 125, 2), ("att17_4", 73, 3), ("qkp4", 63, 4)):
        log.literal(f"res {mode} vgpr={vgpr} lds=10272 private=0 blocks={blocks}")
    todo = {(mode, shape) for mode in MODES for shape in SLABS}
    rows = defaultdict(list)
    for _ in range(len(todo)):
        key = log.take(r"trial p0=(\d+) t0=(\d+) T=(\d+) R=(\d+) name=(\w+) "
                       rf"base_us={NUM} candidate_us={NUM}"+SCORES+r" exact=(\d+) guards=0")
        shape, mode = tuple(map(int, key[:4])), key[4]
        check((mode, shape) in todo, f"unknown or duplicate slab at line {log.pos}")
        todo.remove((mode, shape))
        check(int(key[-1]) == shape[2]*64*512, "incorrect exact count")
        v = log.scores(key[5:-1])
        mid, a, b, low, _ = v
        # Six sorted savings, with x1=low and x3+x4=2*mid. Allow print rounding.
        check(2*low+4*mid-.007 <= 3*(a+b) <= low+3*mid+200.007, "impossible six-round summary")
        rows[mode].append(v)
    log.literal("exact 31 guarded cases per mode")
    return dict(guarded_per_mode=31, shapes=11, timed=33,
                groups={k: paired(v) for k, v in rows.items()})


def fatq(log, gpu):
    log.literal(f"gpu17q gpu={gpu} mode=3 moe17m=0 fat17=3 f16=0")
    rows = defaultdict(list)
    for typ in (16, 17, 22):
        for j in (0, 1):
            seed = 1214 + 17017*gpu + 933791*j
            for i, group in enumerate(GROUPS):
                values = log.trial(rf"trial gpu={gpu} mode=3 t={typ} seed={seed} group={i} count={len(group)} "
                                   rf"rows={sum(group)} exact=25 guards=0 base_ms={NUM} alt_ms={NUM} "
                                   rf"abba_pct={NUM} baab_pct={NUM}")
                for label in ("all", f"group {i}", f"type {typ}"):
                    rows[label].append(values)
    log.literal(f"PASS gpu17q gpu={gpu} mode=3 cases=42 refused=0 guards=0")
    return dict(shapes=7, timed=42, comparisons=42*25, groups={
        k: dict(abba_pct=stats(x[0] for x in v), baab_pct=stats(x[1] for x in v),
                median_ratio_pct=stats(x[2] for x in v),
                both_positive=sum(min(x[:2]) > 0 for x in v)) for k, v in rows.items()})


def wait(log, gpu):
    seed = {1: 1214, 3: 5417}[gpu]
    log.literal(f"gfx906:sramecc+:xnack- GPU={gpu} seed={seed} Q3_K down17+wait13+post, T=1 "
                "production down tile + waiter, ready ABBA 9x32 and delayed ABBA 15x1")
    rows, detail = defaultdict(list), []
    for mask, cpu in ((31, 0), (21, 1), (15, 1), (0, 0)):
        for delay in ((*DELAYS, 0) if cpu else (0,)):
            if delay:
                prefix = (rf"T=1 masks={mask} host_delay_target_us={delay} publish_overshoot_us={NUM} "
                          rf"old_us={NUM} new_us={NUM}")
                rounds = 15
            else:
                prefix = (rf"T=1 masks={mask},-1 shared_picks=0 cpu={cpu},-1 mode=poll_copy "
                          rf"stagepack_us={NUM} test_us={NUM}")
                rounds = 9
            *timing, hits = log.take(prefix+rf" paired_saved_us={NUM} wins=(\d+)/{rounds}")
            *extra, base, test, saved = map(float, timing)
            wins = int(hits)
            check(all(math.isfinite(float(x)) for x in timing) and min(base, test) > 0 and
                  (not extra or extra[0] >= 0) and wins <= rounds and
                  (saved == 0 or (saved > 0) == (wins > rounds//2)), "invalid wait timing or wins")
            pct = 100*saved/base
            check(math.isfinite(pct) and pct < 100, "invalid normalized savings")
            labels = ("ready",) if not delay else ("delayed", f"delay {delay} us", f"delayed mask {mask}")
            for label in labels:
                rows[label].append((pct, 100*(1-test/base)))
            detail.append(dict(mask=mask, target_us=delay, overshoot_us=extra[0] if delay else None,
                               control_us=base, test_us=test, paired_saved_us=saved, normalized_pct=pct,
                               wins=wins, rounds=rounds))
    log.literal("PASS T=1 ready=80 delayed=48 guards+parts+outputs+flags+copied_bytes")
    return dict(ready_checks=80, delayed_checks=48, timed=16,
                groups={k: dict(normalized_pct=stats(x[0] for x in v), median_ratio_pct=stats(x[1] for x in v))
                        for k, v in rows.items()}, detail=detail)


def large(log, gpu):
    log.literal(f"gfx906:sramecc+:xnack- GPU{gpu} sm=60, 5 x 2 chunks, microseconds per chunk, slab=768 bytes=226886144")
    rows = defaultdict(list)
    for shape in BIG:
        prefix = " ".join(map(str, shape))
        for mode in BIG_MODES:
            mid, low, high, delta = map(float, log.take(
                rf"{prefix} {mode} {NUM} {NUM} {NUM} {NUM}% exact={shape[2]*64*512}"))
            check(all(map(math.isfinite, (mid, low, high, delta))) and 0 < low <= mid <= high, "bad chunk times")
            if mode == "att14":
                control = mid
            # The emitter prints extra time, rounded to 0.01 percentage points.
            pct = 100*(1-mid/control)
            check(abs(pct+delta) <= .0052, "wrong att14 comparison")
            if mode != "att14":
                rows[mode].append(pct)
    log.literal("exact 30 guarded cases per mode")
    return dict(guarded_per_mode=30, shapes=11, timed_including_controls=88,
                groups={k: dict(median_ratio_pct=stats(v)) for k, v in rows.items()})


PROBES = {"fat17l": (fat, (1, 2)), "att17l": (att, (1, 2)), "fat17q": (fatq, (1, 3)),
          "waitdnprod17": (wait, (1, 3)), "att17large": (large, (1,))}


def audit(path, family, gpu):
    parse, allowed = PROBES[family]
    check(gpu in allowed, "unexpected device")
    log = Log(path)
    try:
        result = parse(log, gpu)
        check(log.pos == len(log.lines), "extra records")
    except ValueError as exc:
        raise ValueError(f"{path.name} line {log.pos}, {exc}") from exc
    return result


def report(root):
    out = {}
    for family, (_, devices) in PROBES.items():
        for gpu in devices:
            path = root / f"p17-{family}-{gpu}.log"
            if family == "att17large" and not path.exists():
                continue
            out[path.name] = audit(path, family, gpu)
    return out


def table(out):
    print("| Probe | GPU | Group | Measure | n | Median % | Min % | Max % | Positive |")
    print("|---|---:|---|---|---:|---:|---:|---:|---:|")
    for filename, result in out.items():
        _, family, card = Path(filename).stem.split("-")
        for group, metrics in result["groups"].items():
            for measure, row in metrics.items():
                if isinstance(row, dict):
                    print(f"| {family} | {card} | {group} | {measure} | {row['n']} | "
                          f"{row['median']:+.3f} | {row['minimum']:+.3f} | {row['maximum']:+.3f} | {row['positive']} |")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE)
    p.add_argument("--table", action="store_true")
    args = p.parse_args()
    try:
        data = report(args.root)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    if args.table:
        table(data)
    else:
        print(json.dumps(data, indent=2, allow_nan=False))
