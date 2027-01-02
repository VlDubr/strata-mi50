#!/usr/bin/env python3
"""Compare short MI50 Decode17 and CPU Lane17 logs from the four 10-layer stages.

python3 phases.py
python3 phases.py --detail p17f p17g
python3 phases.py --root /path/to/counters p17e p17f p17g

Use only the dedicated -short-counters.log series. The cumulative -counters.log
files can include other runs. Windows are grouped by row count, not client count.
No token or request IDs link these samples to a concurrency level.
"""
import argparse
from collections import defaultdict
from dataclasses import dataclass
import math
from pathlib import Path
import re
from statistics import median

HERE = Path(__file__).resolve().parent
GPUS = range(4)
DEC = re.compile(r"ds4 dec17 gpu=([0-3]) t=([12]) deep=([01]) since=(\d+)")
LANE = re.compile(r"ds4 lane17 window=([123]) calls=512 one=(\d+) pair=(\d+) larger=(\d+) "
                  r"picks=(\d+) ms=(\d+\.\d{3}) high=(\d+\.\d{3})")
COLS = ("engram", "hc_norm", "qa_kv", "qb_rope", "attention", "out_hc",
        "ffn_gate", "publish", "shared", "gate_up", "pcie_wait", "down",
        "reply_wait", "combine", "residual")
PAIR = re.compile(r" n(\d+)=(\d+) v\1=(\d+\.\d)")


@dataclass(frozen=True)
class Sample:
    since: int
    count: tuple
    us: tuple


def require(ok, message):
    if not ok:
        raise ValueError(message)


def parse_dec(line):
    m = DEC.match(line)
    require(m, "bad dec17 header")
    gpu, t, deep, since = map(int, m.groups())
    require(deep == 0, "deep bucket in a short log")
    # The next selected call retrieves a pending event pair, possibly
    # for another bucket. Allow one pair carried over at reset.
    require(since >= 63, "too few eligible starts")
    at = m.end()
    count, us = [], []
    while at < len(line):
        p = PAIR.match(line, at)
        require(p and int(p[1]) == len(count), "missing or misordered phase")
        i, n, v = int(p[1]), int(p[2]), float(p[3])
        require(math.isfinite(v) and (n or not v), "bad phase sum")
        require(not (t == 2 and i in (9, 10) and n), "T=2 samples grouped phases 9/10")
        count.append(n)
        us.append(v)
        at = p.end()
    require(len(count) in (13, 15) and sum(count) == 64, "invalid phase count or batch size")
    return (t, gpu), Sample(since, tuple(count), tuple(us))


def parse_lane(line):
    m = LANE.fullmatch(line)
    require(m, "bad lane17 record")
    t, one, pair, larger, picks = map(int, m.groups()[:5])
    ms, high = map(float, m.groups()[5:])
    require(one + pair + larger >= 512, "empty CPU work counted")
    require((t > 1 or not pair) and (t == 3 or not larger), "impossible group size")
    require(one + 2 * pair + 3 * larger <= picks <= one + 2 * pair + 16 * larger,
            "inconsistent CPU picks")
    require(math.isfinite(ms) and high <= ms + .001 and ms <= 512 * (high + .001),
            "inconsistent CPU time")
    return t, (one, pair, larger, picks, ms, high)


def load(path):
    events, cpu = defaultdict(list), defaultdict(list)
    widths = set()
    for no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            if "ds4 dec17 " in raw:
                key, sample = parse_dec(raw)
                widths.add(len(sample.count))
                events[key].append(sample)
            elif "ds4 lane17 " in raw:
                t, batch = parse_lane(raw)
                cpu[t].append(batch)
        except ValueError as exc:
            raise ValueError(f"{path}:{no} {exc}") from exc
    require(len(widths) == 1, f"{path} missing or mixed phase layouts")
    width = widths.pop()
    if path.name.startswith(("p17e-", "p17f-", "p17g-")):
        require(width == (13 if path.name.startswith("p17e-") else 15), "wrong phase layout for tag")
    for t in (1, 2):
        require(cpu[t], f"{path} missing CPU window {t}")
        for gpu in GPUS:
            require(events[t, gpu], f"{path} missing T={t} GPU{gpu}")
    return width, events, cpu


def columns(t, width):
    return [i for i in range(width) if t != 2 or i not in (9, 10)]


def cell(samples, i):
    n = sum(b.count[i] for b in samples)
    require(n > 0, f"unsampled phase {i}")
    return math.fsum(b.us[i] for b in samples) / n, n


def summarize(events, t, width):
    # Estimate each stage separately. Pooling GPU samples would overweight
    # GPUs whose previous pair was ready when the sampler tried again.
    cells = {(g, i): cell(events[t, g], i) for g in GPUS for i in columns(t, width)}
    stages = [sum(cells[g, i][0] for i in columns(t, width)) / 100 for g in GPUS]
    totals = [sum(cells[g, i][0] for g in GPUS) / 100 if i in columns(t, width) else 0
              for i in range(width)]
    rates = [6400 * len(events[t, g]) / sum(b.since for b in events[t, g]) for g in GPUS]
    return cells, stages, totals, rates


def lane_summary(batches):
    calls = len(batches) * 512
    one, pair, larger, picks, ms, _ = map(sum, zip(*batches))
    return (calls, picks, 100 * pair / (one + pair + larger), 1000 * ms / calls,
            1000 * ms / picks, median(b[4] * 1000 / 512 for b in batches), max(b[5] for b in batches))


def report(root, tags, detail):
    data = [(tag, *load(root / f"{tag}-short-counters.log")) for tag in tags]
    print("Estimated ms for ten layers on each GPU. Sum covers a serial 40-layer window.")
    print("tag   T  gpu0   gpu1   gpu2   gpu3     sum   0+1   2+3   4+5   6+7     8   experts   tail   2..5  8+experts"
          "   printed samples / starts (%) GPUs 0..3")
    details = []
    for t in (1, 2):
        for tag, width, events, cpu in data:
            cells, stages, v, rates = summarize(events, t, width)
            blocks = [v[0]+v[1], v[2]+v[3], v[4]+v[5], v[6]+v[7], v[8], sum(v[9:-1]), v[-1]]
            print(f"{tag:<5} {t} " + " ".join(f"{x:6.3f}" for x in stages) + f" {sum(stages):7.3f} "
                  + " ".join(f"{x:5.3f}" for x in blocks[:5]) + f" {blocks[5]:9.3f} {blocks[6]:6.3f}  "
                  + f"{sum(v[2:6]):6.3f} {sum(v[8:-1]):10.3f}  "
                  + "/".join(f"{x:.2f}" for x in rates))
            details.append((tag, t, width, cells, v))
    print("\nT=2 expert ms, E combines columns 11..13 in one interval")
    print("tag    grouped   reply_wait   combine    wait samples GPUs 0..3")
    for tag, t, width, cells, v in details:
        if t == 2:
            if width == 13:
                print(f"{tag:<6} {v[11]:6.3f} combined")
            else:
                print(f"{tag:<6} {v[11]:6.3f}      {v[12]:6.3f}    {v[13]:6.3f}    "
                      + "/".join(str(cells[g, 12][1]) for g in GPUS))
    print("\nCPU nonempty service calls only. Pair % counts entries, median uses 512-call means.")
    print("tag   T   calls   picks   pair%   us/call   us/pick   median_us   max_call_ms")
    for t in (1, 2):
        for tag, _, _, cpu in data:
            calls, picks, pair, mean, cost, mid, peak = lane_summary(cpu[t])
            print(f"{tag:<5} {t} {calls:7} {picks:7} {pair:7.2f} {mean:9.2f} {cost:9.2f} {mid:11.2f} {peak:13.3f}")
    if detail:
        for tag, t, width, cells, v in details:
            print(f"\n{tag} T={t} us per sampled layer / n by GPU, then 40-layer ms")
            for i in columns(t, width):
                name = COLS[i]
                if i == width - 1:
                    name = "residual"
                elif i == 11:
                    name = "window_experts" if t == 2 else "down"
                    if width == 13:
                        name += "+wait+combine"
                print(f"{i:02} {name:28} " + " ".join(f"{cells[g,i][0]:7.2f}/{cells[g,i][1]:3}"
                      for g in GPUS) + f" {v[i]:7.3f}")
    print("""
Markers 0+1 cover Engram and HC norm, 2+3 query/KV, 4+5 attention/output,
6+7 FFN gate and publication, 8 shared. G defers T=1 output finish across
marker 5. QKRING17 moves KV work across marker 4. QOPT17 moves wq_b
across marker 3 when enabled. Compare 2..5 and shared + experts because
shared computation can overlap the service thread.
T=2 omits 9 and 10. Grouped experts include preparation. Reply wait includes
staging or polling on device. Lane17 times cpu_experts before response reduction.
Nominal event selection 25%. A pending pair can suppress measurements.
Each bucket drops unfinished batches. Times include launch gaps and event costs.
T=2 means two rows, not necessarily two tokens emitted or eight active clients.
Pipeline overlap, handoffs, sampling and other window costs preclude deriving
wall throughput by adding or inverting these intervals.""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--detail", action="store_true")
    parser.add_argument("tags", nargs="*", default=["p17e", "p17f", "p17g"])
    args = parser.parse_args()
    try:
        report(args.root, args.tags, args.detail)
    except (OSError, ValueError) as error:
        parser.error(str(error))
