#!/usr/bin/env python3
"""Check published gfx906 microprobe transcripts. No model or GPU required."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import re
from statistics import median

HERE = Path(__file__).resolve().parent
CARDS = set(range(4))
TYPES = {16: "IQ2_XXS", 17: "IQ2_XS", 22: "IQ2_S"}
ROWS = (24, 39, 95, 110, 247, 457, 762, 1024)
MODES = ("128x1u1", "128x1u5", "256x1u5", "128x2u1", "64x2u5")
# Frozen candidate choices for nj = 2, 3, 4. Never reselect on new devices.
PICKS = {1: ("64x2u5", "256x1u5", "64x2u5"),
         2: ("64x2u5", "128x1u5", "64x2u5"),
         4: ("128x1u1", "64x2u5", "64x2u5"),
         8: ("128x1u1", "128x2u1", "128x2u1")}
US = r"([0-9]{1,14}\.[0-9]{5})"
ORDER = r"(-?[0-9]{1,19}\.[0-9]{4})"


@dataclass(frozen=True)
class Timing:
    base: float
    alt: float
    orders: tuple = ()

    @property
    def pct(self):
        return 100 * (1 - self.alt / self.base)

    @property
    def floor(self):
        return min((self.pct,) + self.orders)


def expect(ok, why):
    if not ok:
        raise ValueError(why)


def match(line, pattern, number):
    m = re.fullmatch(pattern, line)
    expect(m, f"line {number} unexpected record or shape")
    return m.groups()


def moe(lines, gpu):
    expect(len(lines) == 25, "expected 24 MOE timings and PASS")
    result = {}
    for typ in TYPES:
        for n in ROWS:
            i = len(result)
            a, b, pct = map(float, match(lines[i],
                rf"gpu={gpu} type={typ} n={n} base_us=(\d{{1,12}}\.\d{{3}}) "
                r"fused_us=(\d{1,12}\.\d{3}) saving_pct=([+-]\d{1,18}\.\d{2})", i+1))
            expect(min(a, b) > 0, f"line {i+1} nonpositive duration")
            # Printed times rounded to .001 us, savings to .01 pp. Account
            # for the three binary32 operations in 100.f*(a-b)/a.
            u = .0005
            low = 100 * (1 - (b+u)/(a-u))
            high = 100 * (1 - (b-u)/(a+u))
            slack = .005 + 3e-7 * max(1, abs(low), abs(high))
            expect(low-slack <= pct <= high+slack and pct <= 100,
                   f"line {i+1} inconsistent saving_pct")
            result[typ,n] = Timing(a,b)
    expect(lines[-1] == f"PASS moe17m gfx906 gpu={gpu} exact=48/48", "MOE parity trailer")
    return result


def shapes():
    yield "wqa_fp16", 0, 1
    yield "wkv_fp16", 0, 1
    for nj in (2,3,4):
        for t in (1,2,4,8):
            for name in MODES[:-1] if t == 8 else MODES:
                yield name, t, nj


def q8(lines, gpu, extra=False):
    expect(len(lines) == (2 if extra else 120), "wrong Q8 record count")
    # The parity-only W replay inherits R's header. Its footer is distinct.
    flag, = match(lines[0], rf"q8v17r gpu={gpu} q8proj=([0-3]) bytes=9748480", 1)
    if extra:
        expect(lines[1] == f"PASS q8v17w gpu={gpu} q8proj={flag} groups=90 paths=4 dequant=16 guards=0",
               "W parity or guards")
        return int(flag), {}
    result = {}
    for start in (1214,935101):
        seed = start + gpu*17017
        for name,t,nj in shapes():
            i = len(result) + 1
            a,b,abba,baab = map(float, match(lines[i],
                rf"timing what={name} T={t} nj={nj} seed={seed} base_us={US} alt_us={US} "
                rf"abba_pct={ORDER} baab_pct={ORDER}", i+1))
            expect(min(a,b)>0 and max(abba,baab)<100, f"line {i+1} invalid duration or order")
            # The order medians are not derivable from the two arm medians.
            result[name,t,nj,seed] = Timing(a,b,(abba,baab))
    expect(len(result)==118 and
           lines[-1]==f"PASS q8v17r gpu={gpu} q8proj={flag} timings=118 guards=0",
           "R coverage, parity or guards")
    return int(flag), result


def load(root, require_all=False, require_w=False):
    tables = {"moe17m":{}, "q8v17r":{}, "q8v17w":{}}
    for tag, table in tables.items():
        for path in sorted(root.glob(f"p17-{tag}-*.log")):
            m = re.fullmatch(rf"p17-{tag}-([0-3])\.log",path.name)
            expect(m, f"unexpected {tag} log name")
            g = int(m[1])
            try:
                lines = path.read_text(encoding="ascii").splitlines()
                if tag == "moe17m":
                    table[g] = moe(lines,g)
                else:
                    flag,table[g] = q8(lines,g,tag=="q8v17w")
                    expect(flag==3, "published baseline requires q8proj=3")
            except (ValueError,OSError) as exc:
                raise ValueError(f"{path.name} {exc}") from exc
    expect(tables["moe17m"].keys()==CARDS,"need all four MOE logs")
    expect((CARDS if require_all else {0,2}) <= tables["q8v17r"].keys(), "missing required Q8 R GPU")
    if require_w:
        expect(tables["q8v17w"].keys()==CARDS, "need all four Q8 W logs")
    return tables


def summary(label, data):
    pct = [r.pct for r in data]
    delta = [r.base-r.alt for r in data]
    print(f"{label} n={len(data)} pct_min={min(pct):+.3f} pct_med={median(pct):+.3f} "
          f"us_min={min(delta):+.4f} us_med={median(delta):+.4f}", end="")
    if data[0].orders:
        print(f" order_floor={min(r.floor for r in data):+.3f} "
              f"abba_med={median(r.orders[0] for r in data):+.3f} "
              f"baab_med={median(r.orders[1] for r in data):+.3f}",end="")
    print()


def report(tables, all_modes=False):
    for tag, table in tables.items():
        missing = sorted(CARDS-table.keys())
        print(f"{tag} validated={sorted(table)} missing={missing}")
    mm = tables["moe17m"]
    print("MOE exact=48/48 per GPU, guards passed. Times cover seed 17017 only.")
    summary("MOE all",[r for v in mm.values() for r in v.values()])
    for typ,name in TYPES.items():
        summary(name,[v[typ,n] for v in mm.values() for n in ROWS])
    for n in ROWS:
        summary(f"MOE rows={n}",[v[typ,n] for v in mm.values() for typ in TYPES])
    for gpu, cases in mm.items():
        summary(f"MOE GPU{gpu}",list(cases.values()))
    print("Q8 R q8proj=3 parity and guards passed on listed GPUs. W is parity only.")
    qr = tables["q8v17r"]
    groups = {}
    for results in qr.values():
        for (name,t,nj,seed), row in results.items():
            groups.setdefault((name,t,nj),[]).append(row)
    for (name,t,nj), data in groups.items():
        picked = not t or name==PICKS[t][nj-2]
        if picked or all_modes:
            tag = "candidate" if picked else "other"
            summary(f"Q8 {tag} {name} T={t} nj={nj}",data)
    print("Descriptive microseconds and percent saved per operation. No model speed estimate.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=HERE)
    parser.add_argument("--require-all",action="store_true",help="require Q8 R on all four GPUs")
    parser.add_argument("--require-w",action="store_true",help="require extra W parity on all four GPUs")
    parser.add_argument("--all-modes",action="store_true",help="show unselected Q8 modes too")
    args = parser.parse_args()
    try:
        report(load(args.root,args.require_all,args.require_w),args.all_modes)
    except ValueError as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
