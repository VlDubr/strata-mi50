#!/usr/bin/env python3
"""Check complete chronological MI50 counter logs, one process per file.

python3 -B tiles.py p17g-cold p17h-cold
python3 -B tiles.py --bands --root /path/to/res17 p17g

First dense snapshot is cumulative unless a G log has a sibling
p17g-partial-counters.log. Only its earlier dense snapshot is reused.
Short batches advance the baseline even when they have no stage report.
For EGUNIQUE17=2, only the 768-row prefix is compacted. Untouched tail
rows are never counted as savings. dense_ext17 counts additional tiles
and products separately from the full-size dense17 series.
Times are GPU event milliseconds. Engram covers layers 1 and 14. Its gemm
column includes reconstruction on the first slab only. 'more' includes all
later slabs. GEMM A/B samples are separate routed-expert operations. The
probe already weights both estimates by the number of calls at each matched
n. Savings are per layer per interior chunk on one GPU, never wall time.
"""
import argparse
from collections import Counter
import math
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
GPUS = range(4)
EG = {0: 1, 1: 14}
FULL = {"query", "engram_tiles", "engram_refused", "wqa", "wkv"}
EXTRA = {"query_tail", "eg_tail", "wqa_tail", "wkv_tail"}
TAILS = {745, 710, 743, 741, 675, 673, 731, 706}
TIMES = "arrange copy input gemm gate more".split()
BANDS = (32, 48, 64, 96, 128, 192, 256, 384, 481, 1024)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fields(items):
    result = {}
    for item in items:
        k, sep, v = item.partition("=")
        require(sep and k and v and k not in result, "malformed or duplicate key")
        if re.fullmatch(r"[0-9]+", v) or (k == "yoco" and v == "-1"):
            v = int(v)
        elif re.fullmatch(r"[0-9]+\.[0-9]+", v):
            v = float(v)
            require(math.isfinite(v), "nonfinite")
        result[k] = v
    return result


def counts(r, *keys):
    require(all(type(r[k]) is int and r[k] >= 0 for k in keys), "bad count")


def expected(card, reverse):
    # Rebuild the per-n phase and exact matched population without relying
    # on the timing rows. GU uses split pieces, down uses the whole expert.
    result = {}
    for shape, hist in (("gate", card["fat17"]), ("down", card["whole17"])):
        for n, calls in hist.items():
            if not (24 <= n <= (64 if shape == "gate" else 481) or shape == "gate" and n == 1024):
                continue
            j = next(i for i, hi in enumerate(BANDS) if n <= hi)
            key = shape, f"{BANDS[j-1]+1 if j else 1}-{BANDS[j]}"
            phase = n*13 + (7 if shape == "down" else 0)
            b = calls//4*2 + sum(reverse ^ ((phase+i) % 4 in (1, 2)) for i in range(calls % 4))
            result.setdefault(key, Counter()).update(calls=calls, A=calls-b, B=b, paired=calls if 0 < b < calls else 0)
    return result


def validate(card, gpu, chunks, step, last):
    n = chunks-2
    stage = card["stage17"]
    counts(stage, "chunks", "invalid")
    require(stage["chunks"] == chunks and stage["invalid"] == 0 and
            0 <= stage["handoff_ms"] <= stage["middle_ms"] and stage["middle_ms"] > 0, "bad stage")
    layers = card["layers"]
    require(set(layers) == set(range(10*gpu, 10*gpu+10)) and all(v["n"] == n for v in layers.values()),
            "layer ownership or coverage")
    for r in layers.values():
        counts(r, "layer", "n")
        require(r["prep"] >= 0, "negative preparation time")
    require(("egcost17" in card) == (gpu in EG), "missing or unexpected Engram layer")
    sizes = Counter({step: chunks-1}) + Counter([last])
    heads = card["heads"]
    if heads:
        require(gpu in EG and Counter(h["rows"] for h in heads) == sizes, "prefix chunk coverage")
        for h in heads:
            counts(h, "rows", "layer", "head", "projected", "slab", "compact", "fmt", "candidate")
            t, head, p = h["rows"], h["head"], h["projected"]
            require(h["layer"] == EG[gpu] and head == t//768*768 and
                    h["candidate"] in (0, 1) and h["slab"] in (0, 1) and h["compact"] in (0, 1) and
                    type(h["yoco"]) is int and h["yoco"] >= -1, "bad prefix metadata")
            if p:
                require(head >= 2304 and p < head and p % 768 == 0 and
                        h["candidate"] and h["slab"] and h["compact"] and h["fmt"] == 2 and
                        h["yoco"] == -1, "ineligible compacted prefix")
        require(Counter((h["rows"], h["projected"]) for h in heads if h["projected"]) ==
                Counter((r["rows"], r["projected"]) for r in card["unique"]), "prefix and unique disagree")
    unique = Counter()
    for r in card["unique"]:
        counts(r, "layer", "rows", "projected")
        t, p = r["rows"], r["projected"]
        require(r["layer"] == EG.get(gpu) and 256 <= p < t <= 3072 and
                (heads or t % 256 == p % 256 == 0), "bad unique rows")
        unique[t] += 1
    require(not unique - sizes, "excess unique samples")
    if gpu in EG:
        r = card["egcost17"]
        counts(r, "rows", "n", "layer")
        require(r["layer"] == EG[gpu] and r["n"] == n and 0 < r["rows"] <= 768*n, "bad first slab coverage")
        require(all(r[k] >= 0 for k in TIMES) and r["gemm"] > 0 and
                sum(r[k] for k in TIMES) <= layers[EG[gpu]]["prep"]+.04, "bad Engram timings")
        # The first/last chunk is not timed. Projected rows are logged
        # without an index, so either edge can account for a missing sample.
        loss = min(768, step)*n - r["rows"]
        reductions = Counter(min(768, step)-min(768, u["projected"])
                             for u in card["unique"] if u["rows"] == step)
        reductions[0] += chunks-int(step != last)-unique[step]
        excluded = sum(k*v for k, v in reductions.items())-loss
        if step != last:
            require(reductions[excluded] > 0, "impossible first slab sample")
        else:
            require(any(reductions[excluded-k] > int(excluded == 2*k) for k in reductions if reductions[k]),
                    "impossible first slab samples")
    d = card["delta"]
    if d:
        full = (chunks-1)*(step//768) + last//768
        require(d["query"] <= full*10*5, "too many query tiles")
        if "engram_tiles" in d:
            fused = full - sum(u["rows"]//768 - u["projected"]//768 for u in card["unique"])
            require(d["engram_tiles"] <= (20*fused if gpu in EG else 0), "too many fused tiles")
            limit = (int(step == 3072)*(chunks-1)+int(last == 3072))*10
            require(max(d["wqa"], d["wkv"]) <= limit, "too many full-length products")
        if "query_tail" in d:
            partial = sum(freq for t, freq in sizes.items() if t-2304 in TAILS)
            require(d["query_tail"] <= partial*50, "too many partial query tiles")
            require(max(d["wqa_tail"], d["wkv_tail"]) <= partial*10, "too many partial latent products")
            # A legacy compaction replaces the whole chunk with projected
            # rows. A prefix compaction leaves its original tail untouched.
            projected = sizes if heads else sizes-unique+Counter(u["projected"] for u in card["unique"])
            tails = sum(freq for t, freq in projected.items() if t % 768 in TAILS | {256, 512})
            require(d["eg_tail"] <= (20*tails if gpu in EG else 0), "too many partial Engram tiles")
    require("reverse" in card or not card["bands"], "missing A/B trailer")
    if "reverse" not in card:
        return
    require(chunks in (24, 27) and card["reverse"] in (0, 1), "unexpected A/B sample")
    split = Counter()
    for size, calls in card["whole17"].items():
        pieces, tail = divmod(size, 1024)
        if pieces:
            split[1024] += pieces*calls
        if tail:
            split[tail] += calls
    require(split and split == card["fat17"], "inconsistent piece histogram")
    want = expected(card, card["reverse"])
    require(want and want.keys() == card["bands"].keys(), "missing or unexpected band")
    for key, row in card["bands"].items():
        counts(row, "calls", "A", "B", "paired")
        require(all(row[k] == want[key][k] for k in ("calls", "A", "B", "paired")), f"wrong sample counts {key}")
        for k in ("hip_ms", "sol_ms"):
            require(row[k] > 0 if row["paired"] else row[k] == 0, "bad weighted time")


def empty():
    return dict(layers={}, unique=[], heads=[], bands={}, fat17={}, whole17={}, dense={}, prompts=[])


def baseline(path):
    prior = path.with_name("p17g-partial-counters.log")
    if not path.name.startswith("p17g") or path == prior or not prior.is_file():
        return None
    snapshots = {}
    stopped = set()
    for line in prior.read_text(encoding="utf-8").splitlines():
        if line.startswith("ds4 stage17 "):
            r = fields(line.split()[2:])
            require(r["middle_ms"] == 0 and r["gpu"] not in stopped, "unexpected G baseline stage")
            stopped.add(r["gpu"])
        if line.startswith("ds4 dense17 "):
            r = fields(line.split()[2:])
            g = r.pop("gpu")
            counts(r, "query")
            require(g not in snapshots and r.keys() == {"query"} and r["query"] % 5 == 0, "bad G baseline")
            snapshots[g] = r
    require(snapshots.keys() == stopped == set(GPUS), "incomplete G baseline")
    return [snapshots[g] for g in GPUS]


def analyze(lines, prior=None):
    last_submit = [(0, 0)] * 4
    previous = list(prior) if prior else [{} for _ in GPUS]
    cards = [empty() for _ in GPUS]
    runs = []
    end = 0
    for lineno, line in enumerate(lines, 1):
        if line.startswith("ds4 batch transfers, CUDA"):
            match = re.match(r"ds4 batch transfers, CUDA(\d+): requests (\d+),", line)
            require(match and int(match[1]) == end, f"batch order at {lineno}")
            end += 1
            if end < 4:
                continue
            end = 0
            samples = cards[0]["prompts"]
            require(all(c["prompts"] == samples for c in cards), "different submit histories")
            for g, c in enumerate(cards):
                d = c["dense"]
                require(d.keys() == cards[0]["dense"].keys(), "partial dense counters")
                if d:
                    require(set(d) in ({"query"}, FULL, FULL | EXTRA), "dense schema")
                counts(d, *d)
                require(not d.get("engram_refused"), "Engram refusal")
                if g not in EG:
                    require(not d.get("engram_tiles") and not d.get("eg_tail"), "unexpected Engram GPU")
                prev = previous[g]
                require(not prev or prev.keys() == d.keys(), "lost dense series")
                previous[g] = d
                c["has_base"] = bool(prev)
                delta = {k: v-prev[k] for k, v in d.items()} if prev else {}
                require(all(v >= 0 for v in delta.values()) and not delta.get("engram_refused"), "dense reset or refusal")
                require(all(d.get(k, 0) % 5 == 0 for k in ("query", "query_tail")) and
                        all(d.get(k, 0) % 20 == 0 for k in ("engram_tiles", "eg_tail")), "partial dense tiles")
                c["delta"] = delta
            if any("stage17" in c or "reverse" in c or c["bands"] or c["layers"] or "egcost17" in c for c in cards):
                require(all(c["stage17"]["middle_ms"] > 0 for c in cards),
                        "unfinished series (zero middle_ms), exclude this counter log")
                if any("base" in c for c in cards):
                    require(all(c["base"] == cards[0]["base"] for c in cards), "different replay lengths")
                    require(not samples or samples == [cards[0]["base"]], "submit and replay lengths differ")
                    samples = [cards[0]["base"]]
                require(len(samples) == int(match[2]) == 1, "missing or ambiguous prompt length")
                total = samples[0]
                chunks = cards[0]["stage17"]["chunks"]
                require(chunks >= 4 and chunks == math.ceil(total/3072), "expected balanced long prompt")
                step = math.ceil(total/chunks)
                last = total-(chunks-1)*step
                require({g for g, c in enumerate(cards) if c["heads"]} in (set(), set(EG)),
                        "partial prefix telemetry")
                for g, c in enumerate(cards):
                    validate(c, g, chunks, step, last)
                require(len({c.get("reverse") for c in cards}) == 1, "mixed A/B orders")
                runs.append((total, chunks, step, last, cards))
            cards = [empty() for _ in GPUS]
            continue
        if not line.startswith("ds4 "):
            continue
        parts = line.split()
        kind = parts[1]
        if kind == "simheat17" and "tag=base" not in parts:
            continue
        if kind not in ("submit17", "simheat17", "stage17", "layer17", "egcost17", "egunique17", "gemm17", "dense17",
                        "fat17", "whole17", "eghead17", "dense_ext17"):
            continue
        if kind == "submit17" and "scope=prompt" not in parts:
            continue
        hist = kind in ("fat17", "whole17")
        row = fields(parts[2:3] if hist else parts[2:])
        g = row.pop("gpu")
        require(type(g) is int and g in GPUS, f"bad GPU at {lineno}")
        c = cards[g]
        if hist:
            for pair in parts[3:]:
                size, freq = map(int, pair.split(":"))
                require(size not in c[kind] and freq > 0 and
                        (1 <= size <= 1024 if kind == "fat17" else 24 <= size <= 8192), "bad histogram")
                c[kind][size] = freq
        elif kind == "simheat17":
            counts(row, "rows", "chunks")
            if "stage17" in c:
                require("base" not in c and row["chunks"] == c["stage17"]["chunks"], "wrong replay size")
                c["base"] = row["rows"]
        elif kind == "submit17":
            counts(row, "calls", "rows")
            calls, rows = last_submit[g]
            require(row["calls"] == calls+1 and row["rows"] > rows, "broken prompt sequence")
            c["prompts"].append(row["rows"]-rows)
            last_submit[g] = row["calls"], row["rows"]
        elif kind in ("dense17", "dense_ext17"):
            require(row.keys() == EXTRA if kind == "dense_ext17" else row.keys() <= FULL, "dense counter names")
            require(row and not row.keys() & c["dense"].keys(), "duplicate dense counter")
            c["dense"].update(row)
        elif kind == "eghead17":
            c["heads"].append(row)
        elif kind == "egunique17":
            c["unique"].append(row)
        elif kind == "layer17":
            require(row["layer"] not in c["layers"], "duplicate layer")
            c["layers"][row["layer"]] = row
        elif kind == "gemm17":
            if "reverse" in row:
                require("reverse" not in c and row["invalid"] == 0, "bad A/B trailer")
                c["reverse"] = row["reverse"]
            else:
                key = row["shape"], row["n"]
                require(key not in c["bands"] and "reverse" not in c, "duplicate or misplaced band")
                c["bands"][key] = row
        else:
            require(kind not in c, f"duplicate {kind}")
            c[kind] = row
    require(not end and all(c == empty() for c in cards), "truncated batch")
    require(runs, "no complete long runs")
    measured = [(nc, cards[0].get("reverse")) for _, nc, _, _, cards in runs if nc in (24, 27)]
    if any(v is not None for _, v in measured):
        require(all(v is not None for _, v in measured) and
                len({v ^ int(nc == 27) for nc, v in measured}) == 1, "inconsistent order reversal")
    return runs


def summary(tag, runs, detail=False):
    for i, (total, chunks, step, last, cards) in enumerate(runs, 1):
        n = chunks-2
        print(f"{tag} #{i} rows={total} split={chunks-1}x{step}+{last} interior={n}")
        if cards[0]["dense"]:
            source = "delta" if cards[0]["has_base"] else "dense"
            label = "delta" if source == "delta" else "cumulative"
            print(f"  dense {label} GPU0..3", *(f"{k}=" + "/".join(str(c[source][k]) for c in cards)
                                              for k in cards[0][source]))
        for g, j in EG.items():
            c = cards[g]
            eg = c["egcost17"]
            heads = c["heads"]
            saved = (sum(h["head"]-h["projected"] for h in heads if h["projected"]) if heads else
                     sum(r["rows"]-r["projected"] for r in c["unique"]))
            suffix = f" prefix_chunks={len(heads)} tail_rows={sum(h['rows']-h['head'] for h in heads)}" if heads else ""
            print(f"  G{g} L{j} ms/chunk prep={c['layers'][j]['prep']/n:.2f}"
                  f" eg={sum(eg[k] for k in TIMES)/n:.2f} first_rows={eg['rows']/n:.1f}", *(f"{k}={eg[k]/n:.2f}" for k in TIMES),
                  f"unique_chunks={len(c['unique'])}/{chunks} skipped_rows={saved}/{total}{suffix}")
        if "reverse" not in cards[0]:
            print("  no routed GEMM A/B samples")
            continue
        print(f"  A/B reverse={cards[0]['reverse']}  hip->solution ms/layer on matched sizes")
        for g, c in enumerate(cards):
            for shape in ("gate", "down"):
                bands = [(k[1], r) for k, r in c["bands"].items() if k[0] == shape]
                sums = Counter()
                for _, r in bands:
                    sums.update({k: r[k] for k in ("calls", "paired", "hip_ms", "sol_ms")})
                if detail:
                    bands.insert(0, ("all", sums))
                else:
                    bands = [("all", sums)]
                for band, r in bands:
                    a, b = (r[k]/(10*n) for k in ("hip_ms", "sol_ms"))
                    print(f"    G{g} {shape} {band} paired={r['paired']}/{r['calls']}"
                          f" {a:.3f}->{b:.3f} save={a-b:+.3f}" if a else f"    G{g} {shape} {band} no pairs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=HERE)
    p.add_argument("--bands", action="store_true", help="Include individual routed GEMM bands")
    p.add_argument("tags", nargs="+", help="Prefixes or explicit *-counters.log paths")
    args = p.parse_args()
    for name in args.tags:
        path = args.root / (name if name.endswith(".log") else name+"-counters.log")
        try:
            with path.open(encoding="utf-8") as source:
                summary(path.name.removesuffix("-counters.log"), analyze(source, baseline(path)), args.bands)
        except (ValueError, KeyError, TypeError, OSError, IndexError) as error:
            p.error(f"{path}: {error}")
