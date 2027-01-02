#!/usr/bin/env python3
"""Check the first 131072-row cold prefill against each card's transfer counters.

python -B transfers.py p17a p17c p17e p17g p17i
python -B transfers.py --all p17i
python -B transfers.py --contexts p17h
--contexts checks the three cold clients in order against submit deltas and
completed workers. simcap17 replays capacity only, with eviction disabled.
Use a full chronological log from startup through the first decode. The
first command reports the cold request. --all checks every post-drain group
and lists each separately, including interrupt/resume, without adding them.
Eviction rows only exist when reuse was enabled. A null count means absent.
H2D includes restores. Deltas are replay minus actual, in bytes or counts.
moveB is a hypothetical device-copy opportunity already included in H2D.
live_slots is a scalar for uniform reuse, four counts for group reuse or
four vectors of ten counts in layer order for shadow_layers17. Keep all four
shadow_layers17 lines before the reuse plan. Its groups are requested limits.
The copy-count check assumes one coalesced copy per reusable expert.
"""
import argparse
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
GPUS = range(4)
ACTUAL = ("H2D", "copies", "hits", "fills", "restores")
EXTRA = ("hitB", "restB", "moves", "moveB")
SLOTS = (24, 32, 40, 48)
LARGER = (40, 48, 56, 64)
HEAT = ("base", "idle1", "idle2", "rep", "gain", "first", "toll", "bound")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def parse_row(line, where):
    _, kind, *items = line.split()
    data = {}
    for item in items:
        key, sep, value = item.partition("=")
        require(sep and key not in data and (key == "tag" or value.isdecimal()),
                f"{where}: bad counter field")
        data[key] = value if key == "tag" else int(value)
    keys = ("gpu", "slots", "rows", "chunks", "ok", "valid") + ACTUAL + EXTRA
    keys += ("tag", "evict", "plan_ns", "peak_ns") if kind == "simheat17" else ("clashB",)
    require(set(data) == set(keys), f"{where}: unexpected {kind} fields")
    return kind, data


TRANSFER = re.compile(r"ds4 (batch|prompt) transfers, CUDA(\d+): (requests|tokens) (\d+), "
                      r"H2D (\d+) bytes, (\d+) copies, (\d+) local hits, (\d+) fills, (\d+) restores")
EVICT = re.compile(r"ds4 evict17 gpu=(\d+) evictions=(\d+) balanced=([01])")
HEADER = "ds4: MI50 cold prompts "
REUSE = "ds4: prompt reuse "
PLAN = "ds4: reuse plan17 groups="
SHADOW = "ds4 shadow_layers17"
LAYER_PLAN = (48, 64, 64, 48)
SIM = ("ds4 simslots17 ", "ds4 simheat17 ", "ds4 simcap17 ")
DECODE = "ds4 index15 check phase=decode "
MARKERS = (HEADER, REUSE, PLAN, SHADOW, DECODE, "ds4 meta16 ", "ds4 stage17 ", "ds4 layer17 ",
           "ds4 batch transfers,", "ds4 prompt transfers,", "ds4 evict17") + SIM


def shadow_bytes(gpu, counts):
    # perf3/types.txt, two gate-sized matrices and one down per expert.
    def width(i):
        if i in (17, 25, 30):
            return 12_625_920
        if i in (9, 12, 23, 24, 26, 27, 31, 38):
            return 11_888_640
        return 11_151_360
    return sum(n * width(i) for i, n in enumerate(counts, 10 * gpu))


def read_plan(events, i):
    layers = []
    where, line = events[i]
    if line.startswith(SHADOW):
        for gpu in GPUS:
            m = re.fullmatch(r"ds4 shadow_layers17 gpu=([0-3]) slots=(\d\d(?:,\d\d){9}) bytes=([1-9]\d*)", line)
            require(m and int(m[1]) == gpu, f"{where}: missing or malformed layer plan for GPU{gpu}")
            counts = tuple(map(int, m[2].split(",")))
            require(all(n in range(24, 81, 8) for n in counts) and
                    shadow_bytes(gpu, counts) == int(m[3]) <= shadow_bytes(gpu, (LAYER_PLAN[gpu],)*10),
                    f"{where}: inconsistent layer shadow or over budget")
            layers.append(counts)
            i += 1
            require(i < len(events), f"{where}: truncated layer plan")
            where, line = events[i]
    m = re.fullmatch(r"ds4: reuse plan17 groups=(\d\d,\d\d,\d\d,\d\d) bytes=([1-9]\d*)", line)
    require(m, f"{where}: missing or malformed plan")
    requested = tuple(map(int, m[1].split(",")))
    require(min(requested) >= 24 and max(requested) <= 80 and sum(requested) <= 256
            and (not layers or requested == LAYER_PLAN), f"{where}: bad group pool")
    live = layers or [(n,)*10 for n in requested]
    require(sum(shadow_bytes(g, live[g]) for g in GPUS) == int(m[2]),
            f"{where}: wrong shadow bytes or missing layer plan")
    return i, tuple(layers) or requested


def groups(path, extra=()):
    # Both emitters run after prompt_finish, also when a prompt yielded.
    # Per-layer and per-worker samples are not transfer counter snapshots.
    # Keep unrelated output out of the pairing but never cross a group boundary.
    with path.open(encoding="utf-8") as source:
        events = [(f"{path.name}:{i}", line.strip()) for i, line in enumerate(source, 1)
                  if line.lstrip().startswith(MARKERS + extra)]
    i = 0
    size = slots = None
    samples = []
    while i < len(events):
        where, line = events[i]
        if line.startswith(HEADER):
            match = re.search(r"use chunks up to (\d+)\b", line)
            require(match and not samples, f"{where}: bad header or interrupted run")
            size = int(match[1])
        elif line.startswith((PLAN, SHADOW)):
            require(not samples and (slots is None or size is not None), f"{where}: duplicate or interrupted plan")
            i, slots = read_plan(events, i)
            size = None
        elif line.startswith(REUSE):
            match = re.match(r"ds4: prompt reuse (\d+) slots per layer", line)
            require(match and not samples, f"{where}: invalid capacity or interrupted run")
            slots = int(match[1])
            size = None
        elif line.startswith("ds4 evict17"):
            raise ValueError(f"{where}: orphan eviction counter")
        elif line.startswith(("ds4 batch transfers,", "ds4 prompt transfers,")):
            actual, evictions = {}, {}
            for _ in GPUS:
                require(i < len(events), f"{where}: truncated group")
                where, line = events[i]
                match = TRANSFER.fullmatch(line)
                require(match, f"{where}: expected a transfer counter")
                mode, card, unit, length, *counts = match.groups()
                gpu = int(card)
                require(gpu in GPUS and gpu not in actual and int(length) > 0 and
                        unit == ("requests" if mode == "batch" else "tokens"), f"{where}: invalid transfer")
                if not actual:
                    kind, count = mode, int(length)
                require((kind, count) == (mode, int(length)), f"{where}: mixed groups")
                d = actual[gpu] = dict(zip(ACTUAL, map(int, counts)))
                i += 1
                if i < len(events) and events[i][1].startswith("ds4 evict17"):
                    where, line = events[i]
                    m = EVICT.fullmatch(line)
                    require(m and int(m[1]) == gpu and m[3] == "1", f"{where}: bad eviction pair or balance")
                    evictions[gpu] = int(m[2])
                    i += 1
                require(d["fills"] == d["restores"] + evictions.get(gpu, 0) and
                        d["copies"] >= d["fills"] + d["restores"], f"{where}: unbalanced final counters")
            require(not evictions or len(evictions) == 4 and (slots == 48 or isinstance(slots, tuple)),
                    f"{where}: incomplete eviction series")
            require(i == len(events) or not events[i][1].startswith("ds4 evict17"), f"{where}: extra eviction row")
            boundary = events[i][1] if i < len(events) and events[i][1].startswith(DECODE) else None
            yield kind, count, actual, evictions, size, slots, samples, boundary
            samples = []
            continue
        elif not line.startswith(DECODE):
            samples.append((where, line))
        i += 1


def coverage(samples, chunks, sample):
    meta, stages, layers = set(), set(), set()
    expected = set(GPUS) if sample > 4 else meta
    for where, line in samples:
        if line.startswith(SIM):
            continue
        if line.startswith("ds4 meta16 "):
            m = re.match(rf"ds4 meta16 sample={sample} device=(\d+) chunks=(\d+)\b", line)
            require(m and int(m[1]) in GPUS and int(m[1]) not in meta and int(m[2]) == chunks,
                    f"{where}: unexpected meta sample")
            meta.add(int(m[1]))
        elif line.startswith("ds4 stage17 "):
            m = re.match(r"ds4 stage17 gpu=(\d+) chunks=(\d+) invalid=0 middle_ms=(\d+(?:\.\d+)?)\b", line)
            require(m and int(m[1]) in expected - stages and int(m[2]) == chunks and float(m[3]) > 0,
                    f"{where}: incomplete stage")
            stages.add(int(m[1]))
        elif line.startswith("ds4 layer17 "):
            m = re.match(r"ds4 layer17 gpu=(\d+) layer=(\d+) n=(\d+)\b", line)
            require(m and int(m[1]) in stages and int(m[2]) // 10 == int(m[1]) and
                    int(m[2]) not in layers and int(m[3]) == chunks - 2, f"{where}: incomplete layer")
            layers.add(int(m[2]))
    require(len(layers) == 40 and len(meta) == (4 if sample <= 4 else 0), "incomplete prefill")


def series(path, expect_evict):
    for mode, count, actual, evictions, size, slots, samples, boundary in groups(path):
        replay = [parse_row(line, where) for where, line in samples if line.startswith(SIM)]
        if replay and not any(d["rows"] == 131072 for _, d in replay):
            continue
        require(mode == "batch" and count == 1 and size in (3072, 4096), f"{path.name}: wrong cold batch")
        chunks = (131072 + size - 1) // size
        require(all(d["rows"] == 131072 and d["chunks"] == chunks for _, d in replay),
                f"{path.name}: wrong prefill size")
        require(not (expect_evict or isinstance(slots, tuple)) or evictions, f"{path.name}: missing live evictions")
        require(not (replay and evictions), f"{path.name}: replay baseline assumes no live evictions")
        # A planned chunk count can survive an early stop. Confirm actual
        # coverage and the next decoded position before accepting the run.
        coverage(samples, chunks, 1)
        require(boundary and " pos=131072 " in boundary and " T=1 " in boundary,
                f"{path.name}: incomplete cold prefill or missing decode boundary")
        return replay, actual, evictions, size, slots, chunks
    raise ValueError(f"{path.name}: no complete 131072-row series")


def totals(actual):
    return {k: sum(d[k] for d in actual.values()) for k in ACTUAL}


def report(root, tag, expect_evict=False):
    path = root / (tag + "-counters.log")
    replay, actual, evictions, size, capacity, chunks = series(path, expect_evict or tag.split("-")[0] in ("p17i", "p17j", "p17k"))
    return summarize(tag, replay, actual, evictions, size, capacity, chunks)


def summarize(tag, replay, actual, evictions, size, capacity, chunks, rows_count=None):
    out = {"tag": tag, "probe": "evict17" if evictions else None, "rows": rows_count or 131072, "chunks": chunks,
           "chunk_size": size, "live_slots": capacity, "actual": totals(actual), "replay": []}
    if isinstance(capacity, tuple) and isinstance(capacity[0], tuple):
        out["requested_group_slots"] = LAYER_PLAN
        out["shadow_bytes_by_gpu"] = [shadow_bytes(g, capacity[g]) for g in GPUS]
        out["shadow_bytes"] = sum(out["shadow_bytes_by_gpu"])
    if rows_count:
        out["H2D_by_gpu"] = [actual[g]["H2D"] for g in GPUS]
    if not replay:
        if evictions:
            out["actual"]["evictions"] = sum(evictions.values())
            out["evictions_by_gpu"] = [evictions[g] for g in GPUS]
        return out
    kind, first = replay[0]
    heat = kind == "simheat17"
    policies, baseline = {"simheat17": (HEAT, "base"), "simslots17": (SLOTS, 40),
                          "simcap17": (LARGER, 48)}[kind]
    slots = first["slots"] if heat else baseline
    require(slots in (40, 48), f"{tag}: unexpected live capacity")
    entries = {}
    for mode, d in replay:
        gpu = d["gpu"]
        policy = d.get("tag", d["slots"])
        where = f"{tag} GPU{gpu} {policy}"
        require(mode == kind and gpu in GPUS and policy in policies and (gpu, policy) not in entries,
                f"{where}: invalid or duplicate replay")
        require(d["ok"] == d["valid"] == 1, f"{where}: parity or replay failure")
        if heat:
            require(d["slots"] == slots and d["peak_ns"] >= d["plan_ns"], f"{where}: bad heat metadata")
            require(policy != "base" or not d["evict"], f"{where}: baseline eviction")
            require(policy != "bound" or d["restores"] <= actual[gpu]["restores"],
                    f"{where}: excess restores")
        require(d["fills"] == d["restores"] + d.get("evict", 0) and
                d["moves"] <= d["fills"] <= d["copies"] - d["restores"] and
                d["moveB"] <= d["H2D"] - d["restB"], f"{where}: unbalanced transfers")
        for count, size in (("hits", "hitB"), ("moves", "moveB"), ("restores", "restB")):
            require(bool(d[count]) == bool(d[size]), f"{where}: inconsistent {size}")
        if policy == baseline:
            require(all(d[k] == actual[gpu][k] for k in ACTUAL), f"{where}: actual counters differ")
        entries[gpu, policy] = d
    require(len(entries) == len(GPUS) * len(policies), f"{tag}: incomplete replay")
    for gpu in GPUS:
        rows = [entries[gpu, p] for p in policies]
        require(len({d["H2D"] + d["hitB"] - d["restB"] for d in rows}) == 1 and
                len({d["copies"] + d["hits"] - d["restores"] for d in rows}) == 1,
                f"{tag} GPU{gpu}: different underlying transfers")
    require(capacity is None or capacity == slots, f"{tag}: wrong live capacity")
    out.update(probe=kind, live_slots=slots)
    fields = ACTUAL + EXTRA + (("evict",) if heat else ("clashB",))
    for p in policies:
        summed = {k: sum(entries[g, p][k] for g in GPUS) for k in fields}
        delta = {k: summed[k] - out['actual'][k] for k in ACTUAL}
        if rows_count:
            summed["H2D_by_gpu"] = [entries[g, p]["H2D"] for g in GPUS]
        out["replay"].append({"policy": p, **summed, "delta": delta})
    return out


CONTEXTS = (131072, 196608, 262040)


def cold_client(root, tag, rows):
    case = json.loads((root / f"{tag}-{rows}.jsonl").read_text(encoding="utf-8"))
    require(case["case"] == "context" and case["mode"] == "parallel" and case["repeat"] == 0
            and case["n"] == len(case["rows"]) == 1 and case["errors"] == [], "bad context case")
    client = case["rows"][0]
    usage, timing = client["usage"], client["timings"]
    require(client["finish"] == "length" and case["prompt_tokens"] == usage["prompt_tokens"] ==
            timing["prompt_n"] == rows and usage["prompt_tokens_details"]["cached_tokens"] ==
            timing["cache_n"] == 0 and usage["completion_tokens"] == case["total"] ==
            timing["predicted_n"] == 96 and usage["total_tokens"] == rows + 96 and
            0 < client["ttft"] == case["ttft_max"] <= case["wall"], "inconsistent cold client")
    return client["ttft"]


def contexts(root, tag, expect_evict=False):
    path = root / (tag + "-counters.log")
    evict = expect_evict or tag.split("-")[0] in ("p17i", "p17j", "p17k")
    prior = [(0, 0)] * 4
    sample = 0
    selected = []
    # submit17 prompt snapshots are cumulative across intervening mixed batches.
    # Only the first cold request has a decode marker. meta16 stops after four.
    for index, group in enumerate(groups(path, ("ds4 submit17 ", "ds4 slab17 ")), 1):
        mode, count, actual, evictions, size, slots, samples, boundary = group
        deltas = []
        devices = set()
        for where, line in samples:
            if line.startswith("ds4 submit17 ") and " scope=prompt " in line:
                m = re.match(r"ds4 submit17 gpu=([0-3]) mode=[1234] scope=prompt calls=(\d+) rows=(\d+) ", line)
                require(m, f"{where}: malformed prompt")
                gpu, calls, rows = map(int, m.groups())
                last, previous = prior[gpu]
                require(calls == last + 1 and rows > previous, f"{where}: discontinuous prompt series")
                prior[gpu] = (calls, rows)
                deltas.append(rows - previous)
                devices.add(gpu)
        if any(line.startswith("ds4 stage17 ") for _, line in samples):
            sample += 1
        rows = CONTEXTS[len(selected)]
        if index != 1 and rows not in deltas:
            continue
        chunks = (rows + 3071) // 3072
        require(mode == "batch" and count == 1 and size == 3072 and deltas == [rows]*4
                and len(devices) == 4 and len(set(prior)) == 1 and sample >= 1, f"{tag}: wrong standalone group {index}")
        require(index > 1 or boundary and " pos=131072 " in boundary and " T=1 " in boundary,
                "missing first decode")
        require(bool(evictions) == evict and (slots == 48 or evict and isinstance(slots, tuple)),
                "unexpected live reuse policy")
        coverage(samples, chunks, sample)
        replay = [parse_row(line, where) for where, line in samples if line.startswith(SIM)]
        require((not replay if evict else len(replay) == 16) and
                all(kind == "simcap17" and d["rows"] == rows and d["chunks"] == chunks
                    for kind, d in replay), "wrong capacity replay")
        out = summarize(tag, replay, actual, evictions, size, slots, chunks, rows)
        out.update(group=index, ttft_s=cold_client(root, tag, rows), eviction_enabled=evict)
        selected.append((out, samples))
        if len(selected) == len(CONTEXTS):
            return selected
    raise ValueError(f"{tag}: incomplete context series")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--contexts", action="store_true")
    options.add_argument("--all", action="store_true", help="also check and list all groups in log order")
    parser.add_argument("--expect-evict", action="store_true", help="require evict17 on the cold batch")
    parser.add_argument("tags", nargs="+")
    args = parser.parse_args()
    for tag in args.tags:
        if args.contexts:
            for result, _ in contexts(args.root, tag, args.expect_evict):
                print(json.dumps(result, allow_nan=False))
            continue
        result = report(args.root, tag, args.expect_evict)
        if args.all:
            result["groups"] = [
                {"group": i, "mode": kind, "requests" if kind == "batch" else "tokens": count,
                 **totals(actual), "evictions": sum(evicted.values()) if evicted else None}
                for i, (kind, count, actual, evicted, *_) in enumerate(
                    groups(args.root / (tag + "-counters.log")), 1)]
        print(json.dumps(result, allow_nan=False))
