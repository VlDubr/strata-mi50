#!/usr/bin/env python3
"""Check raw MI50 results and reproduce the decode and prefill rates."""
import json
import sys
import re
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent / "20270101-mi50-dsv41-decode"
PERF12 = ROOT.parent / "20270101-mi50-dsv41-decode12"
PERF10 = ROOT.parent / "20261231-mi50x4-v0247-dsv41-perf10"
sys.path.insert(0, str(ROOT.parents[2] / "tools"))
from mi50_decode_compare import compare, parse, require


def read(name, root=ROOT):
    return (root / name).read_text(encoding="utf-8")


def rows(name, root=ROOT):
    return [json.loads(line) for line in read(name + ".jsonl", root).splitlines()]


def kernel_times(card, stem, shapes, modes, selected):
    lines = read(f"p13-{stem}-{card}.log").splitlines()
    require(f"GPU{card}," in lines[0] and "gfx906:" in lines[0], stem)
    times = {key: {} for key in shapes}
    for line in lines[2:]:
        *key, mode, us, lo, hi, delta, exact = line.split()
        name = (key[0], *map(int, key[1:]))
        require(name in shapes and exact == f"exact={shapes[name]}", line)
        slots = times[name]
        require(mode in modes and mode not in slots and 0 < float(lo) <= float(us) <= float(hi), line)
        slots[mode] = float(us)
    for name, slots in times.items():
        require(set(slots) == set(modes), name)
        yield name, 100 * (1 - slots[selected] / slots[modes[0]])


def attention_and_gate(card, gate):
    stem, cases, n_modes = ("route13", 32, 22) if gate else ("att13final", 46, 7)
    lines = read(f"p13-{stem}-{card}.log").splitlines()
    require(f"GPU{card}," in lines[0] and "gfx906:" in lines[0], stem)
    require(lines[-1] == f"exact {cases} guarded cases per mode", stem)
    sizes = [384] if gate else [36, 64, 128, 129, 160, 191, 192, 256, 320, 384, 640]
    times = {(t, n): {} for t in (1, 2) for n in sizes}
    for line in lines[1:-1]:
        t, n, mode, us, lo, hi, delta, exact = line.split()
        slots = times[int(t), int(n)]
        count = int(t) * (384 * 16 if gate else 64 * 512)
        require(exact == f"exact={count}" and 0 < float(lo) <= float(us) <= float(hi), line)
        require(mode not in slots, line)
        slots[mode] = float(us)
        require(abs(100 * (slots[mode] / slots["reference"] - 1) - float(delta[:-1])) < 0.02, line)
    for (t, n), slots in times.items():
        require(len(slots) == n_modes, (stem, t, n))
        mode = (["128-2", "64-20"] if gate else ["split-16-2", "split-8-1"])[t-1]
        yield 100 * (1 - slots[mode] / slots["reference"])


def operators():
    gemv = {(m, t, j, n, k): j*n*t for t in (1, 2) for m, j, n, k in
            (("wo_a", 8, 1024, 4096), ("wo_b", 1, 5120, 8192),
             ("w1_w3", 2, 2304, 5120), ("head_slice", 1, 16384, 5120))}
    experts = {(m, t, groups): width*t for t, groups in ((1, 5), (2, 7), (2, 9))
               for m, width in (("Q3_K", 25600), ("IQ2_XS", 11520), ("IQ2_XXS", 11520))}
    margins = {name: [] for name in ("Q5_K", "Q3_K", "IQ2", "router", "attention")}
    saved, wins = [], 0
    for card in (1, 2):
        for key, pct in kernel_times(card, "gemv13pick", gemv, ("perf12b", "perf13", "mv_kernel"), "perf13"):
            margins["Q5_K"].append(pct)
        for key, pct in kernel_times(card, "expert13final", experts, ("production", "expert13"), "expert13"):
            margins["Q3_K" if key[0] == "Q3_K" else "IQ2"].append(pct)
        margins["attention"].extend(attention_and_gate(card, False))
        margins["router"].extend(attention_and_gate(card, True))
        lines = read(f"p13-wait13final-{card}.log").splitlines()
        require(f"GPU {card}" in lines[0] and lines[-1] == "exact=1062 guarded matrices, delayed=210", card)
        masks = {(1, 21, -1), (1, 31, -1), (2, 21, 21), (2, 31, 21), (2, 21, 31), (2, 31, 31)}
        for line in lines[1:-1]:
            match = re.fullmatch(r"T=(\d+) masks=(\d+),(-?\d+) us base=(\S+) .* stagepack=(\S+) saved=(\S+) wins=(\d+)/21", line)
            require(match and float(match[4]) > float(match[5]) > 0 and 0 < int(match[7]) <= 21, line)
            masks.remove(tuple(map(int, match.groups()[:3])))
            saved.append(float(match[6]))
            wins += int(match[7])
        require(not masks, "missing wait cases")
    for name, margin in margins.items():
        require(min(margin) > 0, name)
        print(name, "time reduction", f"{min(margin):.2f}% to {max(margin):.2f}%")
    print("Mailbox", wins, "of", 21 * len(saved), "wins, paired savings", min(saved), "to", max(saved), "us")


def decode(base, candidate):
    print(base, "vs", candidate)
    warm = [parse(ROOT / f"{tag}-warm.jsonl") for tag in (base, candidate)]
    require(all(set(run) == {(8, 0)} for run in warm), "warm-up coverage")
    for a, b in zip(*(run[8, 0]["rows"] for run in warm)):
        # The running control retained two prefixes. The new service
        # started cold. Only the subsequent matched groups enter the rates.
        require(a["sha256"] == b["sha256"] and a["usage"]["prompt_tokens"] == b["usage"]["prompt_tokens"]
                and a["usage"]["completion_tokens"] == b["usage"]["completion_tokens"] == 16, "warm-up")
    for suffix, tokens, levels, repeats in (("decode", 128, (1, 2, 4, 8), 5), ("long", 256, (1, 8), 3)):
        before, after = [parse(ROOT / f"{tag}-{suffix}.jsonl") for tag in (base, candidate)]
        require(set(before) == {(n, i) for n in levels for i in range(repeats)}, suffix)
        require(all(r["usage"]["completion_tokens"] == tokens and r["timings"]["prompt_n"] == 1
                    for v in before.values() for r in v["rows"]), suffix)
        for item in compare(before, after):
            n = item["n"]
            metric = "median_decode" if n == 1 else "aggregate"
            wins = sum(after[n, i][metric] > before[n, i][metric] for i in range(repeats))
            print(tokens, n, item["checked"], "matched,", wins, "faster groups",
                  *[f"{k} {item[k]['before']:.4f} -> {item[k]['after']:.4f} ({item[k]['change_pct']:+.2f}%)"
                    for k in ("median_decode", "aggregate", "ttft_max")])


def gaps(tag):
    ref = parse(ROOT / "p13control-decode.jsonl")[2, 0]["rows"]
    warm = []
    intervals = []
    primer = parse(ROOT / f"{tag}-pair-warm.jsonl")
    require(set(primer) == {(2, 0)} and all(a["sha256"] == b["sha256"] for a, b in
            zip(ref, primer[2, 0]["rows"])), "pair warm-up")
    extra = parse(ROOT / f"{tag}-gaps.jsonl")
    require(set(extra) == {(2, i) for i in range(16)}, "pair diagnostics")
    archived = parse(PERF12 / "p12b-gaps.jsonl")
    pair = list(compare(archived, extra))[0]
    old = sorted(dt for trial in archived.values() for stream in trial["rows"] for dt in stream["gaps_us"])
    print("Earlier perf12b pair", len(old), "gaps, p50, p99, max in ms",
          median(old) / 1000, old[(len(old) * 99 - 1) // 100] / 1000, max(old) / 1000)
    print("Pair test vs earlier perf12b", pair["checked"], "matched,", pair["aggregate"])
    for group in extra.values():
        warm.append(group)
        for a, b in zip(ref, group["rows"]):
            require(a["sha256"] == b["sha256"] and a["usage"] == b["usage"], "pair response")
            gaps = b["gaps_us"]
            require(len(gaps) == b["fragments"] - 1 and min(gaps) >= 0, "SSE fragment count")
            duration = (b["usage"]["completion_tokens"] - 1) / b["decode"]
            require(abs(sum(gaps) - 1e6 * duration) <= len(gaps) / 2, "SSE fragment timing")
            intervals.extend(gaps)
    intervals.sort()
    print("Pair test", len(intervals), "gaps, p50, p99, max in ms",
          median(intervals) / 1000, intervals[(len(intervals) * 99 - 1) // 100] / 1000, max(intervals) / 1000)
    print("Pair warm throughput", len(warm), median(v["aggregate"] for v in warm),
          "pooled", sum(v["total"] for v in warm) / sum(v["wall"] for v in warm),
          "max wall", max(v["wall"] for v in warm))
    for name in ("p13control", tag):
        test = parse(ROOT / f"{name}-decode.jsonl")
        totals = [trial for (n, _), trial in test.items() if n == 2]
        print(name, "two-client pooled throughput",
              sum(v["total"] for v in totals) / sum(v["wall"] for v in totals))


def sustained(tag):
    warm = parse(ROOT / f"{tag}-sustained-warm.jsonl")
    require(set(warm) == {(8, 0)} and warm[8, 0]["total"] == 8 * 16, "sustained warm-up")
    runs = parse(ROOT / f"{tag}-sustained.jsonl")
    require(set(runs) == {(n, i) for n in (1, 8) for i in range(3)}, "sustained coverage")
    for n in (1, 8):
        groups = [runs[n, i] for i in range(3)]
        intervals = []
        for group in groups:
            for a, b in zip(groups[0]["rows"], group["rows"]):
                require(a["sha256"] == b["sha256"] and a["usage"] == b["usage"] and
                        b["usage"]["completion_tokens"] == 512 and b["timings"]["prompt_n"] == 1, "sustained")
                gaps = b["gaps_us"]
                require(len(gaps) == b["fragments"] - 1 and min(gaps) >= 0 and
                        abs(sum(gaps) - 511e6 / b["decode"]) <= len(gaps) / 2, "SSE fragment timing")
                intervals.extend(gaps)
        intervals.sort()
        print("512 tokens", n, "clients", "decode", median(r["median_decode"] for r in groups),
              "aggregate", median(r["aggregate"] for r in groups), "p50, p99, max gap in ms",
              median(intervals) / 1000, intervals[(len(intervals) * 99 - 1) // 100] / 1000, max(intervals) / 1000)


def prefill(tag):
    samples = rows(f"{tag}-solo")
    require(len(samples) == 3 and not any(r["errors"] for r in samples), "solo")
    cold, first, second = [r["rows"][0] for r in samples]
    require(cold["input_hash"] == first["input_hash"] == second["input_hash"] and
            first["sha256"] == second["sha256"] and first["usage"] == second["usage"], "replay")
    n = cold["usage"]["prompt_tokens"]
    for row, cache in ((cold, 0), (first, n - 1), (second, n - 1)):
        t = row["timings"]
        require(row["usage"]["prompt_tokens"] == n and t["cache_n"] == cache and
                t["prompt_n"] == n - cache and t["prompt_ms"] > 0, "cache accounting")
        print(n, "prompt", cache, "cached", t["prompt_ms"], "ms",
              round(n * 1000 / t["prompt_ms"], 2), "prompt tokens/s")
    print("fresh matches replay", cold["sha256"] == first["sha256"])
    samples = rows(f"{tag}-replays")
    prompts = [(PREV, "p11a-solo"), (PERF10, "p10-solo"), (PREV, "p11fresh1"), (PREV, "p11fresh2")]
    prompts.extend([(PERF12, "p12a-solo"), (PERF12, "p12b-solo")])
    require(len(samples) == len(prompts) and not any(r["errors"] for r in samples), "previous inputs")
    for sample, (folder, name) in zip(samples, prompts):
        a = rows(name, folder)[1]["rows"][0]
        b = sample["rows"][0]
        require(a["timings"]["cache_n"] == b["timings"]["cache_n"] and
                all(a[k] == b[k] for k in ("usage", "input_hash", "sha256")), name)


def service(tag):
    for key, count in (("check", 1), ("smoke", 5)):
        old = rows("p12b-" + key, PERF12)
        new = rows(tag + "-" + key)
        require(len(old) == len(new) == count and all(len(v["rows"]) == 8 for v in old + new), key)
        for a, b in zip(old, new):
            require(a.get("mode") == b.get("mode") and all(r["ok"] for r in b["rows"]) and
                    [(r["i"], r["sha256"]) for r in a["rows"]] == [(r["i"], r["sha256"]) for r in b["rows"]], key)
    current = json.loads(read(f"{tag}-runtime.json"))
    previous = json.loads(read("p12b-runtime.json", PERF12))
    expected = dict(previous["environment"], DS4_MI50_GEMV13="1", DS4_MI50_EXPERT13="1",
                    DS4_MI50_ROUTE_DECODE="1", DS4_MI50_ATTN_DECODE="1", DS4_MI50_HC_WAIT="1")
    require(current["loaded"] and current["health"] == "healthy" and current["restarts"] == 0 and
            current["concurrency"]["serving"] == 8 and current["sha256"] == read(tag + "-digest").strip(), "runtime")
    require(current["environment"] == expected and current["image"] == previous["image"].replace("perf12b", "perf13a") and
            all(current[k] == previous[k] for k in ("model", "cpipe", "f16_rows", "initial_profile_sha256")), "settings")
    require("accepted " + current["image"] + " " + current["sha256"] in read("p13accept.log"), "launcher")
    print("Service checks passed")


if __name__ == "__main__":
    operators()
    decode("p13control", "p13a")
    prefill("p13a")
    service("p13a")
    gaps("p13a")
    sustained("p13a")
