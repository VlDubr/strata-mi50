#!/usr/bin/env python3
"""Check raw MI50 results and reproduce the decode and prefill rates."""
import json
import sys
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent / "20270101-mi50-dsv41-decode"
PERF10 = ROOT.parent / "20261231-mi50x4-v0247-dsv41-perf10"
sys.path.insert(0, str(ROOT.parents[2] / "tools"))
from mi50_cpu12_report import report
from mi50_q8_proj import measurements
from mi50_decode_compare import compare, parse, require


def read(name, root=ROOT):
    return (root / name).read_text(encoding="utf-8")


def rows(name, root=ROOT):
    return [json.loads(line) for line in read(name + ".jsonl", root).splitlines()]


def projection(card, selected):
    tag = "gemvsel" if selected else "gemv2"
    lines = read(f"p12-{tag}-{card}.log").splitlines()
    require(f"GPU{card}, 7 samples x 24 calls" in lines[0], lines[0])
    shapes = dict(wq_b=(1, 32768, 1280), wo_a=(8, 1024, 4096), wo_b=(1, 5120, 8192),
                  w1_w3=(2, 2304, 5120), w2=(1, 5120, 2304), head_slice=(1, 16384, 5120))
    times = {(t, shape): {} for t in (1, 2) for shape in shapes}
    for line in lines[2:]:
        shape, t, jobs, n, k, mode, us, lo, hi, delta, exact = line.split()
        dims = tuple(map(int, (jobs, n, k)))
        require(dims == shapes[shape] and exact == f"exact={int(t)*dims[0]*dims[1]}", line)
        modes = times[int(t), shape]
        require(mode not in modes and 0 < float(lo) <= float(us) <= float(hi), line)
        modes[mode] = float(us)
        change = 100 * (float(us) / modes["reference"] - 1)
        require(abs(change - float(delta[:-1])) < 0.02, line)
    for (t, shape), modes in times.items():
        require(len(modes) == (2 if selected else 41), shape)
        if selected:
            yield t, 100 * (1 - modes["selected"] / modes["reference"])


def upstream():
    for card in (1, 2):
        lines = read(f"p12-upstream12-{card}.log").splitlines()
        require(f"GPU{card}," in lines[0], lines[0])
        times = {}
        for line in lines[2:]:
            label, nc, nj, n, k, mode, us, lo, hi, _, _, status, counts, error = line.split()
            outputs = int(nc) * int(nj) * int(n)
            ndiff, total = map(int, counts.removeprefix("different=").split("/"))
            diff = float(error.removeprefix("max_abs="))
            require(total == outputs and 0 <= ndiff <= outputs and 0 < float(lo) <= float(us) <= float(hi), line)
            require((status, diff > 0) == (("NOT_BIT_EXACT", True) if ndiff else ("BIT_EXACT", False)), line)
            require(ndiff == 0 or mode not in ("reference", "selected"), line)
            key = label, int(nc), mode
            require(key not in times, line)
            times[key] = float(us), ndiff, diff
        for mode, count in (("upstream", 12), ("extra", 8)):
            tests = [(entry, times[label, nc, "selected"]) for (label, nc, kind), entry in times.items()
                     if kind.startswith(mode + "-")]
            require(len(tests) == count and len(times) == 44, mode)
            print("Q5_K GPU", card, mode, "faster", sum(a[0] < b[0] for a, b in tests), "of", count,
                  "nonidentical", sum(a[1] > 0 for a, b in tests), "max abs", max(a[2] for a, b in tests))


def sub8(card):
    for stem in ("sub8", "sub8rot"):
        lines = read(f"p12-{stem}-{card}.log").splitlines()
        require(f"GPU{card}," in lines[0], lines[0])
        times = {}
        for line in lines[2:]:
            label, nc, nj, n, k, mode, us, lo, hi, _, exact = line.split()
            dims = {"wq_b": (32768, 1280), "w2": (5120, 2304)}
            require(nj == "1" and (int(n), int(k)) == dims[label] and
                    exact == f"exact={int(n)*int(nc)}", line)
            key = label, int(nc), mode
            require(key not in times and 0 < float(lo) <= float(us) <= float(hi), line)
            times[key] = float(us)
        modes = ("GEMV3", "old-HIP", "sub8-lds64", "sub8-lds128", "sub8-direct128")
        require(set(times) == {(m, n, k) for m in ("wq_b", "w2") for n in (1, 2) for k in modes}, stem)
        if stem == "sub8rot":
            for m in ("wq_b", "w2"):
                for nc in (1, 2):
                    a, b = times[m, nc, "GEMV3"], times[m, nc, f"sub8-lds{nc*64}"]
                    print(stem, card, m, nc, a, "->", b, "us", f"{100 * (b/a-1):+.2f}%")


def operators():
    report(ROOT / "p12epyc-pair.log")
    for tag in ("hc", "post", "post2"):
        require("mismatch" in read(f"p12-{tag}-1.log"), "rejected variant " + tag)
    savings = {1: [], 2: [], "combine": []}
    for card in (1, 2):
        sub8(card)
        for variant in ("q8proj", "q8selected"):
            timings = measurements(ROOT / f"p12-{variant}-{card}.log")
            if variant == "q8selected":
                for nc in (1, 2):
                    a, b = timings[nc, 2, "reference"], timings[nc, 2, "selected"]
                    print("Q8_0", card, nc, a, "->", b, "us", f"{100 * (b/a-1):+.2f}%")
        require("exact=1062 guarded matrices" in read(f"p12-resident2-{card}.log"), "resident flags")
        list(projection(card, False))
        for t, change in projection(card, True):
            savings[t].append(change)
        for tag in ("hc2", "hc3", "hc4", "post3"):
            lines = read(f"p12-{tag}-{card}.log").splitlines()
            post = tag == "post3"
            require(f"gfx906:sramecc+:xnack- GPU {card}" == lines[0], lines[0])
            if post:
                require(lines.pop() == "exact=432 guarded matrices", tag)
            values = {}
            for line in lines[1:]:
                rec = dict(item.split("=") for item in line.split()[:-1])
                key = int(rec["T"]), int(rec.get("host", 0)), int(rec["mode"])
                require(key not in values and (post or rec["exact"] == "40"), line)
                values[key] = float(rec["median"])
                require(0 < float(rec["min"]) <= values[key] <= float(rec["max"]), line)
            hosts, modes = (3, 7) if post else (1, 3)
            require(set(values) == {(t, h, m) for t in (1, 2) for h in range(hosts)
                                    for m in range(modes)}, tag)
            for t in (1, 2):
                if post:
                    for h in range(hosts):
                        savings["combine"].append(100 * (1 - values[t, h, 3] / values[t, h, 0]))
                elif tag == "hc4":
                    print("HC", card, t, values[t, 0, 0], "->", values[t, 0, 1], "us")
    for name, changes in savings.items():
        print(name, "time saved", f"{min(changes):.2f}% to {max(changes):.2f}%")


def decode(base, candidate):
    print(base, "vs", candidate)
    warm = [parse(ROOT / f"{tag}-warm.jsonl") for tag in (base, candidate)]
    require(all(set(run) == {(8, 0)} for run in warm), "warm-up coverage")
    for a, b in zip(*(run[8, 0]["rows"] for run in warm)):
        require(a["sha256"] == b["sha256"] and a["usage"] == b["usage"] and
                a["usage"]["completion_tokens"] == 16 and a["timings"]["cache_n"] == 0, "warm-up")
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
    ref = parse(ROOT / "p12control-decode.jsonl")[2, 0]["rows"]
    warm = []
    intervals = []
    if tag == "p12b":
        primer = parse(ROOT / "p12b-pair-warm.jsonl")
        require(set(primer) == {(2, 0)} and all(a["sha256"] == b["sha256"] for a, b in
                zip(ref, primer[2, 0]["rows"])), "pair warm-up")
    series = ("p12a-gaps", "p12a-pairs") if tag == "p12a" else ("p12b-gaps",)
    for name in series:
        extra = parse(ROOT / f"{name}.jsonl")
        require(set(extra) == {(2, i) for i in range(16)}, "pair diagnostics")
        for (_, i), group in extra.items():
            cold = name == "p12a-gaps" and i == 0
            if not cold:
                warm.append(group)
            for a, b in zip(ref, group["rows"]):
                require(a["sha256"] == b["sha256"], "pair response")
                if cold:
                    require(b["timings"]["cache_n"] == 0 and b["timings"]["prompt_n"] == 36 and
                            b["usage"]["completion_tokens"] == 128, "uncached pair")
                else:
                    require(a["usage"] == b["usage"], "pair usage and prompt reuse")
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
    for name in ("p12control", tag):
        test = parse(ROOT / f"{name}-decode.jsonl")
        totals = [trial for (n, _), trial in test.items() if n == 2]
        print(name, "two-client pooled throughput",
              sum(v["total"] for v in totals) / sum(v["wall"] for v in totals))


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
    if tag == "p12b":
        prompts.append((ROOT, "p12a-solo"))
    require(len(samples) == len(prompts) and not any(r["errors"] for r in samples), "previous inputs")
    for sample, (folder, name) in zip(samples, prompts):
        a = rows(name, folder)[1]["rows"][0]
        b = sample["rows"][0]
        require(a["timings"]["cache_n"] == b["timings"]["cache_n"] and
                all(a[k] == b[k] for k in ("usage", "input_hash", "sha256")), name)


def service(tag):
    for key, count in (("check", 1), ("smoke", 5)):
        old = rows("p11a-" + key, PREV)
        new = rows(tag + "-" + key)
        require(len(old) == len(new) == count and all(len(v["rows"]) == 8 for v in old + new), key)
        for a, b in zip(old, new):
            require(a.get("mode") == b.get("mode") and all(r["ok"] for r in b["rows"]) and
                    [(r["i"], r["sha256"]) for r in a["rows"]] == [(r["i"], r["sha256"]) for r in b["rows"]], key)
    current = json.loads(read(f"{tag}-runtime.json"))
    previous = json.loads(read("p11a-runtime.json", PREV))
    expected = dict(previous["environment"], DS4_MI50_HC_DECODE="1", DS4_MI50_HC_POST="1", DS4_MI50_GEMV="3")
    if tag == "p12b":
        expected.update(DS4_MI50_SUB8="1", DS4_MI50_Q8_PROJ="3")
    require(current["loaded"] and current["health"] == "healthy" and current["restarts"] == 0 and
            current["concurrency"]["serving"] == 8 and current["sha256"] == read(tag + "-digest").strip(), "runtime")
    require(current["environment"] == expected and current["image"] == previous["image"].replace("perf11a", "perf" + tag[1:]) and
            all(current[k] == previous[k] for k in ("model", "cpipe", "f16_rows", "initial_profile_sha256")), "settings")
    require("accepted " + current["image"] + " " + current["sha256"] in read("p12accept.log" if tag == "p12a" else "p12baccept.log"), "launcher")
    print("Service checks passed")


if __name__ == "__main__":
    operators()
    upstream()
    for tag in ("p12a", "p12b"):
        decode("p12control", tag)
        prefill(tag)
        service(tag)
        gaps(tag)
    decode("p12a", "p12b")
