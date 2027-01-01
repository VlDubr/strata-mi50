#!/usr/bin/env python3
"""Check MI50 cold-run evidence and print the cold and warm HTTP comparisons."""
import hashlib
import json
from pathlib import Path
from statistics import median
import re
import sys

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "20270101-mi50-dsv41-context15"
sys.path.insert(0, str(HERE.parents[2] / "tools"))

from mi50_cold16_compare import MEASURE, compare_cold, read_cold
from mi50_decode_compare import compare, parse, require


def verify_trace(prefix, index):
    traces = json.loads(Path(f"{prefix}-trace.json").read_bytes())
    require([t["size"] for t in traces] == list(MEASURE), prefix)
    r = traces[index]
    n = r["size"]
    data = read_cold(prefix, n)
    for key, suffix in (("http_sha256", ".jsonl"), ("thermal_sha256", "-thermal.json")):
        raw = Path(f"{prefix}-{n}{suffix}").read_bytes()
        require(hashlib.sha256(raw).hexdigest() == r[key], "unmatched thermal and HTTP records")
    require((r["cap_w"], r["restored_w"]) == (105, 225), "different test conditions")
    require(r["engine_reused"] == 0 and r["engine_read"] == n and
            abs(r["engine_prompt_ms"] - data["prompt_ms"]) <= 1, "engine log mismatch")
    require((r["input_hash"], r["answer"]) == (data["input_hash"], data["answer"]), "different hashes")
    samples = r["progress"]
    require(all(b["seconds"] > a["seconds"] and 0 <= a["read"] <= b["read"] <= n
                for a, b in zip(samples, samples[1:])), "unexpected progress")
    # Use the first and last sample inside each band. Progress arrives in
    # whole chunks. The client TTFT and engine prompt_ms remain authoritative.
    def rate(start, end):
        selected = [s for s in samples if start * n <= s["read"] <= end * n]
        if len(selected) < 2:
            return None
        a, b = selected[0], selected[-1]
        return round((b["read"] - a["read"]) / (b["seconds"] - a["seconds"]), 2)
    return rate(.05, .35), rate(.65, .95)


def totals():
    text = (HERE / "p16a-counters.log").read_text(encoding="utf-8")
    pattern = (r"^ds4 meta16 sample=(\d+) device=(\d+) chunks=(\d+) "
               r"bounds=(\d+)/(\d+) slots=(\d+)/(\d+) light=(\d+)/(\d+)$")
    rows = [list(map(int, row)) for row in re.findall(pattern, text, re.M)]
    # Samples one through three are the exact A/B runs on the four devices.
    rows = [r for r in rows if r[0] <= 3]
    require(len(rows) == 12 and {(r[0], r[1]) for r in rows} ==
            {(i, j) for i in range(1, 4) for j in range(4)}, "missing or duplicated counters")
    print("Device samples", len(rows))
    for j, label in ((3, "bounds uploads"), (5, "slot uploads"), (7, "light rows per projection")):
        count = sum(r[j] for r in rows)
        base = sum(r[j+1] for r in rows)
        require(0 < count <= base, label)
        print(f"{label} {count:,} / {base:,} ({100 * (1 - count / base):.2f}% fewer)")


def budget_trials():
    for n in MEASURE:
        r = read_cold(HERE / "p16b", n)
        lines = (HERE / f"p16b-{n}-caps.log").read_text(encoding="utf-8").splitlines()
        require(lines and lines[-1] == "restored", "incomplete power log")
        caps = [list(map(int, line.split()[1:])) for line in lines[:-1]]
        require(caps[0] == [145] * 4 and all(len(row) == 4 for row in caps), "unexpected start")
        require(all(100 <= b <= a <= 145 for x, y in zip(caps, caps[1:])
                    for a, b in zip(x, y)), "unexpected board limit")
        require(r["input_hash"] != read_cold(HERE / "p16a", n)["input_hash"], "expected alternate prefix")
        print(n, "alternate input", r["ttft"], r["prefill"], r["decode"], r["peak"],
              r["pause_seconds"], caps[-1])


def main():
    before, after = HERE / "p16std", HERE / "p16a"
    results = list(compare_cold(before, after))
    for i, diff in enumerate(results):
        bands = [verify_trace(prefix, i) for prefix in (before, after)]
        print(json.dumps(dict(**diff, early_late=bands)))
    ttft = [sum(r["ttft"][k] for r in results) for k in ("before", "after")]
    print(f"Sum to first content {ttft[0]:.2f} -> {ttft[1]:.2f} s ({(ttft[1]/ttft[0]-1)*100:+.2f}%)")
    totals()
    budget_trials()
    old = parse(OLD / "p15c-decode.jsonl")
    trials = [parse(HERE / f"{tag}-decode.jsonl") for tag in ("p16a", "p16a-repeat")]
    for runs in trials:
        require(sum(x["checked"] for x in compare(old, runs)) == 75, "decode coverage")
    for n in (1, 2, 4, 8):
        def stats(groups):
            return [round(median(r[k] for run in groups for (count, _), r in run.items()
                                 if count == n), 4) for k in ("median_decode", "aggregate")]
        print(n, "previous / first / repeat / pooled", stats([old]), stats(trials[:1]),
              stats(trials[1:]), stats(trials))
    for k in ("long", "Study", "save"):
        path = HERE / f"p16a-{k}"
        groups = [json.loads(line) for line in Path(f"{path}.jsonl").read_bytes().splitlines()]
        require(all(r["finish"] == "length" for g in groups for r in g["rows"]), "incomplete replay")
        info = json.loads(Path(f"{path}-spills.json").read_bytes())
        if k == "save":
            require(info["failures"] == 0 and info["spills"] > 0 and info["replayed"] == 8,
                    "no successful parallel spill test")
            require([g["n"] for g in groups] == [8, 8] and
                    all(r["timings"]["cache_n"] == 0 for r in groups[0]["rows"]) and
                    all(r["timings"]["prompt_n"] == 1 for r in groups[1]["rows"]), "repeat cache")
        else:
            times = [g["rows"][0]["timings"] for g in groups]
            require([t["cache_n"] for t in times] == ([0] if k == "Study" else [3400]) + [3400, 3400],
                    "unexpected replay state")
            require(all(t["cache_n"] + t["prompt_n"] == 3401 for t in times), "unexpected length")
            print(k, "prompt ms and effective tok/s", [(t["prompt_ms"], round(3401000 / t["prompt_ms"], 2))
                                                       for t in times])
        print(k, "background spills", info["spills"])
    for label in ("check", "smoke"):
        checks = []
        for prefix in (OLD / "p15c", after):
            groups = Path(f"{prefix}-{label}.jsonl").read_bytes().splitlines()
            checks.append([r["sha256"] for group in groups for r in json.loads(group)["rows"] if r["ok"]])
        require(checks[0] == checks[1] and len(checks[1]) == (8 if label == "check" else 40), label)
        print(label, "equal hashes", len(checks[1]))


if __name__ == "__main__":
    main()
