#!/usr/bin/env python3
"""Check the cold 3072-row experiments against the original 768-row runs."""
from hashlib import sha256
import json
import re
from statistics import median

from results import HERE, MEASURE, compare, parse, read_cold, require, verify_trace
from mi50_quality16 import SHORT


def read(tag, suffix):
    return [json.loads(line) for line in (HERE / f"{tag}-{suffix}.jsonl").read_bytes().splitlines()]


def score(tag, name):
    suite, = read(tag + "qual", name)
    rows = suite["rows"]
    model = json.loads((HERE / f"{tag}-runtime.json").read_bytes())["model"]
    require(suite["suite"] == "quality16" and suite["model_sha256"] == sha256(model.encode()).hexdigest(),
            "quality model")
    require(len(rows) == suite["total"] and sum(x["correct"] for x in rows) == suite["correct"], "score")
    require(all(re.fullmatch("[0-9a-f]{64}", r["sha256"]) and r["completion_tokens"] > 0 and
                0 < r["ttft"] <= r["seconds"] for r in rows), "quality response")
    if name == "small":
        require([r["case"] for r in rows] == [case for case, *_ in SHORT], "missing short cases")
        print(tag, "quality", suite["correct"], "/", len(rows), [r["case"] for r in rows if not r["correct"]])
    else:
        r, = rows
        require(r["prompt_tokens"] == int(name) and r["cache_n"] == 0, "cached retrieval")
        ref, got = r["expected_codes"], r["received_codes"]
        require(len(set(ref)) == len(ref) == 3 and len(got) in (0, 3) and
                r["correct_positions"] == sum(x == y for x, y in zip(ref, got)) and
                r["correct"] == (ref == got and r["finish"] == "stop"), "retrieval")
        info = json.loads((HERE / f"{tag}qual-{name}-thermal.json").read_bytes())
        require(info["size"] == int(name) and info["seconds"] >= r["seconds"] and
                len(info["peak"]) == 3 and all(0 < a < b for a, b in zip(info["peak"], [90, 99, 93])),
                "retrieval monitor")
        print(tag, "codes in position", r["correct_positions"], "/ 3", "finish", r["finish"],
              "first content", r["ttft"], "pauses", sum(info["pauses"]))
    return rows


def counters(tag, experts):
    runtime = json.loads((HERE / f"{tag}-runtime.json").read_bytes())
    original = json.loads((HERE / "p16a-runtime.json").read_bytes())
    env = dict(original["environment"], DS4_MI50_LONG_CHUNK16="3072")
    if tag == "p16d":
        env["DS4_MI50_COMPACT16"] = "1"
    require(runtime["environment"] == env and runtime["health"] == "healthy" and runtime["restarts"] == 0 and
            runtime["loaded"] and runtime["concurrency"]["serving"] == 8, "service configuration")
    for field in ("tokenizer_sha256", "initial_profile_sha256", "model", "cpipe", "f16_rows"):
        require(runtime[field] == original[field], field)
    log = (HERE / f"{tag}-counters.log").read_text(encoding="utf-8")
    require(f"{experts} routed experts on the CPU lane" in log and "up to 3072 (ordinary 768)" in log,
            "placement or chunk size")
    extra = re.findall(r"CUDA(\d+) compact16: \d+ bytes in the original chunk, (\d+) extra", log)
    if tag == "p16d":
        require(sorted(int(i) for i, size in extra) == list(range(4)), "compact allocations")
    print(tag, "CPU experts", experts, "extra MiB by device", [int(b)/2**20 for _, b in sorted(extra)])
    checks = [line for line in log.splitlines() if line.startswith("ds4 index15 check ")]
    require(checks and all("validated=1" in line and "mismatch=0 disabled=0" in line for line in checks),
            "index validation")
    pattern = (r"^ds4 meta16 sample=(\d+) device=(\d+) chunks=(\d+) bounds=(\d+)/(\d+) "
               r"slots=(\d+)/(\d+) light=(\d+)/(\d+)$")
    counts = [list(map(int, row)) for row in re.findall(pattern, log, re.M) if int(row[0]) <= 3]
    require(len(counts) == 12 and {(j, k) for j, k, *_ in counts} ==
            {(j, k) for j in range(1, 4) for k in range(4)}, "missing samples")
    for i, n in enumerate(MEASURE, 1):
        chunks = {x[2] for x in counts if x[0] == i}
        require(chunks == {(n+3071)//3072}, (tag, n, chunks))
    print(tag, "metadata counts", [sum(x[i] for x in counts) for i in range(3, 9)], "checks", len(checks))


def cold():
    tags = ("p16std", "p16a", "p16c", "p16d")
    totals = {t: 0. for t in tags}
    paused = totals.copy()
    for i, n in enumerate(MEASURE):
        runs = [read_cold(HERE / t, n) for t in tags]
        require(len({(r["model"], r["input_hash"]) for r in runs}) == 1, "input changed")
        base = runs[0]
        for tag, r in zip(tags, runs):
            bands = verify_trace(HERE / tag, i)
            totals[tag] += r["ttft"]
            paused[tag] += r["pause_seconds"]
            print(n, tag, "first %.3f (%+.2f%%), prefill %.2f (%+.2f%%), decode %.2f, pauses %.2f" % (
                r["ttft"], 100*(r["ttft"]/base["ttft"]-1), r["prefill"], 100*(r["prefill"]/base["prefill"]-1),
                r["decode"], r["pause_seconds"]), "early/late", bands, "peak", r["peak"])
        print("Equal answer to perf15b", [r["answer"] == base["answer"] for r in runs],
              "C equals D", runs[2]["answer"] == runs[3]["answer"])
    for t in tags:
        print(t, "total first %.2f (%+.2f%%), without recorded pauses %.2f (%+.2f%%)" %
              (totals[t], 100*(totals[t]/totals[tags[0]]-1), totals[t]-paused[t],
               100*((totals[t]-paused[t])/(totals[tags[0]]-paused[tags[0]])-1)))


def short(tag):
    a, b = [parse(HERE / f"{t}-decode.jsonl") for t in ("p16a", tag)]
    if tag == "p16d":
        require(sum(x["checked"] for x in compare(a, b)) == 75, "decode coverage")
    for n in (1, 2, 4, 8):
        pairs = [(r, s) for k in a if k[0] == n for r, s in zip(a[k]["rows"], b[k]["rows"])]
        require(len(pairs) == 5*n and all(x["usage"] == y["usage"] for x, y in pairs), "short inputs")
        print(tag, n, "equal", sum(x["sha256"] == y["sha256"] for x, y in pairs), "/", len(pairs),
              "decode, aggregate, slowest first", *(round(median(r[k] for (c, _), r in b.items() if c == n), 4)
                                                    for k in ("median_decode", "aggregate", "ttft_max")))
    for test, expected in (("check", 8), ("smoke", 40)):
        before, after = [[r["sha256"] for group in read(t, test) for r in group["rows"] if r["ok"]]
                         for t in ("p16a", tag)]
        require(len(before) == len(after) == expected, test)
        if tag == "p16d":
            require(before == after, test)
        print(tag, test, "equal", sum(x == y for x, y in zip(before, after)), "/", expected)


def mixed():
    group, = read("p16dmix", "131072")
    long, = group["rows"]
    short = group["side_requests"]
    require(long["prompt_tokens"] == 131072 and long["cache_n"] == 0 and
            len(short) == 2 and group["model_sha256"] == read("p16dqual", "262040")[0]["model_sha256"],
            "invalid mixed run")
    require(long["correct"] and long["finish"] == "stop" and
            long["expected_codes"] == long["received_codes"] and long["correct_positions"] == 3,
            "mixed retrieval")
    for row, target in zip(short, (32768, 98304)):
        require(row["target"] == target and target <= row["at_read"] < target + 16384 and
                row["cache_n"] == 0 and row["finish"] == "stop" and row["correct"] and
                0 < row["ttft"] <= row["seconds"], "side request")
    info = json.loads((HERE / "p16dmix-131072-thermal.json").read_bytes())
    require(info["size"] == 131072 and info["seconds"] >= long["seconds"], "missing mixed telemetry")
    print("mixed first content", long["ttft"], "pauses", info["pauses"],
          "side requests", [(r["at_read"], r["ttft"], r["finished_before_long"]) for r in short])


if __name__ == "__main__":
    cold()
    mixed()
    for candidate, number in (("p16c", 4898), ("p16d", 4719)):
        counters(candidate, number)
        short(candidate)
    for suite in ("small", "262040"):
        left, right = [score(t, suite) for t in ("p16c", "p16d")]
        require([x["input_hash"] for x in left] == [x["input_hash"] for x in right], "different QA inputs")
        print(suite, "equal", sum(x["sha256"] == y["sha256"] for x, y in zip(left, right)), "/", len(left))
