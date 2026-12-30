"""Verify the sampled outputs and reproduce the prompt and decode comparisons."""
import json
import re
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
OLD = HERE.with_name(HERE.name[:-1] + "3")


def rows(label, directory=HERE):
    return [json.loads(s) for s in (directory / (label + ".jsonl")).read_text().splitlines()]


def traffic(label, prompts):
    records = []
    for line in (HERE / (label + "-counters.log")).read_text().splitlines():
        if not line.startswith("ds4 prompt transfers, "):
            continue
        gpu, tokens, size, ops, hits, fills, restores = map(int, re.findall(r"\d+", line.split("CUDA", 1)[1].replace("H2D", "")))
        if not gpu:
            records.append([])
        assert gpu == len(records[-1])
        assert tokens == prompts[len(records) - 1]["prompt"]
        assert fills == restores
        records[-1].append((size, ops, hits, fills, restores))
    assert len(records) == 4 and all(len(group) == 4 for group in records)
    return [[sum(col) for col in zip(*group)] for group in records]


def rates(label):
    run = rows(label)
    control = rows("p4control")
    assert len(run) == len(control) == 5
    for result, ref in zip(run, control):
        for key in ("model", "topic", "prompt", "cache", "input_hash", "output_hash", "tokens", "finish"):
            assert result[key] == ref[key], (label, key, ref["topic"])
        assert result["tokens"] == 32
        assert result["timing"]["prompt_n"] + result["cache"] == result["prompt"]
    assert all(r["cache"] == 0 for r in run[:4]) and run[4]["cache"] == run[4]["prompt"] - 1
    elapsed = sum(r["timing"]["prompt_ms"] for r in run[:4]) / 1000
    tokens = sum(r["prompt"] for r in run[:4])
    speeds = [round(1000 * r["prompt"] / r["timing"]["prompt_ms"], 2) for r in run]
    print(label, "fresh t/s", speeds[:4], "pooled", round(tokens / elapsed, 2), "s", round(elapsed, 4),
          "effective t/s", speeds[-1], "TTFT s", [round(r["ttft"], 3) for r in run])
    if (HERE / (label + "-counters.log")).is_file():
        by_prompt = traffic(label, run)
        print("  GB", [round(t[0] / 1e9, 3) for t in by_prompt],
              "total bytes, copies, hits, fills, restores", [sum(col) for col in zip(*by_prompt)])


def decode(label):
    reference = rows("perf3", OLD)
    results = rows(label)
    def hashes(run):
        return [(r["i"], r["sha256"]) for r in run["rows"]]
    signatures = {r["n"]: hashes(r) for r in reference}
    for r in results:
        assert r["total"] == 128 * r["n"] and hashes(r) == signatures[r["n"]]
    if label == "p4decode":
        for n in (1, 2, 4, 8):
            for batch in (reference, results):
                part = [r for r in batch if r["n"] == n]
                assert len(part) == 3
                print("N", n, "before" if batch is reference else "after",
                      *(round(median(t[k] for t in part), 3) for k in ("median_decode", "aggregate")))


if __name__ == "__main__":
    for tag in ("p4control", "p4base", "p4reuse", "p4fast", "p4full", "p4live"):
        rates(tag)
    for tag in ("p4reuse-decode", "p4fast-decode", "p4fast-recover", "p4full-decode", "p4full-recover", "p4decode"):
        decode(tag)
    for tag in ("p4fast", "p4full"):
        assert json.loads((HERE / (tag + "-disconnect.json")).read_text())["matches_perf3"]
    for tag in ("p4reg-gpu.log", "p4gpu.log"):
        report = (HERE / tag).read_text()
        assert report.count("MI50 compare: 24 buffers, 0 errors") == 12
        assert report.count("bit-identical") == 28 and "ds4 prompt reuse: passed" in report
    smoke = rows("p4smoke")
    assert len(smoke) == 5 and all(len(d["rows"]) == 8 and all(r["ok"] for r in d["rows"]) for d in smoke)
    for mode in ("sampling", "penalty"):
        a, b = [d for d in smoke if d["mode"] == mode]
        assert [r["sha256"] for r in a["rows"]] == [r["sha256"] for r in b["rows"]]
    retry = rows("p4retry")
    signature = next(d["rows"][0]["sha256"] for d in rows("perf3", OLD) if d["n"] == 1)
    assert len(retry) == 5 and not retry[0]["cache"] and retry[1]["cache"] == retry[1]["prompt"] - 1
    assert all(r["sha256"] == signature for r in retry[2:])
    runtime = json.loads((HERE / "p4runtime.json").read_text())
    assert runtime["loaded"] and runtime["health"] == "healthy" and not runtime["restarts"]
    assert runtime["sha256"] == (HERE / "p4builds.sha256").read_text().splitlines()[-1].split()[0]
    settings = json.loads((HERE / "p4-3.json").read_text())["env"]
    assert all(runtime["environment"][key] == value for key, value in settings.items())
    series = rows("p4parallel")
    assert [r["n"] for r in series] == [1, 2, 8]
    for r in series:
        assert r["total"] == 32 * r["n"] and len(r["rows"]) == r["n"]
        assert all(t["timings"]["cache_n"] == 0 for t in r["rows"])
        tokens = sum(t["timings"]["prompt_n"] for t in r["rows"])
        assert tokens == r["prompt_tokens"]
        print("Long prompts", r["n"], tokens, round(r["wall"], 3), round(tokens / r["wall"], 2))
        samples = [v["busy"] for v in rows("p4util") if v["n"] == r["n"]]
        assert samples and all(len(row) == 4 for row in samples)
        print("GPU busy percent", [round(sum(values) / len(values), 1) for values in zip(*samples)])
    print("All recorded comparisons passed.")
