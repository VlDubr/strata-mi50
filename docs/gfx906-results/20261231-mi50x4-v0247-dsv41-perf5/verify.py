"""Validate the archived streaming responses and recompute the reported rates."""
import hashlib
import json
from pathlib import Path
import re
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "20261231-mi50x4-v0247-dsv41-perf4"
MODEL = "deepseek-v4.1-flash-1214-uncensored-iq2_xs"


def load(name):
    folder = OLD if name.startswith("p4") else ROOT
    return [json.loads(line) for line in (folder / (name + ".jsonl")).read_bytes().splitlines()]


def check_pair(before, after):
    assert before["model"] == after["model"] == MODEL
    assert not before.get("errors") and not after.get("errors")
    assert before["n"] == after["n"]
    assert before.get("case", "perf4") == after.get("case", "perf4")
    assert before["total"] == after["total"]
    assert len(before["rows"]) == len(after["rows"])
    for a, b in zip(before["rows"], after["rows"]):
        for key in ("i", "sha256", "finish", "input_hash"):
            if key in a:
                assert a[key] == b[key], (after.get("case"), b["i"], key)
        for key in ("prompt_tokens", "completion_tokens"):
            assert a["usage"][key] == b["usage"][key]
        for key in ("cache_n", "prompt_n"):
            assert a["timings"][key] == b["timings"][key]
        assert b["timings"]["cache_n"] + b["timings"]["prompt_n"] == b["usage"]["prompt_tokens"]
    if "speedup" in after:
        assert abs(before["wall"] / after["wall"] - after["speedup"]) < 1e-8


def compare(control, candidate, count):
    a, b = load(control), load(candidate)
    assert len(a) == len(b) == count
    for x, y in zip(a, b):
        check_pair(x, y)
    return b


def hashes(run):
    return [(r["i"], r["sha256"]) for r in run["rows"]]


def compare_decode(tag):
    rows = load(tag + "decode")
    assert len(rows) == 12
    # Short probes can start with warm prefixes after a service restart.
    for ref, row in zip(load("p4decode"), rows):
        assert ref["model"] == row["model"] == MODEL and hashes(ref) == hashes(row)
        assert ref["n"] == row["n"] and ref["repeat"] == row["repeat"]
    for n in (1, 2, 4, 8):
        batch = [r for r in rows if r["n"] == n]
        assert len(batch) == 3 and all(r["total"] == n * 128 for r in batch)
        print(tag, "decode", n, *(round(median(r[k] for r in batch), 2)
                                   for k in ("median_decode", "aggregate")))
    tests = load(tag + "smoke")
    assert len(tests) == 5 and all(len(r["rows"]) == 8 for r in tests)
    assert all(t["ok"] for r in tests for t in r["rows"])
    for mode in ("sampling", "penalty"):
        a, b = [v for v in tests if v["mode"] == mode]
        assert hashes(a) == hashes(b)


def transfers(tag):
    # Keep one group of four counters per batch. Only completed batches
    # with all four records contribute to the comparison.
    lines = (ROOT / (tag + "-counters.log")).read_text().splitlines()
    cards, groups = {}, {}
    for line in lines:
        if line.startswith("ds4 batch transfers,"):
            gpu, n, size, copies, hits, fills, restores = map(int, re.findall(r"\d+", line[4:].replace("H2D", "")))
            assert gpu not in cards and fills == restores
            cards[gpu] = (n, size, copies, hits, fills, restores)
        elif line.startswith("ds4 prompt batch:"):
            n, tokens = map(int, re.findall(r"\d+", line[4:]))
            assert line.endswith("completed") and sorted(cards) == [0, 1, 2, 3]
            assert all(record[0] == n for record in cards.values())
            groups[tokens] = [sum(column) for column in zip(*cards.values())][1:]
            cards.clear()
    assert not cards
    if tag == "p5c":
        # The HTTP burst split after four requests. This run did not
        # retain borrowed experts across any prompt boundary.
        assert 20349 not in groups
        groups[20349] = [a + b for a, b in zip(groups[10174], groups[10175])]
    size, copies, hits, fills, restores = groups[20349]
    print(tag, "8 long prompts", round(size / 1e9, 3), "GB", copies, "copies", hits, "hits", restores, "restored")
    return groups


def main():
    for tag in ("p4", "p5", "p5b", "p5c"):
        trials = load("p4parallel") if tag == "p4" else compare("p4parallel", tag + "parallel", 3)
        samples = load(tag + "util")
        for d in trials:
            n = d["n"]
            cards = [s["busy"] for s in samples if s["n"] == n]
            assert all(len(s) == 4 and all(0 <= v <= 100 for v in s) for s in cards)
            assert all(r["timings"]["cache_n"] == 0 for r in d["rows"])
            fresh = sum(r["timings"]["prompt_n"] for r in d["rows"])
            assert fresh == {1: 2543, 2: 5088, 8: 20349}[n] and d["total"] == 32 * n
            print(tag, n, "wall, TTFT, input/wall, busy %",
                  *(round(v, 3) for v in (d["wall"], d["ttft_max"], fresh / d["wall"], mean(map(mean, cards)))))
        if tag == "p4":
            continue
        tests = compare("p5serial", tag + "stress", 5)
        assert all(r["timings"]["prompt_n"] == 1 for r in tests[1]["rows"])
        print(tag, "fresh vs replay differences", sum(a != b for a, b in zip(hashes(tests[0]), hashes(tests[1]))))
        cut, retry = compare("p5cutref", tag + "cut", 2)
        assert cut["disconnect"]["active"] == 4 and len(cut["rows"]) == 3
        assert retry["rows"][0]["timings"]["cache_n"] == 0
        lines = (ROOT / (tag + "-counters.log")).read_text()
        if tag == "p5c":
            for number in (10174, 10175):
                assert f"4 requests, {number} tokens, completed" in lines
            for number in (1024, 3072, 5600):
                assert f"8 requests, {number} tokens, completed" in lines
            assert "2278 tokens, 0 of 3 chunks dispatched" in lines
        else:
            assert "8 requests, 20349 tokens, completed" in lines
        for size in (2278, 4237):
            assert f"stopped while reading the prompt of {size} tokens" in lines
        for row in load(tag + "-decode"):
            baseline = next(d for d in load("p4decode") if d["n"] == row["n"])
            assert hashes(baseline) == hashes(row)
    for tag in ("p5", "p5c"):
        compare_decode(tag)
    sizes = compare("p5sizes", "p5csizes", 5)
    assert all(r["timings"]["prompt_n"] == 1 for r in sizes[-1]["rows"])
    for run in sizes[:-1]:
        assert all(r["timings"]["cache_n"] == 0 for r in run["rows"])
    for a, b in zip(load("p5sizes"), sizes):
        print(b["case"], round(a["wall"], 3), round(b["wall"], 3), round(b["speedup"], 3))
    carry, regular = transfers("p5b"), transfers("p5c")
    print("Traffic reduction %", round(100 * (1 - carry[20349][0] / regular[20349][0]), 2))
    live = load("p5live")
    assert len(live) == 7 and all(not row["errors"] for row in live)
    assert live[-1]["case"] == "overflow" and len(live[-1]["rows"]) == 16
    arrival = load("p5arrival")
    assert len(arrival) == 3
    for sample, run in zip(arrival, live[2:5]):
        assert sample["case"] == run["case"]
        offsets = sample["admitted_ms"]
        assert len(offsets) == 8 and offsets[0] == 0 and sorted(offsets) == offsets
        print("HTTP admission span ms", run["case"], offsets[-1])
    for a, b in ((live[0], live[1]), (live[4], live[5])):
        assert [r["input_hash"] for r in a["rows"]] == [r["input_hash"] for r in b["rows"]]
        print("live fresh vs replay differences", sum(i != j for i, j in zip(hashes(a), hashes(b))))
    for run, n in zip(live, (1, 1, 8, 8, 8, 8, 16)):
        assert run["model"] == MODEL and run["n"] == len(run["rows"]) == n
        assert run["total"] == sum(r["usage"]["completion_tokens"] for r in run["rows"])
        fresh = sum(r["timings"]["prompt_n"] for r in run["rows"])
        assert abs(fresh / run["wall"] - run["input_over_wall"]) < 1e-8
        for r in run["rows"]:
            assert r["timings"]["cache_n"] == (r["usage"]["prompt_tokens"] - 1 if run["case"] == "replay" else 0)
    for d in live[:2]:
        r = d["rows"][0]
        print(d["case"], r["usage"]["prompt_tokens"], r["timings"]["prompt_ms"],
              round(1000 * r["usage"]["prompt_tokens"] / r["timings"]["prompt_ms"], 2))
    for k in ("wall", "ttft_max", "input_over_wall"):
        print("live 8 median", k, round(median(d[k] for d in live[2:5]), 3))
    again = load("p5again")
    assert len(again) == 2
    for ref, test in zip((live[1], live[5]), again):
        check_pair(ref, test)
    cut, retry = load("p5drop")
    assert cut["disconnect"]["active"] == 4 and cut["disconnect"]["live"]["generated"] == 0
    assert cut["disconnect"]["live"]["state"] == "reading"
    assert not cut["errors"] and not retry["errors"]
    assert "stopped while reading the prompt of 5558 tokens" in (ROOT / "p5drop-counters.log").read_text()
    assert retry["rows"][0]["timings"]["prompt_n"] == 5558
    replies = retry["rows"] + cut["rows"]
    assert [r["i"] for r in replies] == [0, 1, 2, 3]
    for code, row in zip(("68417", "73591", "85276", "91345"), replies):
        assert row["sha256"] == hashlib.sha256(code.encode()).hexdigest()
        assert row["timings"]["cache_n"] == 0
    print("Matched 9 cache replays and 4 disconnect/retry responses")
    runtime = json.loads((ROOT / "p5runtime.json").read_bytes())
    assert runtime["model"] == MODEL and runtime["loaded"] and runtime["health"] == "healthy"
    assert runtime["image"].endswith("-perf5c") and runtime["concurrency"]["serving"] == 8
    assert runtime["environment"]["STRATA_DS4_PROMPT_BATCH"] == "1"
    assert runtime["environment"]["STRATA_DS4_PROMPT_BATCH_MS"] == "50"
    assert runtime["restarts"] == 0
    print("All checks passed")


if __name__ == "__main__":
    main()
