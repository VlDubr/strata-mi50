"""Recompute the live stream gaps and check the archived responses with Python 3."""
import hashlib
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "20261231-mi50x4-v0247-dsv41-perf6"
MODEL = "deepseek-v4.1-flash-1214-uncensored-iq2_xs"
CASES = ("stream64", "stream128", "stream256", "long_late", "two_streams", "long_long")
STRESS = ("sustain", "full", "two_reads")


def read(name):
    folder = OLD if name.startswith("p6") else ROOT
    if name == "p5live":
        folder = ROOT.parent / "20261231-mi50x4-v0247-dsv41-perf5"
    return [json.loads(line) for line in (folder / (name + ".jsonl")).read_bytes().splitlines()]


def check(run):
    assert not run["errors"] and run["model"] == MODEL and len(run["rows"]) == run["n"]
    assert run["total"] == sum(row["usage"]["completion_tokens"] for row in run["rows"])
    assert abs(run["wall"] - max(row["end"] for row in run["rows"])) < 1e-6
    for i, r in enumerate(run["rows"]):
        usage, timing = r["usage"], r["timings"]
        assert timing["cache_n"] == usage["prompt_tokens_details"]["cached_tokens"]
        assert timing["cache_n"] + timing["prompt_n"] == usage["prompt_tokens"]
        assert r["i"] == i and usage["completion_tokens"] > 0 and r["finish"] in ("length", "stop")
        assert 0 < r["ttft"] <= r["seconds"]
        assert abs(r["end"] - r["start"] - r["seconds"]) < 1e-6


def overlap(run):
    check(run)
    case = run["case"]
    readers = 2 if case == "two_reads" else 1
    arrivals, running = run["rows"][:readers], run["rows"][readers:]
    for row in run["rows"]:
        assert row["timings"]["cache_n"] == 0 and row["finish"] == "length"
        events = row["event_s"]
        gaps = sorted(y-x for x, y in zip(events, events[1:]))
        assert 2 <= len(events) == row["events"] and events[-1] <= row["seconds"]
        assert row["ttft"] == events[0] and 0 <= gaps[0] <= gaps[-1] == row["max_gap"]
        assert row["p95_gap"] == gaps[math.ceil(.95*len(gaps))-1]
    for a in arrivals:
        assert 3000 <= a["usage"]["prompt_tokens"] <= 3500
        assert a["usage"]["completion_tokens"] == 32
        if case.startswith("stream"):
            assert a["after_events"] == 0
        else:
            assert a["after_events"] == 12
            for r in running:
                assert r["start"] + r["event_s"][11] <= a["start"] < r["start"] + r["event_s"][-1]
    gap = max(row["max_gap"] for row in running)
    ttft = max(row["ttft"] for row in arrivals)
    print(case, "worst gap, prompt TTFT, wall", *(round(x, 4) for x in (gap, ttft, run["wall"])))
    return gap


def main():
    before, after = read("p7base"), read("p7exact")
    assert tuple(d["case"] for d in before) == tuple(d["case"] for d in after) == CASES
    assert sum(d["n"] for d in after) == 13
    for ref, test in zip(before, after):
        old, new = overlap(ref), overlap(test)
        assert old > 10 and new < 1
        assert ref["n"] == test["n"]
        for x, y in zip(ref["rows"], test["rows"]):
            assert all(x[k] == y[k] for k in ("input_hash", "sha256", "finish", "usage", "after_events"))
    stress = read("p7stress")
    assert tuple(d["case"] for d in stress) == STRESS
    for run, counts in zip(stress, ([32, 768], [32, 64, 80, 96, 112, 128, 144, 160], [32, 32, 512])):
        assert [r["usage"]["completion_tokens"] for r in run["rows"]] == counts
        assert overlap(run) < 1
    prompt, stream = stress[0]["rows"]
    assert prompt["end"] < stream["end"]
    assert sum(prompt["start"] < stream["start"] + t < prompt["start"] + prompt["ttft"]
               for t in stream["event_s"]) == 348
    cuts = read("p7drop")
    assert [r["victim"] for r in cuts] == [0, 1]
    for r in cuts:
        i = r["victim"]
        victim, survivor = r["rows"][i], r["rows"][1-i]
        assert victim["active"] == 2 and r["stable"] and r["pending"] == 0
        assert victim["sent"] < victim["disconnected"] < survivor["end"]
        if i == 1:
            assert victim["events"] == 60
        assert survivor["usage"]["completion_tokens"] == [160, 32][i] and survivor["finish"] == "length"
    brief = read("p7latency")
    assert [d["case"] for d in brief] == ["tiny", "short", "late_short"]
    for d, code in zip(brief, ("73821", "48167", "96412")):
        check(d)
        a, b = d["rows"]
        assert b["sha256"] == hashlib.sha256(code.encode()).hexdigest() and b["end"] < a["start"] + a["ttft"]
        print(d["case"], "reply", round(b["seconds"], 3))
    baseline, current = read("p6decode"), read("p7decode")
    assert len(baseline) == len(current) == 12
    for old, new in zip(baseline, current):
        assert old["model"] == new["model"] == MODEL
        assert old["n"] == new["n"] and old["repeat"] == new["repeat"]
        assert new["total"] == 128 * new["n"]
        assert [r["sha256"] for r in old["rows"]] == [r["sha256"] for r in new["rows"]]
    for n in (1, 2, 4, 8):
        batch = [r for r in current if r["n"] == n]
        assert len(batch) == 3
        print("decode", n, *(round(median(r[k] for r in batch), 2) for k in ("median_decode", "aggregate")))
    smoke = read("p7smoke")
    assert len(smoke) == 5 and all(len(r["rows"]) == 8 and all(x["ok"] for x in r["rows"]) for r in smoke)
    for mode in ("sampling", "penalty"):
        a, b = [v for v in smoke if v["mode"] == mode]
        assert [r["sha256"] for r in a["rows"]] == [r["sha256"] for r in b["rows"]]
    solo, repeat, eight = read("p7extra")
    for run in (solo, repeat, eight):
        check(run)
    x, y = solo["rows"][0], repeat["rows"][0]
    assert x["input_hash"] == y["input_hash"] and x["timings"]["cache_n"] == 0
    assert y["timings"]["prompt_n"] == 1
    # Compare each arithmetic path to like-for-like runs. The last-token
    # window on reuse and final prefill chunk can produce different picks.
    retry = read("p7replay")
    assert len(retry) == 12
    different = []
    for name in ("Talcum", "Aragonite", "Quartzite", "Amethyst"):
        rows = [r for r in retry if r["prefix"] == name]
        assert [r["repeat"] for r in rows] == [0, 1, 2]
        for r in rows:
            assert hashlib.sha256(r["output"].encode()).hexdigest() == r["sha256"]
        if name == "Talcum":
            rows = [x, y] + rows
        assert rows[0]["timings"]["cache_n"] == 0
        assert all(r["input_hash"] == rows[0]["input_hash"] for r in rows)
        assert all(r["timings"]["prompt_n"] == 1 and r["sha256"] == rows[1]["sha256"] for r in rows[1:])
        if rows[0]["sha256"] != rows[1]["sha256"]:
            different.append(name)
    print("different between first read and replay", different)
    cross = read("p7cross")
    assert len(cross) == 4
    for name, stem in (("Calcite", "p6extra"), ("Raven", "p5live")):
        ref = [d["rows"][0] for d in read(stem)[:2]]
        rows = [r for r in cross if r["prefix"] == name]
        assert [r["repeat"] for r in rows] == [0, 1]
        assert rows[-1]["timings"]["prompt_n"] == 1
        for r in rows:
            match = ref[int(r["timings"]["cache_n"] > 0)]
            assert r["timings"]["cache_n"] == match["timings"]["cache_n"]
            assert r["input_hash"] == match["input_hash"] and r["sha256"] == match["sha256"]
            assert hashlib.sha256(r["output"].encode()).hexdigest() == r["sha256"]
    for r in (x, y):
        print("input, cached, ms, tokens/s", r["usage"]["prompt_tokens"], r["timings"]["cache_n"],
              r["timings"]["prompt_ms"], round(1000 * r["usage"]["prompt_tokens"] / r["timings"]["prompt_ms"], 2))
    assert eight["n"] == 8 and all(r["timings"]["cache_n"] == 0 for r in eight["rows"])
    print("eight fresh", eight["prompt_tokens"], round(eight["wall"], 3), round(eight["ttft_max"], 3))
    rt = json.loads((ROOT / "p7runtime.json").read_bytes())
    assert rt["loaded"] and rt["health"] == "healthy" and rt["restarts"] == 0
    assert rt["model"] == MODEL and rt["concurrency"]["serving"] == 8
    assert rt["environment"]["STRATA_DS4_SHORT_ROUNDS"] == "32" and rt["image"].endswith("-perf7")
    assert rt["sha256"] == "ceee210bb1f7d4567a27fe367614b296cfe4300ce622e3c172f3e454abfd0d86"
    assert rt["environment"]["STRATA_DS4_PROMPT_BATCH"] == "1"
    assert rt["environment"]["STRATA_DS4_PROMPT_BATCH_MS"] == "50"
    assert rt["environment"]["STRATA_DS4_STREAM_ROUNDS"] == "4"
    assert (ROOT/"p7tokenizer.log").read_text().strip().endswith("OK")
    print("All checks passed")


if __name__ == "__main__":
    main()
