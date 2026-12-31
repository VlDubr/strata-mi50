"""Verify the archived live comparisons, including every individual answer."""
from pathlib import Path
import json
import statistics
import sys

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
PREVIOUS = ROOT.parent / "20261231-mi50x4-v0247-dsv41-perf7"
sys.path.insert(0, str(REPO / "tools"))
import mi50_ttft_compare as paired

MODEL = "deepseek-v4.1-flash-1214-uncensored-iq2_xs"
CASES = ("stream64", "stream128", "stream256", "long_late", "two_streams",
         "long_long", "sustain", "full", "two_reads")


def read(name, folder=ROOT):
    raw = (folder / (name + ".jsonl")).read_bytes().splitlines()
    return [json.loads(line) for line in raw]


def same(old, new):
    assert old["case"] == new["case"]
    assert old["model"] == new["model"] == MODEL
    assert old["n"] == new["n"] == len(old["rows"]) == len(new["rows"])
    assert not old["errors"] and not new["errors"]
    for i, (a, b) in enumerate(zip(old["rows"], new["rows"])):
        assert a["i"] == b["i"] == i
        assert a["timings"]["cache_n"] == b["timings"]["cache_n"] == 0
        assert a["finish"] == b["finish"] == "length"
        for field in ("input_hash", "sha256", "usage"):
            assert a[field] == b[field], (old["case"], i, field)
        for row in (a, b):
            assert row["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
            assert row["usage"]["prompt_tokens"] == row["timings"]["prompt_n"]
            assert 0 < row["ttft"] <= row["seconds"]
            assert abs(row["end"] - row["start"] - row["seconds"]) < 1e-6


def overlap(name):
    old, new = (paired.load([ROOT / (name + ".jsonl")]) for name in ("p8base", name))
    assert tuple(old) == tuple(new) == CASES
    paired.compare(old, new)  # includes rate and max gap from raw SSE event times
    rates, starts, pauses = [], [], []
    for case in CASES:
        ref, test = old[case], new[case]
        same(ref, test)
        n = 2 if case == "two_reads" else 1
        before = [r["ttft"] for r in ref["rows"][:n]]
        after = [r["ttft"] for r in test["rows"][:n]]
        speed = [b["decode"] / a["decode"] for a, b in zip(ref["rows"][n:], test["rows"][n:])]
        rates.extend(speed)
        starts.extend(zip(sorted(before), sorted(after)))
        gap = max(r["max_gap"] for r in test["rows"][n:])
        pauses.append(gap)
        print(case, "prompt TTFT", [round(x, 3) for x in before], [round(x, 3) for x in after],
              "lowest active rate ratio", round(min(speed), 4), "largest gap", round(gap, 4))
    print("Ongoing answers", len(rates), "min/median rate ratio", min(rates), statistics.median(rates))
    print("TTFT median of relative changes", statistics.median(b/a-1 for a, b in starts))
    print("Worst active gap", max(pauses))
    if name == "p8bexact":
        assert len(rates) == 16 and min(rates) > .95 and statistics.median(rates) >= 1
        assert len(starts) == 10 and statistics.median(b/a for a, b in starts) < 1
        assert max(pauses) < 1


def groups(name):
    baseline, candidate = read("p8groupbase"), read(name)
    assert len(baseline) == len(candidate) == 3
    for old, new, n in zip(baseline, candidate, (1, 2, 8)):
        same(old, new)
        assert old["n"] == n and old["total"] == new["total"] == n*32
        for run in (old, new):
            times = [r["ttft"] for r in run["rows"]]
            assert max(times) == run["ttft_max"]
            print(n, "first / median / last / wall", *(round(x, 3) for x in
                  (min(times), statistics.median(times), max(times), run["wall"])))
    assert min(r["end"] for r in candidate[-1]["rows"]) < max(
        r["start"] + r["ttft"] for r in candidate[-1]["rows"])
    if name != "p8bgroupnew":
        return
    replays = read("p8replay")
    assert len(replays) == 2
    for run in replays:
        assert not run["errors"] and len(run["rows"]) == 8
        for x, y in zip(candidate[-1]["rows"], run["rows"]):
            assert x["input_hash"] == y["input_hash"]
            assert y["timings"]["prompt_n"] == 1
            assert y["timings"]["cache_n"] == x["usage"]["prompt_tokens"] - 1
    effective = [1000 * r["usage"]["prompt_tokens"] / r["timings"]["prompt_ms"]
                 for d in replays for r in d["rows"]]
    print("Median effective cached rate", round(statistics.median(effective)))
    mismatches = sum(x["sha256"] != y["sha256"] for x, y in zip(candidate[-1]["rows"], replays[0]["rows"]))
    print("Different fresh versus cached", mismatches)
    assert [r["sha256"] for r in replays[0]["rows"]] == [r["sha256"] for r in replays[1]["rows"]]


def stress():
    trials = read("p8stress")
    assert [r["case"] for r in trials] == ["full", "full", "four_long"]
    saturated = [read("p8bexact")[7], *trials[:2]]
    for trial in trials:
        assert trial["model"] == MODEL and not trial["errors"]
        limits = [32, 64, 80, 96, 112, 128, 144, 160] if trial["case"] == "full" else [128]*4
        assert trial["n"] == len(trial["rows"]) == len(limits)
        for i, (row, limit) in enumerate(zip(trial["rows"], limits)):
            paired.check_row(row, f"{trial['case']} row {i}")
            assert row["i"] == i and row["usage"]["completion_tokens"] == limit
        if trial["case"] == "full":
            prompt, *others = trial["rows"]
            assert prompt["after_events"] == 12
            for other in others:
                assert other["event_s"][11] <= prompt["start"] - other["start"] < other["event_s"][-1]
        else:
            assert all(r["kind"] == "long" and not r["after_events"] for r in trial["rows"])
            assert min(r["end"] for r in trial["rows"]) < max(r["start"] + r["ttft"] for r in trial["rows"])
            print("four long", sorted(round(r["ttft"], 3) for r in trial["rows"]),
                  "worst gap", max(r["max_gap"] for r in trial["rows"]))
    for i in range(8):
        assert len({d["rows"][i]["input_hash"] for d in saturated}) == 3
    print("full TTFT", [round(d["rows"][0]["ttft"], 3) for d in saturated])
    print("full median rates", [round(statistics.median(r["decode"] for r in d["rows"][1:]), 3)
                                for d in saturated])


def regressions():
    baseline, candidate = read("p7decode", PREVIOUS), read("p8decode")
    assert len(baseline) == len(candidate) == 12
    for old, new in zip(baseline, candidate):
        assert old["model"] == new["model"] == MODEL
        assert old["n"] == new["n"] and old["repeat"] == new["repeat"]
        assert new["total"] == 128 * new["n"]
        assert [r["sha256"] for r in new["rows"]] == [r["sha256"] for r in old["rows"]]
    for n in (1, 2, 4, 8):
        batch = [r for r in candidate if r["n"] == n]
        assert len(batch) == 3
        print("decode", n, *(round(statistics.median(r[k] for r in batch), 2)
                            for k in ("median_decode", "aggregate")))
    smoke = read("p8smoke")
    assert len(smoke) == 5 and all(len(r["rows"]) == 8 and all(x["ok"] for x in r["rows"]) for r in smoke)
    for mode in ("sampling", "penalty"):
        a, b = [v for v in smoke if v["mode"] == mode]
        assert [r["sha256"] for r in a["rows"]] == [r["sha256"] for r in b["rows"]]
    cuts = read("p8drop")
    assert [r["victim"] for r in cuts] == [0, 1]
    for r in cuts:
        i = r["victim"]
        victim, survivor = r["rows"][i], r["rows"][1-i]
        assert victim["active"] == 2 and r["stable"] and r["pending"] == 0
        assert victim["sent"] < victim["disconnected"] < survivor["end"]
        assert survivor["usage"]["completion_tokens"] == [160, 32][i] and survivor["finish"] == "length"
    brief = read("p8latency")
    assert [d["case"] for d in brief] == ["tiny", "short", "late_short"]
    for d, ref in zip(brief, read("p7latency", PREVIOUS)):
        assert not d["errors"] and d["rows"][1]["sha256"] == ref["rows"][1]["sha256"]
        assert d["rows"][1]["end"] < d["rows"][0]["start"] + d["rows"][0]["ttft"]
    originals = {r["prefix"]: r for f in ("p7cross", "p7replay")
                 for r in read(f, PREVIOUS) if r["timings"]["prompt_n"] == 1}
    cross = read("p8cross")
    assert len(cross) == len(originals) == 6 and {r["prefix"] for r in cross} == set(originals)
    for r in cross:
        ref = originals[r["prefix"]]
        assert r["timings"]["prompt_n"] == 1
        assert r["timings"]["cache_n"] == ref["timings"]["cache_n"]
        assert all(r[k] == ref[k] for k in ("input_hash", "sha256", "usage"))
    print("Matching warm solo responses across builds", len(cross))
    rt = json.loads((ROOT / "p8runtime.json").read_bytes())
    assert rt["loaded"] and rt["health"] == "healthy" and rt["restarts"] == 0
    assert rt["model"] == MODEL and rt["concurrency"]["serving"] == 8
    assert rt["image"].endswith("-perf8b") and rt["environment"]["STRATA_DS4_STREAM_ROUNDS"] == "4"
    assert rt["sha256"] == "4ba17aeaaaaa44f64656d8390ccafecceb9da6eca392616beb8411e1d515d1a0"
    assert (ROOT/"p8tokenizer.log").read_text().strip().endswith("OK")


if __name__ == "__main__":
    for trial, group in (("p8exact", "p8groupnew"), ("p8bexact", "p8bgroupnew")):
        print(trial)
        overlap(trial)
        groups(group)
    stress()
    regressions()
    print("All checks passed")
