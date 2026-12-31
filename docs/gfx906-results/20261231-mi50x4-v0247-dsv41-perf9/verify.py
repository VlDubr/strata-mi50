"""Recheck the live four-MI50 results. Run this file with Python 3."""
import json
from math import isclose
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
PREV = HERE.with_name("20261231-mi50x4-v0247-dsv41-perf8")
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "tools"))
from mi50_tail_compare import compare, load, metrics
from mi50_ttft_compare import check_row
from mi50_stream_overlap import CASES, LATE, TRIGGER
from mi50_prompt_batch import digest
from p9burst import groups
from p9check import question
from mi50_overflow import prompts, validate

MODEL = "deepseek-v4.1-flash-1214-uncensored-iq2_xs"


def read(name, folder=HERE):
    return load(folder / (name + ".jsonl"))


def bursts(suffix):
    inputs = set()
    same_input = []
    by_rank = []
    ratios = {key: [] for key in ("first", "median", "penultimate", "last", "wall", "decode")}
    for control, trial in (("p9base", suffix + "new"), ("p9ref", suffix + "alternate")):
        old, new = read(control), read(trial)
        print(control, trial)
        print(compare(old, new))
        assert [x["case"] for x in new] == ["eight", "sustained", "four"]
        expected = dict(groups(control == "p9ref"))
        for a, b, n, limit in zip(old, new, (8, 8, 4), (32, 128, 128)):
            assert b["model"] == MODEL and b["n"] == n
            for x in (a, b):
                assert max(r["start"] for r in x["rows"]) < .1
                assert all(r["usage"]["completion_tokens"] == limit for r in x["rows"])
                if limit == 128:
                    for r in x["rows"]:
                        check_row(r, x["case"])
                    print("Maximum gap", round(max(r["max_gap"] for r in x["rows"]), 4))
            assert [r["input_hash"] for r in b["rows"]] == [
                digest(json.dumps([dict(role="user", content=t)])) for t in expected[b["case"]]]
            inputs.update(r["input_hash"] for r in b["rows"])
            times = [[r["ttft"] for r in run["rows"]] for run in (a, b)]
            same_input.extend(y - x for x, y in zip(*times))
            by_rank.extend(y - x for x, y in zip(*map(sorted, times)))
            before = metrics(a, control)
            after = metrics(b, trial)
            for key, series in ratios.items():
                series.append(after[key] / before[key])
    assert len(inputs) == len(same_input) == len(by_rank) == 40
    print("Earlier by rank", sum(d < 0 for d in by_rank), "largest delay", round(max(by_rank), 3))
    print("Earlier by input", sum(d < 0 for d in same_input))
    print("Paired median changes", {k: round(100*(median(v)-1), 2) for k, v in ratios.items()})
    assert median(ratios["last"]) < .98 and max(ratios["last"]) < 1.05
    assert median(ratios["penultimate"]) < 1 and median(ratios["wall"]) < 1
    assert median(ratios["first"]) < 1.08
    if suffix != "p9":
        assert median(ratios["decode"]) >= 1.0 and min(ratios["decode"]) > .93


def ordinary(suffix):
    old, new = read("p8decode", PREV), read(suffix + "decode")
    assert len(old) == len(new) == 12
    for a, b in zip(old, new):
        assert a["model"] == b["model"] == MODEL
        assert (a["n"], a["repeat"]) == (b["n"], b["repeat"])
        assert b["total"] == 128 * b["n"] and len(b["rows"]) == b["n"]
        assert [x["sha256"] for x in a["rows"]] == [x["sha256"] for x in b["rows"]]
        for group in (a, b):
            assert all(x["finish"] == "length" and x["usage"]["completion_tokens"] == 128
                       for x in group["rows"])
            assert isclose(group["wall"], max(x["end"] for x in group["rows"]))
            assert isclose(group["aggregate"], group["total"] / group["wall"])
            assert isclose(group["median_decode"], median(x["decode"] for x in group["rows"]))
    for n in (1, 2, 4, 8):
        batch = [r for r in new if r["n"] == n]
        assert len(batch) == 3
        print("Decode", n, *(round(median(r[k] for r in batch), 2)
                            for k in ("median_decode", "aggregate")))
    smoke = read(suffix + "smoke")
    assert len(smoke) == 5 and all(len(r["rows"]) == 8 and all(x["ok"] for x in r["rows"]) for r in smoke)
    for mode in ("sampling", "penalty"):
        a, b = [v for v in smoke if v["mode"] == mode]
        assert [x["sha256"] for x in a["rows"]] == [x["sha256"] for x in b["rows"]]


def extra():
    cold, warm, one, two, drop = read("p9extra")
    assert [d["case"] for d in (cold, warm, one, two, drop)] == ["solo", "replay", "replay", "replay", "drop"]
    assert not any(d["errors"] for d in (cold, warm, one, two))
    assert cold["n"] == warm["n"] == 1 and one["n"] == two["n"] == 8
    for a, b in ((cold, warm), (read("p9creheat")[0], one), (one, two)):
        assert a["model"] == b["model"] == MODEL
        assert a["n"] == len(b["rows"]) == len(a["rows"])
        for x, y in zip(a["rows"], b["rows"]):
            assert y["input_hash"] == x["input_hash"]
            for row in (x, y):
                assert row["finish"] == "length" and row["usage"]["completion_tokens"] == 32
                assert row["timings"]["cache_n"] == row["usage"]["prompt_tokens_details"]["cached_tokens"]
                assert row["timings"]["cache_n"] + row["timings"]["prompt_n"] == row["usage"]["prompt_tokens"]
            assert y["timings"]["cache_n"] == x["usage"]["prompt_tokens"] - 1
            assert y["timings"]["prompt_n"] == 1 and y["usage"]["completion_tokens"] == 32
        changes = sum(x["sha256"] != y["sha256"] for x, y in zip(a["rows"], b["rows"]))
        print(a["case"], "to", b["case"], "different hashes", changes)
        assert changes == (1 if a is cold else 0 if a is one else 6)
    assert cold["rows"][0]["timings"]["cache_n"] == 0
    for item in (cold, warm):
        r = item["rows"][0]
        print(item["case"], r["usage"]["prompt_tokens"], r["timings"]["prompt_ms"],
              round(1000 * r["usage"]["prompt_tokens"] / r["timings"]["prompt_ms"], 2))
    assert drop["stable"] and drop["pending"] == 0 and len(drop["rows"]) == 4
    victim = drop["rows"][2]
    assert victim["disconnected"] and victim["active"] >= 2
    for i, r in enumerate(drop["rows"]):
        if i != 2:
            assert r["timings"]["cache_n"] == 0 and r["finish"] == "length" and r["usage"]["completion_tokens"] == 32
    mixed = read("p9mixed")
    assert [d["case"] for d in mixed] == ["stream256", "full", "two_reads"]
    for d in mixed:
        assert d["model"] == MODEL and not d["errors"] and len(d["rows"]) == d["n"]
        readers = 2 if d["case"] == "two_reads" else 1
        specs = CASES[d["case"]]
        assert len(specs) == d["n"]
        for i, (r, (_, kind, limit)) in enumerate(zip(d["rows"], specs)):
            assert r["kind"] == kind and r["i"] == i and r["usage"]["completion_tokens"] == limit
            trigger = TRIGGER if i < readers and d["case"] in LATE else 0
            assert r["after_events"] == trigger
            if trigger:
                for other in d["rows"][readers:]:
                    t = other["event_s"]
                    assert other["start"] + t[trigger - 1] <= r["start"] < other["start"] + t[-1]
            check_row(r, d["case"])
        print(d["case"], "max gap on long replies", round(max(r["max_gap"] for r in d["rows"][readers:]), 4))


def twelve():
    from p9twelve import prompts as long_prompts
    expected = [digest(json.dumps([dict(role="user", content=t)])) for t in long_prompts()]
    run, = read("p9ctwelve")
    assert run["n"] == 12 and run["model"] == MODEL and run["case"] == "twelve"
    assert [x["input_hash"] for x in run["rows"]] == expected
    assert max(x["start"] for x in run["rows"]) < .1
    assert all(x["usage"]["completion_tokens"] == 32 and 1100 < x["timings"]["prompt_n"] < 1400
               for x in run["rows"])
    print("p9ctwelve", metrics(run, "p9ctwelve"))


def overflow():
    for suffix in ("cover", "dover", "eover", "fover", "cstagger", "fstagger"):
        run, = read("p9" + suffix)
        validate(run, [[dict(role="user", content=t)] for t in prompts("Fjord" if suffix.endswith("stagger") else "Ridge")])
        print(suffix, run["short_ttft"], run["wall"])
        if suffix in ("dover", "eover", "fover"):
            before, = read("p9cover")
            assert all(x["sha256"] == y["sha256"] for x, y in zip(run["rows"], before["rows"]))
        if suffix == "fstagger":
            before, = read("p9cstagger")
            assert all(x["input_hash"] == y["input_hash"] and x["usage"] == y["usage"]
                       for x, y in zip(run["rows"], before["rows"]))
            changed = sum(x["sha256"] != y["sha256"] for x, y in zip(run["rows"], before["rows"]))
            print("Rejected staggered run, different hashes", changed)
            assert changed == 9
    assert "Different sha256 on row 0" in (HERE / "p9e-rejection.log").read_text()


def after_restart():
    log = (HERE / "p9placement.log").read_text().splitlines()
    assert sum(" restored " in line for line in log) == 3
    assert [int(line.split()[1]) for line in log if line.startswith("ds4:")] == [
        4717, 4717, 4719, 4717, 4719, 4717, 4719]
    runs = read("p9creheat") + read("p9csustain")
    assert len(runs) == 3
    different = []
    for trial, repeat in zip(read("p9calternate"), runs):
        assert trial["model"] == repeat["model"] == MODEL
        assert trial["case"] == repeat["case"] and trial["n"] == repeat["n"]
        assert max(x["start"] for x in repeat["rows"]) < .1
        print("After restart", repeat["case"], metrics(repeat, repeat["case"]))
        count = 0
        for a, b in zip(trial["rows"], repeat["rows"]):
            assert a["input_hash"] == b["input_hash"] and a["usage"] == b["usage"]
            count += a["sha256"] != b["sha256"]
            if trial["case"] != "eight":
                check_row(b, repeat["case"])
        different.append(count)
    arithmetic, = read("p9check")
    assert arithmetic["model"] == MODEL and arithmetic["n"] == len(arithmetic["rows"]) == 8
    for i, r in enumerate(arithmetic["rows"]):
        assert r["input_hash"] == digest(json.dumps([dict(role="user", content=question(i))]))
        assert r["i"] == i and r["ok"] and r["finish"] == "stop" and r["sha256"] == digest(str(61 - i))
    print("Eight arithmetic responses verified")
    print("Different response hashes after restart", different)
    assert different == [7, 8, 4]
    before, after = read("p9cdecode"), read("p9csteady")
    assert len(before) == len(after) == 12
    changed = 0
    for original, repeat in zip(before, after):
        n = original["n"]
        assert original["model"] == repeat["model"] == MODEL and repeat["n"] == n
        assert original["repeat"] == repeat["repeat"]
        assert repeat["total"] == 128 * n and len(repeat["rows"]) == n
        assert isclose(repeat["wall"], max(r["end"] for r in repeat["rows"]))
        assert isclose(repeat["aggregate"], repeat["total"] / repeat["wall"])
        assert isclose(repeat["median_decode"], median(x["decode"] for x in repeat["rows"]))
        for a, b in zip(original["rows"], repeat["rows"]):
            assert b["finish"] == "length" and b["usage"]["completion_tokens"] == 128
            assert a["usage"]["prompt_tokens"] == b["usage"]["prompt_tokens"]
            changed += a["sha256"] != b["sha256"]
    print("Different decode hashes after restart", changed)
    assert changed == 45
    for n in (1, 2, 4, 8):
        batch = [r for r in after if r["n"] == n]
        assert len(batch) == 3
        print("Current rate", n, *(round(median(r[k] for r in batch), 2)
                                   for k in ("median_decode", "aggregate")))


if __name__ == "__main__":
    print("Rejected build, regular groups only")
    bursts("p9d")
    for prefix in ('p9', 'p9b', 'p9c'):
        bursts(prefix)
        ordinary(prefix)
    gain32 = [read(c)[0]["ttft_max"] / read(b)[0]["ttft_max"] for b, c in
              (("p9bnew", "p9cnew"), ("p9balternate", "p9calternate"))]
    assert median(gain32) < 1 and max(gain32) < 1.05
    assert (HERE / "p9tokenizer.log").read_text().strip().endswith("OK")
    after_restart()
    extra()
    twelve()
    overflow()
    state = json.loads((HERE / "p9cruntime.json").read_bytes())
    assert state["loaded"] and state["concurrency"]["serving"] == 8
    assert state["health"] == "healthy" and state["restarts"] == 0
    assert state["model"] == MODEL and state["image"].endswith("-perf9c")
    assert state["cpipe"] == "auto"
    assert state["initial_profile_sha256"] == "5893945da07a0edfc297b4672bcca5df30370b797807cfc194f0bf910c3b5360"
    assert state["sha256"] == "2f68a327433f1ed4504b5fe474d7d2e964c0b070892098bc68faa8c4e6dcc1c8"
    assert state["environment"] == json.loads((PREV / "p8runtime.json").read_bytes())["environment"]
    print("All checks passed")
