"""Check the archived MI50 mixed-length runs. Run with Python 3."""
import hashlib
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "20261231-mi50x4-v0247-dsv41-perf5"
MODEL = "deepseek-v4.1-flash-1214-uncensored-iq2_xs"
CODES = {
    "tiny": ["73821"], "short": ["48167"], "late_tiny": ["25749"],
    "late_short": ["96412"], "mixed": ["83654", "51238"], "late_mixed": ["58320", "42916"],
    "late_seven": ["76215"],
}


def read(name):
    folder = OLD if name.startswith("p5") else ROOT
    return [json.loads(line) for line in (folder / (name + ".jsonl")).read_bytes().splitlines()]


def check_requests(run):
    assert run["model"] == MODEL and len(run["rows"]) == run["n"]
    assert run["total"] == sum(row["usage"]["completion_tokens"] for row in run["rows"])
    assert abs(run["wall"] - max(row["end"] for row in run["rows"])) < 1e-6
    for row in run["rows"]:
        usage, timing = row["usage"], row["timings"]
        assert timing["cache_n"] == usage["prompt_tokens_details"]["cached_tokens"]
        assert timing["cache_n"] + timing["prompt_n"] == usage["prompt_tokens"]
        assert usage["completion_tokens"] > 0 and row["finish"] in ("length", "stop")
        assert 0 < row["ttft"] <= row["seconds"]
        assert abs(row["end"] - row["start"] - row["seconds"]) < 1e-6


def small(run):
    return [r for r in run["rows"] if r["kind"] != "long"]


def latency(name, cases):
    runs = read(name)
    assert [r["case"] for r in runs] == cases
    for run in runs:
        check_requests(run)
        case = run["case"]
        delay_ms = 450 if case.startswith("late_") else 0
        assert all(r["delay_ms"] == delay_ms and abs(r["start"] - delay_ms/1000) < .05 for r in small(run))
        assert not run["errors"]
        assert all(r["timings"]["cache_n"] == 0 for r in run["rows"])
        for r in run["rows"]:
            assert r["events"] > 0 and 0 <= r["max_gap"] <= r["seconds"]
            if r["kind"] == "long":
                assert 3000 <= r["usage"]["prompt_tokens"] <= 3500
                assert r["usage"]["completion_tokens"] == 32
        if case in CODES:
            assert len(small(run)) == len(CODES[case])
            for row, answer in zip(small(run), CODES[case]):
                assert row["sha256"] == hashlib.sha256(answer.encode()).hexdigest()
        else:
            assert small(run)[0]["usage"]["completion_tokens"] == int(case[6:])
        print(name, case, "wall", round(run["wall"], 3), "short TTFT, completion, gap",
              [tuple(round(r[k], 3) for k in ("ttft", "seconds", "max_gap")) for r in small(run)])
    return runs


def paired(before, after, identical):
    for a, b in zip(before, after):
        assert a["case"] == b["case"] and a["n"] == b["n"]
        for x, y in zip(a["rows"], b["rows"]):
            assert (x["i"], x["kind"], x["delay_ms"]) == (y["i"], y["kind"], y["delay_ms"])
            assert x["usage"]["completion_tokens"] == y["usage"]["completion_tokens"]
            if identical:
                for k in ("input_hash", "sha256", "finish", "usage"):
                    assert x[k] == y[k], (a["case"], x["i"], k)
            else:
                assert x["input_hash"] != y["input_hash"]
        for x, y in zip(small(a), small(b)):
            reduction = 100 * (1 - y["ttft"] / x["ttft"])
            print(a["case"], x["kind"], "TTFT reduction %", round(reduction, 2))


def main():
    cases = ["tiny", "short", "late_tiny", "late_short", "mixed"]
    exact = ["tiny", "short", "late_short"]
    control = latency("p6pairs", exact)
    rejected = read("p6exact")
    assert [r["errors"] for r in rejected] == [[], [], ["row 0 different sha256"]]
    for a, b in zip(control, rejected):
        assert a["case"] == b["case"]
        for x, y in zip(a["rows"], b["rows"]):
            assert x["input_hash"] == y["input_hash"] and y["timings"]["cache_n"] == 0
            assert (x["sha256"] != y["sha256"]) == (a["case"] == "late_short" and y["i"] == 0)
    candidate = latency("p6bexact", exact)
    paired(control, candidate, True)
    for run in candidate:
        long, short = run["rows"]
        assert short["end"] < long["start"] + long["ttft"]
    paired(latency("p6base", cases), latency("p6live", cases), False)
    extra = latency("p6more", ["late_mixed", "stream16", "stream32", "stream64"])
    assert small(extra[-1])[0]["max_gap"] > 10
    for run in extra[:3]:
        assert max(r["end"] for r in small(run)) < min(r["start"] + r["ttft"] for r in run["rows"] if r["kind"] == "long")
    full, = latency("p6full", ["late_seven"])
    assert full["n"] == 8 and len(small(full)) == 1
    assert small(full)[0]["end"] < min(r["start"] + r["ttft"] for r in full["rows"] if r["kind"] == "long")
    baseline, current = read("p5cdecode"), read("p6decode")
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
    smoke = read("p6smoke")
    assert len(smoke) == 5 and all(len(r["rows"]) == 8 and all(x["ok"] for x in r["rows"]) for r in smoke)
    for mode in ("sampling", "penalty"):
        a, b = [v for v in smoke if v["mode"] == mode]
        assert [r["sha256"] for r in a["rows"]] == [r["sha256"] for r in b["rows"]]
    solo, repeat, eight = read("p6extra")
    for run in (solo, repeat, eight):
        check_requests(run)
        assert not run["errors"]
    x, y = solo["rows"][0], repeat["rows"][0]
    assert x["input_hash"] == y["input_hash"] and x["timings"]["cache_n"] == 0
    assert y["timings"]["prompt_n"] == 1 and x["sha256"] == y["sha256"]
    for r in (x, y):
        print("input, cached, ms, tokens/s", r["usage"]["prompt_tokens"], r["timings"]["cache_n"],
              r["timings"]["prompt_ms"], round(1000 * r["usage"]["prompt_tokens"] / r["timings"]["prompt_ms"], 2))
    assert eight["n"] == 8 and all(r["timings"]["cache_n"] == 0 for r in eight["rows"])
    print("eight fresh", eight["prompt_tokens"], round(eight["wall"], 3), round(eight["ttft_max"], 3))
    rt = json.loads((ROOT / "p6runtime.json").read_bytes())
    assert rt["loaded"] and rt["health"] == "healthy" and rt["restarts"] == 0
    assert rt["model"] == MODEL and rt["concurrency"]["serving"] == 8
    assert rt["environment"]["STRATA_DS4_SHORT_ROUNDS"] == "32" and rt["image"].endswith("-perf6b")
    assert rt["sha256"] == "51b270dba3d407d5bf15b0696b65775f2da76c01320ce98b53111811a98d4745"
    assert rt["environment"]["STRATA_DS4_PROMPT_BATCH"] == "1"
    assert rt["environment"]["STRATA_DS4_PROMPT_BATCH_MS"] == "50"
    assert (ROOT/"p6btokenizer.log").read_text().strip().endswith("OK")
    cancel, recovery = read("p6drop")
    assert cancel["case"] == "cancel" and recovery["case"] == "recovery"
    assert cancel["disconnect"]["active"] == 3 and cancel["disconnect"]["i"] == 0
    assert not cancel["errors"] and not recovery["errors"]
    rows = recovery["rows"] + cancel["rows"]
    assert [r["sha256"] for r in rows] == [hashlib.sha256(code.encode()).hexdigest()
                                           for code in ("30714", "95183", "42876")]
    assert all(r["timings"]["cache_n"] == 0 for r in rows)
    print("All checks passed")


if __name__ == "__main__":
    main()
