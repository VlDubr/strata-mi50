"""Verify the captured measurements. Run in normal Python (assertions enabled)."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def read(stem):
    return [json.loads(line) for line in (HERE / (stem + ".jsonl")).read_text().splitlines()]


def check(trials, tokens):
    for t in trials:
        n = t["n"]
        assert t["total"] == tokens * n and len(t["rows"]) == n
        assert {r["i"] for r in t["rows"]} == set(range(n))
        assert abs(t["aggregate"] - t["total"] / t["wall"]) < 1e-6
        assert abs(t["median_decode"] - median(r["decode"] for r in t["rows"])) < 1e-6
        for r in t["rows"]:
            assert r["finish"] == "length" and r["usage"]["completion_tokens"] == tokens
            assert len(r["sha256"]) == 64


def stats(stem):
    groups = defaultdict(list)
    trials = read(stem)
    check(trials, 128)
    for t in trials:
        groups[t["n"]].append(t)
    for n, rows in groups.items():
        assert [x["repeat"] for x in rows] == list(range(len(rows)))
        print(stem, n, *(round(median(t[k] for t in rows), 3) for k in ("aggregate", "median_decode")),
              "aggregate by run", *(round(t["aggregate"], 3) for t in rows))


def hashes(stem):
    return {(t["n"], t["repeat"], r["i"]): r["sha256"] for t in read(stem) for r in t["rows"]}


def gpu():
    timing = defaultdict(list)
    for s in (HERE / "gpu3.log").read_text().splitlines():
        if s.startswith("board="):
            mode = "golden"
        if s.startswith("mode="):
            mode = s[-1]
        if s.startswith("MI50 IQ"):
            _, fmt, n, _, op, _, val = s.split()
            timing[fmt, n, op, mode].append(float(val.split("=")[1]))
    for key in sorted({k[:3] for k in timing}):
        rows = [timing[key + (mode,)] for mode in ("0", "3")]
        assert all(len(r) == 4 for r in rows)
        print(*key, "median us", *(round(median(r), 3) for r in rows))
    assert (HERE / "gpu3.log").read_text().count("MI50 compare: 8 buffers, 0 errors") == 16
    alt = (HERE / "gpu-alt.log").read_text()
    assert alt.count("MI50 compare: 8 buffers, 0 errors") == 4 and "ALL OK" in alt
    for n in ("n=1", "n=2"):
        us = [float(s.split("median_us=")[1]) for s in alt.splitlines()
              if s.startswith("MI50 IQ") and " down " in s and n in s]
        assert len(us) == 16
        print("Q3_K down", n, "median us", median(us[0::4] + us[1::4]), median(us[2::4] + us[3::4]))


def gate_check():
    raw = (HERE / "gpu-gate.log").read_text()
    assert raw.count("MI50 compare: 8 buffers, 0 errors") == 8
    for fmt in ("IQ2_XXS", "IQ2_XS"):
        for n in ("n=1", "n=2"):
            rows = [s for s in raw.splitlines() if s.startswith("MI50 " + fmt + "/Q3_K") and
                    " gate_up " in s and n in s]
            us = [float(s.split("median_us=")[1]) for s in rows]
            assert len(us) == 12
            assert len({s.split("hash=")[1].split()[0] for s in rows}) == 1
            print(fmt, n, "gate/up median us", *(round(median(us[i::3]), 3) for i in range(3)))


def paired_builds():
    elapsed = [0.0, 0.0]
    for suffix in ("", "_hold"):
        before = hashes("perf2" + suffix)
        assert before == hashes("perf3" + suffix) and len(before) == (27 if suffix else 45)
        for i, stem in enumerate(("perf2", "perf3")):
            runs = read(stem + suffix)
            assert len(runs) == (6 if suffix else 12)
            elapsed[i] += sum(t["wall"] for t in runs if t["repeat"] > 0)
        ref, final = (read(stem + suffix) for stem in ("perf2", "perf3"))
        for n in {t["n"] for t in ref}:
            metric = "median_decode" if n == 1 else "aggregate"
            old, new = (median(t[metric] for t in group if t["n"] == n) for group in (ref, final))
            assert new >= old * 0.985
    assert elapsed[1] < elapsed[0] * 0.995
    print("perf2 and perf3 short response hashes match, warm group wall seconds", *elapsed)


def transition():
    tests = read("transition")
    assert len(tests) == 15
    groups = tests[2::3]
    assert all(t["n"] == 8 for t in tests[0::3]) and all(t["n"] == 2 for t in tests[1::3])
    check(tests[0::3] + tests[1::3], 16)
    check(groups, 128)
    first = next(t for t in read("perf3") if t["n"] == 4)
    for t in groups:
        assert t["n"] == 4
        assert [r["sha256"] for r in t["rows"]] == [r["sha256"] for r in first["rows"]]
        assert [r["timings"]["cache_n"] for r in t["rows"]] == [35, 35, 0, 0]
    values = [t["aggregate"] for t in groups]
    print("N=4 two cached, two fresh (min, median, max)", min(values), median(values), max(values))


def unseen():
    runs = read("sustained")
    check(runs, 512)
    assert [t["n"] for t in runs] == [1, 8]
    for t in runs:
        assert all(r["timings"]["cache_n"] == 0 for r in t["rows"])
        print("512 tokens", t["n"], t["aggregate"], t["median_decode"], t["ttft_max"])
    runs = read("length_study")
    check(runs, 64)
    assert len(runs) == 2
    for i, t in enumerate(runs):
        assert t["n"] == 1
        r = t["rows"][0]
        p = r["timings"]
        assert p["cache_n"] == r["usage"]["prompt_tokens_details"]["cached_tokens"] == (8440 if i else 0)
        assert r["usage"]["prompt_tokens"] == p["prompt_n"] + p["cache_n"] == 8441
        print("8441 tokens", p["cache_n"], p["prompt_ms"], 8441000 / p["prompt_ms"])


def main():
    gpu()
    gate_check()
    paired_builds()
    transition()
    unseen()
    print("workload, concurrency, aggregate median, decode median, individual aggregate rates")
    for stem in ("v1control", "v1hold", "resident", "kernels", "cost", "tiled", "perf2", "perf3"):
        stats(stem)
        if stem.startswith("v1"):
            continue
        stats(stem + "_hold")
    for f in sorted(HERE.glob("*_long.jsonl")):
        trials = read(f.stem)
        check(trials, 64)
        assert len(trials) == 2
        for i, t in enumerate(trials):
            r = t["rows"][0]
            p, u = r["timings"], r["usage"]
            assert p["cache_n"] == u["prompt_tokens_details"]["cached_tokens"] == (3400 if i else 0)
            assert u["prompt_tokens"] == 3401 and p["prompt_n"] + p["cache_n"] == 3401
            print(f.stem, "effective" if i else "real", p["cache_n"], p["prompt_ms"],
                  round(3401000 / p["prompt_ms"], 2))
    for suffix in ("", "_hold", "_long"):
        before, after = hashes("resident" + suffix), hashes("kernels" + suffix)
        assert before == after == hashes("tiled" + suffix), suffix
        print("same placement, matching answers", suffix or "main", len(before))
    for stem in ("perf2", "perf2_hold"):
        by_topic = {}
        for (_, _, topic), value in hashes(stem).items():
            assert by_topic.setdefault(topic, value) == value
        assert len(by_topic) == 8
    for stem in ("smoke3", "perf3_smoke"):
        smoke_check(stem)
    for stem in ("multi-check3", "multi-check4"):
        assert (HERE / (stem + ".log")).read_text().count("72 of 72") >= 2
    print("PASS")


def smoke_check(stem):
    smoke = read(stem)
    assert len(smoke) == 5 and all(len(t["rows"]) == 8 and all(r["ok"] for r in t["rows"]) for t in smoke)
    for mode in ("sampling", "penalty"):
        a, b = [t for t in smoke if t["mode"] == mode]
        assert [r["sha256"] for r in a["rows"]] == [r["sha256"] for r in b["rows"]]


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so validation checks execute.")
    main()
