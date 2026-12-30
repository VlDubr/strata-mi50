"""Recompute the live HTTP comparisons from the captured JSON lines."""
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def read(stem):
    return [json.loads(line) for line in (HERE / (stem + ".jsonl")).read_text().splitlines()]


def summary(stem):
    groups = {}
    for trial in read(stem):
        n = trial["n"]
        rows = trial["rows"]
        assert len(rows) == n
        assert all(r["usage"]["completion_tokens"] == 128 and r["finish"] == "length" for r in rows)
        assert trial["total"] == 128 * n
        assert abs(trial["aggregate"] - 128 * n / trial["wall"]) < 1e-6
        groups.setdefault(n, []).append(trial)
    return {n: (median(t["aggregate"] for t in runs),
                median(t["median_decode"] for t in runs),
                max(t["ttft_max"] for t in runs)) for n, runs in groups.items()}


if __name__ == "__main__":
    print("profile,parallel,median_aggregate,median_per_request_decode,worst_ttft_s")
    for profile in ("base", "control", "final"):
        for parallel, metrics in summary(profile).items():
            print(profile, parallel, *(round(x, 3) for x in metrics), sep=",")
    for profile in ("original", "reload", "combo", "oldbalance", "balance", "spark"):
        print(profile, "individual runs (parallel, aggregate, median decode, worst TTFT)")
        for t in read(profile):
            print(t["n"], *(round(t[k], 3) for k in ("aggregate", "median_decode", "ttft_max")))
    print("prompt trial, prompt tokens, reused, prompt ms, rate, type")
    for f in sorted(HERE.glob("*_long.jsonl")):
        for t in read(f.stem):
            r = t["rows"][0]
            p = r["usage"]["prompt_tokens"]
            ms = r["timings"]["prompt_ms"]
            c = r["timings"]["cache_n"]
            print(f.stem, p, c, ms, round(p * 1000 / ms, 2), "effective" if c else "real")
    for before, after in (("reload", "combo"), ("oldbalance", "balance")):
        results = {(t["n"], t["repeat"]): t for t in read(after)}
        for a in read(before):
            b = results[a["n"], a["repeat"]]
            assert {r["i"]: r["sha256"] for r in a["rows"]} == {r["i"]: r["sha256"] for r in b["rows"]}
            print("same answer hashes", before, after, a["n"], a["repeat"])

    # Each topic must produce its own response consistently at all tested concurrency levels.
    answers = {}
    for trial in read("final"):
        for r in trial["rows"]:
            assert answers.setdefault(r["i"], r["sha256"]) == r["sha256"]
    assert len(answers) == 8
    smoke = read("smoke")
    assert len(smoke) == 5 and all(len(t["rows"]) == 8 and all(r["ok"] for r in t["rows"]) for t in smoke)
    for mode in ("sampling", "penalty"):
        a, b = [t for t in smoke if t["mode"] == mode]
        assert [r["sha256"] for r in a["rows"]] == [r["sha256"] for r in b["rows"]]
    print("stable final hashes and HTTP smoke checks passed")
