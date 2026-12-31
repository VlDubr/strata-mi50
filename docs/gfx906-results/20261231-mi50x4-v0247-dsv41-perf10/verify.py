"""Audit the archived MI50 engine trials, including cold input and output checks."""
from pathlib import Path
from math import isclose
import json
import re
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tools"))
from mi50_overflow import MODEL, compare, report_metrics, require
from mi50_prompt_batch import digest, perf4_prompt

PREVIOUS = HERE.with_name(HERE.name.removesuffix("10") + "9")
sys.path.insert(0, str(PREVIOUS))
from p9check import question


def read(stem):
    return [json.loads(row) for row in (HERE / (stem + ".jsonl")).read_text(encoding="utf-8").splitlines() if row]


def trials(tag):
    rows = read(tag)
    require([r["seed"] for r in rows] == [11, 12, 16, 17, 18], "Missing trials")
    for run in rows:
        require(run["case"] == ("stagger" if run["seed"] in (12, 16) else "overflow"), "Wrong schedule")
        require(run.get("compact", False) == (run["seed"] == 18), "Wrong input size")
        require(run.get("long_tokens", 32) == (128 if run["seed"] == 18 else 32), "Wrong answer size")
    return rows


def summary(a, b):
    print(compare(a, b))
    for x, y in zip(a, b):
        long_rank = [round(v - u, 3) for u, v in zip(x["long_ttft"], y["long_ttft"])]
        ends = [sorted(r["end"] for r in run["rows"][:8]) for run in (x, y)]
        short = [sorted(r["seconds"] for r in run["rows"][8:]) for run in (x, y)]
        require(y["long_wall"] <= x["long_wall"] and y["long_ttft"][-1] <= x["long_ttft"][-1],
                "Long group took longer")
        require(max(y["short_ttft"]) < min(x["short_ttft"]) and max(short[1]) < min(short[0]),
                "Short responses did not finish earlier")
        print("Seed", x["seed"], "long TTFT deltas by rank", long_rank,
              "long finish deltas", [round(v - u, 3) for u, v in zip(*ends)],
              "short durations", [[round(t, 3) for t in s] for s in short])
    for mode in ("overflow", "stagger", "cooled", "all"):
        pairs = [(report_metrics(x), report_metrics(y)) for x, y in zip(a, b)
                 if mode == "all" or (mode == "cooled" and x["seed"] >= 15) or
                 (x["case"] == mode and x.get("long_tokens", 32) == 32)]
        print(mode, len(pairs), "groups, medians and median relative changes")
        for key in ("short_first", "short_last", "short_done_first", "short_done_last",
                    "long_median", "long_last", "long_wall", "long_decode", "wall"):
            old, new = zip(*[(x[key], y[key]) for x, y in pairs])
            ratios = [v / u for u, v in zip(old, new)]
            print(f"  {key:16} {median(old):7.3f} -> {median(new):7.3f}  {100*(median(ratios)-1):+6.2f}%")


def probe(build):
    print(build)
    values = {}
    mode = None
    modes = []
    for line in (HERE / (build + "-f16.log")).read_text(encoding="utf-8").splitlines():
        if line.startswith("device gfx906"):
            mode = int(line.rsplit("=", 1)[-1])
            modes.append(mode)
        elif line.startswith("type"):
            match = re.fullmatch(r"type (\d+), k=(\d+) n=(\d+), 11796480 exact half values, median ([0-9.]+) us", line)
            require(match and mode in (0, 1), "Bad kernel measurement")
            t, k, n, us = match.groups()
            require({int(k), int(n)} == {2304, 5120} and float(us) > 0, "Wrong dimensions")
            values.setdefault(t, [[], []])[mode].append(float(us))
    require(modes == [0, 1, 1, 0] and set(values) == {"16", "17", "22", "11"}, "Wrong GPU probe")
    for t, (a, b) in values.items():
        require(len(a) == len(b) == 2, "Two runs per path required")
        if build != "perf10b":
            require(median(b) < median(a), "Slower expansion")
        print(f"type {t}  {median(a):.2f} -> {median(b):.2f} us  {100*(median(b)/median(a)-1):+.2f}%")


def sweep():
    values = {}
    for line in (HERE / "p10tune.log").read_text(encoding="utf-8").splitlines()[3:]:
        kind, mode, us, low, high, _, exact = line.split()
        require(exact == "exact=11796480" and 0 < float(low) <= float(us) <= float(high), "Invalid sweep")
        series = values.setdefault(kind, {})
        require(mode not in series, "Duplicate measurement")
        series[mode] = float(us)
    require(set(values) == {"IQ2_XXS", "IQ2_XS", "IQ2_S", "Q3_K"}, "Missing type")
    for kind, series in values.items():
        require(len(series) == 18 and series["1-128-1-1-0"] < series["reference"], "Bad screening run")
        print(kind, "selected vs reference", series["1-128-1-1-0"], series["reference"])


def router():
    groups = {}
    for fn in ("p10route.log", "p10rttails.log"):
        for line in (HERE / fn).read_text(encoding="utf-8").splitlines():
            if line.startswith("T="):
                header = re.fullmatch(r"T=(\d+), 36 variants exact over (\d+) scores and all guard words", line)
                require(header and int(header[1]) * 384 == int(header[2]), "Invalid router score count")
                n = int(header[1])
                require(n not in groups, "Duplicate router sweep")
                groups[n] = {}
            elif line.startswith(("reference", "1x", "2x", "4x", "8x")):
                shape, us, low, high, _ = line.split()
                require(shape not in groups[n] and 0 < float(low) <= float(us) <= float(high), "Bad router sample")
                groups[n][shape] = float(us)
    require(set(groups) == {97, 601, 602, 636, 637, 638, 639}, "Missing router sweeps")
    for n, data in groups.items():
        old, new = data["reference"], data["4x8-256-0"]
        require(len(data) == 37 and new < old, "Invalid selected router")
        print(f"Router T={n}  {old:.3f} -> {new:.3f} us  {100*(new/old-1):+.2f}%")


def service():
    decode = read("p10-decode")
    require(len(decode) == 12, "Missing rate samples")
    warmups = read("p10cold16")
    require(len(warmups) == 4 and len({t["rows"][0]["sha256"] for t in warmups}) == 1 and
            all(t["model"] == MODEL and t["n"] == 1 and t["total"] == 16 and
                t["rows"][0]["timings"]["prompt_n"] == 36 and t["rows"][0]["timings"]["cache_n"] == 0
                for t in warmups), "Unmatched cold startup requests")
    for i in range(8):
        require(len({t["rows"][i]["sha256"] for t in decode if t["n"] > i}) == 1,
                "Different output across concurrency levels")
    previous = [json.loads(row) for row in (PREVIOUS / "p9csteady.jsonl").read_bytes().splitlines()]
    require(len(previous) == len(decode), "Missing historical measurement")
    matched = 0
    for x, y in zip(previous, decode):
        require((x["n"], x["repeat"], x["model"]) == (y["n"], y["repeat"], y["model"]), "Different case")
        for u, v in zip(x["rows"], y["rows"]):
            require(u["i"] == v["i"] and u["usage"] == v["usage"], "Different row order or usage")
            matched += u["sha256"] == v["sha256"]
    print("Ordinary decode hashes matching the historical perf9c run", matched, "of 45")
    for n in (1, 2, 4, 8):
        group = [r for r in decode if r["n"] == n]
        require(len(group) == len(set(r["repeat"] for r in group)) == 3, "Missing repeat")
        for r in group:
            require(r["model"] == MODEL and len(r["rows"]) == n and r["total"] == 128 * n, "Wrong decode group")
            require(isclose(r["wall"], max(x["end"] for x in r["rows"])) and
                    isclose(r["median_decode"], median(x["decode"] for x in r["rows"])) and
                    isclose(r["aggregate"], r["total"] / r["wall"]), "Invalid decode timing")
            require(all(x["finish"] == "length" and x["usage"]["completion_tokens"] == 128 for x in r["rows"]),
                    "Incomplete output")
        print("Decode", n, *(round(median(r[key] for r in group), 2) for key in ("median_decode", "aggregate")))
    cold, warm = read("p10-solo")
    require(cold["case"] == "solo" and warm["case"] == "replay", "Missing replay")
    for item in (cold, warm):
        require(item["model"] == MODEL and item["n"] == 1 and not item["errors"], "Invalid single read")
        row, = item["rows"]
        t, u = row["timings"], row["usage"]
        require(t["cache_n"] == u["prompt_tokens_details"]["cached_tokens"] and
                t["prompt_n"] + t["cache_n"] == u["prompt_tokens"] and
                row["finish"] == "length" and u["completion_tokens"] == 32, "Invalid single read counters")
        print(item["case"], u["prompt_tokens"], t["cache_n"], t["prompt_ms"],
              round(u["prompt_tokens"] * 1000 / t["prompt_ms"], 2))
    a, b = cold["rows"][0], warm["rows"][0]
    prompt = [dict(role="user", content="Heliotrope " + perf4_prompt(1, 0))]
    require(a["input_hash"] == b["input_hash"] == digest(json.dumps(prompt)) and
            a["timings"]["prompt_n"] == 2546 and not a["timings"]["cache_n"] and
            a["timings"]["prompt_n"] == b["timings"]["cache_n"] + 1 and b["timings"]["prompt_n"] == 1,
            "Unexpected cache reuse")
    print("Replay identical", a["sha256"] == b["sha256"])
    smoke = read("p10-smoke")
    require(len(smoke) == 5 and all(len(r["rows"]) == 8 and all(x["ok"] for x in r["rows"]) for r in smoke),
            "Failed smoke check")
    for mode in ("sampling", "penalty"):
        a, b = [[x["sha256"] for x in v["rows"]] for v in smoke if v["mode"] == mode]
        require(a == b, "Non-repeatable " + mode)
    arithmetic, = read("p10-check")
    require(arithmetic["model"] == MODEL and arithmetic["n"] == len(arithmetic["rows"]) == 8, "Short checks missing")
    for i, row in enumerate(arithmetic["rows"]):
        msg = [dict(role="user", content=question(i))]
        require(row["i"] == i and row["input_hash"] == digest(json.dumps(msg)) and row["ok"] and
                row["finish"] == "stop" and row["sha256"] == digest(str(61 - i)),
                "Unexpected arithmetic answer")


def runtime():
    old, new = [json.loads((HERE / (k + "-runtime.json")).read_text(encoding="utf-8"))
                for k in ("p10control", "p10fast")]
    for key in ("model", "cpipe", "initial_profile_sha256", "f16_rows"):
        require(old[key] == new[key], f"Different {key}")
    require(dict(old["environment"], DS4_MI50_ROUTER="1", DS4_PROMPT_FENCES="1") == new["environment"],
            "Different environment")
    require(old["sha256"] == "2f68a327433f1ed4504b5fe474d7d2e964c0b070892098bc68faa8c4e6dcc1c8" and
            new["sha256"] == "66ebf248dfa4b3b1679cdaf6464d818aa7a43b8fbf60a4cd2fe633cb3c547e09" and
            new["f16_rows"] == "0" and new["image"].endswith("-perf10f"),
            "Unexpected binary or kernel")
    require(old["model"] == MODEL and old["cpipe"] == "auto" and
            old["initial_profile_sha256"] == "3a760f5b1e66a390de509ec4d6e007453ad3cf99170266bd8c164f781d39aacc",
            "Wrong initial conditions")
    for app in (old, new):
        require(app["loaded"] and app["health"] == "healthy" and app["restarts"] == 0, "Service error")
        require(app["concurrency"] == {"serving": 8, "requested": 8}, "Wrong slot count")


def candidate(build, rows):
    tag = "p10" + build + "test"
    app = json.loads((HERE / (tag + "-runtime.json")).read_bytes())
    old = json.loads((HERE / "p10control-runtime.json").read_bytes())
    require(app["image"].endswith("-perf10" + build) and app["health"] == "healthy" and
            not app["restarts"] and app["f16_rows"] == rows, "Invalid candidate state")
    for key in ("model", "environment", "cpipe", "initial_profile_sha256", "concurrency"):
        require(app[key] == old[key], f"Different {key} in {tag}")
    runs = read(tag)
    require([r["seed"] for r in runs] == [16, 17, 18], "Missing candidate run")
    print(compare(trials("p10control")[-3:], runs))


if __name__ == "__main__":
    runtime()
    candidate("b", "0")
    candidate("e", "1")
    summary(trials("p10control"), trials("p10fast"))
    sweep()
    router()
    probe("perf10b")
    probe("perf10e")
    service()
    print("All checks passed")
