#!/usr/bin/env python3
"""Describe matched 128-token waves across passes and builds.

python3 summary17.py p17h p17i p17j
python3 summary17.py --json p17base p17h p17i p17j

The first tag supplies the performance comparison. Every pass is checked
against p17base for model, output hashes, usage and cache state. Pair by
pass and repeat index at the same concurrency. If either tag is p17base
only the first pass is paired. These are descriptive comparisons of runs
in acquisition order. Waves within a pass share state and hardware.
"""
import argparse
import json
import math
from statistics import median

from overview import HERE, LEVELS, REF, compare, parse, require, verify_gaps


def read_pass(tag, control=None):
    trial = parse(HERE / (tag + "-decode.jsonl"))
    require(set(trial) == {(n, i) for n in LEVELS for i in range(5)}, f"{tag} incomplete matrix")
    if control is not None:
        require(sum(r["checked"] for r in compare(control, trial)) == 75, f"{tag} answer count")
    for group in trial.values():
        for row in group["rows"]:
            require(row["usage"]["completion_tokens"] == 128, f"{tag} wrong token count")
            g = verify_gaps(row, tag)
            times = (row["ttft"], row["timings"]["prompt_ms"], row["timings"]["predicted_ms"])
            require(all(math.isfinite(x) and x > 0 for x in times), f"{tag} invalid latency")
            # Client seconds also include the end of the stream after last content.
            span = 127 / row["decode"]
            require(g["max"] <= span + 1e-8 and span <= row["seconds"] - row["ttft"] + 1e-8,
                    f"{tag} invalid decode interval")
            events = g["events"]
            require(len(events) <= g["count"] and all(
                g["threshold"] <= event["gap"] <= g["max"] and
                math.isclose(event["gap"], event["end"] - event["start"], abs_tol=1e-8)
                for event in events), f"{tag} invalid gap event")
            if events:
                require(max(e["gap"] for e in events) == g["max"], f"{tag} missing longest gap")
    return trial


def spread(xs):
    middle = median(xs)
    return dict(waves=len(xs), median=middle, minimum=min(xs), maximum=max(xs),
                mad=median(abs(x-middle) for x in xs))


def paired(first, later):
    require(len(first) == len(later) and first, "unpaired waves")
    changes = [100 * (y/x-1) for x, y in zip(first, later)]
    positive = sum(y > x for x, y in zip(first, later))
    return dict(**spread(changes), positive=positive, positive_pct=100*positive/len(first),
                ties=sum(x == y for x, y in zip(first, later)))


def rates(passes, n, field):
    return [[run[n, i][field] for i in range(5)] for run in passes]


def describe(samples, reference):
    pooled = sum(samples, [])
    result = dict(pooled=spread(pooled), passes=[spread(values) for values in samples])
    if len(samples) == 2:
        a, b = result["passes"]
        result["pass_median_change_pct"] = 100*(b["median"]/a["median"]-1)
        result["pass_pairs_pct"] = paired(*samples)
    if reference:
        common = min(len(samples), len(reference))
        result["vs_first_pct"] = paired(sum(reference[:common], []), sum(samples[:common], []))
        result["vs_first_by_pass_pct"] = [paired(a, b) for a, b in zip(reference, samples)]
    return result


def pauses(passes, n):
    observations = [(p, i, r["i"], r["gaps"])
                    for p, run in enumerate(passes, 1)
                    for i in range(5) for r in run[n, i]["rows"]]
    p, i, client, worst = max(observations, key=lambda x: x[-1]["max"])
    return dict(max_ms=1000*worst["max"], worst_pass=p, repeat=i, client=client,
                intervals=sum(g["count"] for *_, g in observations),
                ge100ms=sum(len(g["events"]) for *_, g in observations),
                affected_waves=len({(p, i) for p, i, _, g in observations if g["events"]}))


def report(tags):
    require(tags and len(tags) == len(set(tags)), "provide distinct tags")
    control = read_pass(REF)
    baseline = None
    results = []
    for tag in tags:
        passes = [control] if tag == REF else [read_pass(k, control) for k in (tag, tag+"-repeat")]
        levels = []
        for n in LEVELS:
            metrics = {label: describe(rates(passes, n, field),
                                       rates(baseline, n, field) if baseline else None)
                       for label, field in (("stream", "median_decode"), ("group", "aggregate"))}
            levels.append(dict(n=n, checked=n*5*len(passes), gaps=pauses(passes, n), **metrics))
        results.append(dict(tag=tag, passes=len(passes), waves=20*len(passes),
                            checked=sum(level["checked"] for level in levels), levels=levels))
        if baseline is None:
            baseline = passes
    return dict(reference=tags[0], checked=sum(row["checked"] for row in results),
                total_waves=sum(row["waves"] for row in results), builds=results)


def table(out, mode):
    print(f"Checked {out['checked']} answers in {out['total_waves']} waves. Paired with {out['reference']}.")
    print("Stream is median client decode after first content. Group is total tokens per wall second.")
    print("Each pass gives median and median absolute deviation across five waves in tokens/s.")
    print("Change compares pass medians. Max gap and count cover consecutive nonempty SSE chunks.")
    print("Pairs match pass and repeat. Delta is the median paired change. Wins count strict increases.")
    print("Only common passes are paired. Repeated waves share state. Counts are descriptive.")
    print("tag       N metric       pass1 MAD     pass2 MAD   change   pooled  wave min..max"
          "     delta    wins      win%  max_ms >=100ms")
    for build in out["builds"]:
        for row in build["levels"]:
            name = mode or ("stream" if row["n"] == 1 else "group")
            metric = row[name]
            pooled, gaps = metric["pooled"], row["gaps"]
            passes = [f"{s['median']:6.2f} {s['mad']:4.2f}" for s in metric["passes"]]
            delta = f"{metric['pass_median_change_pct']:+6.2f}%" if len(passes) == 2 else "      -"
            pair = metric.get("vs_first_pct")
            vs = (f"{pair['median']:+6.2f}% {pair['positive']:3}/{pair['waves']:<2} {pair['positive_pct']:6.1f}%"
                  if pair else "      -      -       -")
            print(f"{build['tag']:9} {row['n']} {name:6} {'  '.join(passes):24} {delta}"
                  f" {pooled['median']:8.2f} {pooled['minimum']:6.2f}..{pooled['maximum']:6.2f}"
                  f" {vs} {gaps['max_ms']:7.1f} {gaps['ge100ms']:6}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="include both rate metrics and pass details")
    parser.add_argument("--metric", choices=("stream", "group"), help="override overview.py table convention")
    parser.add_argument("tags", nargs="+")
    args = parser.parse_args()
    output = report(args.tags)
    if args.json:
        print(json.dumps(output, allow_nan=False))
    else:
        table(output, args.metric)
