#!/usr/bin/env python3
"""Measure a sequence of notebook extensions on one server with a 262144-token slot."""
import argparse
from pathlib import Path

if __package__:
    from .mi50_context14 import ContextBench, notebook, require
else:
    from mi50_context14 import ContextBench, notebook, require


BASE = 65536
LIMIT = 262144
OUTPUT = 96
API_SLACK = 8  # CTX_SLACK in the installed Strata HTTP server
LAST = LIMIT - OUTPUT - API_SLACK
MEASURE = (131072, 196608, LAST)
STEP = 8192
DEPTHS = (*range(BASE, LAST, STEP), LAST)


def extend(bench, previous, size, target):
    require(BASE <= size < target <= LAST, "invalid extension")
    head, body, tail = notebook(STEP, 0, 0)
    # Tokenize the new records separately to avoid a full-history binary search.
    header = f"\nInspection report {target}.\n" + head
    lo, hi = 0, len(body)
    budget = target - size
    while hi - lo > 32:
        mid = (lo + hi) // 2
        if bench.count(header + body[:mid] + tail) <= budget - 12:
            lo = mid
        else:
            hi = mid
    prefix = previous + header + body[:lo]
    pad = target - bench.count(prefix + tail)
    for _ in range(4):
        require(0 <= pad <= 128, "unexpected tokenizer padding")
        prompt = prefix + " x" * pad + tail
        delta = target - bench.count(prompt)
        if delta == 0:
            return prompt
        pad += delta
    raise RuntimeError("prompt sizing")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path.home() / "strata-data/config/dsv41.json")
    parser.add_argument("--port", type=int, default=8095)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--directory", type=Path, required=True, help="directory for generated test inputs only")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--size", type=int, choices=DEPTHS)
    selection.add_argument("--concurrent", action="store_true", help="replay all three primed contexts together")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--replay", action="store_true")
    parser.set_defaults(mode="parallel", reference=None, suite="context")
    args = parser.parse_args()
    size = args.size
    args.tokens = OUTPUT if args.concurrent or size in MEASURE or size == BASE else 16
    bench = ContextBench(args)
    if args.concurrent:
        require(not args.prepare and not args.replay, "prime each depth separately before concurrent replay")
        prompts = [(args.directory / f"notes-{n}.txt").read_bytes().decode() for n in MEASURE]
        require(tuple(bench.count(p) for p in prompts) == MEASURE, "unexpected lengths")
        # A first round rebinds the slots. Compare the next five rounds.
        for _ in range(6):
            bench.run("replay", prompts)
            require(not bench.errors, str(bench.errors))
        return
    path = args.directory / f"notes-{size}.txt"
    if args.prepare:
        args.directory.mkdir(exist_ok=True, parents=True)
        if size == BASE:
            prompt = bench.make(BASE, 0, 0, True)
        else:
            prev = DEPTHS[DEPTHS.index(size) - 1]
            previous = (args.directory / f"notes-{prev}.txt").read_bytes().decode()
            prompt = extend(bench, previous, prev, size)
        with path.open("xb") as f:
            f.write(prompt.encode())
        return
    prompt = path.read_bytes().decode()
    require(bench.count(prompt) == size, "unexpected input size")
    for idx in range(4 if size in MEASURE else 1):
        bench.run("replay" if idx or args.replay or size == BASE else "followup", [prompt])
        require(not bench.errors, str(bench.errors))


if __name__ == "__main__":
    main()
