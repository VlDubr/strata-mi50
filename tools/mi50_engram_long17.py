#!/usr/bin/env python3
"""Measure a single long retrieval with zero KV reuse on an idle MI50 server.

    python3 tools/mi50_engram_long17.py --size 262040 --prefix-set 0 --seed 41

Use a fresh prefix for each deployment. Pin the first body_hash with --body-hash
for subsequent runs of that size and seed. A valid timing can accompany a wrong
answer. This probe cannot establish cold Engram rows or cold storage pages.
"""
import argparse
import json
import math
from pathlib import Path
import random
import re

if __package__:
    from .mi50_engram_load17 import EngramBench, LIMIT, digest, require
else:
    from mi50_engram_load17 import EngramBench, LIMIT, digest, require


SIZES = (131072, 262040)
STARTS = (
    "North South East West Red Blue Green White Black Gold".split(),
    "Water River Lake Sea Wind Rain Snow Ice Sun Moon".split(),
)
TASK = "Return only the eight digits of the dispatch code. No other text."
NODES = "relay mixer buffer sampler encoder router fan motor sensor pump gauge switch timer bus camera valve modem spindle filter lathe".split()
AREAS = "rack bay cabin platform bench tower hall vault field tunnel gallery bridge shop lab pier shed annex kiln chamber depot".split()
ACTIONS = "checked calibrated moved replaced tuned isolated inspected reset measured tested cleaned adjusted aligned restarted repaired".split()
CONDITIONS = "startup shutdown vibration ramp drift overload cooling service maintenance rehearsal handover assembly delivery inspection".split()
UNITS = "ms us Hz kHz mV mA mm rpm Pa KiB".split()
TYPES = "input backup digital output serial optical secondary main auxiliary reference control analog mobile test local external remote primary".split()
STATES = "scheduled extended initial manual automatic brief partial controlled intermittent final emergency routine monthly gradual".split()
NAMES = "Beryl Dawn Amber Sable Larch Finch Willow Reed Comet Orion Vega Atlas Birch Hazel Coral Maple Cedar Flint Frost Stone".split()


def note(rng, index):
    """Emit a unique field record. No numeric field can resemble the answer."""
    pick = rng.choice
    a, b = rng.sample(NODES, 2)
    a, b = f"{pick(TYPES)} {a}", f"{pick(TYPES)} {b}"
    x, y = rng.sample(NAMES, 2)
    place, action, event = pick(AREAS), pick(ACTIONS), pick(CONDITIONS)
    event = f"{pick(STATES)} {event}"
    tag = ''.join(rng.choices('abcdefghjkmnpqrstuvwxyz', k=5))
    value = f"{rng.randrange(10, 990)}.{rng.randrange(100):02} {pick(UNITS)}"
    # Separate base-1000 fields to avoid a second long decimal string.
    label = f"{tag}-{index//1000}-{index%1000}"
    form = rng.randrange(4)
    if form == 0:
        return f"{x} {place} {label}. We {action} the {a} after {event}. The {y} {b} registered {value}."
    if form == 1:
        return f"During {event} at {place} {label}, {x} {action} the {b}. Reading from {y} {a} dropped to {value}."
    if form == 2:
        return f"{label} | {event} | {place} {x} | {a} {action} | {y} {b} peak {value}."
    b = b.replace(" ", "_")
    return f"{place} {label} before {event}. {x} {action} the {a}. {y} logged sample({b}, {tag}) = {value}."


def document(count, size, seed, prefix_set):
    require(size in SIZES and 0 <= prefix_set < 10, "Invalid probe")
    rng = random.Random(digest(json.dumps(["long17", seed, size])))
    code = str(rng.randrange(10000000, 100000000))
    words = STARTS[SIZES.index(size)]
    calls = 0

    def tokens(prompt):
        nonlocal calls
        calls += 1
        require(calls <= 16, "Tokenizer call budget exceeded")
        n = count(prompt)
        require(type(n) is int and n > 0, "Invalid tokenizer count")
        return n

    def header(word, extra):
        return f"{word} log" + " x" * extra + ". " + TASK + "\n"

    # Equalize token lengths even if the opening words split differently.
    reference = tokens(header(words[0], 5))
    offset = reference - tokens(header(words[prefix_set], 0))
    require(0 <= offset <= 10, "Prefix length")
    prefix = header(words[prefix_set], offset)
    require(tokens(prefix) == reference, "Unstable prefix")
    notes = []

    def render(n, pad):
        while len(notes) < n:
            notes.append(note(rng, len(notes)))
        return "\n".join([*notes[:n//2], f"The dispatch code is {code}.",
                          *notes[n//2:n], "Marks:" + " x" * pad, TASK])

    # Estimate the slope on a small sample, refine it near the target and
    # reserve some padding. Adding a line can move the midpoint by one note.
    n = 128
    baseline = tokens(prefix + render(0, 0))
    for attempt in range(9):
        used = tokens(prefix + render(n, 0))
        require(used > baseline, "Tokenizer did not grow")
        remaining = size - used
        if 2 <= remaining <= 128:
            break
        reserve = size//20 if attempt == 0 else (256 if attempt == 1 else 64)
        n = round(n * (size - baseline - reserve) / (used - baseline))
        require(128 <= n <= size//4, "Unexpected note count")
    else:
        raise RuntimeError("Could not size notes")

    # A bare Marks line can merge its colon and newline into one token.
    pad = remaining - 1
    body = render(n, pad)
    correction = size - tokens(prefix + body)
    if correction:
        pad += correction
        require(1 <= pad <= 132, "Invalid padding")
        body = render(n, pad)
        require(tokens(prefix + body) == size, "Wrong prompt length")
    require(re.findall(r"\d{8,}", body) == [code], "Ambiguous code")
    return prefix + body, code, dict(body_hash=digest(body), notes=n, padding=pad, count_calls=calls)


def validate(row, text, messages, size, code):
    usage, timing = row["usage"], row["timings"]
    n = usage["completion_tokens"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    total = usage.get("total_tokens", size + n)
    counts = (n, cached, total, timing["cache_n"], timing["prompt_n"], usage["prompt_tokens"],
              timing["predicted_n"])
    require(all(type(v) is int for v in counts), "Invalid counts")
    require(timing["cache_n"] == cached == 0 and timing["prompt_n"] == usage["prompt_tokens"] == size,
            "Unexpected size or KV reuse")
    require(0 < n <= LIMIT and n == timing["predicted_n"] and total == size + n,
            "Invalid completion count")
    finish = row["finish"]
    require(finish == "stop" or (finish == "length" and n == LIMIT), "Incomplete response")
    require(text and row["sha256"] == digest(text) and row["input_hash"] == digest(json.dumps(messages)),
            "Mismatched hashes")
    require(all(type(v) in (float, int) and math.isfinite(v) and v > 0
                for v in (timing["prompt_ms"], row["ttft"], row["seconds"]))
            and row["ttft"] <= row["seconds"], "Invalid timing")
    return dict(valid=True, correct=(text == code and finish == "stop"), finish=finish,
                prompt_n=size, cache_n=cached, completion_tokens=n, prompt_ms=timing["prompt_ms"],
                ttft=row["ttft"], seconds=row["seconds"], prefill_tps=1000*size/timing["prompt_ms"],
                input_hash=row["input_hash"], sha256=row["sha256"])


def run(bench, args):
    require(bench.model in [m["id"] for m in bench.get("models")["data"]], "Model mismatch")
    require(bench.active() == 0, "Server busy")
    prompt, code, meta = document(bench.count, args.size, args.seed, args.prefix_set)
    require(args.body_hash is None or meta["body_hash"] == args.body_hash, "Changed body")
    messages = [dict(role="user", content=prompt)]
    require(bench.active() == 0, "Server busy")
    row, text = bench.ask(0, messages, None, False, max_tokens=LIMIT)
    result = validate(row, text, messages, args.size, code)
    print(json.dumps(dict(case="long", step=0, seed=args.seed, prefix_set=args.prefix_set,
                          **meta, **result), allow_nan=False), flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path.home() / "strata-data/config/dsv41.json")
    parser.add_argument("--port", type=int, default=8095)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--size", type=int, choices=SIZES, required=True)
    parser.add_argument("--prefix-set", type=int, choices=range(10), required=True)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--body-hash")
    parser.set_defaults(reference=None)
    args = parser.parse_args(argv)
    if not (1 <= args.port <= 65535 and 1 <= args.timeout <= 3600):
        parser.error("Invalid port or timeout")
    if args.body_hash is not None and not re.fullmatch("[0-9a-f]{64}", args.body_hash):
        parser.error("Invalid body hash")
    return args


def main():
    args = parse_args()
    try:
        run(EngramBench(args), args)
    except Exception as exc:
        raise SystemExit("Long Engram probe failed (" + type(exc).__name__ + ")") from None


if __name__ == "__main__":
    main()
