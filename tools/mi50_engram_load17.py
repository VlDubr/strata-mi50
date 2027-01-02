#!/usr/bin/env python3
"""Four serial synthetic Engram probes on an isolated idle MI50 instance.

    python3 tools/mi50_engram_load17.py --size 1024 --seed 41
    python3 tools/mi50_engram_load17.py --size 8192 --seed 42 --reverse

Use a fresh seed for every independent trial. Compare input_hash across
identically seeded deployments. cache_n tests KV only. For Engram, compare
per-request engine deltas of eg_hits, eg_rows and eg_reads plus process
read_bytes on a dedicated instance. Duplicate rows within a batch also count
as hits. A fresh seed cannot certify cold OS pages or an empty row cache.
Never clear slots, resident caches or system pages for this test.
"""
import argparse
import json
import math
from pathlib import Path
import random

if __package__:
    from .mi50_prompt_batch import Bench, digest, require
    from .mi50_prompt_sizes import SizeBench
else:
    from mi50_prompt_batch import Bench, digest, require
    from mi50_prompt_sizes import SizeBench


SIZES = (1024, 4096, 8192, 16384, 32768)
LIMIT = 16
PLACES = "harbor station meadow valley island village orchard quarry lake hill market canal ridge depot gallery garden".split()
ROLES = "pilot diver ranger farmer artist sailor baker mason miner scout trader guard nurse driver guide teacher".split()
ITEMS = "maps stones lamps seeds baskets sails frames jars boxes drums bells ropes tools flags coats keys".split()
COLORS = "red blue pink black green orange grey white yellow brown gold silver copper violet purple amber".split()
ACTIONS = "counted moved checked carried painted packed sorted found marked stored cleaned weighed".split()
TIMES = "dawn midday dusk midnight sunrise sunset noon daybreak".split()


class EngramBench(Bench):
    # Share the tokenizer endpoint. The prompt-size suite also enforces
    # a fixed 32-token completion and an unrelated list of target sizes.
    count = SizeBench.count


def block(rng):
    pick = rng.choice
    sentences = []
    for _ in range(4):
        place, dest = rng.sample(PLACES, 2)
        who, other = rng.sample(ROLES, 2)
        item = f"{rng.randrange(10, 99)} {pick(COLORS)} {pick(ITEMS)}"
        if rng.randrange(2):
            sentence = (f"At {pick(TIMES)} the {who} {pick(ACTIONS)} {item} "
                        f"near the {place} with the {other}.")
        else:
            sentence = (f"Between the {place} and the {dest}, the {who} and "
                        f"the {other} {pick(ACTIONS)} {item} before {pick(TIMES)}.")
        sentences.append(sentence)
    return " ".join(sentences)


def documents(count, size, seed, salt, prefix_set=0):
    rng = random.Random(digest(json.dumps([salt, seed, size])))
    code = str(rng.randrange(10000000, 100000000))
    # Permute the same four single-letter route names. Each starts a distinct
    # user message even if the tokenizer splits the shared session identifier.
    # Keep the document body and the number of RNG draws independent of
    # the prefix set. New runs can reuse Engram rows without a KV hit.
    alphabet = rng.sample("ABCDEFGHIJKLMNOPQRSTUVWXYZ", 24)
    labels = alphabet[4 * prefix_set:4 * (prefix_set + 1)]
    require(len(labels) == 4, "Invalid prefix set")
    session = "".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=16))
    headers = [" / ".join(labels[i:] + labels[:i]) + " survey " + session for i in range(4)]
    question = "Return only the eight digits of the dispatch code. No other text."
    blocks = []

    def render(index, n, pad):
        body = blocks[:n]
        if index % 2:
            body.reverse()
        body.insert(n // 2, "The dispatch code is " + code + ".")
        return "\n".join([headers[index], *body, "Marks:" + " x" * pad, question])

    def length(n):
        tokens = count(render(0, n, 0))
        require(type(tokens) is int and tokens > 0, "Invalid token count")
        return tokens

    # Keep one padding sequence for all four messages. Never tune one side
    # independently, which could bias both word frequencies and cache hits.
    low, high = 0, 1
    while True:
        require(high <= size // 16, "Tokenizer failed to bound corpus")
        blocks.extend(block(rng) for _ in range(high - len(blocks)))
        if length(high) > size:
            break
        low, high = high, high * 2
    while high - low > 1:
        mid = (low + high) // 2
        if length(mid) <= size:
            low = mid
        else:
            high = mid
    pad = size - length(low)
    # The tokenizer can merge the colon and newline of an empty Marks
    # line. Measure the nonempty form once before padding all four inputs.
    if pad:
        pad += size - count(render(0, low, pad))
    require(low >= 4 and 0 <= pad <= 160, "Unexpected block length")
    prompts = [render(i, low, pad) for i in range(4)]
    require(all(count(text) == size for text in prompts), "Unequal tokenization")
    return prompts, code, low


def validate(row, text, messages, size, code):
    usage, t = row["usage"], row["timings"]
    n, cached = usage["completion_tokens"], t["cache_n"]
    counts = [n, cached, t["prompt_n"], usage["prompt_tokens"],
              usage["prompt_tokens_details"]["cached_tokens"], t["predicted_n"]]
    require(all(type(v) is int for v in counts), "Invalid token counts")
    require(usage["prompt_tokens_details"]["cached_tokens"] == cached == 0
            and t["prompt_n"] == usage["prompt_tokens"] == size, "Unexpected KV reuse or size")
    require(row["finish"] == "stop" and 0 < n <= LIMIT and n == t["predicted_n"]
            and usage.get("total_tokens", size + n) == size + n, "Incomplete generation")
    require(text == code and row["sha256"] == digest(code)
            and row["input_hash"] == digest(json.dumps(messages)), "Answer or hash mismatch")
    require(all(type(v) in (float, int) and math.isfinite(v) and v > 0
                for v in (t["prompt_ms"], row["seconds"], row["ttft"])), "Invalid timing")
    return dict(prompt_n=size, cache_n=cached, completion_tokens=n, prompt_ms=t["prompt_ms"],
                ttft=row["ttft"], seconds=row["seconds"], input_hash=row["input_hash"],
                sha256=row["sha256"], prefill_tps=1000 * size / t["prompt_ms"])


def run(bench, args):
    require(bench.model in [m["id"] for m in bench.get("models")["data"]], "Model mismatch")
    require(bench.active() == 0, "Server busy")
    prompts, code, blocks = documents(bench.count, args.size, args.seed, args.salt, args.prefix_set)
    order = (1, 0, 3, 2) if args.reverse else (0, 1, 2, 3)
    for step, i in enumerate(order):
        require(bench.active() == 0, "Server busy")
        messages = [dict(role="user", content=prompts[i])]
        row, text = bench.ask(step, messages, None, False, max_tokens=LIMIT)
        label = ("A", "B", "A2", "B2")[i]
        cached = row["timings"]["cache_n"]
        if type(cached) is int and cached != 0:
            print(json.dumps(dict(case=label, cache_n=cached, valid=False)), flush=True)
        result = validate(row, text, messages, args.size, code)
        print(json.dumps(dict(case=label, step=step, blocks=blocks, valid=True, **result),
                         allow_nan=False), flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path.home() / "strata-data/config/dsv41.json")
    parser.add_argument("--port", type=int, default=8095)
    parser.add_argument("--size", type=int, choices=SIZES, default=1024)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--salt", default="engram17")
    parser.add_argument("--prefix-set", type=int, choices=range(6), default=0,
                        help="Use four new leading letters for the same document body")
    parser.add_argument("--reverse", action="store_true", help="Run B, A, B2, A2")
    parser.set_defaults(reference=None)
    args = parser.parse_args(argv)
    if not (1 <= args.port <= 65535 and 1 <= args.timeout <= 3600 and 1 <= len(args.salt) <= 128):
        parser.error("Invalid port, timeout or salt length")
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        run(EngramBench(args), args)
    except Exception as exc:
        # Never echo HTTP bodies, config contents, prompts or completions.
        raise SystemExit(f"Engram measurement failed ({type(exc).__name__})") from None


if __name__ == "__main__":
    main()
