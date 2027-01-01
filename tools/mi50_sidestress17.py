#!/usr/bin/env python3
"""Measure a cold 65,536-token retrieval with three short concurrent side bursts.

Send one synthetic cold 65,536-token retrieval long request. Then send three
simultaneous short bursts of 2, 4 and 8 clients when the long job's live
prompt_read reaches 1/5, 2/5 and 3/5 of its prompt. A slow earlier burst may
postpone a later burst past its threshold if the long job still reads its
prompt. Stdout contains one JSONL object with all 14 side results and the long
result. No prompt text, response text, model name or credentials are printed.

    python3 tools/mi50_sidestress17.py --size 65536 --word Seabird
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import re
import time

if __package__:
    from . import mi50_quality16 as q
    from .mi50_prompt_batch import digest, require
else:
    import mi50_quality16 as q
    from mi50_prompt_batch import digest, require


SIZE = 65536
BURSTS = (2, 4, 8)
FRACTIONS = (1, 2, 3)
SIDE_WORDS = ("Amber", "Birch", "Cedar", "Delta", "Ember", "Fjord", "Grove",
              "Haven", "Ivory", "Juniper", "Kestrel", "Larch", "Maple", "Nettle")
SIDE_CASES = tuple(
    (f"side{i + 1}",
     f"{word} check. Request {i + 1}: what is {20 + i} + {7 + i}? Reply with the integer only.",
     str(27 + 2 * i))
    for i, word in enumerate(SIDE_WORDS)
)


def long_case(count, size, word):
    require(size == SIZE and isinstance(word, str) and bool(re.fullmatch("[a-zA-Z]{1,32}", word)),
            "Invalid size or first word")
    return q.long_case(count, size, word)


def input_hash(prompt):
    return digest(json.dumps([dict(role="user", content=prompt)]))


def validate_row(row, prompt):
    require(row["input_hash"] == input_hash(prompt), "Invalid input hash")
    require(bool(re.fullmatch("[0-9a-f]{64}", row["sha256"])), "Invalid response hash")
    require(row["cache_n"] == 0, "Invalid prompt cache hit")
    require(row["prompt_tokens"] > 0 and row["completion_tokens"] > 0 and
            row["finish"] in ("stop", "length"), "Incomplete response")


def measure_side(bench, case):
    name, prompt, expected = case
    try:
        row = q.measure(bench, name, prompt, expected)
    except TimeoutError:
        raise RuntimeError("Side request timed out") from None
    validate_row(row, prompt)
    return row


def inject(bench, future, size):
    """Run the three bursts while the long retrieval reads its prompt."""
    require(size == SIZE and len(SIDE_CASES) == sum(BURSTS), "Invalid side layout")
    deadline = time.monotonic() + bench.args.timeout
    bursts, offset = [], 0
    for index, (clients, fraction) in enumerate(zip(BURSTS, FRACTIONS)):
        target = (size * fraction + 4) // 5
        while True:
            if future.done():
                future.result()
                raise RuntimeError("Missed the requested prefill interval")
            require(time.monotonic() < deadline, "No prefill progress before timeout")
            live = bench.get("metrics").get("live") or {}
            done = live.get("prompt_read") or 0
            if (live.get("state", "reading") == "reading" and
                    live.get("prompt_total") == size and live.get("reused") == 0 and
                    done >= target and not future.done()):
                break
            time.sleep(.5)
        cases = SIDE_CASES[offset:offset + clients]
        offset += clients
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=clients) as pool:
            rows = list(pool.map(lambda case: measure_side(bench, case), cases))
        seconds = time.perf_counter() - started
        require(len(rows) == clients, "Missing side response")
        finished_before_long = not future.done()
        for row in rows:
            row.update(burst=index, target=target, at_read=done,
                       finished_before_long=finished_before_long)
        bursts.append(dict(burst=index, n=clients, target=target, at_read=done,
                           finished_before_long=finished_before_long,
                           seconds=round(seconds, 4),
                           ttft_max=max(row["ttft"] for row in rows),
                           correct=sum(row["correct"] for row in rows),
                           rows=rows))
    return bursts


def run(bench, size, word):
    require(size == SIZE, "Invalid size or first word")
    require(bench.model in [m["id"] for m in bench.get("models")["data"]], "Model mismatch")
    require(not bench.active(), "Server busy")
    prompt, expected = long_case(bench.count, size, word)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(q.measure, bench, "retrieval", prompt, expected, size)
        bursts = inject(bench, future, size)
        long_row = future.result()
    validate_row(long_row, prompt)
    side_rows = [row for burst in bursts for row in burst["rows"]]
    require(len(side_rows) == sum(BURSTS) == 14, "Missing side response")
    summaries = [dict(burst=b["burst"], n=b["n"], target=b["target"], at_read=b["at_read"],
                      finished_before_long=b["finished_before_long"], seconds=b["seconds"],
                      ttft_max=b["ttft_max"], correct=b["correct"],
                      cases=[row["case"] for row in b["rows"]])
                 for b in bursts]
    return dict(suite="sidestress17", model_sha256=digest(bench.model), size=size,
                correct=int(long_row["correct"]) + sum(row["correct"] for row in side_rows),
                total=1 + len(side_rows), long=long_row, bursts=summaries,
                side_requests=side_rows)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path.home() / "strata-data/config/dsv41.json")
    parser.add_argument("--port", type=int, default=8095)
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--size", type=int, choices=(SIZE,), help="run the cold 65536 token long test")
    parser.add_argument("--word", help="distinct first word for the fresh long input")
    parser.set_defaults(reference=None)
    return parser


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not (math.isfinite(args.timeout) and args.timeout > 0) or args.size != SIZE or not args.word:
        parser.error("Use a positive timeout and provide --size 65536 and --word")
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        report = run(q.QualityBench(args), args.size, args.word)
    except RuntimeError as error:
        raise SystemExit(str(error)) from None
    except Exception as error:
        raise SystemExit(f"Sidestress measurement failed ({type(error).__name__})") from None
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
