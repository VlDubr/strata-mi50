#!/usr/bin/env python3
"""Compare the eight arithmetic checks and five sampling waves against perf16e.

Use --seed for the additional two sampling waves per concurrency with
request 6 first or last. --report prints discrepancies without failing on
a different answer. Malformed or incomplete files always fail.
"""
import argparse
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "20270101-mi50-dsv41-cold16"
SMOKE = [("arithmetic", 0), ("sampling", 0), ("sampling", 1), ("penalty", 0), ("penalty", 1)]
ORDER = [6, 0, 1, 2, 3, 4, 5, 7]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path, size):
    waves = [json.loads(s) for s in path.read_bytes().splitlines()]
    require(len(waves) == size, f"{path.name} expected {size} groups")
    return waves


def answers(wave, ids, check=False):
    require([r["i"] for r in wave["rows"]] == list(ids), "wrong row set or order")
    out = {}
    for row in wave["rows"]:
        require(row["ok"] is True and row["finish"] in ("stop", "length"), "request failed")
        require(re.fullmatch("[a-f0-9]{64}", row["sha256"]), "invalid answer hash")
        if check:
            u = row["usage"]
            signature = [row["input_hash"], u["prompt_tokens"], u["completion_tokens"], u["total_tokens"]]
            require(re.fullmatch("[a-f0-9]{64}", signature[0]) and
                    0 < signature[1] < signature[3] == sum(signature[1:3]), "invalid check or token totals")
        else:
            require(type(row["tokens"]) is int and row["tokens"] > 0, "missing output tokens")
            signature = [row["tokens"]]
        out[row["i"]] = [row["sha256"], row["finish"], *signature]
    return out


def packets(root, tag):
    check, = read(root / (tag + "-check.jsonl"), 1)
    require(check["n"] == 8, "wrong check concurrency")
    yield "check", answers(check, range(8), True)
    for (mode, rep), wave in zip(SMOKE, read(root / (tag + "-smoke.jsonl"), len(SMOKE))):
        require((wave["mode"], wave["repeat"]) == (mode, rep), "wrong sampling wave")
        yield f"{mode}-{rep}", answers(wave, range(8))


def report(tag, seed=False):
    reference = dict(packets(BASE, "p16e"))
    trial = dict(packets(HERE, tag))
    if seed:
        waves = read(HERE / (tag + "-seed.jsonl"), 8)
        for wave, (n, rep) in zip(waves, ((n, rep) for n in (1, 2, 4, 8) for rep in range(2))):
            require((wave["mode"], wave["n"], wave["repeat"]) == ("sampling", n, rep), "wrong seed wave")
            key = f"seed-{n}-{rep}"
            trial[key] = answers(wave, ORDER[:n][::-1] if rep else ORDER[:n])
            reference[key] = reference["sampling-0"]
    changed = {}
    for key, group in trial.items():
        different = []
        for i, fields in group.items():
            ref = reference[key][i]
            require(fields[1:] == ref[1:], f"{tag} {key} {i} input, length or finish changed")
            if fields[0] != ref[0]:
                different.append(i)
        if different:
            changed[key] = different
    return dict(tag=tag, checked=sum(map(len, trial.values())), changed=changed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("tags", nargs="+")
    args = parser.parse_args()
    mismatch = False
    for name in args.tags:
        result = report(name, args.seed)
        print(json.dumps(result))
        mismatch |= bool(result["changed"])
    raise SystemExit(1 if mismatch and not args.report else 0)
