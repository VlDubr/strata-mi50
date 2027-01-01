#!/usr/bin/env python3
"""Measure a full MI50 prefill with a fresh first word at each context depth."""
import argparse
from pathlib import Path

if __package__:
    from .mi50_context15 import ContextBench, MEASURE, OUTPUT, require
else:
    from mi50_context15 import ContextBench, MEASURE, OUTPUT, require


def cold_prompt(bench, source, size, word):
    require(size in MEASURE and word.isascii() and word.isalpha(), "invalid cold input")
    header, rest = source.split(" ", 1)
    require(header == "Raven" and word != header and rest.startswith("field notes."), "use variant zero of the extended notebook")
    left, pad, right = rest.rpartition(" x")
    require(pad and right.startswith("\nWrite a detailed technical handbook"), "missing padding")
    text = word + " " + left
    delta = size - bench.count(text + right)
    if delta < 0:
        require(delta >= -8 and text.endswith(" x" * -delta), "cannot remove enough padding")
        text = text[:2 * delta]
    else:
        require(delta <= 8, "input differs from the original notebook")
        text += " x" * delta
    prompt = text + right
    require(bench.count(prompt) == size, "unexpected final length")
    return prompt


class ColdBench(ContextBench):
    def ask(self, i, messages, barrier, cancel, **kw):
        row, text = super().ask(i, messages, barrier, cancel, **kw)
        check_row(row, self.args.size)
        return row, text


def check_row(row, size):
    u, t = row["usage"], row["timings"]
    require(u["prompt_tokens"] == t["prompt_n"] == size and
            u["prompt_tokens_details"]["cached_tokens"] == t["cache_n"] == 0,
            "server did not perform a full cold prefill")
    require(row["finish"] == "length" and t["predicted_n"] == u["completion_tokens"] == OUTPUT,
            "incomplete decode")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path.home() / "strata-data/config/dsv41.json")
    parser.add_argument("--port", type=int, default=8095)
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--size", type=int, choices=MEASURE, required=True)
    parser.add_argument("--word", required=True, help="first word unique to this cold history")
    parser.add_argument("--prepare", type=Path, help="write this synthetic input without issuing a completion")
    parser.set_defaults(tokens=OUTPUT, mode="parallel", reference=None, suite="context")
    args = parser.parse_args()
    bench = ColdBench(args)
    source = (args.directory / f"notes-{args.size}.txt").read_bytes().decode()
    prompt = cold_prompt(bench, source, args.size, args.word)
    if args.prepare:
        with args.prepare.open("xb") as f:
            f.write(prompt.encode())
        return
    bench.run("context", [prompt])
    require(not bench.errors, str(bench.errors))


if __name__ == "__main__":
    main()
