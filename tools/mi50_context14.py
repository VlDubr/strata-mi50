#!/usr/bin/env python3
"""Measure uncached prefill and subsequent streaming decode at several depths.

Use a distinct first word for each fresh pass. Keep the same seed and
notebook contents across builds. Fail closed if cache accounting differs.
"""
import argparse
from pathlib import Path

if __package__:
    from .mi50_prompt_batch import Bench, require
    from .mi50_prompt_sizes import SizeBench
else:
    from mi50_prompt_batch import Bench, require
    from mi50_prompt_sizes import SizeBench


WORDS = (
    "Gannet Glacier Garnet Gable Garden Gecko Galley Garlic",
    "Kestrel Kingdom Kernel Kettle Knight Knob Kite Kiwi",
    "Pelican Pencil Pearl Pebble Peony Pickle Pillow Pine",
    "Falcon Feather Ferry Fence Finch Film Fog Forge",
    "Raven River Ribbon Radar Rail Radio Ray Reef",
    "Violet Village Venus Valley Velvet Vault Violin Vapor",
    "Badger Basil Barrel Bay Beach Bee Bell Birch",
    "Jacket Jasmine Jewel Juniper Jet Joker Jazz Jade",
)
SIZES = (512, 2048, 4096, 8192, 16384, 32768, 65536, 131072)


EXTENSIONS = (32768, 40960, 49152, 57344, 65536)


def notebook(size, variant, row):
    word = WORDS[SIZES.index(size)].split()[variant * 2 + row]
    head = f"{word} field notes. Analyze the following measurements.\n"
    body = "".join(
        f"Channel {i % 7}: temperature {17 + i % 23}, pressure {100 + (i*37) % 121}, "
        f"flow {3 + (17*i) % 91}, torque {(13*i) % 53}.\n"
        for i in range(size // 12 + 40))
    tail = ("\nWrite a detailed technical handbook about wind turbine maintenance. "
            "Use 40 numbered sections with three sentences each. Start at section 1.")
    return head, body, tail


class ContextBench(Bench):
    count = SizeBench.count

    def make(self, size, variant, row, extend=False):
        require(size in SIZES or extend, "intermediate sizes require --extend")
        head, body, tail = notebook(size if size in SIZES else 65536, variant, row)
        if extend:
            require(size in EXTENSIONS, "extend the 16K notebook along the benchmark sequence")
            prev = 16384 if size == 32768 else size - 8192
            head = self.make(prev, variant, row, prev > 16384) + "\nAdditional measurements.\n"
        # Search near the target then fill with single-token words. Count
        # through the local tokenizer. Chat framing can add a constant.
        lo, hi = 0, len(body)
        while hi - lo > 32:
            mid = (lo + hi) // 2
            if self.count(head + body[:mid] + tail) <= size - 8:
                lo = mid
            else:
                hi = mid
        base = head + body[:lo]
        need = size - self.count(base + tail)
        for _ in range(4):
            require(need >= 0, "prompt sizing")
            prompt = base + " x" * need + tail
            delta = size - self.count(prompt)
            if delta == 0:
                return prompt
            need += delta
        raise RuntimeError("prompt sizing")

    def ask(self, i, messages, barrier, cancel, **kw):
        return super().ask(i, messages, barrier, cancel, max_tokens=self.args.tokens)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path.home() / "strata-data/config/dsv41.json")
    parser.add_argument("--port", type=int, default=8095)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--size", type=int, choices=sorted(set(SIZES + EXTENSIONS)), required=True)
    parser.add_argument("--variant", type=int, choices=range(4), required=True)
    parser.add_argument("--clients", type=int, choices=(1, 2), default=1)
    parser.add_argument("--replays", type=int, choices=range(5), default=1)
    parser.add_argument("--warm-only", action="store_true")
    parser.add_argument("--extend", action="store_true", help="append records to the 16K notebook in stages")
    parser.set_defaults(mode="parallel", reference=None, suite="context")
    args = parser.parse_args()
    require(args.tokens >= 2, "need two output tokens")
    bench = ContextBench(args)
    prompts = [bench.make(args.size, args.variant, i, args.extend) for i in range(args.clients)]
    first = "followup" if args.extend else "context"
    for idx in range(args.replays + 1):
        bench.run("replay" if (idx or args.warm_only) else first, prompts)
        require(not bench.errors, str(bench.errors))


if __name__ == "__main__":
    main()
