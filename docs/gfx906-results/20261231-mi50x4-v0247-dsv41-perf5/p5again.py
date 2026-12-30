"""Repeat the two live cache hits after unrelated requests have taken the slots."""
from argparse import Namespace
from pathlib import Path
from mi50_prompt_batch import Bench, perf4_prompt, require
from p5live import OPENINGS


def main():
    args = Namespace(config=Path.home() / "strata-data/config/dsv41.json", port=8095,
                     mode="parallel", timeout=240, reference=Path("p5live.jsonl"))
    b = Bench(args)
    for n, offset in ((1, 0), (8, 17)):
        prompts = [OPENINGS[offset+i] + " " + perf4_prompt(n, i) for i in range(n)]
        b.run("replay", prompts)
    require(not b.errors, str(b.errors))


if __name__ == "__main__":
    main()
