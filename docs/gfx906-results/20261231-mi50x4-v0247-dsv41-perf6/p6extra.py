#!/usr/bin/env python3
"""Measure a fresh prompt, its replay and a burst of eight fresh long inputs."""
from argparse import Namespace
from pathlib import Path
from mi50_prompt_batch import Bench, perf4_prompt, require

def main():
    args = Namespace(config=Path.home() / "strata-data/config/dsv41.json", port=8095,
                     mode="parallel", timeout=240, reference=None)
    b = Bench(args)
    require(b.model == "deepseek-v4.1-flash-1214-uncensored-iq2_xs", "Wrong model")
    solo = ["Calcite " + perf4_prompt(1, 0)]
    b.run("solo", solo)
    b.run("replay", solo)
    names = ("Vessel", "Barley", "Cowbell", "Gemstone", "Nutmeg", "Curtain", "Pocket", "Library")
    b.run("eight", [name + " " + perf4_prompt(8, i) for i, name in enumerate(names)])
    require(not b.errors, str(b.errors))

if __name__ == "__main__":
    main()
