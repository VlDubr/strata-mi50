#!/usr/bin/env python3
"""Measure fresh and cached requests with disjoint text on the selected service.

Run with tools/ on PYTHONPATH. A repeat reuses the previous prompt except
for its last token. The log includes answer hashes for both arithmetic paths.
"""
import argparse
from pathlib import Path
from mi50_prompt_batch import Bench, perf4_prompt, require

OPENINGS = ("Raven", "Falcon", "Otter", "Alpine", "Lagoon", "Nimbus", "Birch", "Maple", "Cedar",
            "Tulip", "Salmon", "Sapphire", "Rubber", "Walnut", "Garnet", "Orchid", "Horizon",
            "Kepler", "Violet", "Mercury", "Lemon", "Papaya", "Bronze", "Castle", "Alder")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path.home() / "strata-data/config/dsv41.json")
    parser.add_argument("--port", type=int, default=8095)
    parser.set_defaults(mode="parallel", timeout=300, reference=None)
    b = Bench(parser.parse_args())
    require(b.model in [d["id"] for d in b.get("models")["data"]], "Model mismatch")
    offset = 0
    for run, n in enumerate((1, 8, 8, 8)):
        prompts = [OPENINGS[offset+i] + " " + perf4_prompt(n, i) for i in range(n)]
        offset += n
        b.run("fresh" + str(run), prompts)
        if run in (0, 3):
            b.run("replay", prompts)
    # Oversubscription exercises a second wave with eight engine slots.
    names = ("Crane", "Window", "Telescope", "Kitchen", "Octave", "Circle", "Desert", "North",
             "Flute", "Sequoia", "Violin", "Mint", "Forest", "Sunset", "Hammer", "Banana")
    prompts = [name + " field notes.\n" + "The device runs at full power in the test chamber.\n" * 25
               + f"Describe the design of {name.lower()} equipment in 20 numbered sections."
               for name in names]
    b.run("overflow", prompts)
    require(not b.errors, str(b.errors))


if __name__ == "__main__":
    main()
