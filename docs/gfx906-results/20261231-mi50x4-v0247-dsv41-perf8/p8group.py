"""Run one, two, then eight fresh long inputs on an idle live host."""
from argparse import Namespace
from pathlib import Path
from mi50_prompt_batch import Bench, perf4_prompt, require

def groups():
    for name, labels in (
        ("solo", ("Mistral",)),
        ("pair", ("Maritime", "Thermal")),
        ("eight", ("Power", "Granite", "Indigo", "Chestnut", "Parrot", "Field", "Circle", "Apple")),
    ):
        yield name, [label + " Summit " + perf4_prompt(len(labels), i) for i, label in enumerate(labels)]


if __name__ == "__main__":
    b = Bench(Namespace(config=Path.home() / "strata-data/config/dsv41.json", port=8095,
                        mode="parallel", timeout=180, reference=None))
    require(b.model == "deepseek-v4.1-flash-1214-uncensored-iq2_xs", "Wrong model")
    for case, texts in groups():
        b.run(case, texts)
    require(not b.errors, str(b.errors))
