"""Run eight long prompts with short and extended answers, then four long prompts."""
from argparse import ArgumentParser, Namespace
from pathlib import Path
from mi50_prompt_batch import Bench, perf4_prompt, require
from mi50_stream_overlap import OverlapBench, CASES, inputs

def groups(repeat=False):
    tag = ' Meadow ' if repeat else ' Plateau '
    yield "eight", [name + tag + perf4_prompt(8, i) for i, name in enumerate(
        ("Brass", "Bronze", "Bell", "Bay", "Cave", "Birch", "Barrel", "Banana"))]
    for case, names in [
        ("sustained", ("Moonstone", "Bluebell", "Planet", "Glory", "June", "Copper", "Light", "Orbit")),
        ("four", ("Forest", "Harbor", "Ruby", "Ivory")),
    ]:
        CASES[case] = tuple((name, "long", 128) for name in names)
        yield case, inputs(case, "Garnet " if repeat else "Passage ")

if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--alternate", action="store_true")
    opts = parser.parse_args()
    args = Namespace(config=Path.home() / "strata-data/config/dsv41.json", port=8095,
                     mode="parallel", timeout=260, reference=None)
    for name, texts in groups(opts.alternate):
        b = Bench(args) if name == "eight" else OverlapBench(args)
        require(b.model == "deepseek-v4.1-flash-1214-uncensored-iq2_xs", "Wrong model")
        if name != "eight":
            b.specs, b.readers, b.ready = CASES[name], len(texts), {}
        b.run(name, texts)
        require(not b.errors, str(b.errors))
