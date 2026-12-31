"""Queue twelve fresh long prompts at an eight-slot service."""
from argparse import Namespace
from pathlib import Path
from mi50_prompt_batch import Bench, perf4_prompt, require


def prompts():
    names = ("Crane", "Plover", "Eagle", "Robin", "Lark", "Falcon", "Swift",
             "Swan", "Raven", "Gull", "Magpie", "Martin")
    line = "Temperature, pressure, flow and torque were recorded every second.\n"
    return [name + " Cliffside " + perf4_prompt(8, i % 8).replace(line * 208, line * 96)
            for i, name in enumerate(names)]


if __name__ == "__main__":
    args = Namespace(config=Path.home() / "strata-data/config/dsv41.json", port=8095,
                     mode="parallel", timeout=260, reference=None)
    b = Bench(args)
    require(b.model == "deepseek-v4.1-flash-1214-uncensored-iq2_xs", "Wrong model")
    require(b.get("status")["concurrency"]["serving"] == 8, "Unexpected capacity")
    before = b.get("metrics")["engine"]["gen"]
    b.run("twelve", prompts())
    require(not b.errors, str(b.errors))
    require(before == b.get("metrics")["engine"]["gen"], "Engine restarted")
