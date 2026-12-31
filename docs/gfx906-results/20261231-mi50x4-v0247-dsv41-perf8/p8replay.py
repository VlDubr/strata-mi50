"""Reopen all eight prompts twice. Run after p8group.py on the same host."""
from argparse import Namespace
from pathlib import Path
from mi50_prompt_batch import Bench, require
from p8group import groups

if __name__ == "__main__":
    b = Bench(Namespace(config=Path.home() / "strata-data/config/dsv41.json", port=8095,
                        mode="parallel", timeout=180, reference=None))
    texts = dict(groups())["eight"]
    first = b.run("replay", texts)
    second = b.run("replay", texts)
    require(not b.errors, str(b.errors))
    require(first == second, "Repeated cached responses differ")
