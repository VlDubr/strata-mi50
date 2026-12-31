"""Compare cached and fresh solo runs. Use with the repository tools on PYTHONPATH."""
from argparse import Namespace
import json
from pathlib import Path
from mi50_prompt_batch import Bench, perf4_prompt, require

args = Namespace(config=Path.home() / "strata-data/config/dsv41.json", port=8095,
                 mode="parallel", timeout=150, reference=None)
b = Bench(args)
for name in ("Talcum", "Aragonite", "Quartzite", "Amethyst"):
    text = name + " " + perf4_prompt(1, 0)
    for i in range(3):
        require(not b.active(), "Server busy")
        row, answer = b.ask(0, [dict(role="user", content=text)], None, False)
        print(json.dumps(dict(prefix=name, repeat=i, output=answer, sha256=row["sha256"],
                              input_hash=row["input_hash"], usage=row["usage"], timings=row["timings"])), flush=True)
