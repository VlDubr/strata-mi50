"""Check six cached solo inputs against the earlier perf7 warm hashes."""
from argparse import Namespace
import json
from pathlib import Path
from mi50_prompt_batch import Bench, perf4_prompt, require

if __name__ == "__main__":
    b = Bench(Namespace(config=Path.home() / "strata-data/config/dsv41.json", port=8095,
                        mode="parallel", timeout=150, reference=None))
    require(b.model == "deepseek-v4.1-flash-1214-uncensored-iq2_xs", "Wrong model")
    for name in ("Calcite", "Raven", "Talcum", "Aragonite", "Quartzite", "Amethyst"):
        text = name + " " + perf4_prompt(1, 0)
        require(not b.active(), "Server busy")
        row, _ = b.ask(0, [dict(role="user", content=text)], None, False)
        print(json.dumps(dict(prefix=name, sha256=row["sha256"], input_hash=row["input_hash"],
                              usage=row["usage"], timings=row["timings"])), flush=True)
