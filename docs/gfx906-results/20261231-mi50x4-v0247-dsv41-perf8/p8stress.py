"""Exercise saturated decode and replies that outlive the 32-round head start."""
from argparse import Namespace
from pathlib import Path

from mi50_prompt_batch import require
from mi50_stream_overlap import CASES, OverlapBench

if __name__ == "__main__":
    b = OverlapBench(Namespace(config=Path.home() / "strata-data/config/dsv41.json",
                               port=8095, mode="parallel", timeout=180, reference=None))
    require(b.model == "deepseek-v4.1-flash-1214-uncensored-iq2_xs", "Wrong model")
    for prefix in ("Midnight ", "Cedar "):
        b.measure("full", prefix)
    CASES["four_long"] = tuple((k, "long", 128) for k in ("Quartz", "Studio", "Lemon", "Rock"))
    b.measure("four_long", "Sandstone ")
    require(not b.errors, str(b.errors))
