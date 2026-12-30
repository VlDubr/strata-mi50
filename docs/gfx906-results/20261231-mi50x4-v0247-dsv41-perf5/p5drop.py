"""Drop the longest stream in a live group, check replies and retry the dropped input.

Use the repository tools directory on PYTHONPATH. Run once with new openings.
"""
from argparse import Namespace
from pathlib import Path
from mi50_prompt_batch import Bench, require


def main():
    args = Namespace(config=Path.home() / "strata-data/config/dsv41.json", port=8095,
                     mode="parallel", timeout=240, suite="disconnect", reference=None,
                     lead_ms=12, cancel_after=2.)
    b = Bench(args)
    model = "deepseek-v4.1-flash-1214-uncensored-iq2_xs"
    require(b.model == model, "Unexpected model")
    start = b.get("metrics")["engine"]["gen"]
    requests = (("Marigold", 615, "68417"), ("Butterfly", 18, "73591"),
                ("Turntable", 24, "85276"), ("Porcelain", 30, "91345"))
    prompts = [f"{name} component check.\n"
               + "The sample passed the vibration and pressure tests.\n" * count
               + f"Return only the five digits {code} with no other text."
               for name, count, code in requests]
    replies = b.run("cancel", prompts, cancel=0)
    require(not b.errors, str(b.errors))
    retry = b.run("recovery", prompts[:1])
    require(not b.errors, str(b.errors))
    require(start == b.get("metrics")["engine"]["gen"], "The engine restarted")
    for (_, _, code), actual in zip(requests, retry + replies[1:]):
        require(actual.strip() == code, f"Expected {code}, received {actual!r}")


if __name__ == "__main__":
    main()
