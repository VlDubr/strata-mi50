"""Interrupt a long prompt with two shorter requests, disconnect it and retry.

Run once on an idle server with fresh inputs. Add the repository's tools
directory to PYTHONPATH. Save stdout to a new JSONL file.
"""
from argparse import Namespace
from pathlib import Path
from mi50_prompt_batch import Bench, require


def main():
    args = Namespace(config=Path.home() / "strata-data/config/dsv41.json", port=8095,
                     mode="parallel", timeout=240, suite="disconnect", reference=None,
                     lead_ms=450, cancel_after=2.)
    b = Bench(args)
    require(b.model == "deepseek-v4.1-flash-1214-uncensored-iq2_xs", "Unexpected model")
    start = b.get("metrics")["engine"]["gen"]
    cases = [("Headstock", 352, "30714"), ("Pottery", 0, "95183"), ("Meteor", 15, "42876")]
    prompts = [f"{name} interruption test.\n"
               + "The sample passed the vibration and pressure tests.\n" * count
               + f"Return only the five digits {code} with no other text."
               for name, count, code in cases]
    replies = b.run("cancel", prompts, cancel=0)
    require(not b.errors, str(b.errors))
    args.lead_ms = 0
    retry = b.run("recovery", prompts[:1])
    require(not b.errors, str(b.errors))
    require(start == b.get("metrics")["engine"]["gen"], "The engine restarted")
    for (_, _, code), actual in zip(cases, retry + replies[1:]):
        require(actual.strip() == code, f"Unexpected answer for {code}")


if __name__ == "__main__":
    main()
