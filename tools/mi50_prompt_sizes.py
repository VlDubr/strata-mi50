#!/usr/bin/env python3
"""Compare prompt scheduling around a 768-token server prefill window.

Run each side with empty slots and the same server configuration except for
the change under test. The server sets the window. Tokenization is untimed.

    python3 mi50_prompt_sizes.py --port 8095 >baseline.jsonl
    python3 mi50_prompt_sizes.py --port 8095 --reference baseline.jsonl >candidate.jsonl
"""
import argparse
import http.client
import json
from pathlib import Path

if __package__:
    from .mi50_prompt_batch import Bench, require
else:
    from mi50_prompt_batch import Bench, require


# Disjoint initial words across all fresh rows and mi50_prompt_batch suites.
CASES = (
    ("size128", (128,) * 8, ("Solar panels", "Gas burners", "Metal presses", "Steam boilers",
                            "Water pumps", "Oil filters", "Air compressors", "Heat exchangers")),
    ("size384", (384,) * 8, ("Electric motors", "Power transformers", "Signal cables", "Control valves",
                            "Pressure gauges", "Speed sensors", "Door switches", "Light meters")),
    ("size700", (700,) * 8, ("Fuel cells", "Steel pipes", "Fire alarms", "Rail brakes",
                            "Jet engines", "Clock springs", "Glass lenses", "Chain drives")),
    ("mixed_sizes", (100, 300, 600, 1500), ("Radio antennas", "Engine mounts", "Ball bearings", "Fan belts")),
)


class SizeBench(Bench):
    def count(self, prompt):
        body = dict(model=self.model, messages=[dict(role="user", content=prompt)], thinking={"type": "disabled"})
        c = http.client.HTTPConnection("127.0.0.1", self.args.port, timeout=self.args.timeout)
        try:
            c.request("POST", "/v1/messages/count_tokens", body=json.dumps(body).encode(), headers=self.headers)
            with c.getresponse() as r:
                require(r.status == 200, f"tokenize HTTP {r.status}")
                return json.load(r)["input_tokens"]
        finally:
            c.close()

    def prompt(self, topic, target):
        # Measure the chat template and each device-specific line on the
        # deployed tokenizer. Fill the remaining tokens with short readings.
        def render(lines, extra):
            return (f"{topic} inspection log.\n"
                    + f"The {topic.lower()} passed the test under full load.\n" * lines
                    + "Readings: normal" + " normal" * extra + ".\n"
                    + f"Write a maintenance manual for {topic.lower()} in 40 numbered sections. Start at 1.")

        base = self.count(render(0, 0))
        stride = self.count(render(1, 0)) - base
        require(0 < stride and base <= target, f"Cannot fit {topic} in {target} tokens")
        lines, extra = divmod(target - base, stride)
        prompt = render(lines, extra)
        require(self.count(prompt) == target, f"Tokenizer could not size {topic} to {target} tokens")
        return prompt

    def ask(self, i, messages, barrier, cancel):
        row, text = super().ask(i, messages, barrier, cancel)
        usage = row["usage"]
        require(usage["prompt_tokens"] == self.targets[i],
                f"Row {i} expected {self.targets[i]} prompt tokens, got {usage['prompt_tokens']}")
        require(usage["completion_tokens"] == 32, f"Row {i} incomplete generation")
        return row, text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path.home() / "strata-data/config/dsv41.json")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--reference", type=Path, help="Compare against a JSONL file from this suite")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.set_defaults(mode="parallel")
    args = ap.parse_args()
    if args.timeout <= 0:
        ap.error("Use a positive timeout")
    bench = SizeBench(args)
    require(bench.model in [d["id"] for d in bench.get("models")["data"]], "Model mismatch")
    for ref in bench.reference.values():
        require(ref["mode"] == "parallel" and not ref["errors"], "Invalid size reference")
    for case, targets, topics in CASES:
        prompts = [bench.prompt(topic, target) for topic, target in zip(topics, targets)]
        bench.targets = targets
        bench.run(case, prompts)
        if case == "mixed_sizes":
            # A replay feeds one row via the decode path. Compare it to
            # the reference replay, which uses that same arithmetic.
            bench.run("replay", prompts)
    if bench.errors:
        raise SystemExit("\n".join(bench.errors))


if __name__ == "__main__":
    main()
