"""Repeat a long fresh prompt, its cached prefix and three short decode checks."""
import argparse
import json
from pathlib import Path
import threading
import bench
import prefill4

ap = argparse.ArgumentParser()
ap.add_argument("--config", type=Path, default=Path.home()/"strata-data/config/dsv41.json")
ap.add_argument("--port", type=int, default=8095)
bench.args = ap.parse_args()
bench.cfg = json.loads(bench.args.config.read_text())
original = prefill4.prompt
prefill4.prompt = lambda topic: original(topic).replace("Inspect the entire", "Analyze the entire")
for _ in range(2):
    prefill4.run('ledger8',32)
bench.args.tokens = 128
bench.args.long = 0
bench.barrier = threading.Barrier(1)
for idx in range(3):
    with bench.call("status") as stream:
        assert not json.load(stream)["activity"]["in_flight"]
    result = bench.run(0)
    result.pop('start')
    result.pop('end')
    print(json.dumps(result),flush=True)
