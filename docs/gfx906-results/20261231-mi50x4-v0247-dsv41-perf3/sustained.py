#!/usr/bin/env python3
"""Measure a longer response with all-new prefixes. Keep this independent of calibration."""
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from statistics import median
import threading
import bench


def measure(topics):
    n = len(topics)
    with bench.call("status") as stream:
        if json.load(stream)["activity"]["in_flight"]:
            raise RuntimeError("Server busy")
    bench.TOPICS = topics
    bench.barrier = threading.Barrier(n)
    with ThreadPoolExecutor(max_workers=n) as pool:
        rows = list(pool.map(bench.run, range(n)))
    origin = min(r["start"] for r in rows)
    for r in rows:
        r["start"] -= origin
        r["end"] -= origin
    seconds = max(r["end"] for r in rows)
    total = sum(r["usage"]["completion_tokens"] for r in rows)
    print(json.dumps(dict(model=bench.cfg["model_name"], n=n, repeat=0, wall=seconds, total=total,
                          aggregate=total / seconds, median_decode=median(r["decode"] for r in rows),
                          ttft_max=max(r["ttft"] for r in rows), rows=rows)), flush=True)


if __name__ == "__main__":
    bench.args = Namespace(port=8095, tokens=512, long=0)
    bench.cfg = json.loads((Path.home() / "strata-data/config/dsv41.json").read_text())
    measure(["relational database query optimization and concurrent transactions"])
    measure(["C++ thread synchronization", "distributed file systems", "radio telescope design",
             "numerical weather prediction", "automated integration testing", "medical imaging sensors",
             "high speed electric trains", "industrial heat exchangers"])
