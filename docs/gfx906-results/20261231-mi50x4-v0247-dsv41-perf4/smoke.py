#!/usr/bin/env python3
"""Check independent answers and mixed per-row sampler options. Report no API key or generated text."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import threading
import time

import bench

ap = argparse.ArgumentParser()
ap.add_argument("--config", type=Path, default=Path.home() / "strata-data/config/dsv41.json")
ap.add_argument("--port", type=int, default=8095)
bench.args = ap.parse_args()
bench.cfg = json.loads(bench.args.config.read_text())


def ask(i, mode):
    if mode == "arithmetic":
        a, b = 11 + i, 50 - 2*i
        content = f"Сколько будет {a} + {b}? В ответе напиши только число."
        options = dict(temperature=0, max_tokens=16)
    else:
        content = f"Write a technical glossary of {bench.TOPICS[i]} in detail. Start with A."
        options = dict(temperature=0.25 + 0.06*i, top_p=0.9, max_tokens=48)
        if mode == "penalty" and i % 2:
            options.update(frequency_penalty=0.2, presence_penalty=0.2)
    barrier.wait(timeout=10)
    body = dict(model=bench.cfg["model_name"], messages=[dict(role="user", content=content)],
                stream=False, seed=410+i, reasoning_effort="none", **options)
    with bench.call("chat/completions", body) as r:
        ans = json.load(r)
    choice = ans["choices"][0]
    value = choice["message"]["content"].strip()
    assert value and choice["finish_reason"] in ("stop", "length")
    ok = mode != "arithmetic" or value.rstrip(".") == str(a+b)
    return dict(i=i, sha256=hashlib.sha256(value.encode()).hexdigest(), ok=ok,
                tokens=ans["usage"]["completion_tokens"], finish=choice["finish_reason"])


for mode in ("arithmetic", "sampling", "penalty"):
    for repeat in range(1 if mode == "arithmetic" else 2):
        with bench.call("status") as r:
            assert json.load(r)["activity"]["in_flight"] == 0
        barrier = threading.Barrier(8)
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=8) as pool:
            rows = list(pool.map(lambda i: ask(i, mode), range(8)))
        print(json.dumps(dict(mode=mode, repeat=repeat, rows=rows,
                              wall=time.perf_counter()-start)), flush=True)
