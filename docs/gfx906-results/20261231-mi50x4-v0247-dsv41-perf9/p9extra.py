"""Exercise replay, cold solo input, and one disconnect during four long prompts."""
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time

from mi50_prompt_batch import Bench, perf4_prompt, require
from p9burst import groups


def interrupt(b):
    labels = ["Snow", "Harbor", "Pine", "Sapphire"]
    barrier = threading.Barrier(len(labels))
    generation = b.get("metrics")["engine"]["gen"]
    require(not b.active(), "Server busy")

    def send(i):
        messages = [dict(role="user", content=labels[i] + " Laguna " + perf4_prompt(8, i))]
        barrier.wait(timeout=10)
        time.sleep(i * .009)
        row, _ = b.ask(i, messages, None, i == 2)
        return row

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(send, range(4)))
    start = min(r["start"] for r in rows)
    for row in rows:
        row["start"] -= start
        row["end"] -= start
    while b.active() and time.perf_counter() - start < 120:
        time.sleep(.1)
    out = dict(case="drop", rows=rows, pending=b.active(), stable=generation == b.get("metrics")["engine"]["gen"])
    print(json.dumps(out), flush=True)
    require(out["stable"] and out["pending"] == 0, "Restart or incomplete drain")
    require(rows[2]["disconnected"] and rows[2]["active"] >= 2, "No overlap at disconnect")
    for row in rows:
        if row.get("disconnected"):
            continue
        require(row["finish"] == "length" and row["usage"]["completion_tokens"] == 32, "Truncated survivor")
        require(row["timings"]["cache_n"] == 0, "Unexpected reuse")


if __name__ == "__main__":
    args = Namespace(config=Path.home() / "strata-data/config/dsv41.json", port=8095,
                     mode="parallel", timeout=180, reference=None, cancel_after=17, suite="cancel")
    b = Bench(args)
    require(b.model == "deepseek-v4.1-flash-1214-uncensored-iq2_xs", "Wrong model")
    solo = ["Halibut " + perf4_prompt(1, 0)]
    b.run("solo", solo)
    b.run("replay", solo)
    texts = dict(groups(True))["eight"]
    first = b.run("replay", texts)
    second = b.run("replay", texts)
    require(not b.errors and first == second, "Cache replay failed")
    interrupt(b)
