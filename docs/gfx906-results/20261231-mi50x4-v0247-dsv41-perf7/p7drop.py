"""Interrupt the prompt during a streamed answer and then interrupt the answer.

Use a fresh prefix on an idle MI50 server. Put the repository tools directory
on PYTHONPATH. Logs timing and hashes, never completion text or credentials.
"""
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
from pathlib import Path
import threading
import time

from mi50_prompt_batch import Bench, digest, receive, require
from mi50_prompt_latency import timed_events
from mi50_stream_overlap import inputs


def exercise(b, victim):
    first, cut = threading.Event(), threading.Event()
    texts = inputs("long_late", f"Marble {victim} ")
    start = time.perf_counter()
    generation = b.get("metrics")["engine"]["gen"]
    require(not b.active(), "Server busy")

    def ask(i):
        if i == 0:
            require(first.wait(45), "Answer did not start")
        body = json.dumps(dict(model=b.model, messages=[dict(role="user", content=texts[i])],
                               temperature=0, seed=42, max_tokens=[32, 160][i], stream=True,
                               reasoning_effort="none", stream_options={"include_usage": True}))
        stamps = []
        c = HTTPConnection("127.0.0.1", b.args.port, timeout=100)
        t = time.perf_counter()

        def watch(stream):
            for line in timed_events(stream, stamps):
                if i == 1 and len(stamps) >= 12:
                    first.set()
                if i == 1 and len(stamps) >= 60:
                    cut.set()
                yield line

        def disconnected():
            active = b.active()
            return dict(row=i, sent=t-start, disconnected=time.perf_counter()-start,
                        active=active, events=len(stamps))

        try:
            c.request("POST", "/v1/chat/completions", body=body.encode(), headers=b.headers)
            if victim == i == 0:
                require(cut.wait(40), "No decode during prefill")
                return disconnected()
            with c.getresponse() as stream:
                require(stream.status == 200, "Request failed")
                if victim == i == 1:
                    for _ in watch(stream):
                        if cut.is_set():
                            return disconnected()
                    raise RuntimeError("Answer finished before disconnect")
                text, _, _, finish, timing, usage = receive(watch(stream))
                return dict(row=i, sent=t-start, end=time.perf_counter()-start, events=len(stamps),
                            sha256=digest(text), finish=finish, usage=usage, cache=timing["cache_n"],
                            max_gap=max(y-x for x, y in zip(stamps, stamps[1:])))
        finally:
            c.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(ask, (0, 1)))
    while b.active() and time.perf_counter()-start < 90:
        time.sleep(.1)
    survivor = rows[1-victim]
    stable = generation == b.get("metrics")["engine"]["gen"]
    print(json.dumps(dict(victim=victim, rows=rows, stable=stable, pending=b.active())), flush=True)
    require(stable and not b.active() and rows[victim]["active"] == 2, "Engine restart or missing overlap")
    require(survivor["finish"] == "length" and survivor["usage"]["completion_tokens"] == [160, 32][victim],
            "Truncated survivor")


if __name__ == "__main__":
    bench = Bench(Namespace(config=Path.home() / "strata-data/config/dsv41.json", port=8095,
                            timeout=120, reference=None))
    for victim in (0, 1):
        exercise(bench, victim)
