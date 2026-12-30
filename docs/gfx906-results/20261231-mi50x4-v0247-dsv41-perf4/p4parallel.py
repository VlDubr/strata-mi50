#!/usr/bin/env python3
"""Measure simultaneous long requests with different first words and zero KV reuse."""
import argparse, concurrent.futures, hashlib, json, os, statistics, threading, time, urllib.request
from pathlib import Path

TOPICS = ["wind turbines", "mechanical watches", "diesel engines", "suspension bridges",
          "liquid cooling systems", "lithography", "rotary pumps", "rocket engines",
          "flywheels", "high speed rail", "lead batteries", "steam turbines",
          "planetary gears", "speed sensors", "gas turbines", "marine diesels"]


def call(path, body=None):
    req = urllib.request.Request(f"http://127.0.0.1:{args.port}/v1/{path}",
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Authorization": "Bearer " + cfg["api_key"], "Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=300)


def run(i):
    prompt = (f"Task {i+1}: describe {TOPICS[i]} in detail. " +
              "Write a numbered technical handbook of 40 sections with 3 complete sentences per section. Start at 1.")
    if args.long:
        prompt = f"{TOPICS[i + {1: 0, 2: 1, 8: 3}[barrier.parties]].title()} data sheet. Inspect the records.\n" + (
            "Temperature, pressure, flow and torque were recorded every second.\n" * args.long) + prompt
    body = dict(model=cfg["model_name"], messages=[dict(role="user",content=prompt)],
                max_tokens=args.tokens, stream=True, temperature=0, seed=42, reasoning_effort="none",
                stream_options={"include_usage": True})
    barrier.wait(timeout=10)
    start = time.perf_counter()
    first = last = None
    content = []
    timing = {}
    usage = {}
    done = False
    finish = None
    with call("chat/completions",body) as stream:
        for line in stream:
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                done = True
                break
            evt = json.loads(line[5:])
            if "error" in evt:
                raise RuntimeError("API error")
            if evt.get("timings"):
                timing = evt["timings"]
            if evt.get("usage"):
                usage = evt["usage"]
            for ch in evt.get("choices", []):
                d = ch.get("delta") or {}
                s = (d.get("reasoning_content") or "") + (d.get("content") or "")
                if s:
                    last = time.perf_counter()
                    if first is None:
                        first = last
                    content.append(s)
                finish = ch.get("finish_reason") or finish
    end = time.perf_counter()
    if not (done and finish and content and usage.get("completion_tokens")):
        raise RuntimeError("Incomplete response")
    n = usage["completion_tokens"]
    return dict(i=i, start=start, end=end, ttft=first-start, seconds=end-start,
                decode=(n-1)/max(1e-6,last-first), finish=finish, usage=usage, timings=timing,
                sha256=hashlib.sha256("".join(content).encode()).hexdigest())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path.home()/"strata-data/config/dsv41.json")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--tokens",type=int,default=32)
    ap.add_argument("--repeat",type=int,default=1)
    ap.add_argument("--long",type=int,default=208)
    ap.add_argument("--levels",type=int,nargs="+",default=[1,2,8])
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    with call("models") as models:
        assert cfg["model_name"] in [d["id"] for d in json.load(models)["data"]]
    for n in args.levels:
        for r in range(args.repeat):
            with call("status") as status:
                st = json.load(status)
                if st["activity"]["in_flight"]:
                    raise RuntimeError("Server busy")
            barrier = threading.Barrier(n)
            with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
                rows = list(pool.map(run,range(n)))
            assert all(row["timings"]["cache_n"] == 0 for row in rows)
            t0 = min(row["start"] for row in rows)
            dur = max(row["end"] for row in rows)-t0
            nt = sum(row["usage"]["completion_tokens"] for row in rows)
            for row in rows:
                row["start"] -= t0
                row["end"] -= t0
            fresh = sum(row["timings"]["prompt_n"] for row in rows)
            print(json.dumps(dict(prompt_tokens=fresh, input_over_wall=fresh/dur, model=cfg["model_name"], n=n, repeat=r, wall=dur, total=nt,
                  aggregate=nt/dur, median_decode=statistics.median(row["decode"] for row in rows),
                  ttft_max=max(row["ttft"] for row in rows), rows=rows)),flush=True)
