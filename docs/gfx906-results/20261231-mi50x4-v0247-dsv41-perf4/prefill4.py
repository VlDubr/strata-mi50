#!/usr/bin/env python3
"""Measure fresh prefill and subsequent decode on a local authenticated Strata service."""
import argparse, hashlib, json, statistics, time
from pathlib import Path
import bench


def prompt(topic):
    if topic.startswith("ledger"):
        n = 700 if topic == "ledger8" else 280
        return ("Inspect" if topic == "ledger8" else "Review") + " the entire notebook.\n" + (
            "Temperature, pressure, flow and torque were recorded every second.\n" * n
        ) + "Task 1: describe wind turbines in detail. Write a numbered technical handbook of 40 sections with 3 complete sentences per section. Start at 1."
    if topic == "code":
        return "Audit these independent functions.\n" + "".join(
            f"def bill_{i}(x, y):\n    a = max(x + {i * 3}, y - {i + 1})\n    return a * {i % 7 + 1} + x // {i + 2}\n\n"
            for i in range(89)) + "Write a numbered handbook with 25 examples of input and output and detailed explanations."
    if topic == "report":
        devices = ["turbine", "brake", "compressor", "motor", "axle", "engine", "shaft", "pump"]
        return "Compare the measured signals in detail.\n" + "".join(
            f"Record {i}: the {devices[i%8]} operated for {13*i%137} minutes at {110 + i*7%83} degrees. The gauge reading was {i*37%1009} after the test.\n"
            for i in range(112)) + "Write a numbered report of 30 sections in Russian with three complete sentences per section."
    raise ValueError(topic)


def run(topic, tokens):
    with bench.call("status") as stream:
        if json.load(stream)["activity"]["in_flight"]:
            raise RuntimeError("Server busy")
    text = prompt(topic)
    body = dict(model=bench.cfg["model_name"], messages=[dict(role="user",content=text)],
                max_tokens=tokens, stream=True, temperature=0, seed=42, reasoning_effort="none",
                stream_options={"include_usage": True})
    start = time.perf_counter()
    first = last = None
    content = []
    timing = {}
    usage = {}
    done = False
    finish = None
    with bench.call("chat/completions",body) as stream:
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
    p = usage["prompt_tokens"]
    cached = timing["cache_n"]
    assert cached == usage["prompt_tokens_details"]["cached_tokens"]
    assert timing["prompt_n"] + cached == p
    print(json.dumps(dict(topic=topic,model=bench.cfg["model_name"],tokens=n,finish=finish,wall=end-start,
                          ttft=first-start,decode=(n-1)/max(1e-6,last-first),prompt=p,cache=cached,
                          timing=timing,input_hash=hashlib.sha256(text.encode()).hexdigest(),
                          output_hash=hashlib.sha256("".join(content).encode()).hexdigest())),flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path.home()/"strata-data/config/dsv41.json")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("topics", nargs="*", default=["ledger", "code", "report", "ledger8", "ledger8"])
    args = ap.parse_args()
    bench.args = args
    bench.cfg = json.loads(args.config.read_text())
    for topic in args.topics:
        run(topic, args.tokens)
