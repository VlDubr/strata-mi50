#!/usr/bin/env python3
"""Check DeepSeek prompt scheduling on a local Strata service. Prints JSONL.

Use independent empty slot stores for the serial reference and parallel run.
The suites use disjoint inputs. Do not clear any live slots.

    python3 mi50_prompt_batch.py --suite perf4 --reference p4parallel.jsonl
    python3 mi50_prompt_batch.py --suite stress --mode serial >serial.jsonl
    python3 mi50_prompt_batch.py --suite stress --reference serial.jsonl
    python3 mi50_prompt_batch.py --suite disconnect --mode serial >cut-ref.jsonl
    python3 mi50_prompt_batch.py --suite disconnect --reference cut-ref.jsonl --cancel-after 3

The disconnect suite closes one HTTP stream during prompt processing,
checks the three survivors and resubmits the dropped prompt. HTTP status and
hashes cannot establish the exact GPU stop point. Check the engine log too.

The batch input rate includes queueing and decode. The server's per-request
timings can overlap. Do not sum those times to estimate aggregate throughput.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
from pathlib import Path
import socket
import statistics
import threading
import time


TOPICS = ("wind turbines", "mechanical watches", "diesel engines", "suspension bridges",
          "liquid cooling systems", "lithography", "rotary pumps", "rocket engines",
          "flywheels", "high speed rail", "lead batteries")


def perf4_prompt(n, i, *, records=208):
    """Keep these bytes identical to p4parallel.py in the perf4 results."""
    title = TOPICS[i + {1: 0, 2: 1, 8: 3}[n]].title()
    return (f"{title} data sheet. Inspect the records.\n"
            + "Temperature, pressure, flow and torque were recorded every second.\n" * records
            + f"Task {i+1}: describe {TOPICS[i]} in detail. "
            + "Write a numbered technical handbook of 40 sections with 3 complete sentences per section. Start at 1.")


def stress_prompts():
    return [
        "Copper wire inventory.\n" + "Each reel carries five hundred metres of insulated cable.\n" * 118
        + "Explain the inspection procedure for insulated copper cables in 40 numbered steps.",
        "Quartz oscillator audit.\n" + "".join(
            f"Sample {i}: period {i % 7 + 4}, phase {(17 * i) % 31}, channel {i % 3}.\n"
            for i in range(98))
        + "Write a detailed technical report with a numbered section for each channel.",
        "Volcano observatory.\n" + "".join(
            f"def pressure_{i}(x):\n    return x * {i + 2} - {i * 3}\n\n" for i in range(140))
        + "Write a detailed test plan in Russian for these functions, including examples.",
        "Jupiter survey.\n" + "The satellite records the orbital velocity and wind speed every hour.\n" * 243
        + "List 40 ways to estimate atmospheric circulation from these observations. Explain each.",
    ]


def cancel_prompts():
    return [
        f"{name} research station.\n" + (f"The {device} was checked before each measurement.\n" * length)
        + f"Write a maintenance manual for the {device} in 20 numbered sections."
        for name, device, length in (("Tundra", "barometer", 119), ("Coastal", "generator", 282),
                                     ("Mountain", "seismograph", 170))
    ]


def disconnect_prompts():
    # Distinct lengths let the client identify the dropped row in /metrics.
    return [
        f"{name} workshop log.\n"
        + f"The {device} was connected to a calibrated sensor for each trial.\n" * length
        + f"Describe the {device} in 30 sections. Explain its operating principles and common faults."
        for name, device, length in (("Granite", "clutch", 208), ("Obsidian", "motor", 351),
                                     ("Cobalt", "brake", 241), ("Marble", "pump", 284))
    ]


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def receive(stream):
    first = last = finish = None
    content = []
    timing, usage = {}, {}
    for line in stream:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        event = json.loads(data)
        require("error" not in event, "API error in stream")
        timing = event.get("timings") or timing
        usage = event.get("usage") or usage
        for choice in event.get("choices", []):
            delta = choice.get("delta") or {}
            text = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
            if text:
                last = time.perf_counter()
                if first is None:
                    first = last
                content.append(text)
            finish = choice.get("finish_reason") or finish
    else:
        raise RuntimeError("Missing [DONE]")
    require(content and finish in ("length", "stop") and usage.get("completion_tokens"), "Incomplete response")
    require(timing["cache_n"] == usage["prompt_tokens_details"]["cached_tokens"], "Conflicting cache counts")
    require(timing["cache_n"] + timing["prompt_n"] == usage["prompt_tokens"], "Conflicting prompt counts")
    return "".join(content), first, last, finish, timing, usage


class Bench:
    def __init__(self, args):
        self.args = args
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
        self.model = cfg["model_name"]
        self.headers = {"Authorization": "Bearer " + cfg["api_key"], "Content-Type": "application/json"}
        self.reference = {}
        self.errors = []
        if args.reference:
            for line in args.reference.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                key = (r.get("case", "perf4"), r["n"])
                require(key not in self.reference and r["model"] == self.model, "Wrong model or duplicate reference")
                self.reference[key] = r

    def get(self, name):
        c = http.client.HTTPConnection("127.0.0.1", self.args.port, timeout=10)
        try:
            path = "/metrics" if name == "metrics" else "/v1/" + name
            c.request("GET", path, headers=self.headers)
            with c.getresponse() as r:
                require(r.status == 200, f"{name} HTTP {r.status}")
                return json.load(r)
        finally:
            c.close()

    def active(self):
        status = self.get("status")
        require(status["loaded"], "Engine is not ready")
        return status["activity"]["in_flight"]

    def ask(self, i, messages, barrier, cancel, *, max_tokens=32):
        body = dict(model=self.model, messages=messages, max_tokens=max_tokens, stream=True, temperature=0, seed=42,
                    reasoning_effort="none", stream_options={"include_usage": True})
        payload = json.dumps(body).encode()
        c = http.client.HTTPConnection("127.0.0.1", self.args.port, timeout=self.args.timeout)
        try:
            if barrier:
                barrier.wait(timeout=10)
                if getattr(self.args, "suite", "") == "disconnect" and not cancel:
                    time.sleep(self.args.lead_ms / 1000)
            start = time.perf_counter()
            c.request("POST", "/v1/chat/completions", body=payload, headers=self.headers)
            if cancel:
                time.sleep(self.args.cancel_after)
                active = self.active()
                evidence = {}
                if self.args.suite == "disconnect":
                    # Some servers expose all active requests outside the slot
                    # view. Record aggregate evidence separately in that case.
                    metrics = self.get("metrics")
                    live = metrics["live"]
                    slots = live["slots"]
                    evidence = dict(
                        engine_gen=metrics["engine"].get("gen"),
                        live={k: live.get(k) for k in ("running", "outside_slots", "queued", "waiting",
                                                       "admitting", "state", "generated")},
                        reading=[dict(prompt_tokens=s["prompt_tokens"], prompt_read=s.get("prompt_read"))
                                 for s in slots if s["state"] == "reading" and not s["generated"]],
                    )
                # This worker alone owns the connection, with no pending reader.
                # Signal EOF before closing so the engine can drop just this row.
                require(c.sock is not None, "Cancel connection closed before disconnect")
                c.sock.shutdown(socket.SHUT_RDWR)
                return dict(i=i, disconnected=True, active=active, start=start, end=time.perf_counter(),
                            **evidence), ""
            with c.getresponse() as stream:
                require(stream.status == 200, f"Row {i} HTTP {stream.status}")
                text, first, last, finish, timing, usage = receive(stream)
            end = time.perf_counter()
        finally:
            c.close()
        count = usage["completion_tokens"]
        return dict(i=i, start=start, end=end, ttft=first-start, seconds=end-start,
                    decode=(count-1)/max(1e-6, last-first), finish=finish, usage=usage, timings=timing,
                    input_hash=digest(json.dumps(messages)), sha256=digest(text)), text

    def run(self, case, prompts, previous=None, cancel=None):
        n = len(prompts)
        parallel = self.args.mode == "parallel"
        ref = self.reference.get((case, n))
        require(ref or not self.args.reference, f"Missing {case} N={n} reference")
        require(not self.active(), "Server busy")
        barrier = threading.Barrier(n) if parallel else None

        def one(i):
            messages = [dict(role="user", content=prompts[i])]
            if previous:
                messages.extend([dict(role="assistant", content=previous[i]),
                                 dict(role="user", content="Continue the previous answer. Provide ten examples.")])
            return self.ask(i, messages, barrier, i == cancel)

        # The serial oracle omits the disconnected row. Its first complete
        # read is the recovery check in both runs.
        indices = [i for i in range(n) if parallel or i != cancel]
        with ThreadPoolExecutor(max_workers=n if parallel else 1) as pool:
            results = list(pool.map(one, indices))
        rows = [r for r, _ in results if not r.get("disconnected")]
        disconnected = next((r for r, _ in results if r.get("disconnected")), None)
        start = min(r["start"] for r, _ in results)
        wall = max(r["end"] for r, _ in results) - start
        for r, _ in results:
            r["start"] -= start
            r["end"] -= start
        errors = []
        # A completed SSE response can precede release of the server's slot.
        # Include the dropped row in this wait, outside the timed interval.
        deadline = time.monotonic() + self.args.timeout
        while self.active():
            require(time.monotonic() < deadline, "Engine did not drain after batch")
            time.sleep(.1)
        if disconnected:
            if disconnected["active"] != n:
                errors.append("not all requests were active at disconnect")
            if case == "disconnect":
                victim = self.reference["retry", 1]["rows"][0]["usage"]["prompt_tokens"]
                reading = [r["prompt_tokens"] for r in disconnected["reading"]]
                live = disconnected["live"]
                if live["outside_slots"] == n and not reading:
                    if (live["running"] != n or live["state"] != "reading" or live["generated"] != 0
                            or any(live[k] != 0 for k in ("queued", "waiting", "admitting"))):
                        errors.append("could not confirm a full batch during prefill")
                elif len(reading) != n or reading.count(victim) != 1:
                    errors.append("could not identify the dropped row in a full group of reading slots")
                if any(r["start"] + r["ttft"] <= disconnected["end"] for r in rows):
                    errors.append("a survivor emitted content before disconnect")
                metrics = self.get("metrics")
                if disconnected["engine_gen"] != metrics["engine"].get("gen"):
                    errors.append("engine restarted during cancellation")
        for r in rows:
            cached = r["timings"]["cache_n"]
            if case == "perf4" and r["usage"]["completion_tokens"] != 32:
                errors.append(f"row {r['i']} unexpected completion length")
            if case == "replay":
                ok = cached == r["usage"]["prompt_tokens"] - 1
            elif case == "followup":
                ok = cached > 0
            else:
                ok = cached == 0
            if not ok:
                errors.append(f"row {r['i']} unexpected cache count {cached}")
        total = sum(r["usage"]["completion_tokens"] for r in rows)
        fresh = sum(r["timings"]["prompt_n"] for r in rows)
        run = dict(case=case, mode=self.args.mode, model=self.model, n=n, repeat=0, wall=wall, total=total,
                   aggregate=total/wall, prompt_tokens=fresh, input_over_wall=fresh/wall,
                   median_decode=statistics.median(r["decode"] for r in rows),
                   ttft_max=max(r["ttft"] for r in rows), rows=rows)
        if disconnected:
            run["disconnect"] = disconnected
        if ref:
            expected = {r["i"]: r for r in ref["rows"]}
            require(set(expected) == {r["i"] for r in rows}, "Reference row IDs differ")
            for r in rows:
                other = expected[r["i"]]
                r["ttft_delta"] = r["ttft"] - other["ttft"]
                for field in ("sha256", "finish", "input_hash"):
                    if field in other and r[field] != other[field]:
                        errors.append(f"row {r['i']} different {field}")
                for field in ("prompt_tokens", "completion_tokens"):
                    if r["usage"][field] != other["usage"][field]:
                        errors.append(f"row {r['i']} different {field}")
                if r["timings"]["cache_n"] != other["timings"]["cache_n"]:
                    errors.append(f"row {r['i']} different cache_n")
            run.update(speedup=ref["wall"]/wall, ttft_max_delta=run["ttft_max"]-ref["ttft_max"])
        run["errors"] = errors
        self.errors.extend(f"{case} N={n} {error}" for error in errors)
        print(json.dumps(run), flush=True)
        return [text for _, text in results]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path.home() / "strata-data/config/dsv41.json")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--suite", choices=["perf4", "stress", "disconnect"], default="perf4")
    ap.add_argument("--mode", choices=["parallel", "serial"], default="parallel")
    ap.add_argument("--levels", type=int, nargs="+", choices=[1, 2, 8], default=[1, 2, 8])
    ap.add_argument("--reference", type=Path, help="Compare against a JSONL file from the same suite")
    ap.add_argument("--cancel-after", type=float, default=2.0, help="Seconds after submitting the cancel row")
    ap.add_argument("--lead-ms", type=int, default=0, help="Give the disconnected row a head start in its batch")
    ap.add_argument("--timeout", type=float, default=300.0)
    args = ap.parse_args()
    if args.timeout <= 0 or args.cancel_after <= 0 or args.lead_ms < 0 or len(set(args.levels)) != len(args.levels):
        ap.error("Use positive timeouts and unique levels")
    if args.suite == "disconnect" and args.mode == "parallel" and not args.reference:
        ap.error("Use --reference with the serial disconnect run to verify survivors and recovery")
    bench = Bench(args)
    require(bench.model in [d["id"] for d in bench.get("models")["data"]], "Model mismatch")
    if args.suite == "perf4":
        for n in args.levels:
            bench.run("perf4", [perf4_prompt(n, i) for i in range(n)])
    elif args.suite == "disconnect":
        if args.mode == "parallel":
            for key in (("disconnect", 4), ("retry", 1)):
                ref = bench.reference.get(key)
                require(ref and ref["mode"] == "serial" and not ref["errors"], "Invalid disconnect reference")
        prompts = disconnect_prompts()
        bench.run("disconnect", prompts, cancel=1)
        bench.run("retry", [prompts[1]])
    else:
        mixed = stress_prompts()
        previous = bench.run("mixed", mixed)
        bench.run("replay", mixed)
        bench.run("followup", mixed, previous)
        cancel = cancel_prompts()
        bench.run("cancel", cancel, cancel=1)
        bench.run("recovery", [cancel[1]])
    if bench.errors:
        raise SystemExit("\n".join(bench.errors))


if __name__ == "__main__":
    main()
