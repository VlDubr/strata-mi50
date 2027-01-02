#!/usr/bin/env python3
"""Cold simultaneous prompts at a fixed aggregate input budget. All durations in seconds.

  python3 tools/mi50_many17.py --total 32768 >base.jsonl
  # Restore the cold test state before replaying the same inputs.
  python3 tools/mi50_many17.py --total 32768 --reference base.jsonl >candidate.jsonl

Use --prepare FILE to emit just {id: user_text} for offline token matching.
The benchmark never writes slots. Prepare and token counting are untimed.
prefill_tps runs from earliest send through latest first content.
decode_tps spans earliest first content through latest last content (includes
skew and any overlapping prompt work). input_wall_tps includes the whole wave.
gaps measure SSE content chunks, which need not be individual tokens.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import struct
import sys
import threading

if __package__:
    from . import mi50_saturated17 as sat
    from .mi50_prompt_sizes import SizeBench
else:
    import mi50_saturated17 as sat
    from mi50_prompt_sizes import SizeBench

LIMIT = 64
TOTALS = (32768, 65536)
CLIENTS = (2, 4, 8)
WORDS = ("Amber Beacon Coral Drift Ember Flint Grove Harbor Indigo Juniper Lagoon Maple Nectar Orchid "
         "Pebble Quartz Ripple Summit Timber Umber Velvet Willow Xenon Yellow Zinc Copper Denim Frost").split()
check = sat.check


def identity(total, n, i):
    return f"many17-{total}-{n}-{i}"


def prompt(count, total, n, i):
    index = TOTALS.index(total)*14 + n-2 + i
    word, topic, size = WORDS[index], sat.TOPICS[i], total//n
    head = f"{word} maintenance log for {topic}. Session {identity(total,n,i)}.\n"
    body = "".join(f"Record {j}: temperature {20+(j+index)%41}, pressure {100+(37*j+index)%151}, "
                   f"flow {3+(17*j+index)%91}, torque {(13*j+index)%53}.\n" for j in range(size//12))
    tail = ("\nUse the records to write a detailed technical handbook about " + topic +
            ". Write 40 numbered sections with three sentences each. Begin with section 1.")
    lo, hi = 0, len(body)
    while hi-lo > 48:
        mid = (lo+hi)//2
        if count(head+body[:mid]+tail) <= size-8:
            lo = mid
        else:
            hi = mid
    base = head+body[:lo]
    pad = size-count(base+tail)
    for _ in range(4):
        check(0 <= pad <= 128, "padding")
        text = base + " x"*pad + tail
        delta = size-count(text)
        if not delta:
            return text
        pad += delta
    raise sat.Failure("tokenizer")


def request(text):
    messages = [dict(role="user", content=text)]
    body = dict(model=sat.MODEL, messages=messages, temperature=0, seed=42, stream=True,
                reasoning_effort="none", max_tokens=LIMIT, stream_options={"include_usage": True})
    return json.dumps(body).encode(), hashlib.sha256(json.dumps(messages).encode()).hexdigest()


def signature(group, total, n):
    check((group["case"], group["model"], group["total_input"], group["n"], len(group["rows"])) ==
          ("many17", sat.MODEL, total, n, n), "reference_shape")
    result = []
    for i, row in enumerate(group["rows"]):
        u, t = row["usage"], row["timings"]
        check(row["i"] == i and row["finish"] == "length" and
              u["prompt_tokens"] == t["prompt_n"] == total//n and
              u["prompt_tokens_details"]["cached_tokens"] == t["cache_n"] == 0 and
              u["completion_tokens"] == t["predicted_n"] == LIMIT and
              u["total_tokens"] == total//n + LIMIT, "not_cold_or_incomplete")
        pair = row["input_hash"], row["sha256"]
        check(all(re.fullmatch("[0-9a-f]{64}", s) for s in pair), "hash")
        result.append(pair)
    check(len({x for x, _ in result}) == n, "duplicate_input")
    return result


def wave(client, total, prompts, timeout):
    payload = [request(text) for text in prompts]
    n = len(payload)
    barrier = threading.Barrier(n)
    done = queue.Queue()
    stop = threading.Event()
    client.idle()
    deadline = sat.clock() + timeout

    def worker(i):
        try:
            body, input_hash = payload[i]
            barrier.wait(timeout=max(0, deadline-sat.clock()))
            start = sat.clock()
            check(start < deadline and not stop.is_set(), "late_start")
            def progress(_):
                check(not stop.is_set(), "cancelled")
            stamps, row = client.post(body, LIMIT, progress, deadline)
            end = sat.clock()
            check(end <= deadline, "deadline")
            delta = [y-x for x,y in zip(stamps, stamps[1:])]
            row.update(i=i, input_hash=input_hash, start=start, first=stamps[0], last=stamps[-1],
                       end=end, ttft=stamps[0]-start, seconds=end-start, chunks=len(stamps),
                       decode=(LIMIT-1)/(stamps[-1]-stamps[0]), gaps=sat.gaps(delta))
            done.put((row,delta))
        except Exception as exc:
            done.put((None, str(exc) if isinstance(exc, sat.Failure) else type(exc).__name__))

    rows, gaps = [], []
    try:
        for i in range(n):
            threading.Thread(target=worker, args=(i,), daemon=True).start()
        for _ in range(n):
            try:
                row, delta = done.get(timeout=max(0, deadline-sat.clock()))
            except queue.Empty:
                raise sat.Failure("wave_timeout") from None
            if row is None:
                raise sat.Failure(delta)
            rows.append(row)
            gaps.extend(delta)
    finally:
        stop.set()
        barrier.abort()
    rows.sort(key=lambda r:r["i"])
    origin = min(r["start"] for r in rows)
    for row in rows:
        for key in ("start","first","last","end"):
            row[key] -= origin
    skew = max(r["start"] for r in rows)
    first, last = min(r["first"] for r in rows), max(r["first"] for r in rows)
    wall = max(r["end"] for r in rows)
    check(skew < first, "not_simultaneous")
    group = dict(case="many17", model=sat.MODEL, total_input=total, n=n, rows=rows,
                 send_skew=skew, first=first, last_first=last, wall=wall, gaps=sat.gaps(gaps),
                 ttft_min=min(r["ttft"] for r in rows), ttft_max=max(r["ttft"] for r in rows),
                 prefill_tps=total/last, input_wall_tps=total/wall, output_wall_tps=n*LIMIT/wall,
                 decode_tps=n*(LIMIT-1)/(max(r["last"] for r in rows)-first))
    signature(group,total,n)
    client.idle(drain=True)
    return group


def slot_matches(directory, tokens, since_ms):
    """Read-only helper for a stopped service. Supply the trusted tokenizer's
    complete user-text ids from --prepare, excluding the two template leaders.
    Match only new DS4META3 records with the same full content and length.
    The caller owns isolation of these names. No metadata or SSD writes here.
    """
    check(type(since_ms) is int and since_ms > 0 and tokens, "manifest")
    valid = {identity(t,n,i):t//n for t in TOTALS for n in CLIENTS for i in range(n)}
    encoded = {}
    for key, ids in tokens.items():
        check(key in valid and 2 <= valid[key]-len(ids) <= 12 and
              all(type(x) is int and 0 <= x < 2**31 for x in ids), "manifest_tokens")
        encoded[key] = struct.pack(f"<{len(ids)}i",*ids)
    check(len({v[:32] for v in encoded.values()}) == len(tokens), "shared_content_prefix")
    found = {}
    for path in directory.glob("slot-*.meta"):
        m = re.fullmatch(r"slot-([0-9]+)-[0-9]+\.meta",path.name)
        if not m or int(m[1]) < since_ms or path.is_symlink() or not path.is_file():
            continue
        if not 128 <= path.stat().st_size <= 2**21:
            continue
        buf = path.read_bytes()
        if buf[:8] != b"DS4META3" or buf[-8:] != buf[:8]:
            continue
        offset = 24+struct.unpack_from("<Q",buf,8)[0]
        if offset+8 > len(buf):
            continue
        count = struct.unpack_from("<Q",buf,offset)[0]
        end = offset+8+4*count
        if end+8 > len(buf):
            continue
        marks = struct.unpack_from("<Q",buf,end)[0]
        if marks > 19 or end+8+marks*8+78 != len(buf):
            continue
        _, pages, blob, _, transport, uuid = struct.unpack_from("<4QB37s",buf,len(buf)-78)
        if (transport not in (1,2) or not blob or pages != (blob+4095)//4096 or
                blob != struct.unpack_from("<Q",buf,offset-8)[0] or
                not re.fullmatch(rb"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}\x00",uuid)):
            continue
        for key, data in encoded.items():
            if count-valid[key] in (63,64) and buf.startswith(data,offset+16):
                check(key not in found, "ambiguous_slot")
                found[key] = path.name
    return found


class Local(sat.Local):
    count = SizeBench.count

    def __init__(self, args):
        super().__init__(args)
        self.args, self.model = args, sat.MODEL


def run(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path.home()/"strata-data/config/dsv41.json")
    p.add_argument("--port", type=int, default=8095)
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--total", type=int, choices=TOTALS, default=32768)
    p.add_argument("--clients", type=int, nargs="+", choices=CLIENTS, default=CLIENTS)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--reference", type=Path)
    mode.add_argument("--prepare", type=Path)
    a = p.parse_args(argv)
    check(len(set(a.clients))==len(a.clients) and a.timeout>0, "arguments")
    reference = {}
    if a.reference:
        for line in a.reference.read_text().splitlines():
            group = json.loads(line)
            n = group["n"]
            check(n in CLIENTS and n not in reference, "bad_reference")
            reference[n] = signature(group,a.total,n)
        check(set(reference)==set(a.clients), "reference_clients")
    client = Local(a)
    prompts = {identity(a.total,n,i):prompt(client.count,a.total,n,i) for n in a.clients for i in range(n)}
    if a.prepare:
        with a.prepare.open("x", encoding="utf-8") as f:
            os.chmod(a.prepare,0o600)
            json.dump(prompts,f)
        return
    for n in a.clients:
        texts = [prompts[identity(a.total,n,i)] for i in range(n)]
        if reference:
            check([request(t)[1] for t in texts]==[x for x,_ in reference[n]], "input_mismatch")
        group = wave(client,a.total,texts,a.timeout)
        print(json.dumps(group,allow_nan=False),flush=True)
        if reference:
            check(signature(group,a.total,n)==reference[n], "answer_mismatch")


if __name__=="__main__":
    try:
        run()
    except Exception as exc:
        print(str(exc) if isinstance(exc,sat.Failure) else type(exc).__name__,file=sys.stderr)
        sys.exit(1)
