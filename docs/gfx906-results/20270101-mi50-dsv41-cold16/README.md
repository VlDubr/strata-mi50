# Uncached DeepSeek-V4.1-Flash 1214 on four MI50s

## Identical prompts, identical power limits

The engines processed 589,720 new input tokens each. The HTTP responses
and engine logs both report zero cache hits on all six requests. All three
pairs of 96-token answers matched by SHA-256. The encoder, quantization,
expert count, 768-token chunk size and 512-token restore tail are unchanged.
The 262,040-token case fills a 262,144-token slot with 96 output tokens
and eight positions reserved by the API.

| New input | First content, s | Change | Real prefill, tok/s | Cooling pauses, s | Decode, tok/s |
|---:|---:|---:|---:|---:|---:|
| 131,072 | [346.89](p16std-131072.jsonl) → [361.21](p16a-131072.jsonl) | +4.13% | 378.24 → 363.23 | 0 → 15.11 | 34.27 → 33.96 |
| 196,608 | [523.02](p16std-196608.jsonl) → [522.49](p16a-196608.jsonl) | −0.10% | 376.30 → 376.68 | 0 → 0 | 33.72 → 33.63 |
| 262,040 | [732.20](p16std-262040.jsonl) → [733.10](p16a-262040.jsonl) | +0.12% | 358.22 → 357.79 | 30.27 → 32.06 | 33.96 → 33.89 |

The table compares [perf15b](p16std-trace.json) with [perf16a](p16a-trace.json).
Across these three requests, time to first content totalled **1,602.11 s
and 1,616.79 s** (+0.92%). The 128K candidate included a 15.11 s NVMe
pause. The longest run paused for GPU cooling on both builds. Subtracting
observed pauses as a diagnostic gives 1,571.84 s and 1,569.63 s (−0.14%).
This test shows no clear overall latency improvement from the code alone.
Reported prefill divides the fresh token count by engine prompt time.
First content is measured by the streaming client. Decode counts the 95
intervals between the 96 output tokens.

The [device counters](p16a-counters.log) show where the work changed.
Across three requests and four devices, the engine issued **30,760**
uploads of packed group boundaries for **256,387** active batches
(88.00% fewer uploads). It sent **123** virtual-slot maps over 30,760
layer visits (99.60% fewer). The Q8 row lists contained **12,333,996**
active positions versus **144,129,408** padded positions per projection
(91.44% fewer). The counters measure metadata operations and scheduled
rows before device-specific dispatch. They do not measure total expert
weight bytes or elapsed time.

## Generation and repeated requests

The short test uses a 16-token warm-up for eight clients and five
128-token groups per level. We repeated it after the cold tests because
the first four-client result was lower. Both sets of 75 answers matched
the [perf15b run](../20270101-mi50-dsv41-context15/p15c-decode.jsonl)
in token usage, cache counts and answer hashes. The last two columns pool
the ten groups per level. The [first run](p16a-decode.jsonl) and the
[repeat](p16a-repeat-decode.jsonl) were both at the normal board limits.

| Clients | Previous total, tok/s | First total | Repeat total | Pooled total | Pooled decode per client |
|---:|---:|---:|---:|---:|---:|
| 1 | 40.48 | 40.41 | 40.18 | 40.19 | 40.28 |
| 2 | 79.35 | 79.29 | 79.10 | 79.16 | 40.05 |
| 4 | 143.51 | 140.15 | 143.42 | 143.36 | 36.85 |
| 8 | 213.79 | 212.46 | 213.08 | 212.79 | 27.82 |

[Arithmetic](p16a-check.jsonl) and [sampling, penalty and smoke tests](p16a-smoke.jsonl)
matched the prior 8 and 40 answers respectively. The [historical comparison](history.py)
uses the original one-client warm-up and three groups per level. Those
measurements have different cache occupancy and are kept separate.

The [eight-client slot test](p16a-save.jsonl) used 88 copies of the
historical sensor line and the prefixes Black, Blue, Green, Red, White,
Purple, Pink and Yellow followed by ` notebook.\n`. The client requested
16 tokens twice. All eight replays recomputed one input token. The engine
[overlapped four SSD writes](p16a-save-spills.json) and reported zero
write failures.

On a [fresh 3,401-token input](p16a-Study.jsonl) we changed the first word
from Read to Study. **Real prefill** was **339.27 tok/s** with 0 cached
tokens and 10,024.4 ms of prompt time. First content arrived at 10.038 s.
The next two requests reused 3,400 tokens each. **Effective warm acceptance**
was 72,983 and 85,884 tok/s (46.6 and 39.6 ms). This rate counts all
cached tokens. The [log recorded one background eviction](p16a-Study-spills.json).
The [older 466.4 ms result](p16history-long.jsonl) used a different first
word and slot history. The [original input](p16a-long.jsonl) was already
cached on perf16a and took 88.9, 36.0 and 46.3 ms without a background
spill. These observations cannot isolate how much latency the writer saves.

## Per-card power trial

The [optional test helper](../../../tools/mi50_prefill_budget.py)
started each board at 145 W and stepped each limit down independently
as temperature rose. The final settings were 100 / 110 / 105 / 125 W
in all three trials. The four limits returned to 225 W after every
request. The helper is separate from the service. It defaults to a
read-only check. Its explicit apply mode requires write access to
the four board controls, a supervising process holding stdin open,
and independent thermal monitoring.

| New tokens | First word | First content, s | Real prefill, tok/s | Peak hotspot, °C | Cooling, s |
|---:|:---|---:|---:|---:|---:|
| [131,072](p16b-131072.jsonl) | Copper | 340.14 | 385.75 | 87 | 0 |
| [196,608](p16b-196608.jsonl) | Ocean | 526.45 | 373.84 | 88 | 0 |
| [262,040](p16b-262040.jsonl) | Thorn | 862.10 | 304.21 | 89 | 150.28 |

These are separate uncached requests on perf16a with alternative
prefixes. The fastest 128K observation in this series did not carry
over to 192K. NVMe cooling delayed the 256K request even with cooler
GPUs. The per-card policy is excluded from the deployed profile.
The [128K](p16b-131072-caps.log), [192K](p16b-196608-caps.log)
and [256K](p16b-262040-caps.log) logs show the limit changes.

## Test conditions

The comparison uses DeepSeek-V4.1-Flash 1214 uncensored IQ2_XS on four
32 GB MI50s with an EPYC 7302 and ROCm 10. The service has eight
262,144-token slots, 32 GiB of SSD KV storage, 16 CPU expert workers
and five routed experts per token per layer. Both builds keep the same
weights, HTTP server, incremental tokenizer and initial expert placement.
The older service had already handled other traffic. Initial placement
alone cannot make its recent expert history identical to a new process.

Each row covers **one complete request per build**. Both sides used 105 W
per GPU during these long tests. Each test waited for a GPU hotspot at
or below 49 °C and NVMe composite temperature at or below 60 °C before
dispatch. The guard paused computation at a 92 °C GPU hotspot, 88 °C HBM,
86 °C GPU edge or 69 °C NVMe composite temperature, or a storage alarm.
The NVMe sampling interval was five seconds during generation. The four
power limits returned to 225 W after each request. The service launcher
does not change power limits or run the benchmark guard.

These are rates at the test power limit. Cooling time remains in both
the measured first-content latency and the engine prompt time. Pre-run
cooling, model loading and the separate token-count check are outside
the request. The measurements do not establish the maximum continuous
rate at 225 W. A single run cannot distinguish small differences from
normal variation.

The three synthetic notebooks use the same generator as the
[earlier continuation tests](../20270101-mi50-dsv41-context15/README.md).
The first word is unique at each depth. Both images receive the same
messages at that depth. No user cache flush is required. The test only
accepts zero reuse in both HTTP fields and verifies the engine's read
counter. The traces contain sampled progress, thermal state, digests
of each HTTP and thermal record, and the engine's rounded times.
The answer hash covers the streamed text. Equal text on this workload
does not prove equality for every possible input.

## What changed in the engine

- `DS4_MI50_INDEX16=1` lets one thread score two keys against the
  same query for eligible prefill tiles. It reuses query loads and
  keeps the original accumulation order. The single-key path handles
  other shapes.
- `DS4_MI50_META16=1` packs row boundaries and mixed expert pointers
  once per streamed layer. Unchanged virtual-slot maps stay on the
  device. The FFN split writes into the next input buffer when direct
  placement is available. The gate requires FLOW15, prompt reuse and
  at least 32,768 fresh tokens in the current run.
- `DS4_MI50_LIGHT16=1` packs active rows for experts with 1–16
  assignments into the same metadata upload. Q8 uses this list while
  the subsequent projections keep their existing strides. Invalid or
  oversized layouts use the original path.
- `DS4_MI50_SAVE16=1` lets a fully restorable text replay overlap
  one file-backed SSD eviction. The worker has exclusive access to
  the slots. The next slot access, request completion and shutdown
  wait for it. This path does not speed up the first read of a
  cold prompt.

### Operator measurements

Both cards ran the same 20 timed index shapes. The median reduction
in score time was **7.74%** on [GPU 1](p16-index16exact-1.log) and
**8.04%** on [GPU 2](p16-index16exact-2.log). For 32 queries and
262,144 keys the times were 3,331.52 → 3,072.80 µs and
3,359.04 → 3,088.16 µs. Each probe checked 59 score, 32 selection and
48 split cases. The single-key timing uses the original kernel.

For 330 live Q8 rows out of 1,040 scheduled positions, gate input
quantization took 63.41 → 29.06 µs on [GPU 1](p16-light16exact-1.log)
and 63.89 → 29.34 µs on [GPU 2](p16-light16exact-2.log). Down input
quantization took 28.71 → 13.92 µs and 28.93 → 14.09 µs. Full groups
of 768 rows were slightly slower, by less than 0.5%. All ten cases
per GPU matched exactly. These measurements cover individual kernels.

The separate projection experiment slowed the median light case
by 34.9% and 34.5% and changed the median tiled case by less than 0.3%.
The deployed engine keeps the original projections. See
[GPU 1](p16-projection16-1.log) and [GPU 2](p16-projection16-2.log).

### Excluded trials

The [preliminary records](experiments/) document why the protocol
changed. The 225 W attempt reached a 100 °C hotspot and the 130 W
attempt hit a cooling timeout. Neither produced a complete HTTP result.
A preliminary 105 W run with a different first word and much more
frequent NVMe polling took 498.39 s to first content, including 152.95 s
of cooling and diagnostic time. None of these trials enters the comparison.
Files with `index16a`, `index16b2` and `index16final` in that directory
are development probes. The latter changed the code used as its own
baseline. The final comparison above uses `index16exact`.

## Reproduction

Run these commands from the repository root with Python 3. The first
report repeats the December 30 comparison and the second validates the
cold requests, the short HTTP runs and the diagnostic counters.

```sh
python3 docs/gfx906-results/20270101-mi50-dsv41-cold16/history.py
python3 docs/gfx906-results/20270101-mi50-dsv41-cold16/results.py
```

Generate the synthetic input files with `tools/mi50_context15.py`
and `--prepare` in increasing order from 65,536, in increments of
8,192 through 253,952 and then 262,040. Preparation uses the token
counter only. On each isolated test service, use the same three first
words and ensure the test conversations have no saved history.

```sh
python3 tools/mi50_cold16.py --directory notes15 --size 131072 --word Violet
python3 tools/mi50_cold16.py --directory notes15 --size 196608 --word Winter
python3 tools/mi50_cold16.py --directory notes15 --size 262040 --word Island
```

The HTTP driver does not control thermals, change hardware settings or
modify stored conversations outside normal request handling. Record
thermal telemetry separately. To generate standalone HIP tests, pass
`--emit FILE.cu` to [the index probe](../../../tools/mi50_index16.py),
[the Q8 probe](../../../tools/mi50_light16.py) or
[the projection experiment](../../../tools/mi50_projection16.py).
