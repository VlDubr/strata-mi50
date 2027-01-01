# Uncached DeepSeek-V4.1-Flash 1214 on four MI50s

## Repeated short arrivals on perf16e

On [perf16d](p16dmix-131072.jsonl), once a long read yielded to the
first short request the scheduler could not grant a second interruption.
On [perf16e](p16emix-131072.jsonl), `STRATA_DS4_SIDE16=1` lets a solo
cold read of at least 32,768 tokens yield again. On each restart stage
zero admits four more chunks before it checks for another short input.
This rule also covers a short request that arrived before the first
chunk. It preserves the previous policy for groups, active replies and
restored prefixes. If a restore point is already in progress, that
row must finish. The remaining delay includes time to drain work that
has already entered the pipeline.

| Request | Long tokens read on arrival | First content on perf16d, s | On perf16e, s | Change |
|:---|---:|---:|---:|---:|
| 23-token question | 33,539 | 25.09 | 25.25 | +0.60% |
| 22-token question | 100,617 | 64.78 | 26.10 | −59.71% |
| 131,072-token log | 0 | 309.20 | 328.01 | +6.08% |

Both tests used 105 W per GPU with zero cached tokens and no cooling
pauses. All input and answer hashes matched. Both questions finished
before the long answer, which returned the three codes in the requested
order. This is one paired test. The second short request saved 38.68 s
and the long request took 18.81 s longer. In a separate solo run, the
identical 128K speed input took 293.88 s on perf16d and 306.87 s on
perf16e (+4.42%). The two builds gave the same answer and recorded
identical counts of expert batches and metadata uploads. This variation
limits how precisely the cost of the interruption can be isolated.

### Uncached requests on the deployed profile

The [perf16e trace](p16e-trace.json) confirms zero reused tokens at all
three depths. Each row represents one complete HTTP request at 105 W
per GPU with 96 output tokens. The 128K input is identical to the
earlier one. For the other two sizes we changed the first word and
adjusted the padding to avoid restoring a previous conversation. Those
two rows are independent checks of the [deployed engine](p16e-runtime.json).
The matched comparison with perf15b uses perf16d below.

| Fresh tokens | First word | First content, s | Prefill, tok/s | Decode, tok/s | Cooling, s |
|---:|:---|---:|---:|---:|---:|
| [131,072](p16e-131072.jsonl) | Violet | 306.87 | 427.62 | 34.12 | 0 |
| [196,608](p16e-196608.jsonl) | Prairie | 435.45 | 452.06 | 33.98 | 0 |
| [262,040](p16e-262040.jsonl) | Willow | 584.98 | 448.48 | 33.83 | 2.07 |

At 256K the counters advanced at about 475 tok/s over the 5–35% input
band and 454 tok/s over the 65–95% band. Peak GPU hotspot was 92 °C.
The separate [short answer check](p16equal-small.jsonl) scored 14/15
and reproduced the same error on the Russian word count. There was no
cache reuse in that check. The [GPU counters](p16e-counters.log) show
the same expert placement and workspace size as perf16d.

### Short generation on the deployed profile

The first five groups at each level followed an eight-client warm-up
with no cached tokens. The repeat also warmed eight clients, six of
whom had matching cached prefixes. Every timed group had the same token
and cache counts. All 150 short answers, 40 smoke-test answers and eight
arithmetic checks matched perf16d by hash. Power limits were 225 W.

| Clients | [First total](p16e-decode.jsonl), tok/s | [Repeat total](p16e-repeat-decode.jsonl) | Pooled total | Pooled decode per client |
|---:|---:|---:|---:|---:|
| 1 | 40.52 | 40.24 | 40.25 | 40.33 |
| 2 | 79.51 | 79.35 | 79.36 | 40.14 |
| 4 | 143.68 | 143.47 | 143.51 | 36.90 |
| 8 | 212.91 | 213.45 | 213.13 | 27.87 |

The medians include every group. Three groups in the first run were
unusually slow at 13.77, 40.55 and 129.43 tok/s total for one, two
and eight clients respectively. The slower intervals occurred during
generation. The cause is unresolved. The repeat ranged from 211.21
to 213.94 tok/s at eight clients. The original December 30 procedure
uses a single warm-up client and three groups at each level. See the
[separate rerun](p16ehistory-decode.jsonl) and [comparison](history.py).

## Cold prefill with compact buffers on perf16d

The 256K request reached first content **148.53 seconds sooner** than on
perf15b. Across 589,720 fresh tokens, total wait for first content fell
from **1,602.11 to 1,314.17 seconds** (−17.97%). These are measurements
from the streaming client. Each side ran once per length at 105 W per
GPU and generated 96 tokens. The [perf15b trace](p16std-trace.json)
and [perf16d trace](p16d-trace.json) confirm matching inputs, zero reuse
in the HTTP and engine records and the full number of processed tokens.

| New input | First content, s | Change | Prefill, tok/s | Change | Decode, tok/s |
|---:|---:|---:|---:|---:|---:|
| 131,072 | [346.89](p16std-131072.jsonl) → [293.88](p16d-131072.jsonl) | −15.28% | 378.24 → 446.56 | +18.06% | 34.27 → 33.44 |
| 196,608 | [523.02](p16std-196608.jsonl) → [436.62](p16d-196608.jsonl) | −16.52% | 376.30 → 450.87 | +19.82% | 33.72 → 34.03 |
| 262,040 | [732.20](p16std-262040.jsonl) → [583.67](p16d-262040.jsonl) | −20.29% | 358.22 → 449.50 | +25.48% | 33.96 → 33.65 |

At 256K, perf15b paused for 30.27 s of GPU cooling. The three timed
perf16d requests had no cooling pauses. Removing only the recorded
pause gives a 16.85% reduction at 256K and 16.39% across the three
requests. This is a diagnostic estimate. The table keeps wall time.
At 256K the counters advanced at about 475 tok/s over the 5–35% input
band and 454 tok/s over the 65–95% band on perf16d. Progress arrives
in whole chunks at roughly 20-second sampling intervals. The change in
generation speed after first content ranged from −2.45% to +0.89%
across the three inputs.

The [device log](p16d-counters.log) shows 7,720 group boundary uploads
across the three prompts, down from 30,760 on perf16a. There were
88,444 active expert batches compared with 256,387. The new allocation
added 60 MiB on GPU 0 and 70.625 MiB on each other GPU. All four cards
retained the original placement of 10,641 experts in VRAM and 4,719
in host memory. The [runtime record](p16d-runtime.json) includes
the environment and executable, tokenizer and initial profile hashes.

All three long free-form answer hashes changed relative to perf15b.
They also differ between perf16c and perf16d. The larger matrix batches
and expert placement can change numerical results. These timing runs
cannot establish that either version answers better. The
[short fixed-answer test](p16dqual-small.jsonl) scored 14/15. The model
miscounted a Russian word. The answers matched perf16c on all 15 cases.
The [separate retrieval test](p16dqual-262040.jsonl) read 262,040 new
tokens and returned all three codes in the requested order. It finished
with a normal stop after ten output tokens. First content took 580.13 s
including [4.12 s of cooling](p16dqual-262040-thermal.json). The input
and answer hashes both matched the perf16c retrieval run.

## Why the chunk size matters

With a 768-token ceiling the three cold requests used 171, 256 and
342 chunks. At 3,072 they use **43, 64 and 86**. The engine balances
the rows between chunks to avoid a short final chunk. A larger group
lets more rows use a staged expert before its storage is reused.
It also reduces the number of hand-offs between cards. These counts
measure scheduling work. Neither the number of distinct experts
nor the bytes transferred scales directly with the chunk count.

The [first version](p16c-runtime.json) reserved the entire new workspace
before placing the experts. It left **4,898** of the 15,360 experts on
the CPU instead of **4,719**. At eight clients it delivered 208.09 tok/s.
Only five of 75 short answers and 14 of 40 smoke-test answers matched
perf16a by hash. All eight arithmetic checks passed.

The [compact version](p16d-runtime.json) places the experts first. It
keeps the normal 768-row allocation and reuses space on the same compute
stream. The attention output projections can use the completed query
buffer. The shared FFN and the routed projections can reuse storage in
turn. Index scores fit into the later accumulation buffer. Copy rings,
inter-device transfers, source buffers and carry state have independent
storage. The loader prepares the larger pinned host buffers and checks
the remaining device memory on all four boards before publishing any
new pointers. It retains the ordinary path on allocation failure.

Use both `DS4_MI50_LONG_CHUNK16=3072` and `DS4_MI50_COMPACT16=1` with
the [MI50 environment](../../../deploy/mi50/dsv41-perf-env.json) and
`--prefill-chunk 768`. The higher limit applies to cold prompts starting
at 32,768 tokens, including a resumed slice of the same initial read.
Short requests and ordinary extensions retain the previous ceiling.
The compact path is restricted to the tested four-card geometry.
The [host tests](../../../tools/test_mi50_compact16.py) check memory
bounds, the vision reserve and recovery from allocation failures.

### Full allocation before expert placement

At a fixed 105 W per card, [perf16c](p16c-trace.json) finished all
three cold prompts with no cooling pauses. It cut total time to first
content from 1,602.11 s on perf15b to 1,321.70 s. Each 96-token answer
differed from its 768-row counterpart. Reducing the number of hand-offs
did not preserve identical text.

| New input | First content, s | Change from perf15b | Prefill, tok/s | Decode, tok/s |
|---:|---:|---:|---:|---:|
| [131,072](p16c-131072.jsonl) | 296.17 | −14.62% | 443.10 | 33.40 |
| [196,608](p16c-196608.jsonl) | 439.76 | −15.92% | 447.64 | 32.97 |
| [262,040](p16c-262040.jsonl) | 585.77 | −20.00% | 447.88 | 33.45 |

The [short benchmark](p16c-decode.jsonl) delivered 40.32 tok/s for
one client. At 2, 4 and 8 clients combined throughput was 76.70,
138.25 and 208.09 tok/s. The [fixed answer key](p16cqual-small.jsonl)
gave 14/15. The model missed the whole-word count in Russian.
The [262,040-token retrieval](p16cqual-262040.jsonl) returned 3/3 codes
in order and stopped normally. It took 587.07 s to first content
with two cooling pauses totalling 4.14 s.

### Short requests at normal board power

For each build, the driver warmed all eight slots with 16 tokens and
then ran five 128-token groups at each level. The table shows medians.
The aggregate includes prompt handling and the wait for first content.
The last column reports the slowest client in each group.

| Clients | Total on [perf16a](p16a-decode.jsonl), tok/s | Total on [perf16c](p16c-decode.jsonl) | Total on [perf16d](p16d-decode.jsonl) | Decode per client on perf16d | First content on perf16d, ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 40.41 | 40.24 | 40.43 | 40.52 | 30.8 |
| 2 | 79.29 | 76.70 | 79.36 | 40.13 | 60.9 |
| 4 | 140.15 | 138.25 | 143.01 | 36.73 | 122.0 |
| 8 | 212.46 | 208.09 | 213.18 | 27.88 | 242.3 |

On perf16d all 75 measured responses, [40 smoke responses](p16d-smoke.jsonl)
and [eight arithmetic checks](p16d-check.jsonl) matched perf16a by hash.
For context, the earlier perf16a repeat reached 143.42 tok/s at four
clients and 213.08 at eight. The compact layout recovered the short
throughput lost to the full allocation. The small differences from
perf16a are comparable to the variation between its runs.

### Short arrivals during a cold 128K read

In a [separate mixed request](p16dmix-131072.jsonl) perf16d returned
all three codes and answered two arithmetic questions correctly.
First content took 309.20 s for the 131,072-token log. The 23-token
and 22-token questions arrived at 33,539 and 100,617 tokens read.
The clients waited **25.09 s and 64.78 s** for first content.
Both finished before the long response. There were
[no cooling pauses](p16dmix-131072-thermal.json). The first arrival
had to wait for work already in the pipeline. After that interruption,
the scheduler kept its short-request budget exhausted until the
remaining long input finished.

## First comparison with 768 rows on both builds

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

## Generation and repeated requests on perf16a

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
and five routed experts per token per layer. All builds keep the same
weights, HTTP server, incremental tokenizer and initial expert profile.
The full allocation in perf16c changed how many experts fit on the GPUs.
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
The first word is unique at each depth. All images receive the same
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
report repeats the December 30 comparison. The second validates the
768-row runs and the third checks the four matched builds, the 3,072-row path,
the additional scheduler build and the separate fixed-answer tests.

```sh
python3 docs/gfx906-results/20270101-mi50-dsv41-cold16/history.py
python3 docs/gfx906-results/20270101-mi50-dsv41-cold16/results.py
python3 docs/gfx906-results/20270101-mi50-dsv41-cold16/long.py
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

For the additional perf16e runs use `Violet`, `Prairie` and `Willow`.
The mixed test uses the same `Seabird` input on each of two isolated
runs. The short questions arrive at the first matching progress sample
after one quarter and three quarters of the log have been read.

The [quality probe](../../../tools/mi50_quality16.py) checks 15 short
answers against a fixed key. Its separate long request places one code
at the beginning, one near the middle and one at the end of a synthetic
log. A full pass requires all three codes in the requested order
(BRAVO, CHARLIE, ALPHA), no other text and a normal stop. These probes
have their own output budgets and are excluded from the speed table.

```sh
python3 tools/mi50_quality16.py
python3 tools/mi50_quality16.py --size 262040 --word Lighthouse
python3 tools/mi50_quality16.py --size 131072 --word Seabird --interleave
```

The HTTP driver does not control thermals, change hardware settings or
modify stored conversations outside normal request handling. Record
thermal telemetry separately. To generate standalone HIP tests, pass
`--emit FILE.cu` to [the index probe](../../../tools/mi50_index16.py),
[the Q8 probe](../../../tools/mi50_light16.py) or
[the projection experiment](../../../tools/mi50_projection16.py).
