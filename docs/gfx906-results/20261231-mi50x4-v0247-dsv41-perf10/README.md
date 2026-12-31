# Two short requests behind eight long reads on four MI50s

On 2026-12-31 we ran DeepSeek-V4.1-Flash 1214 IQ2_XS on the same
four 32 GB MI50s, EPYC 7302, 107 GiB of RAM and ROCm 10 service as
[perf9c](../20261231-mi50x4-v0247-dsv41-perf9/README.md). The API image
uses v0.2.47. The engine is built from the gfx906 fork with upstream
through v0.2.48. The runs used five routed experts per token per layer,
16 CPU threads, 10 layers per GPU, 768-token chunks, eight 262,144-token
slots, vision and 32 GiB of SSD KV storage.

## Three temperature-controlled comparisons

The [control](p10control.jsonl) is `perf9c`. The [selected build](p10fast.jsonl)
is `perf10f`. Each group started with eight long requests. Two short
requests arrived during prefill and generated 32 tokens each. The two
short columns show seconds to first content in increasing order. The
long columns show the last wait for content, time to complete all
eight streams in seconds and median decode in tokens/s per stream.

| Input and answer tokens per long client | Short 1 | Short 2 | Long last | Long wall | Long decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| ~2,546 × 32, simultaneous, seed 17 | 50.44 → 19.53 | 50.44 → 31.68 | 52.11 → 51.40 | 53.28 → 52.54 | 21.47 → 23.76 |
| ~2,547 × 32, staggered, seed 16 | 56.26 → 17.81 | 56.26 → 24.57 | 57.82 → 57.76 | 59.73 → 59.60 | 27.27 → 27.18 |
| ~1,202 × 128, simultaneous, seed 18 | 47.02 → 13.65 | 47.02 → 16.69 | 48.45 → 46.33 | 53.20 → 51.07 | 13.63 → 14.78 |

Long group wall time decreased in all three trials. Individual waits
can still increase. The median long wait rose 0.81, 0.27 and 0.11 s
for seeds 16, 17 and 18. The largest increase at one rank was 0.86 s.
Median long decode changed by −0.32%, +10.65% and +8.40% respectively.
The [control state](p10control-runtime.json) and
[selected state](p10fast-runtime.json) identify the binaries and settings.

The short requests had 26 or 27 input tokens. Time from each send
to the end of the HTTP response includes pauses after first content.
The table sorts these two durations separately for each run.

| Seed | Faster short response, s | Slower short response, s |
| --- | ---: | ---: |
| 17 | 51.61 → 21.02 | 51.61 → 33.19 |
| 16 | 57.47 → 19.00 | 57.47 → 25.73 |
| 18 | 48.28 → 15.88 | 48.28 → 19.16 |

## Two additional prompt sets

These runs used different inputs and 32 output tokens each. The two
control runs preceded the cooldown rule. Each short column measures
time to first content. All 50 response hashes across the five pairs
matched the corresponding control output.

| Schedule | Short 1 | Short 2 | Long last | Long wall | Long decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| Simultaneous, seed 11 | 50.60 → 19.55 | 50.60 → 31.65 | 52.20 → 51.30 | 53.38 → 52.44 | 21.31 → 23.96 |
| Staggered, seed 12 | 57.61 → 17.35 | 57.61 → 24.12 | 59.16 → 57.22 | 61.03 → 59.07 | 27.09 → 27.13 |

## What changed in the scheduler

The previous event loop could finish a response while prefill was still
running, but pending GEN lines waited until the entire batch returned.
A finished slot could sit idle for tens of seconds.

* [Admission](../../../engine/src/dsv41_mi50/ds4_main.cpp) now takes
  a bounded snapshot of arriving lines at an existing decode pause.
  It keeps them in FIFO order. While the GPUs still own the prefill
  batch it only reuses a released slot, never a row still being read.
* The fast path requires a full set of long conversations, at least
  four reading together, resumable prompt batching, streaming and a
  positive initial answer budget. Adaptive picking is excluded. On the
  deployed settings a new plain text request must have fewer than 96
  prompt tokens and ask for 1–32 output tokens. A larger line at the
  front keeps its place. At most two short requests can enter this
  way per batch, one at a time.
* A fresh pair can share a generation turn with one short stream.
  Two decode cohorts use transfer slots 2 and 3. Prefill retains slots
  0 and 1. After an interrupted leader the
  [pipeline](../../../engine/src/dsv41_mi50/ds4_model.cu) publishes each
  long row separately. A short stream can join such a row if both
  answers fit in the initial 32 rounds. The two share those rounds.
* If one or two answers are already running, a short prompt advances
  in windows of 16 tokens, with a final window of up to 17 for the
  checkpoint. It keeps the four-round generation budget. A partially
  read request returns to the ordinary queue at its exact cursor.
  This avoids starting another chunk pass while the prefill workers
  hold the warm-up mutex.
* The final revision counts a long stream already answering towards
  saturation. When there is no reusable prefix it prefers an empty slot,
  then a history below the slot-save threshold. This avoids an extra
  save of a large conversation during a pause. The normal LRU rule
  breaks ties. Ordinary slot selection is unchanged.
* If the first long request replaces a slot large enough to save, the
  reader can use one quiet interval after admission to collect another
  long request. This uses the same fixed deadline as a burst of two
  or more requests. Saving a slot used to consume the entire first
  interval in some cases. The new interval still ends as soon as the
  next line is available or all slots are full.

## Measurements

The [HTTP harness](../../../tools/mi50_overflow.py) sends eight long
prompts, waits for eight active requests with no generated tokens,
then sends two short prompts. It checks that all ten overlap before
first content. The native engine exposes aggregate counters on this
server. The captures include these counters and client timestamps.
The staggered case sends one long prompt 0.7 seconds before the other
seven. Each client times first nonempty streamed content from its own
send. The long wall time runs from the first send until the last long
HTTP stream finishes. Concurrent requests can enter the engine in
different orders. The last wait is the maximum across the eight clients.

We started the engines from the same frozen expert-count profile
(`3a760f5b1e66a390de509ec4d6e007453ad3cf99170266bd8c164f781d39aacc`).
Only saved test records matching the tokenized benchmark inputs were
set aside for replay. The verifier checks zero cached tokens in every
measured overflow row. It checks each client input, output SHA-256,
token counts, completion reason, overlap and the absence of pending
requests. First content and completion include HTTP and scheduling.

The [first trial](p10btest.jsonl) used the scheduler from `8634c184b`
and the original kernel. When a long request had a head start, pairing
the other long rows reduced group wall time from 59.73 to 57.72 s.
It also increased the second wait by 6.04 s, the fourth by 5.83 s
and the sixth by 4.98 s. Median long decode fell from 27.27 to 22.31
tokens/s per stream. We rejected that grouping. With simultaneous
starts the first trial reduced the two short waits from 50.44 s each
to 20.04 and 32.63 s but increased long wall time by 0.64 s.

The [next candidate](p10etest.jsonl), `perf10e` (`c296e4d4d`), kept
the individual turns after an interruption. This removed the wait for
a second long row. It also enabled the alternative FP16 expansion
kernel below. With a head start, short waits fell to 19.23 and 26.39 s
but long wall time rose to 63.98 s. With simultaneous sends, the
first content came at 14.19 s and later responses started individually
instead of in pairs. That group took 63.43 s. The two 128-token groups
on the control and this candidate took 53.20 and 53.23 s respectively.
Both candidates matched all 30 cold response hashes. These trials do
not isolate the cost of the different kernels from admission order.
The deployment uses the original FP16 expansion.

These are individual runs, not production percentiles. Seeds 16, 17
and 18 used a GPU cooldown before each group. Seeds 11 and 12 are
supplementary. The 11 and 12 control runs preceded this cooldown rule.
Two [back-to-back control runs](p10warm-controls.jsonl) with higher
temperatures are excluded from comparisons. A trial with both the
longer inputs and 128 generated tokens stopped at the thermal guard.
The 128-token comparison uses the shorter input set on both builds.

The [thermal log](p10-thermals.log) contains the original start and
peak readings in °C for GPU edge, junction and memory, each the
maximum across four GPUs. The last two numbers in each benchmark
line are SSD sensor readings in thousandths of a degree Celsius.
All three main comparisons started at or below 43 °C on the GPU
edge. The first run after loading perf10f started at 37 °C versus
43 °C for the corresponding control. With perf10f the maximum
junction readings were 94, 99 and 88 °C for seeds 16, 17 and 18.
Seed 12 briefly reached 100 °C. These measurements do not establish
throughput under continuous thermal load.

## Routing and transfer synchronization

The [router](../../../engine/src/dsv41_mi50/ds4_router_mi50.inc) in
`perf10f` (`f74091030`) computes four expert rows and eight tokens per
logical warp. It shares weight and activation loads across the tile.
Each accumulator sees the original FP32 inputs in the same order, with
the same fused multiply-adds and final reduction. The path requires
gfx906, a 384 × 5,120 matrix, a 1,024-element output stride, 16-byte
aligned inputs and 96–4,096 tokens. Short windows and decode use the
original kernel.

The [GPU sweep](p10route.log) on the second MI50 compared 36 variants
with the original code on 637 tokens. The selected `4x8-256-0` tile
took 883.214 µs instead of 4,604.298 µs per launch. The reference
and all variants matched for all 244,608 scores and the padding.
The [additional lengths](p10rttails.log) cover 97, 601, 602, 636, 638
and 639 tokens. The [screening program](../../../tools/mi50_router_tune.py)
uses seven groups of 12 calls for the main case and was run with
three groups of three calls for the other lengths.

The [streamed expert ring](../../../engine/src/dsv41_mi50/ds4_model.cu)
records one completion event per contiguous group of experts. A group
cannot cross the end of the ring. The FIFO copy stream must overwrite
its first slot before it can reach any later slot of that group. The
wait on the first slot therefore covers the entire group. The old
scheme remains in use for direct writes and resident slot reuse.
The [CPU test](../../../tools/test_mi50_prompt_fences.py) checks for
overwrites before the last read at each starting phase, including
partial transfers, cancellations and resumed prompts.

## Expert expansion

The [screening program](../../../tools/mi50_f16_tune.py) times one
contiguous 1214 expert matrix on GPU 0. Each of four formats has
17 candidates and a reference. Every [timing](p10tune.log) follows
an exact check of 11,796,480 half values, then seven groups of 64
launches. Each gate or up matrix has 5,120 columns and 2,304 rows.
The down matrix has 2,304 columns and 5,120 rows.

The [first flat kernel](perf10b-f16.log) improved IQ2_S but slowed the
other three formats. It stayed off during the scheduler trial. The
[selected kernel](../../../engine/src/dsv41_mi50/ds4_iq.cu) uses
128 threads per block, one group of eight weights per lane, direct
IQ2 table lookups and packed Q3_K codes. Its dispatch checks the HIP
target, runtime device, format, exact matrix dimensions, output stride
and alignment. Other cases use the existing path.

The [linked probe](../../../tools/mi50_f16_rows_hip.cpp) uses the
engine object files. Combining adjacent rows forces the original path
on the same bytes. Each launch configuration must match the reference
and preserve the guard region. Each measurement is the median of seven
groups of 100 launches, in off/on/on/off order. The table uses the
mean of the two medians in each mode. These timings exclude transfers,
matrix multiplication and the rest of the model.

| Weight format | Previous, µs | [Selected](perf10e-f16.log), µs | Time saved |
| --- | ---: | ---: | ---: |
| IQ2_XXS | 45.51 | 38.47 | 15.47% |
| IQ2_XS | 48.07 | 38.06 | 20.82% |
| IQ2_S | 56.32 | 40.09 | 28.82% |
| Q3_K | 54.77 | 47.08 | 14.03% |

## Ordinary HTTP throughput on perf10f

The [HTTP runs](p10-decode.jsonl) used 128 generated tokens per
request. The table shows medians of three trials per level. Decode
is the median stream rate. Aggregate throughput counts the tokens of
all streams over the full group duration, including prompt processing.
Later requests can reuse KV. These are measurements of the selected
service, separate from the cold comparisons.

| Concurrent requests | Decode per stream | Total throughput |
| ---: | ---: | ---: |
| 1 | 32.25 tok/s | **32.20 tok/s** |
| 2 | 32.10 tok/s | **63.49 tok/s** |
| 4 | 29.82 tok/s | **114.68 tok/s** |
| 8 | 21.68 tok/s | **166.01 tok/s** |

The [single fresh request and replay](p10-solo.jsonl) used
`"Heliotrope " + perf4_prompt(1, 0)` and 32 output tokens each.
Real prefill on 2,546 new tokens took 8.8183 s, or **288.72 new tokens/s**.
With 2,545 cached tokens and one new token the prompt phase took
0.0728 s for an **effective rate of 34,972.53 tokens/s** counting the whole
input. The two output hashes matched.

All eight ordinary prompts produced the same output each time within
perf10f, including across concurrency levels. All 45 hashes differed
from the [restored perf9c service](../20261231-mi50x4-v0247-dsv41-perf9/p9csteady.jsonl)
despite identical usage counters. The [earlier run](../20261231-mi50x4-v0247-dsv41-perf9/README.md#on-the-restored-service)
also changed all 45 outputs after restarting the same binary with
updated expert counts. The historical comparison cannot isolate the
effect of the binary from previous requests and expert placement.

In this round the [four startup records](p10placement.log) each
show 4,719 experts in host memory. The [first 16-token answers](p10cold16.jsonl)
to a fresh 36-token input matched on perf9c, perf10b, perf10e and
perf10f in that order. The 50 longer output comparisons above use
this same frozen starting profile.

The [40 nonstreaming checks](p10-smoke.jsonl) covered arithmetic,
seeded sampling and penalties. The two sets of eight answers in each
sampling mode were repeatable. All eight [streamed arithmetic checks](p10-check.jsonl)
returned the expected integers. These checks do not measure model quality.

To rerun these tests use the [streaming benchmark](../20261231-mi50x4-v0247-dsv41-perf4/bench.py)
with `--levels 1 2 4 8 --repeat 3`, the [sampler test](../20261231-mi50x4-v0247-dsv41-perf4/smoke.py)
and the [arithmetic test](../20261231-mi50x4-v0247-dsv41-perf9/p9check.py).
The arithmetic test requires `tools` on `PYTHONPATH`.

## Reproduction

The [build recipe](../../../deploy/mi50/Dockerfile.dsv41-perf) uses
the installed MI50 base image. The test host reused the CMake build
directory and replaced the engine in its existing v0.2.47 API image.
The [launcher](../../../deploy/mi50/run-dsv41.sh) uses the existing
service config. Merge the [environment overrides](../../../deploy/mi50/dsv41-perf-env.json)
with that config and retain `DS4_CPIPE_K=auto`. Keep
`DS4_MI50_F16_ROWS` unset. Set `DS4_MI50_ROUTER=0` or
`DS4_PROMPT_FENCES=0` to test the original router or ring events.
No change to the number or precision of experts is needed.

On the benchmark host, use a separate test store per build, the same
initial expert profile and the same prompt seeds. Run the following
commands from the repository root, one at a time with the server idle
and cool. The output files contain client metrics and hashes.

```sh
python3 tools/mi50_overflow.py --seed 16 --stagger >run16.jsonl
python3 tools/mi50_overflow.py --seed 17 >run17.jsonl
python3 tools/mi50_overflow.py --seed 18 --compact --long-tokens 128 >run18.jsonl
python3 tools/mi50_overflow.py --seed 11 >run11.jsonl
python3 tools/mi50_overflow.py --seed 12 --stagger >run12.jsonl
python3 tools/mi50_overflow.py --compare control16.jsonl run16.jsonl
```

Run [verify.py](verify.py) offline with Python 3 to check these archived
results. The CPU harnesses compile the engine code against simulated
slots and streams. They cover cancellation, budget and prompt-size
limits, interrupted reads, a full batch with a running answer, FIFO
ordering behind a waiting long request, and KV history selection.
The [GPU sweep](../../../tools/mi50_f16_tune.py) is a separate test
for an idle card with HIP installed.

```sh
python3 docs/gfx906-results/20261231-mi50x4-v0247-dsv41-perf10/verify.py
CXX=g++ UBSAN=1 python3 -m unittest tools.test_mi50_resume tools.test_mi50_admission tools.test_mi50_pair_pipe tools.test_mi50_prompt_gate tools.test_mi50_overflow tools.test_mi50_tail_compare tools.test_mi50_f16_rows tools.test_mi50_prompt_fences tools.test_mi50_router
python3 tools/mi50_router_tune.py --host
python3 tools/mi50_router_tune.py --device 1 --tokens 637
python3 tools/mi50_f16_tune.py --root . --device 0 --samples 7 --launches 64
```
