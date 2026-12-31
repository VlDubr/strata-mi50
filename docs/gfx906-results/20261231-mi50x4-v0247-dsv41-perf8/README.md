# Prompt latency with simultaneous generation on four MI50s

The 2026-12-31 comparison used the live DeepSeek-V4.1-Flash 1214
IQ2_XS service on four 32 GB MI50s, an EPYC 7302, 107 GiB of RAM and
ROCm 10. The baseline was [perf7](../20261231-mi50x4-v0247-dsv41-perf7/README.md).
The first trial used engine commit `35d120c17` and the revised trial
used `8236c1161`. The two builds used the
same tokenizer, balanced initial expert profile, 10/10/10/10 split,
768-token maximum chunk, 16 CPU threads, five routed experts per token
per layer, eight 262,144-token slots, vision and a 32 GiB SSD KV store.
The model's full six-expert configuration was outside this comparison.

## Scheduling

Previously the server waited until every GPU had finished all the
prompts before sampling the first token of any of them. With two or more
eligible prompts including a long one, each GPU now reports when it has
saved the restore points for a row. The head also copies its logits out.
Once all four stages have finished a row, the controller can commit
that row and start its answer while the other prompts continue. Rows
are published in order. A skipped or interrupted row defers the remaining
publications until the group returns to the ordinary scheduler.

Prompt workers still park at safe boundaries. The previous controller
also waited for outstanding GPU work to finish on every card before
starting decode. The new controller can submit decode while the tail
of the previous prompt layer runs. Each device uses an additional
nonblocking HIP stream with private attention scratch and transfer
counters. The separate decode stream drains before the controller resumes
the prompt workers. Once the first stage admits a fourth chunk, or a row
is ready to publish, the controller uses the original per-device stream
and its FIFO ordering. Temporary borrowing of resident expert slots remains
disabled in this path. The default engine settings leave interleaving
off. This deployment keeps `STRATA_DS4_PROMPT_BATCH=1`,
`STRATA_DS4_PROMPT_BATCH_MS=50`, `STRATA_DS4_SHORT_ROUNDS=32` and
`STRATA_DS4_STREAM_ROUNDS=4`.

A newly published row with no other active answers can run for up to
the initial short-answer budget (32 rounds in this deployment). With any
answer already running, the controller keeps the four-round budget. It does not choose a policy
based on the output token limit.

## Why the first trial was rejected

`perf8` overlapped GPU streams for the whole prompt. In the
[eight-request trial](p8groupnew.jsonl), first content for the earliest
request moved from 49.29 s to 9.78 s, but the latest moved from 49.29 s
to 61.42 s. The first seven requests then generated about 12 tokens/s
each. In [the mixed trials](p8exact.jsonl), the 512-token answer with
two simultaneous new prompts slowed down by 10.2%. With a 256-token
answer, consecutive 32-token intervals went from about 1.8 s during
pipeline fill to 2.8 s under full load, versus 2.1 s and 2.3 s on
`perf7`. This motivated limiting overlap to the fill phase.

## Live measurements

Each paired case used the same inputs once per build. All requests in the
paired cases had zero cached tokens. The tests sent real HTTP requests
over loopback. TTFT is the elapsed time between sending a request and
receiving its first nonempty content event. The API can group tokens
into an event. The wall time includes the full responses and trailers.

### Simultaneous long requests

[Baseline](p8groupbase.jsonl) and [candidate](p8bgroupnew.jsonl) used
2,545–2,547 input tokens per request. All 11 output hashes and usage
counts matched. Each answer contained 32 tokens. Measurements are in
seconds except for the median decode rate per stream in tokens/s.

| Requests | Inputs | Earliest TTFT | Median TTFT | Latest TTFT | Group wall time | Decode rate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2,547 | 9.37 → 9.54 | 9.37 → 9.54 | 9.37 → 9.54 | 10.58 → 10.75 | 25.69 → 25.65 |
| 2 | 5,092 | 14.70 → 9.46 | 14.70 → 12.76 | 14.70 → 16.06 | 15.97 → 17.29 | 24.43 → 25.35 |
| 8 | 20,366 | 49.29 → 9.96 | 49.29 → 34.92 | 49.29 → 60.43 | 51.21 → 61.67 | 16.17 → 25.61 |

Six of eight clients started receiving content earlier. The first wait
fell by 79.8% and the median by 29.1%. Interleaving generation costs
time for the later prompts. The last two waited 53.16 and 60.43 s,
and the entire group took 10.46 s longer. This trade-off applies when
generation starts as soon as each prompt finishes. A single isolated
prompt still uses the original path. It took 0.17 s longer here.

### One or two new long prompts during generation

All 26 responses matched between [perf7](p8base.jsonl) and
[perf8b](p8bexact.jsonl). Each new input was 3,191–3,193 tokens
with a 32-token reply. The first three cases started both requests
together. The others sent the new requests after event 12 on every
ongoing stream. The table shows TTFT in seconds for the new prompts
in arrival-of-content order. Rates are median tokens/s for the ongoing
answers. The minimum change compares each answer to its own baseline.
Gaps are the largest interval in seconds between content events on any
ongoing answer. Wall time starts with the earliest request in the group.

| Case | TTFT before | TTFT after | Ongoing rate | Min change | Max gap | Wall time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `stream64` | 12.90 | 12.93 | 21.11 → 22.12 | +4.80% | 0.184 → 0.154 | 14.09 → 14.15 |
| `stream128` | 15.68 | 15.09 | 16.38 → 17.86 | +9.07% | 0.205 → 0.139 | 16.88 → 16.29 |
| `stream256` | 20.43 | 19.53 | 15.17 → 15.97 | +5.28% | 0.219 → 0.166 | 21.62 → 20.73 |
| `long_late` | 14.67 | 14.24 | 17.81 → 19.23 | +7.99% | 0.205 → 0.140 | 16.61 → 16.16 |
| `two_streams` | 15.73 | 15.43 | 15.45 → 16.15 | +4.52% | 0.212 → 0.150 | 18.05 → 17.74 |
| `long_long` | 15.13 | 14.46 | 14.51 → 15.79 | +8.85% | 0.221 → 0.154 | 27.43 → 26.84 |
| `sustain` | 23.93 | 22.61 | 18.92 → 19.38 | +2.44% | 0.221 → 0.182 | 40.93 → 39.95 |
| `full` | 21.01 | 20.90 | 10.54 → 10.59 | -2.54% | 0.238 → 0.179 | 25.42 → 25.22 |
| `two_reads` | 36.96 / 36.96 | 22.99 / 36.07 | 14.36 → 14.73 | +2.59% | 0.226 → 0.190 | 38.89 → 37.96 |

Across the ten new requests, the median relative change in TTFT was
−3.4%. It improved for nine and rose by 0.03 s for one. Across the
16 ongoing answers, the median paired change was +2.5%. Twelve sped
up and four slowed down, all in the seven-stream case. The largest
decrease was 2.54% for a 64-token answer, which finished 56 ms later.
The longest gap across the nine tests fell from 238 to 190 ms.

In `two_reads` the 512-token answer gained 2.59%. The first newly
admitted answer shared the GPU with the previous answer and the remaining
prompt. Its own rate fell from 25.14 to 12.23 tokens/s, but it finished
in 25.56 s instead of 38.19 s. The second new answer finished in 37.27 s
instead of 38.19 s. There is no per-stream speed guarantee.

### Normal generation and checks after activation

The [ordinary HTTP benchmark](p8decode.jsonl) requested 128 generated
tokens per stream, three runs per level. Medians include repeated
inputs that can benefit from KV reuse. All 45 hashes matched the
[previous results](../20261231-mi50x4-v0247-dsv41-perf7/p7decode.jsonl).
Throughput includes time spent on the prompt. Decode measures generation
after first content. Differences below 1% in these runs do not establish
a speedup or a slowdown.

| Streams | Decode per stream, tokens/s | Total throughput, tokens/s |
| ---: | ---: | ---: |
| 1 | 29.63 → 29.54 | 29.60 → 29.51 |
| 2 | 28.81 → 28.65 | 57.10 → 56.79 |
| 4 | 24.54 → 24.49 | 95.44 → 95.83 |
| 8 | 17.30 → 17.31 | 133.78 → 133.95 |

All 40 [smoke-test responses](p8smoke.jsonl) passed, including repeated
sampling and penalty checks. The [real tokenizer check](p8tokenizer.log)
passed. The fresh solo prompt used 9.5291 s of reported prompt time for
2,547 tokens (267.29 new tokens/s). The two [replays](p8replay.jsonl) of
the eight-request group reused all but the last token. The median
of total input length divided by reported prompt time across the 16
reads was 40,256 tokens/s effective. This rate counts the cached prefix.
Both sets of warm hashes matched each other. Six of eight warm outputs
differed from the uncached output. The [previous tests](../20261231-mi50x4-v0247-dsv41-perf7/README.md)
also found cold versus warm differences in the solo path. These
observations do not identify the first numerical difference. The six [cached solo controls](p8cross.jsonl)
reused 2,544 or 2,545 tokens and matched all six archived warm hashes
from [the earlier solo tests](../20261231-mi50x4-v0247-dsv41-perf7/p7replay.jsonl)
and [cross-version checks](../20261231-mi50x4-v0247-dsv41-perf7/p7cross.jsonl).
These controls did not use the same prompts as the eight-way replay.

In the [disconnect tests](p8drop.jsonl), cancelling the prompt left the
160-token answer intact. Cancelling the answer left the 32-token
response to the prompt intact. Both tests drained with no restart. In
three [short-request tests](p8latency.jsonl), the short response
finished before the long request produced its first content.

### Additional load tests

[Two more saturated runs and a four-prompt test](p8stress.jsonl)
used different fresh inputs. Only the candidate ran these tests.
Across the matched test and the two additional runs, the long input
arriving during seven answers had a TTFT of 20.90, 20.85 and 21.01 s.
The corresponding median rates for the seven answers were 10.59, 10.56
and 10.47 tokens/s. The longest gap across both additional runs was
215 ms. These are checks of variability, without a paired comparison
for the new prefixes.

Four simultaneous long requests each produced 128 tokens. First content
arrived after 10.80, 22.53, 34.21 and 45.77 s. The first three
generated at 15.37–15.56 tokens/s while prefill continued. The last
generated at 25.41 tokens/s. The largest interval between content
events was 186 ms. The batch finished in 50.77 s.

## Reproduction

Run [verify.py](verify.py) with Python 3 to check the archived responses.
It imports [the comparison tool](../../../tools/mi50_ttft_compare.py) to
recompute the streaming rates and gaps from raw SSE timestamps and
uses the previous deployment's archived decode, cache and short-answer results.
[The runtime record](p8runtime.json) identifies the image, executable,
verified configuration and health at the end of the run.

For a new test, run the following from the repository root on the service
host. Use independent empty test stores or prefixes absent from each
store. Do not clear live slots. The harness removes no data. The live
comparison excluded only newly saved benchmark records matching the
entire tokenized synthetic prompt. The harness reads the service key
from its local configuration. Use the same model and starting expert
profile for both builds.

```sh
out=docs/gfx906-results/20261231-mi50x4-v0247-dsv41-perf8
cases="stream64 stream128 stream256 long_late two_streams long_long sustain full two_reads"
python3 tools/mi50_stream_overlap.py --prefix Lunar --cases $cases >p8base.jsonl
PYTHONPATH=tools python3 "$out/p8group.py" >p8groupbase.jsonl
# Switch to the candidate.
python3 tools/mi50_stream_overlap.py --prefix Lunar --cases $cases --reference p8base.jsonl >p8bexact.jsonl
PYTHONPATH=tools python3 "$out/p8group.py" >p8bgroupnew.jsonl
python3 tools/mi50_ttft_compare.py p8base.jsonl p8bexact.jsonl
PYTHONPATH=tools python3 "$out/p8replay.py" >p8replay.jsonl
PYTHONPATH=tools python3 "$out/p8drop.py" >p8drop.jsonl
python3 tools/mi50_prompt_latency.py --prefix Cotton --cases tiny short late_short >p8latency.jsonl
PYTHONPATH=tools python3 "$out/p8stress.py" >p8stress.jsonl
PYTHONPATH=tools python3 "$out/p8cross.py" >p8cross.jsonl
```

[Admission](../../../tools/test_mi50_admission.py),
[resume](../../../tools/test_mi50_resume.py) and
[gate](../../../tools/test_mi50_prompt_gate.py) tests exercise production
scheduling code with simulated device operations. The
[comparison tests](../../../tools/test_mi50_ttft_compare.py) cover mismatched
inputs, inconsistent measurements and slowdown detection.
