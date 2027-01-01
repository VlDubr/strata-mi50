# DeepSeek 1214 on four MI50s, 2027-01-01

## Generation over HTTP

With 128 output tokens, perf13a reached **40.18 tokens/s** on one
stream and **210.17 tokens/s** across eight clients. Relative to a
fresh perf12b control, these gains were **6.19%** and **8.58%**.
For 256-token replies, the gains were **7.30%** and **9.38%**.
The candidate won all 26 matched groups on these metrics. All 102
responses matched the control in output hash, length and cache use.
The slowest first token in a group also improved at each tested
concurrency when comparing medians.

| Output tokens | Clients | Decode before | Decode after | Total before | Total after | Total gain | Last TTFT before | Last TTFT after |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 1 | 37.84 | 40.18 | 37.77 | 40.10 | +6.15% | 32.3 ms | 31.0 ms |
| 128 | 2 | 37.39 | 39.41 | 73.98 | 77.92 | +5.32% | 63.2 ms | 62.0 ms |
| 128 | 4 | 34.57 | 36.57 | 134.67 | 142.29 | +5.65% | 128.2 ms | 123.0 ms |
| 128 | 8 | 25.23 | 27.48 | 193.56 | 210.17 | +8.58% | 252.2 ms | 244.0 ms |
| 256 | 1 | 36.79 | 39.47 | 36.75 | 39.43 | +7.29% | 32.9 ms | 32.0 ms |
| 256 | 8 | 24.49 | 26.82 | 191.84 | 209.84 | +9.38% | 255.1 ms | 245.9 ms |

The control gave 37.84 and 193.56 tokens/s, slightly above the
[earlier perf12b run](../20270101-mi50-dsv41-decode12/README.md)
at 37.59 and 192.45. This comparison uses the fresh control
throughout. All group medians include every measured trial. For
example, the slowest two-client trial on the candidate achieved
74.08 tokens/s and its median was 77.92.

## Streaming latency

We repeated a separate [two-client test](p13a-gaps.jsonl) 16 times
after its own [warm-up](p13a-pair-warm.jsonl). Each response had 128
tokens. For this diagnostic the comparison is with the
[earlier perf12b sample](../20270101-mi50-dsv41-decode12/p12b-gaps.jsonl).
All 32 response hashes, lengths and cache counts match. Both samples
contain 4,032 intervals between nonempty SSE fragments. A fragment
can span multiple tokens. These clocks include transport and client
scheduling.

| Two clients | Median total tok/s | Median gap | 99th percentile | Maximum |
| --- | ---: | ---: | ---: | ---: |
| perf12b, archived | 74.12 | 26.55 ms | 46.71 ms | 54.08 ms |
| perf13a | 78.44 | 25.07 ms | 33.55 ms | 49.33 ms |

The main five-group series and this diagnostic have different
sample counts. The main series includes a slower group and reports
77.92 tokens/s for two clients.

## Longer replies

An additional [512-token series](p13a-sustained.jsonl) used perf13a
alone after another [warm-up](p13a-sustained-warm.jsonl). Each level
ran three times with one fresh prompt token per client. All 27
replies reached the length limit and each client reproduced its
output hash across repeats at that level. We have no matched perf12b
series for this length.

| Clients | Decode per stream | Total throughput | Median gap | 99th percentile | Maximum |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 38.54 tok/s | 38.52 tok/s | 25.83 ms | 29.48 ms | 107.41 ms |
| 8 | 25.92 tok/s | 205.18 tok/s | 38.31 ms | 48.78 ms | 87.15 ms |

The first single-stream run included a 107.41 ms interval after
fragment 351. It did not repeat on the next two runs. Some clients
received fewer than 512 nonempty fragments for 512 tokens. The gap
statistics describe what the HTTP client received. They cannot
attribute a pause to a particular kernel. The [sustained run](p13sustain.log)
reached a peak GPU junction sample of **99 °C**, close to the test
supervisor's stop condition of four consecutive samples at 100 °C
or one at 104 °C. These measurements do not establish continuous
thermal stability.

## Prompt processing and deployment checks

With an empty prefix cache, the 2,546-token prompt took 8.7655 s,
or **290.46 tokens/s real prefill**. On the first replay the server
reused 2,545 tokens and processed one new token in 45.9 ms. The
**effective rate of 55,468.41 tokens/s** counts all prompt tokens,
including those restored from cache. The second replay took 45.3 ms.
All three answers matched.

The [fresh prompt and replays](p13a-solo.jsonl) used one new
prefix to ensure a cold start. This is a single prefill observation.
The [six older long prompts](p13a-replays.jsonl) matched their
recorded input hashes, cache counts, usage and output hashes.
All [eight arithmetic cases](p13a-check.jsonl) and the [40 smoke
checks](p13a-smoke.jsonl), including sampling and penalties, matched
perf12b. The tests cover the recorded workload. They do not prove
equivalence on arbitrary prompts or measure model quality against
a six-expert configuration.

The [load log](p13alive.log) records 68 pauses to cool the NVMe
drive. Peak readings were 66.85 °C and 94.85 °C on the two drive
sensors. The service became ready about eight minutes after the
switch began. During the 128-token HTTP series the highest recorded
GPU junction temperature was 88 °C, compared with 91 °C in the
[control](p13base.log). For the 256-token series the readings were
86 °C and 88 °C. These are samples from the monitoring loop.
The [acceptance log](p13accept.log) records the verified binary
and launcher digests. The previous container, startup script and
configuration are available for rollback.

## Workload and controls

The server runs the installed DeepSeek-V4.1-Flash 1214 uncensored
IQ2_XS pack on four 32 GB MI50s with ROCm 10.0 and an EPYC 7302.
The API image is v0.2.47. The local engine source includes upstream
v0.2.48 at **0ad1f3d24**. The baseline uses perf12b at **ed5b57bb6**
and the candidate uses **aba6980de**. The [build summary](p13a-build.log)
identifies the HIP executable. The [runtime record](p13a-runtime.json)
gives the image, initial profile digest, flags, health and slot count.

Each card runs ten layers. Both deployments used the same initial
placement profile, 16 CPU expert workers, five routed experts per
layer and token, eight 262,144-token slots, automatic pipeline
sizing, vision and 32 GiB of SSD KV storage. FP16 expert expansion
remained off. No clock, fan, driver or thermal settings changed.
The candidate adds five switches to the
[previous environment](../20270101-mi50-dsv41-decode12/p12b-runtime.json).

The control ran immediately before the kernel experiments on the
same server. We used the same [streaming client](../20261231-mi50x4-v0247-dsv41-perf4/bench.py),
temperature zero, seed 42, reasoning disabled. The [control warm-up](p13control-warm.jsonl)
reused 35 tokens for two prompts. We excluded both 16-token warm-ups.
For every measured request we checked the model, client number,
output SHA-256, token counts, cache use and finish reason. Each
prompt needed one new token after reuse. See [control 128](p13control-decode.jsonl),
[candidate 128](p13a-decode.jsonl), [control 256](p13control-long.jsonl)
and [candidate 256](p13a-long.jsonl).

Each group starts all clients together. Stream decode divides the
output token count minus one by elapsed time from first to last
content. Each group reports the median of those rates. Total
throughput divides all output tokens by group wall time from the
earliest request start, including prompt processing. Last TTFT is
the largest time to first content among the clients in that group.
The table reports the median of each group metric across five runs
at 128 tokens or three at 256. The single-client headline uses
stream decode. Concurrent headlines use total throughput. Short,
fixed prompts exercise decode with a warm prefix. Deployment order
was fixed, so the two series can include thermal and scheduling
variation.

## Kernel choices

In a four-stage pipeline, eight clients can supply two token rows
to a stage. The fast paths target one or two rows. Other shapes
keep their existing implementations. Each switch defaults to off.
All comparisons below are separate synthetic kernel timings on two
physical gfx906 cards. A percentage measures elapsed time saved
against that operation in perf12b.

| Switch | Change | Time saved on the measured shapes | Logs |
| --- | --- | ---: | --- |
| DS4_MI50_ATTN_DECODE | Keep the query in registers and specialize complete 64-row tiles | 12.79–49.24% | [GPU 1](p13-att13final-1.log), [GPU 2](p13-att13final-2.log) |
| DS4_MI50_ROUTE_DECODE | Reuse an F32 gate row for two tokens and tune the workgroup per row count | 13.75–38.76% | [GPU 1](p13-route13-1.log), [GPU 2](p13-route13-2.log) |
| DS4_MI50_GEMV13 | Share Q5_K activation tiles in LDS | 5.09–29.77% | [GPU 1](p13-gemv13pick-1.log), [GPU 2](p13-gemv13pick-2.log) |
| DS4_MI50_EXPERT13 | Decode Q3_K with 16 lanes per row and select signs for IQ2_XS and IQ2_XXS | 16.39–21.30% Q3_K, 0.60–4.60% IQ2 | [GPU 1](p13-expert13final-1.log), [GPU 2](p13-expert13final-2.log) |
| DS4_MI50_HC_WAIT | Read readiness and CPU flags together and stage both flags in VRAM | 0.61–1.47 μs | [GPU 1](p13-wait13final-1.log), [GPU 2](p13-wait13final-2.log) |

* The [attention kernel](../../../engine/src/dsv41_mi50/ds4_att13.inc)
  keeps the original butterfly, tile order and F32 accumulation.
  Complete tiles in one buffer skip per-row bounds checks. Partial
  tiles and tiles crossing from the window into unpacked KV rows use
  checked loads. Two shared buffers keep previous probabilities valid
  while waves compute the next scores. The probe checks 46 cases per
  mode, including mixed lengths and 640 rows. An explicit DS4_ATTN_PRE
  overrides this path. The earlier [prefetch comparison](p13-att13-1.log)
  also measured the CUDA-oriented prefetch depth of eight. It lost on MI50.
* The [router](../../../engine/src/dsv41_mi50/ds4_route13.inc)
  keeps 160 ordered FMAs per lane. The test compares 21 variants over
  32 guarded inputs per mode. It includes padding in the output stride.
* [Q5_K](../../../engine/src/dsv41_mi50/ds4_gemv13.inc) uses
  32 lanes per row. The NC=1 output projection with K=8192 loads
  its activation in two halves, so each block uses 5 KiB of LDS.
  The selected cases compare against perf12b and the generic mv_kernel.
  The vocabulary projection sample covers 16,384 of 129,280 rows.
  The two earlier eight-lane projections retain their existing dispatch.
* The [expert down projection](../../../engine/src/dsv41_mi50/ds4_expert13.inc)
  keeps the even and odd blocks in separate accumulators, then restores
  the original reduction order. The checks include shared and distinct
  experts for two-token windows. The routing decision and expert count
  are unchanged.
* The [mailbox kernel](../../../engine/src/dsv41_mi50/ds4_wait13.inc)
  still waits for the CPU producer. A sequence tag and two row flags
  occupy one spare reply word. The 256-slot ring fixes the low three
  sequence bits for each slot. A nonzero tag distinguishes the first
  response from an empty slot. The CPU publishes both the original
  sequence and the extra word on each generation when enabled. A single
  poller reads the mapped word and gives 20 or 40 workgroups local
  flags on the same stream. The probe checks 1,062 matrices and 210
  delayed publications per GPU. Staging won 243 of 252 paired timing
  rounds. Polling in every workgroup caused regressions. Skipping the
  wait would need a separate lifetime guarantee. Both remain test cases.

The timings above include warm data and use the pack's
[observed shapes](../20270101-mi50-dsv41-decode12/p12-shapes.json).
The HTTP runs measure the combined effect. Operator percentages cannot
be added or used to estimate model throughput.

## Reproduce the checks

From the repository root, run the verifier to recalculate the
measurements from the archived data. It requires Python only.
The [GCC](p13f-gxx.log) and [Clang](p13f-clangxx.log) host runs
each cover 74 discovered tests and the extra programs below.
The [GCC expert tests](p13ex-gxx.log) and [Clang expert tests](p13ex-clangxx.log)
also exercise the selected and experimental modes.

```sh
res=docs/gfx906-results/20270101-mi50-dsv41-decode13
python3 -B "$res/server.py"
for cc in g++ clang++; do
  export CXX="$cc" UBSAN=1
  python3 -B -m unittest discover -s tools -p 'test_mi50*.py'
  for test in gemv12_check q8_proj_check post12_test expert13_check wait13_test; do
    python3 -B "tools/mi50_$test.py"
  done
  for mode in --gate --packed --selected; do
    python3 -B tools/mi50_expert13_check.py "$mode"
  done
done
```

For the selected kernels, use ROCm 10 with idle MI50s. Choose
device numbers for the host. The five generators below produce
the same HIP source as the final hardware tests, modulo line endings.
The other operator logs preserve development sweeps, including
intermediate variants that did not enter the engine.

```sh
tmp=$(mktemp -d)
python3 -B tools/mi50_att13.py --emit "$tmp/att13final.cu"
python3 -B tools/mi50_route13.py --emit "$tmp/route13.cu"
python3 -B tools/mi50_expert13.py --selected --emit "$tmp/expert13final.cu"
python3 -B tools/mi50_gemv13.py --selected --emit "$tmp/gemv13pick.cu"
python3 -B tools/mi50_wait13.py > "$tmp/wait13final.cu"
for op in att13final route13 expert13final gemv13pick wait13final; do
  flags=
  if [ "$op" = wait13final ]; then flags=-pthread; fi
  hipcc -O3 $flags -std=c++17 --offload-arch=gfx906 -x hip \
    -DSTRATA_USE_HIP=1 -DSTRATA_EXPERIMENTAL_GFX906=1 \
    -Iengine/include/strata/hip_compat -Iengine/include \
    -Iengine/src/dsv41_mi50 -Iengine/third_party/ggml \
    "$tmp/$op.cu" -o "$tmp/$op"
  for gpu in 1 2; do
    set -- "$gpu"
    if [ "$op" = gemv13pick ]; then set -- "$gpu" 7 24; fi
    HSA_FORCE_FINE_GRAIN_PCIE=1 "$tmp/$op" "$@"
  done
done
```

Use the [MI50 build recipe](../../../deploy/mi50/Dockerfile.dsv41-perf)
and the [environment settings](../../../deploy/mi50/dsv41-perf-env.json)
for the candidate. Start each deployment with an identical copy of
the frozen expert placement profile. Use the installed API's local
authentication on port 8095. Allow cooldown before each warm-up,
the 256-token series and the independent follow-up samples.

```sh
bench="$res/../20261231-mi50x4-v0247-dsv41-perf4/bench.py"
tag=p13control  # repeat with p13a on the candidate
python3 "$bench" --levels 8 --tokens 16 --repeat 1 > "$tmp/$tag-warm.jsonl"
python3 "$bench" --levels 1 2 4 8 --tokens 128 --repeat 5 > "$tmp/$tag-decode.jsonl"
python3 "$bench" --levels 1 8 --tokens 256 --repeat 3 > "$tmp/$tag-long.jsonl"
# Compare after both captures
for mode in decode long; do
  python3 tools/mi50_decode_compare.py "$tmp/p13control-$mode.jsonl" "$tmp/p13a-$mode.jsonl"
done
gaps="$res/../20270101-mi50-dsv41-decode12/gaps.py"
python3 "$gaps" --levels 2 --tokens 128 --repeat 1 > "$tmp/pair-warm.jsonl"
python3 "$gaps" --levels 2 --tokens 128 --repeat 16 > "$tmp/gaps.jsonl"
python3 "$gaps" --levels 8 --tokens 16 --repeat 1 > "$tmp/sustained-warm.jsonl"
python3 "$gaps" --levels 1 8 --tokens 512 --repeat 3 > "$tmp/sustained.jsonl"
```

The [arithmetic](../20261231-mi50x4-v0247-dsv41-perf9/p9check.py)
and [sampling](../20261231-mi50x4-v0247-dsv41-perf4/smoke.py)
scripts use the same local API. The prefill check calls
[Bench.run](../../../tools/mi50_prompt_batch.py) three times with
`["Tourmaline " + perf4_prompt(1, 0)]`. Use a new initial word if
this prefix is cached and verify the actual token counts.
