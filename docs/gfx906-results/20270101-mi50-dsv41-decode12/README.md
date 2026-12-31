# DeepSeek 1214 on four MI50s, 2027-01-01

## Final deployment · perf12b

On this server, perf12b reached **37.59 tokens/s** on one stream
and **192.45 tokens/s** in total for eight clients. The table
compares perf11a and perf12b on the installed 1214 IQ2_XS model.
It uses the same [protocol and control](#generation-over-http)
as the intermediate perf12a build below. The throughput column
uses wall time including time to first content.

| Output tokens | Clients | Decode before | Decode after | Total before | Total after | Total gain | Last TTFT before | Last TTFT after |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 1 | 33.20 | 37.59 | 33.15 | 37.52 | +13.16% | 35.5 ms | 32.3 ms |
| 128 | 2 | 32.94 | 37.46 | 65.18 | 74.09 | +13.66% | 70.5 ms | 63.3 ms |
| 128 | 4 | 30.57 | 34.50 | 119.13 | 134.31 | +12.74% | 142.4 ms | 127.3 ms |
| 128 | 8 | 22.36 | 25.08 | 171.52 | 192.45 | +12.20% | 282.8 ms | 253.7 ms |
| 256 | 1 | 32.44 | 36.81 | 32.42 | 36.78 | +13.44% | 37.1 ms | 33.1 ms |
| 256 | 8 | 21.78 | 24.40 | 170.75 | 191.24 | +12.01% | 282.8 ms | 252.4 ms |

At 128 tokens per answer, single-stream decode rose **13.20%**
and eight-client throughput rose **12.20%** relative to perf11a.
At 256 tokens the gains were **13.46%** and **12.01%**.
The second round of kernel changes alone added 1.68% and 2.32%
over perf12a at 128 tokens and 2.12% and 1.88% at 256 tokens.
Using decode for a single client and total rate for concurrent
clients, perf12b was faster than perf11a in all 26 groups and
faster than perf12a in 24. We kept every measured group, including
the slow [two-client trial on perf12a](#two-client-latency).

The follow-up engine at `9e898f52d` starts with all three
perf12a GPU settings and enables `DS4_MI50_Q8_PROJ=3` and
`DS4_MI50_SUB8=1`. The latter adapts the upstream strategy of
assigning eight lanes to a row. It restores the HIP order of
accumulation using four registers, then combines partial sums
in the same order as the earlier 32-lane kernel. It applies only
to wq_b and w2. Q8_0 uses a grid that covers exactly the rows
present in the combined projections. The [runtime record](p12b-runtime.json)
identifies the exact executable and initial profile. See the
[GPU measurements](#comparisons-outside-the-perf12a-engine)
for the kernel comparisons.

The [load log](p12blive.log) records 58 NVMe cooling pauses
before the model was ready. The highest observed readings were
67.85 °C and 95.85 °C for the two drive sensors. The highest
GPU junction reading in the 128-token test was 91 °C.
The [warm-up](p12b-warm.jsonl) produced the same eight
16-token responses with no cached tokens as in both earlier
tests. The [128-token runs](p12b-decode.jsonl) and the
[256-token runs](p12b-long.jsonl) matched both earlier builds
on all 102 response hashes, lengths and cache counts. The
same [arithmetic](p12b-check.jsonl) and [sampling checks](p12b-smoke.jsonl)
also matched. The [acceptance log](p12baccept.log) records
the installed launcher and engine checksums. The previous
container and startup files remain available for rollback.


The [fresh 2,547-token prompt](p12b-solo.jsonl) took 8.8255 s with zero cache
hits, or **288.60 tokens/s real prefill**. On the first
replay, the server restored 2,546 tokens and processed one new
token in 49.7 ms. The **effective rate of 51,247.48 tokens/s**
counts the entire prompt including cached tokens. The second
replay took 48.6 ms. All three answer hashes matched.
The [five previous prompts](p12b-replays.jsonl) also reproduced
their respective cached results, including the perf12a input.

The five main two-client runs on perf12b took 3.44–3.52 s and
returned 73.84 tokens/s over their combined wall time. We
then repeated the test with a dedicated [warm-up](p12b-pair-warm.jsonl)
and [16 more groups](p12b-gaps.jsonl) of 128 tokens per client.
All 32 measured answers matched the reference hashes and cache
counts. Throughput was 74.12 tokens/s by median and 74.14 tokens/s
over the combined wall time. No group exceeded 3.46 s.

The [client](gaps.py) recorded 4,032 intervals between successive
nonempty SSE fragments. A fragment may include multiple tokens.
The median interval was 26.55 ms, the 99th percentile was 46.71 ms
and the maximum was 54.08 ms. The [run log](p12bpairs.log)
records the group results. To reproduce, run the client once with
`--levels 2 --repeat 1` for warm-up and again with
`--levels 2 --repeat 16` for measurement.

## Generation over HTTP

### Intermediate deployment · perf12a

The perf12a build reached **36.97 tokens/s** on one stream and
**188.08 tokens/s** in total with eight clients. The gains were
11.33% and 9.66% over a fresh measurement of perf11a on the
same server. A second series with 256-token answers gave gains
of 11.11% and 9.94%. The rates below are medians, in output
tokens per second. Percentages use unrounded values.

| Output tokens | Clients | Decode before | Decode after | Total before | Total after | Total gain | Last TTFT before | Last TTFT after |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 1 | 33.20 | 36.97 | 33.15 | 36.90 | +11.29% | 35.5 ms | 32.9 ms |
| 128 | 2 | 32.94 | 36.49 | 65.18 | 72.19 | +10.75% | 70.5 ms | 64.7 ms |
| 128 | 4 | 30.57 | 34.05 | 119.13 | 132.51 | +11.23% | 142.4 ms | 130.6 ms |
| 128 | 8 | 22.36 | 24.62 | 171.52 | 188.08 | +9.66% | 282.8 ms | 259.0 ms |
| 256 | 1 | 32.44 | 36.05 | 32.42 | 36.02 | +11.10% | 37.1 ms | 33.2 ms |
| 256 | 8 | 21.78 | 23.95 | 170.75 | 187.72 | +9.94% | 282.8 ms | 257.4 ms |

One run starts all requests together. Decode divides the output
count minus one by the time from first to last nonempty content.
For multiple clients we take the median across streams in that run.
Total throughput divides all output tokens by elapsed time from
the first request to the last completion. Last TTFT is the longest
time to first content among the clients. The table shows medians
of these group metrics over five repetitions at 128 tokens and
three at 256.

The two [control](p12control-warm.jsonl) and [candidate](p12a-warm.jsonl)
warm-ups each returned eight matching 16-token answers with no
cache hits. Every measured request reused 35 or 36 prompt tokens
and evaluated one. The 75 pairs at 128 tokens
([control](p12control-decode.jsonl), [candidate](p12a-decode.jsonl))
and 27 at 256 tokens ([control](p12control-long.jsonl),
[candidate](p12a-long.jsonl)) matched in SHA-256, token counts,
cache state and finish reason. Each build generated 16,512 measured
tokens on eight fixed prompts. The control ran first. A brief
CPU compilation overlapped part of the 256-token single-client
control. Its median was 32.44 tokens/s, close to the [earlier
32.39 tokens/s](../20270101-mi50-dsv41-decode/README.md).
The results apply to the tested inputs, lengths and machine.

### Two-client latency

One group out of 26 ran slower on perf12a. In the 128-token
two-client series, repeat 1 took 11.39 s compared with 3.52–3.56 s
for the other four. First content still arrived in about 65 ms.
The engine recorded 11.35 s of prediction time. We kept the run.
Dividing all 1,280 output tokens by the sum of the five group
durations gives **50.10 tokens/s** for perf12a compared with
**65.16 tokens/s** for perf11a, despite the faster median.

We instrumented the same [streaming client](gaps.py) to measure
the interval between successive nonempty fragments. Two additional
series of 16 groups used two clients and 128 tokens per answer.
All 64 answers matched the reference hashes. In the [first
series](p12a-gaps.jsonl) the first group had two cold prompts
after the other tests. The initial checker expected all warm
requests and [reported a cache mismatch](p12a-diag.log). We kept
that group for the fragment timing analysis and ran a [second
series](p12a-pairs.jsonl) with the same warm cache counts as the
control. All 16 groups in that series [passed](p12pairs.log).

Across the 31 warm groups, throughput was 72.56 tokens/s by
median and 72.39 tokens/s over their combined wall time. The
slowest warm group finished in 3.61 s. Among all 8,064 intervals
in both series, the median was 27.18 ms, the 99th percentile was
48.12 ms and the maximum was 108.42 ms. A fragment may contain
more than one token. The original stall did not recur. Its cause
remains unknown. To reproduce, run `python3 "$res/gaps.py"`
twice and check the recorded cache counts before grouping results.

## Configuration

Both runs used DeepSeek-V4.1-Flash 1214 IQ2_XS, a 16-core EPYC
7302 with 16 CPU expert workers, four 32 GB MI50s and ROCm 10.
The [runtime record](p12a-runtime.json) lists the image, engine
digest, initial profile digest and tuning flags. The deployment
replaced the engine binary in the perf4 API image (v0.2.47).
The source tree already contained upstream commit `0ad1f3d24`.

We kept the same five routed experts per layer per token,
`DS4_CPIPE_K=auto`, prompt scheduling, eight 262,144-token
slots, vision and 32 GiB of SSD KV storage. Each engine started
from a separate copy of the same frozen placement profile.
10,641 of the 15,360 routed experts were in VRAM. All 4,719
others were copied into pinned RAM at load. The [tensor
summary](p12-shapes.json) records dimensions and formats from
the installed pack for the attention and shared-expert
projections. It contains no weights.

The [control log](p12base.log) and [candidate log](p12a-load.log)
record temperature samples. While loading, the supervisor paused
the container 102 times to let the NVMe drive cool. It observed
61.85 °C on the primary sensor and 93.85 °C on the secondary at
their peaks. The GPU junction peak during the 128-token series
was 92 °C on perf12a and 94 °C on perf11a. No driver, clock, fan
or thermal settings changed. The [acceptance log](p12accept.log)
records the installed image and launcher checksum. The previous
container, configuration and launcher were retained for rollback.

### Output checks

The [fresh 2,546-token prompt](p12a-solo.jsonl) took 8.8574 s
with zero cache hits, or **287.44 tokens/s real prefill**.
The first replay processed one new token in 50.5 ms after
restoring 2,545 tokens. Its **effective rate of 50,415.84
tokens/s** counts the whole prompt including cached tokens.
The second replay took 50.2 ms. All three answer hashes matched.

The [eight arithmetic checks](p12a-check.jsonl) and the [40
arithmetic, sampling and penalty checks](p12a-smoke.jsonl)
matched the prior build. The test driver reused the HTTP client
variable for a result dictionary and exited before submitting
the four older prompts. The load log retains the traceback with
local paths removed. We fixed the variable name and [resumed](p12resume.log)
just that step. All four [cached replies](p12a-replays.jsonl)
matched the previous input hashes, token counts, cache counts
and output hashes. These checks compare specific prompts and
cache states. They do not measure model quality in general.

## What changed in perf12a

The [engine](../../../engine/src/dsv41_mi50/) at `70b2a5075` targets
one or two tokens per decode window on gfx906. The four pipeline
stages each hold ten layers. Eight clients can therefore exercise
two-row kernels. A client count and a kernel row count mean
different things.

* `DS4_MI50_GEMV=3` selects wave64 Q5_K matrix-vector products for
  six projection shapes. Lanes share packed weight bits and scales.
  The decoder keeps the original reduction order and falls back
  for other shapes and devices. The [first](p12-gemv2-1.log) and
  [second](p12-gemv2-2.log) MI50 each ran 40 variants plus a
  reference on 12 inputs. In separate checks of the chosen dispatch
  on [GPU 1](p12-gemvsel-1.log) and [GPU 2](p12-gemvsel-2.log), time
  fell 14.11–21.62% for one row and 6.40–27.02% for two. Every
  compared output matched bit for bit. The standalone head test
  measures 16,384 of 129,280 output rows. HTTP requests use the full
  vocabulary.
* `DS4_MI50_HC_DECODE=1` runs normalization with the incoming
  coefficients alongside the projections for the next coefficients.
  One extra block shares the grid with 24 independent dot products.
  The last projection block runs the Sinkhorn iterations. One row
  took 11.04–11.05 µs instead of 24.39–24.51 µs. Two rows took
  13.77–13.78 µs instead of 26.92–27.00 µs. The separate final
  kernel in mode 2 took longer. Both [GPU 1](p12-hc4-1.log) and
  [GPU 2](p12-hc4-2.log) matched the old path on 40 inputs per
  shape, including one and twenty iterations. The [first version](p12-hc-1.log)
  rounded a product differently. Explicit fused multiply-adds fixed
  that discrepancy. The hc2 and hc3 logs preserve the intermediate
  comparisons.
* `DS4_MI50_HC_POST=1` combines the five expert partials, shared
  expert and CPU result with all four residual streams in the
  same kernel. It keeps the original CPU completion wait. Explicit
  rounding of the first product restored parity after two
  [failed](p12-post-1.log) [attempts](p12-post2-1.log). Mode 3
  uses 256 threads and four outputs per thread. It reduced time
  by 45.17–57.52% across the tested mailbox states. All 432
  candidate matrices per card matched on [GPU 1](p12-post3-1.log)
  and [GPU 2](p12-post3-2.log), including poisoned unused rows.
  Together the two fusions remove up to 120 launches over 40 layers.
* The [EPYC comparison](p12epyc-pair.log) used 16 workers and
  alternated the paired Q3_K path off, on, on, off, on, off, off,
  on. Each of six configurations checked complete CPU expert
  groups against ggml. Time changes ranged from −5.20% to +4.12%.
  The deployed profile leaves `DS4_Q3_PAIR` off.

The timings in this section measure individual operations. The
HTTP comparison measures the combined
effect including scheduling, synchronization, token sampling and
server overhead.

## Comparisons outside the perf12a engine

We isolated the two upstream Q5_K kernels from
[ds4_iq.cu](../../../engine/src/dsv41/ds4_iq.cu) and used the
fork's HIP compatibility layer to compile them for wave64. On
[GPU 1](p12-upstream12-1.log) and [GPU 2](p12-upstream12-2.log)
the original selection beat the new kernels in 2 of 12 cases on
each card. With two rows the original eight-lane reduction ran
27.32–27.42% faster on wq_b and 0.37–0.97% faster on w2.
All 12 forms differed from the HIP reference on each card.
The largest absolute difference was 0.00390625 in this fixture.
The extra eight-lane variants for the other shapes were slower.
This compares isolated kernels using the same inputs and does
not measure the complete upstream server.

We adapted the eight-lane approach by maintaining four independent
accumulators per output and combining them in the reference order.
The [first version](p12-sub8-1.log) passed for both wq_b and w2
on [both devices](p12-sub8-2.log). Rotating four registers in a
loop made the result faster. The final [GPU 1](p12-sub8rot-1.log)
and [GPU 2](p12-sub8rot-2.log) probes check three layouts against
the deployed GEMV kernel and the old HIP path. Every output bit
matched. With one row and 64 threads, wq_b took 21.49–21.72%
less time and w2 took 17.98–18.24% less. With two rows and 128
threads, savings were 37.59–37.61% and 20.55–21.31%.
The follow-up engine selects these paths with `DS4_MI50_SUB8=1`
inside the existing GEMV device and shape checks.

The [Q8_0 sweep on GPU 1](p12-q8proj-1.log) and
[GPU 2](p12-q8proj-2.log) covered 48 variants for each of six
cases. The installed model runs wq_a and wkv together in all
40 layers. The selected 256-thread variant stages the packed
weights in shared memory and unrolls five iterations. The
[actual dispatch on GPU 1](p12-q8selected-1.log) and
[GPU 2](p12-q8selected-2.log) saved 1.37–1.44 µs for one row
and 3.02–3.18 µs for two in the two-job case. That totals about
55–58 µs and 121–127 µs across 40 serial calls, before accounting
for overlap. The optional switch is `DS4_MI50_Q8_PROJ=3`.
It was absent from the perf12a build and enabled in perf12b.

We also tried bypassing the mapped CPU flag read for rows with
all five expert pointers present. This preserved the completion
wait. On [GPU 1](p12-resident2-1.log) and [GPU 2](p12-resident2-2.log),
all 1,062 cases matched per card. A fully resident pair saved
1.86–1.96 µs, while two mixed rows cost an extra 0.20–0.25 µs.
This stayed a standalone experiment.

## Reproduce the checks

From the repository root, verify the recorded data without a GPU.
The script also checks the previous release's output digests.

```sh
res=docs/gfx906-results/20270101-mi50-dsv41-decode12
python3 -B "$res/server.py"
```

For host tests on Linux with AVX2, use the compilers installed on
the test machine. This session ran both GCC and Clang.

```sh
tmp=$(mktemp -d)
for cc in g++ clang++; do
  CXX="$cc" UBSAN=1 python3 -B -m unittest discover -s tools -p 'test_mi50*.py'
  CXX="$cc" UBSAN=1 python3 -B tools/mi50_gemv12_check.py
  CXX="$cc" UBSAN=1 python3 -B tools/mi50_post12_test.py
  CXX="$cc" UBSAN=1 python3 -B tools/mi50_q8_proj_check.py
  "$cc" -std=c++17 -O3 -fsanitize=address,undefined -fno-sanitize-recover=all \
    -fno-omit-frame-pointer tools/mi50_cpu12_check.cpp -o "$tmp/pairs"
  "$tmp/pairs"
done
cmake -S engine -B "$tmp/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=OFF -DSTRATA_PORTABLE=ON \
  -DSTRATA_BUILD_DSV41=ON -DSTRATA_DSV41_MI50=ON \
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=ON
cmake --build "$tmp/build" --target ds4_gg_bench
taskset -c 0-15 sh tools/mi50_cpu12.sh "$tmp/build/ds4_gg_bench" 16 192 17 > "$tmp/pair.log" 2>&1
python3 tools/mi50_cpu12_report.py "$tmp/pair.log"
```

For the HIP probes, use ROCm 10 and idle MI50s. Choose device
indices for the local system. Both compile definitions are needed
for the gfx906 code paths. The selected projection probe performs
seven rounds of 24 calls. HC and post use 11 rounds of 256 calls
and nine rounds of 128 calls, respectively.

```sh
python3 tools/mi50_hc12.py > "$tmp/hc4.cu"
python3 tools/mi50_post12.py > "$tmp/post3.cu"
python3 tools/mi50_gemv12.py --emit "$tmp/gemv2.cu"
python3 tools/mi50_gemv12.py --selected --emit "$tmp/gemvsel.cu"
python3 tools/mi50_q8_proj.py --emit "$tmp/q8proj.cu"
python3 tools/mi50_q8_proj.py --selected --emit "$tmp/q8selected.cu"
python3 tools/mi50_upstream12.py --emit "$tmp/upstream12.cu"
python3 tools/mi50_post12_resident.py > "$tmp/resident2.cu"
python3 tools/mi50_sub8.py --emit "$tmp/sub8rot.cu"
for op in hc4 post3 gemv2 gemvsel q8proj q8selected upstream12 resident2 sub8rot; do
  hipcc -O3 -std=c++17 --offload-arch=gfx906 -x hip \
    -DSTRATA_USE_HIP=1 -DSTRATA_EXPERIMENTAL_GFX906=1 \
    -Iengine/include/strata/hip_compat -Iengine/include \
    -Iengine/src/dsv41_mi50 -Iengine/third_party/ggml \
    "$tmp/$op.cu" -o "$tmp/$op"
  for gpu in 1 2; do
    HSA_FORCE_FINE_GRAIN_PCIE=1 "$tmp/$op" "$gpu"
  done
done
```

For HTTP checks, use the [MI50 build recipe](../../../deploy/mi50/Dockerfile.dsv41-perf)
and the [environment settings](../../../deploy/mi50/dsv41-perf-env.json).
Start with identical copies of the initial expert profile. Use
[the same client](../20261231-mi50x4-v0247-dsv41-perf4/bench.py)
for each deployment, with local authentication and port 8095.
Let the cards cool before each warm-up and before the 256-token
series. The client requests streaming, temperature zero, seed 42
and no reasoning.

```sh
bench="$res/../20261231-mi50x4-v0247-dsv41-perf4/bench.py"
tag=p12control  # repeat with p12a and p12b after switching builds
python3 "$bench" --levels 8 --tokens 16 --repeat 1 > "$tmp/$tag-warm.jsonl"
python3 "$bench" --levels 1 2 4 8 --tokens 128 --repeat 5 > "$tmp/$tag-decode.jsonl"
# Cool down before the longer answers.
python3 "$bench" --levels 1 8 --tokens 256 --repeat 3 > "$tmp/$tag-long.jsonl"
# After both captures
for mode in decode long; do
  for build in p12a p12b; do
    python3 tools/mi50_decode_compare.py "$tmp/p12control-$mode.jsonl" "$tmp/$build-$mode.jsonl"
  done
done
```

The [arithmetic](../20261231-mi50x4-v0247-dsv41-perf9/p9check.py)
and [sampling](../20261231-mi50x4-v0247-dsv41-perf4/smoke.py)
scripts use the same local API. The long prompt check runs
`["Rhodonite " + perf4_prompt(1, 0)]` for perf12a and `["Chalcedony " + perf4_prompt(1, 0)]` for perf12b,
three times each with
[Bench.run](../../../tools/mi50_prompt_batch.py). Use a new initial
word if that prefix is already present in the KV store and verify
the cold request's cache count.
