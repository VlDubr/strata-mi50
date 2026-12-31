# DeepSeek 1214 decode trials, 2027-01-01

## Service on four MI50s

On 2027-01-01 we compared the installed perf10f engine with
perf11a over local HTTP on port 8095. Both used the same 1214
IQ2_XS model, five routed experts per layer per token, 16 CPU
workers, the same initial expert profile, eight slots and a
persistent 32 GiB KV store. The [runtime record](p11a-runtime.json)
lists the image, engine and profile digests and tuning parameters.
The deployment reused the v0.2.47 perf4 API image and replaced
only the engine binary. The live configuration also selects the
new kernels and a separate writable copy of the startup profile.
The service retained vision, the short-request scheduler and
automatic pipeline grouping.

The [acceptance log](p11accept.log) records the binary and installed
launcher checksums. The previous container, launcher and configuration
remain available for rollback. No driver, clock, fan or thermal
settings changed.

| Tokens | Clients | Decode before | Decode after | Total before | Total after | Total gain | Last TTFT before | Last TTFT after |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 1 | 32.34 | 33.30 | 32.30 | 33.25 | +2.94% | 36.4 ms | 35.1 ms |
| 128 | 2 | 32.09 | 33.01 | 63.48 | 65.33 | +2.91% | 73.1 ms | 70.1 ms |
| 128 | 4 | 29.92 | 30.54 | 116.56 | 119.00 | +2.09% | 146.5 ms | 141.5 ms |
| 128 | 8 | 21.88 | 22.36 | 167.89 | 171.67 | +2.25% | 289.8 ms | 282.8 ms |
| 256 | 1 | 31.63 | 32.39 | 31.61 | 32.37 | +2.40% | 37.5 ms | 36.3 ms |
| 256 | 8 | 21.36 | 21.75 | 167.39 | 170.46 | +1.84% | 290.7 ms | 283.0 ms |

All rates are output tokens per second. Each group reports
the median per-stream decode rate, the sum of output tokens
divided by elapsed time from earliest request to last completion,
and the longest wait for a first nonempty fragment (TTFT).
Decode divides the output count minus one by the time between
first and last nonempty content. The table gives the median of
each group metric across five runs for 128 tokens and three for 256.
The throughput gain uses unrounded medians.

The [control](p11control-warm.jsonl) and [candidate](p11a-warm.jsonl)
warm-ups had eight matching 16-token answers with no cache hits.
All measured prompts reused 35 or 36 tokens and processed one
new token. The 75 pairs at 128 tokens ([before](p11control-decode.jsonl),
[after](p11a-decode.jsonl)) and 27 pairs at 256 tokens
([before](p11control-long.jsonl), [after](p11a-long.jsonl))
matched in output SHA-256, token usage and cache counts. These
are 16,512 generated tokens per build across eight fixed prompts.
The control ran before the candidate. Timing variation is visible at four
clients, where one of the five runs was slower.

On a fresh 2,546-token prompt, the engine processed all 2,546
new tokens in 8.8575 s with zero cache hits. This gives
**287.44 tokens/s real prefill**. On replay it reused
2,545 tokens and processed 1 new token in 53.7 ms. The
**effective rate of 47,411.55 tokens/s** counts the whole prompt
including cached tokens. The fresh and cached output hashes differed.

The first check required a fresh and a restored prompt to give the
same answer. The Tamarind pair failed that check. We retained both
records and tested the two paths separately. The [three additional
Tamarind reads](p11repeat.jsonl) matched the original cached result.
Three [Heliotrope reads](p11paired.jsonl) all hit the persistent
cache and matched the [perf10f replay](../20261231-mi50x4-v0247-dsv41-perf10/p10-solo.jsonl)
on the same input. The first request in both additional files is
labelled `solo` and reports an unexpected cache count. Both were
already cached and are counted here only as replays.

Two other fresh prompts ([Pistachio](p11fresh1.jsonl) and
[Watermelon](p11fresh2.jsonl)) each matched two cached replays.
A full prompt and a one-row restoration can use different final
token windows. An earlier [perf9 test](../20261231-mi50x4-v0247-dsv41-perf9/README.md)
also saw different hashes across those paths. No fresh perf10f
record exists for Tamarind, so the cause of this difference is
unresolved. We required matching hashes across builds for equal
cache states and stable hashes within repeated cached reads.
All 48 arithmetic, sampling and penalty outputs also matched the
[previous smoke](../20261231-mi50x4-v0247-dsv41-perf10/p10-smoke.jsonl)
and [arithmetic](../20261231-mi50x4-v0247-dsv41-perf10/p10-check.jsonl)
records.

See the [fresh prompt and replay](p11a-solo.jsonl),
[eight streamed arithmetic checks](p11a-check.jsonl) and
[40 nonstreaming checks](p11a-smoke.jsonl). Both seeded sampling
and penalty runs repeated the same eight answer hashes. These
checks cover the test prompts only. They do not measure model
quality. The [control](p11control.log) and [longer control](p11longcontrol.log)
logs record GPU temperatures. The [deployment](p11alive.log) and
[follow-up](p11postwait.log) logs show startup, cooldowns and
the two candidate runs. NVMe temperature protection paused loading
64 times. The control and candidate ran with unchanged thermal limits.

## EPYC and MI50 measurements

We tested the 1214 IQ2_XS pack on the same EPYC 7302, 107 GiB of RAM
and four 32 GB gfx906 cards as [perf10f](../20261231-mi50x4-v0247-dsv41-perf10/README.md).
The candidate uses engine sources at `7cf5f067a`, with upstream through
v0.2.48, a v0.2.47 API image and ROCm 10.0. The pack contains 29 IQ2_XXS,
eight IQ2_XS and three IQ2_S gate/up layers. Its down projection is Q3_K.

The [first CPU run](p11epyc.log) used 16 workers across all 32 logical
CPUs. The [second](p11pinned.log) limited the container to CPUs 0–15,
the core set used by the engine's workers. The pinned log contains
a stray status line in the CPU name. All 96 timing records are
intact. Both compared synthetic
groups of one, two or four experts with one or two tokens per expert.
Each timed pass checked every result bit against ggml. There were
96 group measurements per run. In the second run, time per IQ2_XS
group fell 4.3–21.1% with the upstream AVX2 rows and per-entry
quantization. IQ2_XXS ranged from 7.5% faster to 0.7% slower.
The [CPU response test](p11sum-final.log) used ordinary host RAM.

On the same EPYC, the [one-worker run](p11single.log) pinned the
benchmark to CPU 0. Across the six shapes per format, median time
per IQ2_XXS group fell by 1.15–2.65% and IQ2_XS by 21.81–27.77%.
Each mode used four runs of seven timed passes. These are isolated
CPU measurements. The one-client HTTP result still uses all 16
CPU workers and four GPUs.

The GPU tests ran on one idle card at a time. Both cards used wave64.
The [first](p11-wave.log) and [second](p11b-wave.log) trials screened
the number of threads, loop unrolling and scheduling barriers. The
[Q3_K tests on GPU 1](p11-quad.log) and [GPU 2](p11b-quad.log) compared
four-lane loads with the existing packed-weight path. We then timed
the actual selected kernels against the original kernels on
[GPU 1](p11-production.log) and [GPU 2](p11b-production.log). Each
variant had to match every output and guard word before timing.
These are median operator times over seven rounds of 48 launches.

| Operator | Tokens | Groups | Reduction in time across both cards |
| --- | ---: | ---: | ---: |
| IQ2_XXS gate/up | 1 | 5 | 2.33–4.02% |
| IQ2_XXS gate/up | 2 | 7 or 9 | 0.87–2.16% |
| IQ2_XS gate/up | 2 | 7 or 9 | 4.56–5.93% |
| Q3_K down | 1 or 2 | 5, 7 or 9 | 16.77–18.41% |

We also tested unrolling the Q3_K loop by two, four or five with
128 and 256 threads. [GPU 1](p11-unroll.log) and [GPU 2](p11b-unroll.log)
each ran nine rounds of 64 launches. The fastest unrolled variant
per shape changed time by −0.49% to +0.01% relative to the selected
kernel. The preferred setting varied across cards and shapes. We
kept the 128-thread loop without unrolling.

The [first mailbox test](p11-publish.log) and [second mailbox test](p11b-publish.log)
read the request as soon as the CPU saw the expected sequence number,
before HIP stream synchronization. All 768 comparisons passed. With
one token and a CPU assignment, fusion cut the median from about
28.6 to 26.7 µs. With two tokens and CPU assignments, the fused path
took 31.3–35.3 µs against 28.5–28.6 µs. We retained the separate
launch for pairs. Run [server.py](server.py) to check the records.

## Development host

These tests use synthetic IQ2_XXS gate and up weights, Q3_K down
weights and Q8_K activations. The CPU was a Ryzen 7 9800X3D under
Ubuntu on WSL with eight visible cores. The MI50 service uses an EPYC
7302. The tests cover CPU operators and offline HIP compilation. They
do not establish new generation rates for the service.

## Time per CPU expert group

The [one-worker](p11-lane-one.log) and [eight-worker](p11-lane-final.log)
trials use the engine's persistent CPU pool. Each group runs gate, up,
SwiGLU, hidden activation quantization and down. The input activation
is already quantized. The test rotates over 17 or 34 experts, dropping
a partial group at the end of each pass. It uses 48 gate rows and 64
down rows per job. Each entry is one expert and the tokens routed to
it. A worker count measures CPU parallelism. Tokens per expert do not
measure concurrent client requests.

| Workers | Tokens per expert | Entries | Control µs | AVX2 only µs | Selected µs | Time change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 1072.83 | 1039.70 | 1039.70 | −3.09% |
| 1 | 1 | 2 | 2131.69 | 2076.21 | 2066.27 | −3.07% |
| 1 | 2 | 1 | 1528.44 | 1495.29 | 1495.29 | −2.17% |
| 1 | 2 | 2 | 3075.74 | 3005.21 | 2983.13 | −3.01% |
| 8 | 1 | 1 | 181.48 | 178.31 | 178.31 | −1.75% |
| 8 | 1 | 2 | 354.79 | 344.22 | 334.28 | −5.78% |
| 8 | 1 | 4 | 694.01 | 680.13 | 665.38 | −4.13% |
| 8 | 1 | 8 | 1366.31 | 1331.43 | 1322.60 | −3.20% |
| 8 | 2 | 1 | 218.67 | 215.19 | 215.19 | −1.59% |
| 8 | 2 | 2 | 425.68 | 420.66 | 407.26 | −4.33% |
| 8 | 2 | 4 | 836.44 | 822.15 | 806.06 | −3.63% |
| 8 | 2 | 8 | 1650.75 | 1625.60 | 1601.20 | −3.00% |

GCC 15.2 built the Release benchmark. Each number is the median
of four runs. Each run takes the median of 13 or 31 measured passes
after warm-up. The two schedules alternate within each run. The
kernel order is 0, 1, 1, 0, 1, 0, 0, 1. The selected column uses the
new kernel with the split schedule for one entry and per-entry
quantization for two or more. Each timed pass checks all the final
rows against ggml. [An exploratory run](p11-lane.log) used only two
runs per mode and showed higher variance during development.

The separate bulk test creates new threads per phase and uses the
best time of each run. The first single-token implementation gave
−1.54% at [256 MB](p11-host-performance.log) and +0.89% at
[768 MB](p11-host-large.log) in eight-worker bandwidth. With the
final one- and two-token code the medians rose by 5.74% and 3.28%
in [22-expert](p11-256-final.log) and [68-expert](p11-768-final.log)
runs. The one-worker increases were 2.88% and 3.35%. These are
indicative results on this host. The short trials vary between runs.

The 1214 pack also uses IQ2_XS. The upstream AVX2 implementation
reduced split-schedule time by 9.3–24.9% across the [one-worker](p11-xs-1.log)
and [eight-worker](p11-xs-8.log) trials and their repeats
([one](p11-xs-confirm-1.log), [eight](p11-xs-confirm-8.log)).
For three to six tokens, time fell by 7.2–26.8% with
[one](p11-xs-wide-1.log) or [eight](p11-xs-wide-8.log) workers.
The opt-in selector `DS4_QUANT_ROWS=16,17` adds IQ2_XS up to six
tokens. Larger groups retain the old dispatch. The [GCC](p11-xs-check.log)
and [Clang](p11-xs-check-clang.log) trials cover both gate types,
six configuration values and group sizes from 1 to 64 including
both sides of the cutoff.

The [response reduction](p11-lanesum.log) used ordinary host RAM.
It completed 29–65% faster in 128 comparisons across four compiler
configurations. These are sub-microsecond savings for some shapes.
The previous [tiled loop](p11-lanesum-tile.log) slowed down for
five or more experts with GCC. The selected version specializes
all one to eight picks. [Ten builds](p11-lanesum-check.log) each
checked 384 mixed windows, signed zero, contraction and fallbacks.

## Runtime controls

The new paths require explicit settings. A build with the previous
service environment keeps its original kernel selection.

- `DS4_QUANT_ROWS=16,17` adds upstream IQ2_XS rows to the existing
  IQ2_XXS setting. A value of `17` selects XS alone. At seven tokens
  per expert the previous dispatcher switches to wide rows, so XS
  keeps that dispatcher from seven onward. See the [GCC](p11-xs-check.log)
  and [Clang](p11-xs-check-clang.log) checks through 64 tokens and
  the [one-worker](p11-xs-confirm-1.log) and [eight-worker](p11-xs-confirm-8.log)
  confirmations.
- `DS4_MI50_DECODE=3` with `DS4_MI50_IQ=3` selects the measured
  GPU variants on gfx906. Bit 1 selects four-lane Q3_K loads with
  128 threads. Bit 2 selects the IQ2 gate kernels with 256 threads
  for XXS or 512 for paired XS. Single-token XS remains unchanged.

- `DS4_XXS_ZEN2` selects 5120-wide IQ2_XXS rows for one or two tokens.
  The two-token path shares grid lookups, signs and scales. Both
  paths must match the linked ggml dot bit for bit at first use.
- `DS4_IQ_PIPELINE` lets the worker that finishes an expert's gate
  rows quantize its output. Down jobs can then start without waiting
  for other experts. One NUMA node, 2–16 entries and 5120 × 2304
  IQ2_XXS or IQ2_XS with Q3_K down are required. Separate phases
  remain in use for profiling or more workers than hardware threads.
  The benchmark can force either schedule to study these limits.
  The [GCC](p11-host-check.log) and [Clang](p11-clang-check.log)
  stress checks include deliberate oversubscription at 16 workers.
- `DS4_MI50_LANE_SUM` accumulates CPU expert contributions in slot
  order and writes each response element once. It requires the
  experimental HIP build, AVX2 and normal floating-point semantics.
- `DS4_MI50_DIRECT_PRE` writes the next attention coefficients in
  place after the current attention has consumed them. MTP and
  sublayer dumps keep the copy.
- `DS4_MI50_DIRECT_MULTI` transfers up to four compressed KV or
  index segments through the existing mapped staging area without
  a local gather or scatter copy. The slot acknowledgements stay in place.
- `DS4_MI50_FUSE_PUBLISH` combines routing and CPU request publication
  in one block for one row of 384 experts. All mapped-memory writers
  fence before the sequence number changes. The device probe can
  also exercise two rows.

The last three controls also require a real gfx906 device and a
non-GLM GGUF pack. Clang 21 compiled the changed HIP units and
the mailbox probe for gfx906 with local HIP 7.1 development files.
[Assembly metadata](p11-gfx906-asm.log) from the screening build
covers three router kernels and 130 expert test specializations,
all wave64 without register spills. The two fused routing kernels
use 3,268 and 6,408 bytes of shared memory.

## Reproduce

Run from the repository root on Linux. Use a fresh output directory.
[verify.py](verify.py) checks the archived timings and counts. The
thread sanitizer also ran the synthetic pipeline callbacks with
eight workers and both completion modes.

```sh
res="$PWD/docs/gfx906-results/20270101-mi50-dsv41-decode"
python3 "$res/verify.py"
for cc in g++ clang++; do
  CXX="$cc" UBSAN=1 python3 -B -m unittest discover -s tools -p 'test_mi50*.py'
done
tmp=$(mktemp -d)
cmake -S engine -B "$tmp/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=OFF -DSTRATA_PORTABLE=ON \
  -DSTRATA_BUILD_DSV41=ON -DSTRATA_DSV41_MI50=ON \
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=ON
cmake --build "$tmp/build" --target ds4_gg_bench
(cd "$tmp" && WORKERS=8 sh "$res/cpu.sh" "$tmp/build/ds4_gg_bench")
# On the EPYC host, with its CPU numbering and worker count
taskset -c 0 sh "$res/epyc.sh" "$tmp/build/ds4_gg_bench" 1 7
sh "$res/epyc.sh" "$tmp/build/ds4_gg_bench" 16 13
taskset -c 0-15 sh "$res/epyc.sh" "$tmp/build/ds4_gg_bench" 16 21
for cc in clang++ g++; do
  "$cc" -std=c++17 -O3 tools/mi50_lane_sum.cpp -o "$tmp/reduce"
  DS4_MI50_LANE_SUM=1 "$tmp/reduce" --bench
done
```

On an idle gfx906 device, use the HIP build of the updated engine
and the actual device number. Set `OBJ` to the directory containing
its kernel object. The mailbox probe checks the response **before**
stream synchronization. The CPU replay cannot verify PCIe visibility.

```sh
hipcc -O3 -std=c++17 --offload-arch=gfx906 -Iengine/src/dsv41_mi50 \
  -Iengine/include/strata/hip_compat -c tools/mi50_publish_hip.cpp -o "$tmp/publish.o"
hipcc --offload-arch=gfx906 "$tmp/publish.o" "$OBJ/ds4_kernels.cu.o" -o "$tmp/publish"
"$tmp/publish" 0
python3 tools/mi50_gpu11_tune.py --root . --device 0 --samples 7 --launches 48
python3 tools/mi50_gpu11_tune.py --root . --device 0 --quad --samples 7 --launches 48
python3 tools/mi50_gpu11_tune.py --root . --device 0 --quad --samples 9 --launches 64
```

For service acceptance, keep the same model, initial expert profile,
eight slots, CPU affinity and 32 GiB persistent SSD KV store. Cool
the cards before each series. Begin with a warm-up, then run all
four concurrency levels in order. Let the cards cool before the
longer output test. Run the same sequence on each engine. Compare
only matching requests, hashes, usage and cache counts. The client
uses temperature zero, seed 42, streaming and no reasoning.

The [arithmetic check](../20261231-mi50x4-v0247-dsv41-perf9/p9check.py)
uses the local tools directory on `PYTHONPATH`. The [sampling and
penalty check](../20261231-mi50x4-v0247-dsv41-perf4/smoke.py) runs after
the long prompt. For that prompt, pass `["Tamarind " + perf4_prompt(1, 0)]`
to `Bench.run` in [mi50_prompt_batch.py](../../../tools/mi50_prompt_batch.py)
twice, using the parallel mode. Choose a fresh prefix when rerunning
on a store that has already seen this prompt and verify zero cache hits.

```sh
bench="$res/../20261231-mi50x4-v0247-dsv41-perf4/bench.py"
tag=p11control  # use p11a for the second build
python3 "$bench" --levels 8 --tokens 16 --repeat 1 > "$tmp/$tag-warm.jsonl"
python3 "$bench" --levels 1 2 4 8 --tokens 128 --repeat 5 > "$tmp/$tag-decode.jsonl"
# Cool down again before the long series.
python3 "$bench" --levels 1 8 --tokens 256 --repeat 3 > "$tmp/$tag-long.jsonl"
# After both captures, compare each series.
for mode in decode long; do
  python3 tools/mi50_decode_compare.py "$tmp/p11control-$mode.jsonl" "$tmp/p11a-$mode.jsonl"
done
# Verify the archived results without running the engine.
python3 -B "$res/server.py"
```
