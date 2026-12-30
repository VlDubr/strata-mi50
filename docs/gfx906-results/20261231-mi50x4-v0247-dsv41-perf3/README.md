# DeepSeek-V4.1-Flash 1214 on four MI50s · expert placement and decode kernels

2026-12-31 · 4× MI50 32 GB, EPYC 7302, ROCm 10.0. Compare the [service at the start of this round](v1control.jsonl) with the [deployed service](perf3.jsonl). The model and five routed experts per layer stayed the same. All rates below are tokens/s.

| Concurrent requests | Decode per stream, before / after | Total throughput, before / after | Total change |
| ---: | ---: | ---: | ---: |
| 1 | 26.93 / 29.60 | 26.88 / **29.57** | +10.0% |
| 2 | 24.63 / 28.54 | 48.86 / **56.49** | +15.6% |
| 4 | 21.19 / 24.10 | 83.13 / **94.49** | +13.7% |
| 8 | 13.61 / 16.97 | 105.48 / **131.42** | +24.6% |

The [second set](v1hold.jsonl) requests answers in Russian. [The live run](perf3_hold.jsonl) increased solo decode from 28.30 to 31.63 and N=8 aggregate from 135.57 to 157.89. The results depend on the prompt distribution and KV reuse.

[Fresh prefill and cache reuse](perf3_long.jsonl) measured **288.75 new tokens/s** (11778.2 ms for 3,401 tokens, zero cached) and **61,169 tokens/s effective** (55.6 ms for 3,401 tokens including 3,400 cached). Warm acceptance counts the repeated prefix. The [first-round measurement](../20261230-mi50x4-v0247-dsv41/final_long.jsonl) was 295.3 new tokens/s. The later test changed the first word from Read to Scan to avoid a saved prefix. No speedup was observed for fresh prefill.

## Paired trials

| Build and placement | Main solo decode | Main N=8 first / repeat | Russian solo decode | Russian N=8 first / repeat | Both suites |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Previous build, calibrated](resident.jsonl) | 28.12 | 93.96 / 130.39 | [29.39](resident_hold.jsonl) | 103.96 / 150.84 | 53.698 s |
| [New kernels, calibrated](kernels.jsonl) | 28.53 | 94.49 / 130.69 | [30.01](kernels_hold.jsonl) | 104.10 / 151.49 | 53.269 s |
| [New kernels, cost planner](cost.jsonl) | 28.50 | 95.44 / 132.44 | [28.19](cost_hold.jsonl) | 104.01 / 150.27 | 53.680 s |
| [Alternate Q3_K, calibrated](tiled.jsonl) | 28.56 | 92.11 / 125.87 | [31.34](tiled_hold.jsonl) | 104.82 / 152.41 | 53.347 s |

Rates are tokens/s. Solo is the median of two observations. N=8 uses
the group wall clock. The last column sums the eight timed short runs
and excludes model loading, warm-up and the long prompts. The small
differences in the last column do not establish a statistically significant
winner. The previous build with calibrated placement already accounts for
most of the improvement. The chosen build performed well on both workloads.

- **Kernel changes.** The previous build, the first optimized build and the alternate
  Q3_K build with the same placement matched on 38 responses each, including the
  long prompt and its repeat. The CPU lane used the same route counts.
  The 3,401-token cold prefill times for the previous and first optimized builds were 11.745 and 11.772 s. There is
  no cold prefill improvement from these changes in this test.
- **Cost planner.** `DS4_PLACE_COST=1` maximizes expected CPU dot time saved
  at the actual byte budget of each group. It enumerates up to three
  slot sizes after reserving the mandatory per-layer floors. Throughputs
  come from the [prior EPYC operator measurements](../20261230-mi50x4-v0247-dsv41/README.md).
  The prediction fell from 2.522 to 2.504 ms/token. There were 4,726
  experts in RAM versus 4,717 with the original allocator. The observed
  tradeoff between the two suites did not justify enabling this flag.
- **Alternate Q3_K.** The [second GPU run](gpu-alt.log) used global loads,
  branchless unpacking and DPP lane exchanges in the [alternate kernel](tiled.patch).
  Median Q3_K down times for five experts fell from 124.25 to 83.59 µs
  for one token and from 188.97 to 135.71 µs for two. The [engine counters](diagnostics-tiled.log)
  show the same number of CPU picks, but CPU time on the warm main
  N=8 test rose from 6.06 to 6.49 s. The Q3_K change alone did not win.
  The two isolated runs are insufficient to attribute that CPU variation
  to a GPU instruction change.

The patches in this record apply individually to `db5c10a58` using
`git apply --unidiff-zero`. The [combined patch](gate.patch) matches the header in `83c339bc6`
apart from an introductory comment and line endings. The standalone Q3_K
variant is retained only for comparison.

### Combined GPU changes

The [last operator comparison](gpu-gate.log) repeats the original and
first optimized variants on each card before measuring combined IQ2 and
Q3_K changes. The [combined patch](gate.patch) issues independent loads
before the first wait and uses DPP for exchanges that fit inside each
16-lane row. The original cross-row exchange remains. Both logical
32-lane groups in a physical wave stay independent. All eight buffer
comparisons passed on each card for both optimized variants.

| Gate/up, five experts | Original | First | Combined |
| --- | ---: | ---: | ---: |
| IQ2_XXS, one token | 96.78 µs | 78.08 µs | 63.13 µs |
| IQ2_XXS, two tokens | 147.38 µs | 138.56 µs | 109.61 µs |
| IQ2_XS, one token | 98.78 µs | 84.86 µs | 67.77 µs |
| IQ2_XS, two tokens | 150.63 µs | 152.72 µs | 121.31 µs |

The full HTTP comparison used matching profile snapshots with separate
counter files. Both builds used the same SSD store. Only the two long
prefixes were kept at the restart. The second test substituted Scan for
Read at the start of the [long prompt](gate_long.py) to measure a new
prefill.

### Which build stayed online

Compare the [first deployment](deployment.log) and [combined deployment](deployment4.log).
The [main](perf2.jsonl) and [Russian](perf2_hold.jsonl) trials on perf2
and their [main](perf3.jsonl) and [Russian](perf3_hold.jsonl) counterparts
on perf3 matched all 72 short answer hashes. On the main suite the combined
kernels raised solo decode from 28.55 to 29.60 and N=8 aggregate from 129.51
to 131.42. On the Russian suite the corresponding figures were 30.15 to
31.63 and 150.73 to 157.89. The sum of the 12 repeated group times across
both suites fell from 67.073 to 65.098 seconds (2.9%). The [perf2 long run](perf2_long.jsonl)
measured 289.82 new tokens/s and the [perf3 long run](perf3_long.jsonl)
measured 288.75. The comparison used one fresh long prompt per build.

The rollout required matching hashes, no drop larger than 1.5% in any
short workload median (solo decode or aggregate for concurrent requests)
and at least 0.5% less total time on the repeats. The combined build passed
these checks and the smoke tests. For the first N=8 group, the main suite
improved from 90.18 at the start of this round to 109.66, and the Russian
suite from 95.26 to 107.90. These groups had four and seven entirely new
prompts respectively.

### Slow four-request group

The first N=4 perf3 group reached only 58.98 tokens/s, down from 81.12 on
perf2 and 72.94 on the control. Its maximum time to first content was
1.00 s versus 0.99 s on perf2. Decode slowed to 16.55 per stream.
The following two groups reached 95.18 and 94.49 in total with four
cached prefixes. The slow group is included in the three-run median.

To repeat the transition, [fill the eight slots](transition.py) with the
second workload and prime two of the four main inputs. All [five checks](transition.jsonl)
had the same prompt reuse counts (35, 35, 0, 0) and the same output hashes
as the slow group. Total speed ranged from 82.18 to 82.87, with a median
of 82.38. The original slowdown did not recur. Its cause is unknown.
These five extra groups are excluded from the comparison tables.

### Longer generations on unseen inputs

A separate [512-token run](sustained.jsonl) used [nine new topics](sustained.py).
None of the prompts reused any tokens. Solo decode reached 29.98 tokens/s
and the entire request averaged 29.18 tokens/s. The eight concurrent requests
completed 4,096 tokens at 117.30 tokens/s in total. Median decode was 16.39
per stream and the longest wait for first content was 3.73 seconds. This is
one run on the deployed build, outside the paired comparison.

The [8,441-token test](length_study.jsonl) used a fresh first word and
700 repetitions of the notebook line. New prefill took 23.081 seconds
(365.71 new tokens/s). Acceptance with 8,440 reused tokens took 59.1 ms
(142,826 tokens/s effective). This test illustrates the effect of input
length. It uses a different prompt from the earlier historical tests.

The [instrumented kernel trial](diagnostics.log) split the 3,401-token input
into five chunks. The four GPUs streamed 8.7, 19.8, 16.3 and 13.1 GB of
expert data from host RAM. The counters reported zero expert file reads.
The new one- and two-token kernels target decode. These timings do not
separate the costs of DMA, attention and the chunked matrix operations.

## Isolating placement from code

All trials used DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO IQ2_XS, five routed
experts per layer, 40 layers, 384 experts per layer and the same GGUF files.
The pack's full setting is six. Five was the service setting before this work.
The router, guard, context limit of 262,144 tokens per conversation, vision,
16 CPU threads, queue of eight slots and 32 GiB file-backed SSD cache stayed
enabled as before. Each MI50 32 GB handled ten layers on ROCm 10.0. The host
has one EPYC 7302. The HTTP wrapper is v0.2.34, the pack engine is based on
Strata v0.2.47, engine 0.1.99.

The initial live [main run](v1control.jsonl) used one, two, four and eight
requests, in that order. The [second workload](v1hold.jsonl) asks for Russian
lectures on separate topics and uses one and eight. Each stage has three
128-token runs. The client counts the entire group from the first request
to the last completed response. Decode measures the interval from first to
last content event using 127 token intervals. The median for a group of
requests uses the median stream. A fresh group generally takes longer.
The same topics at smaller concurrency can prime a subset of its prompts.
In the main suite the initial control had a fresh first solo prompt. The
new builds had already seen that prompt in a 16-token check. For each of
the two repeats the three runs reused the same tokens. In the first N=8
group, four main prompts and one Russian prompt had a cached prefix in
every build.

In the isolated trials the server loaded the same read-only counter file
and used a separate empty slot directory in each run. After one 16-token
warm-up, each workload ran twice at N=1 and twice at N=8. Both workloads
started at N=1. The first N=8 request group had only one repeated prefix.
Use the second pass to compare sustained throughput. All trials ended with
a fresh 3,401-token input and a repeat of that input. A 64-token answer
followed each input. A repeat can produce a different answer because a
cached prefix and a new chunked prefill take different paths. Compare the
same cache state across builds.

### Calibration

The previous counter file represented 5,374,900 routed tokens per layer.
Its in-sample estimate of six CPU picks per 200 was too optimistic for
these requests. The [older instrumented run](../20261230-mi50x4-v0247-dsv41/diagnostics.txt)
measured 31.5 in the warm N=1 test and 32.5 in a warm N=8 group.
The [new instrumented runs](diagnostics.log) show 20.6 and 21.5 with
the balanced profile. The CPU lane took 6.05 s in the 1,024-token
resident group, compared with about 9.12 s in the older run.
Request statistics record global changes at completion. Divide 172.1
picks per 1,600 by eight for that group. Do not average it with the
zero entries from the other seven completions.

1. Save a private counter snapshot before the benchmarks and another
   immediately before [calibration](training.py). The four groups of eight
   new prompts cover English and Russian, programming, science, mathematics
   and writing. [All 32 responses](training.log) reached 256 tokens each.
   The four deltas contain 9,006 routed tokens including prompts. Each
   layer saw exactly five picks per token. No benchmark delta was used to
   train the profile.
2. [Leave one group out](calibrate.py), fit on the other three and repeat
   for all four groups. Normalize separately within each layer. The
   [best tested mixture](calibrate.log) used 90% calibration data and 10%
   from the older 1214 seed. Only the first 40 trunk rows of the 43-row
   seed entered this calculation. Its average estimate was 13.20 CPU
   picks per 200 on held-out groups, versus 29.84 with the prior live
   profile. The test on the old counts alone showed a regression risk.
3. [Minimize the worse of the two estimates](balance_profile.py) over
   historical weights spaced five percentage points apart. The selected
   [balance](balance_profile.log) uses 15% prior live traffic, 8.5% 1214
   seed and 76.5% new calibration data. It predicts 13.27 on held-out
   traffic and 13.15 on historical traffic. These numbers estimate
   expert counts. They are not measurements of generation speed.
4. [Screen](split_candidates.py) all 85 contiguous splits with 8 to 12
   layers per card. The [first eight](split_candidates.log) rank by
   estimated CPU work using the [layer formats](types.txt), rounded VRAM
   budgets and a 250 MB allowance per additional layer. The fastest
   estimate kept 10/10/10/10. The DMA estimate assumes independent
   samples and excludes speculative transfers. The live GPU allocator
   uses each device's measured free space.

All snapshots stay on the model host. The scripts use private files in
their working directory. To reproduce the calibration on that host,
copy the original counter file to `profile-v1.bin`, then take a fresh
`profile-beforetrain.bin` after measuring the control. Use an idle server
with a writable counter file. Run `training.py`, `calibrate.py`,
`balance_profile.py` and `split_candidates.py` in order. The first script
assumes the original pack and counter paths and sends 32 requests. The
last three work offline. Put the result in a new file beside the old one.
Changing CPU versus GPU residency can change answers. CPU activations
use Q8_K scales over 256 elements, while the GPU uses 32. Preserve the
old profile and its matched SSD cache for rollback.

### Placement after a restart

The current process keeps its placement as it accumulates counters.
The [offline audit](audit_profile.py) compared private snapshots taken
before and after the acceptance tests and the five N=4 repeats. This was
before the extra 512-token and long-input checks. It used the same
rounded budgets as the calibration. It makes no changes to the service.

The [audit](audit_profile.log) covered 20,490 new routed tokens.
Reloading those counters would replace about 235 GPU experts. The estimate
on historical counts would move from 13.15 to 13.34 CPU picks per 200.
The initial deployment traded a higher historical estimate (6.00 to 13.15)
for fewer CPU picks on the separate control workload (25.10 to 16.00).
The on-restart estimate for the benchmarks is biased because they have
entered the live counters. It is not a forecast of the next user's speed.
Run `python3 audit_profile.py --current profile-after-perf3.bin` with
the retained snapshots on the host. A later live counter file will give
different results.

The [final audit](audit_final.log) after the two additional benchmarks
used `--current profile-final-perf3.bin`. It covered 33,997 routed tokens.
It predicts 393 replacements and 13.51 historical CPU picks per 200
on the next load. This is a projection from counts at a specific time.
The 10,643 GPU experts loaded in this session stayed in place.

### Kernels and tests

The production-sized [GPU test](../../../engine/tests/dsv41/iq_expert_test.cpp)
uses 5,120 input columns, 2,304 inner columns, five experts per token
and both shared and unshared experts at two tokens. It checks untouched
slots and finite outputs. The down projection takes separate fixed Q8
inputs. The test times five sets of 100 launches after ten warm-ups.
[Four boards](gpu3.log) each ran modes 3, 2, 1 and 0 against a mode 0
reference, with zero differing buffers in all 16 comparisons. In this first variant, median
IQ2_XXS gate/up time at one token fell from 96.55 to 77.76 microseconds.
IQ2_XS fell from 98.77 to 84.68. At two tokens the XXS kernel gained
about 6% and the XS kernel took about 1% longer. The pack has 29 XXS,
eight XS and three S layers. S gate/up uses the original kernel.

The [CPU test](cpu3.log) compared Q3_K down projection with ggml on
258,584 rows per run. All results matched bit for bit. The AVX2 variant
sped up a single thread, but the paired 16-thread runs showed no clear
benefit. `DS4_Q3_ZEN2` stays off. The complete expert tests cover
IQ2_XXS, IQ2_XS and IQ2_S with Q3_K down on the EPYC. Publishing a batch
completion once per worker reduces the number of atomic updates. The
[two CPU tests](cpu-checks.log) exercise 16,384 batches per mode and
compare 516 budget and layer combinations against exhaustive search.
The service thread also reuses its scratch list. With the dynamic
expert cache off, it stops recording an unbounded list of CPU misses
and unused heat counts. The per-expert profile counters still work.

To check the GPU operators, use the HIP build from the [build recipe](../../../deploy/mi50/Dockerfile.dsv41-perf).
Select one card at a time with `ROCR_VISIBLE_DEVICES`. Use a fresh
temporary directory for the reference file.

```sh
cmake --build "$build" --target ds4_pool_test ds4_placement_test ds4_lane_bench ds4_gg_bench ds4_iq_test
"$build/ds4_placement_test"
for b in 0 1; do DS4_POOL_BATCH_DONE=$b "$build/ds4_pool_test"; done
export DS4_WIN_NE=2
DS4_MI50_IQ=0 "$build/ds4_iq_test" --bench-mi50 --dump "$tmp/iq.bin"
for m in 3 2 1 0; do DS4_MI50_IQ=$m "$build/ds4_iq_test" --bench-mi50 --cmp "$tmp/iq.bin"; done
```

## Deployment and repeat checks

The live engine adds the [combined kernel change](gate.patch) to `db5c10a58`. The [build recipe](../../../deploy/mi50/Dockerfile.dsv41-perf)
targets real gfx906 with the experimental switch on. The server used an
incremental Release build and copied its executable into a child of the
previous local image. The 13 files in the first engine change matched the server source after
line-ending normalization. The final header differs from the tested variant
only in comments. The executable
SHA-256 is `017d490a2e62a54812bfa7c6726caa14bd68503bafc453f844d3d285f713a837`.

Use [the environment overrides](../../../deploy/mi50/dsv41-perf-env.json) with
the pack configuration from the [previous deployment](../20261230-mi50x4-v0247-dsv41/README.md).
`DS4_MI50_IQ=3` selects both specializations (1 gate/up only, 2 down only,
0 original). `DS4_POOL_BATCH_DONE=1` selects per-worker completion.
The [launcher](../../../deploy/mi50/run-dsv41.sh) uses
`strata-gfx906:0.2.47-mi50-dsv41-perf3`. Set `--expert-profile` to the new
`expert-profile-perf3.bin` inside the pack. For the first change in placement,
start with a new SSD store and slot directory. The combined build reused
`mflashkv-dsv41-1214-iq2_xs-perf2.bin` and
`ds4-slots-1214-iq2_xs-perf2` from the preceding deployment, because
the initial placement was identical. The running service continues to accumulate
expert counts, so the placement can change at the next restart. The
read-only snapshots in the lab avoid that change. A separate private
copy of the initial counters is stored beside the live profile under
`expert-profile-perf3.initial.bin`. Use a new writable copy to reproduce
the tested start state. To roll back, gracefully
stop the new container, restore the former launcher and config, and run the
previous image with its original counter file, SSD store and slot directory.

The [eight-sequence test](multi-check4.log) compares text logits at 72
positions for both batch and continuous K=4 pipeline modes.
The [HTTP smoke test](perf3_smoke.jsonl) checks eight arithmetic answers in
Russian plus repeat sampling with fixed seeds, mixed temperatures and
penalties. These are sample checks. They do not measure general model
quality or test image inputs or the full context limit.

Run the following commands on an idle authenticated
model host. Work in a fresh directory with copies of the scripts to keep
all captured results intact. The scripts obtain credentials locally and
retain response hashes, timing and token counts. For a cold prefill
measurement, confirm
`cache_n == 0` on the first long request.

```sh
python3 bench.py --levels 1 --repeat 1 --tokens 16
python3 bench.py --levels 1 2 4 8 --repeat 3
python3 holdout.py --levels 1 8 --repeat 3
python3 gate_long.py --long 280 --tokens 64 --levels 1 --repeat 2
python3 smoke.py
python3 transition.py
python3 sustained.py
sed 's/Read the entire notebook/Study the entire notebook/' bench.py > length_study.py
python3 length_study.py --long 700 --levels 1 --repeat 2 --tokens 64
```

Run `python3 report.py` in the archive directory to check the captured
data with [report.py](report.py). It does not need a running model.

### Additional validation

The first focused Windows HTTP run passed 119 tests and 40 subtests,
with one skip. It covered DSV4.1, restore points, speed and batching.
The separate DeepSeek parallel and picture suites passed 51 tests and
two subtests. The first Linux unittest run passed 110 with 10 skips.
The standalone pool and placement tests also passed with ASan and UBSan.
The broader Windows `tools/check --only py-serve` run took 22m55s.
Of 3,982 tests, 3,797 passed, 88 failed and 97 were skipped. Failures
included an unexpected response code and a temporary log file held
open at cleanup. The wrapper and its tests are unchanged from the
control commit `f0501906a`. The broader suite is not green.

An additional Linux run of eight wrapper modules ran 69 tests with 53
passes, five failures, seven errors and four skips. The failures involved
the HTTP response code and resume progress. The slot allocation test
doubles lacked `slot_prompt` and resume workers reported missing `proc`.
These tests run without the MI50 model. The seven documentation checks
passed. The GPU and server evidence covers only the cases listed above.
