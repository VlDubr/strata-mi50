# DeepSeek V4.1 Flash 1214 on four MI50s, 2026-12-30

The test used the installed `deepseek-v4.1-flash-1214-uncensored-iq2_xs` pack
on an AMD EPYC 7302 (16 cores, 32 hardware threads), 107 GiB of RAM, four
MI50 32 GB cards and ROCm 10.0. The fork at `35121c1d3` includes the upstream
v0.2.47 merge `8ea3c1a19` (upstream `03bfd7fa6`). The API and tokenizer still
come from the previously deployed v0.2.34 container.

## End-to-end service measurements

Each cell shows median per-request decode / median aggregate throughput
in tokens per second. The last column gives the largest time to first
content in the three runs on the deployed engine.

| Simultaneous requests | As found | Old image after restart | Deployed | Aggregate change vs restart | Max TTFT |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 21.47 / 21.48 | 23.98 / 23.97 | 26.77 / 26.74 | +11.6% | 0.04 s |
| 2 | 18.44 / 36.68 | 21.63 / 42.94 | 24.97 / 49.15 | +14.5% | 0.52 s |
| 4 | 14.29 / 56.37 | 16.74 / 65.98 | 21.38 / 83.72 | +26.9% | 1.04 s |
| 8 | 9.01 / 70.78 | 10.90 / 85.15 | 13.73 / 106.79 | +25.4% | 2.08 s |

[bench.py](bench.py) opens concurrent streaming HTTP requests on the host
loopback interface. The server reports 128 completion tokens per request.
The client starts with one 16-token warm-up, then runs three groups at each
of N=1, 2, 4 and 8. Prompts are different within each group. They repeat
between groups. Temperature is zero with seed 42. The benchmark asks for
no reasoning. The live server still honors client choices.

Per-request decode counts all but the first completion token over the time
from first to last non-empty content. The group statistic takes the median
across requests and then the median across runs. Aggregate counts all
completion tokens from the first request start through the last stream
close, including prompt time. This makes first use slower than reuse.
At N=8 the first group in the series reuses 140 prompt tokens across
the requests, subsequent groups reuse 281. This is a shared-prefix test,
so results may differ for eight long, fresh prompts.

Compare [base](base.jsonl), [control](control.jsonl) and [final](final.jsonl).
The second column of measurements controls for restarting the service.
The expert placement profile changes with use, including benchmark traffic.
Reloading the old image alone raised N=8 throughput from 70.78 to 85.15.
A comparison against the first run alone overstates the improvement.
Output hashes also changed between old-image restarts. The paired checks
below hold the placement profile fixed. The December 16 historical run
used 220 tokens at temperature 0.3 and a different set of prompts. The deployed run also had a 16-token launch check before
the common warm-up. Its [first response](launch-check.jsonl) includes
initial kernel startup.

## Prompt processing

On the running service, [the fresh prompt and its repeat](final_long.jsonl)
measured **295.3 new tokens/s** (3,401 tokens in 11.517 s, zero cached)
and **56,215 tokens/s effective** (3,400 cached, 60.5 ms total prompt
time). The initial [cold run](base_long.jsonl) reached 282.94 new tokens/s.
The additional [fresh prompt check](fresh_long.jsonl) changes the first
word of the input from "Read" to "Study".

The rate for a fresh prompt divides new tokens by server prompt time.
The warm effective rate divides the full prompt by that time, including
cached tokens. Only one token required computation on the repeat. Both
[control prompts](control_long.jsonl) already had 3,400 cached tokens.
The isolated [old engine](oldbalance_long.jsonl) and
[new engine](balance_long.jsonl) with the same placement processed
295.91 and 295.44 new tokens/s respectively. There is no measurable
cold prefill gain from the code changes alone in this sample.

## Where the gain came from

The following isolated trials used a read-only placement snapshot, the
same five experts per token, 16 CPU threads, 262,144-token context and eight
slots. Each trial warmed up with one short response. N=8 starts immediately
after N=1, so only 35 prompt tokens are reused on its first pass. The
repeat reuses 281. Listed solo values are individual decode observations.
The N=8 columns use aggregate throughput.

| Engine and settings | Solo runs | N=8 first | N=8 repeat |
| --- | ---: | ---: | ---: |
| [Upstream standalone](original.jsonl), original split | 23.41 | 44.76 | — |
| [New fork](combo.jsonl), original split | 25.32, 25.45 | 68.38 | 83.77 |
| [Old image](oldbalance.jsonl), balanced | 24.74, 24.86 | 75.21 | 97.07 |
| [New fork](balance.jsonl), balanced | 18.28, 26.49 | 78.04 | 102.22 |
| [New fork with DSpark](spark.jsonl), balanced | 26.61, 26.69 | 46.54 | 54.80 |

- **Placement.** Changing the split from 9/10/11/10 to 10/10/10/10,
  the prompt ring from 256 to 128 MiB and the attention slab from 1024
  to 768 increased VRAM residency from 10,573 to 10,645 of 15,360 experts.
  The CPU lane shrank from 54.8 to 53.9 GB. In the repeated single-stream
  sample it handled 31.5 of 200 routed picks per token, down from 36.4.
  Its work fell from about 13.0 to 11.2 ms per token. These times overlap
  GPU work. At eight streams the same CPU lane is shared by all requests.
  See [engine counters](diagnostics.txt).
- **CPU and GPU changes.** The balanced fork improved the first and repeat
  N=8 runs by 3.8% and 5.3% over the balanced old image. All 18 paired
  responses matched by SHA-256, including the slow first solo run. The two
  isolated solo trials alone cannot establish a stable speedup. The [earlier
  reload](reload.jsonl) and first new-engine trial at the original split
  also matched at N=1 and N=8. Never assume bitwise equality across
  different placements.
- **Upstream.** The original standalone engine used this pack and the
  fork's HIP compatibility headers for wave64. Its build used HIP Release
  and `DS4_AHEAD=0` at runtime. It lacked the fork's continuous pipeline,
  MFlashKV and 1214 non-BOS guard. Its HIP pin ceiling left 51.0 GiB
  pageable. Fresh [prefill](original_long.jsonl) reached 214.56 tok/s.
  One background compiler thread was still active and only one group
  ran at each concurrency. This comparison guides deployment and includes
  differences in hardware support and active features.
- **DSpark.** Loading the draft model left 5,474 experts on CPU instead
  of 4,715. On this pack the draft path disables the continuous pipeline.
  The small observed solo advantage cost nearly half the repeat aggregate
  rate. Keep `--dspark none` for concurrent service.
- **Operators.** IQ2_XXS is the gate/up format on 29 of 40 layers. The
  remaining layers use IQ2_XS or IQ2_S and all down projections use Q3_K.
  The upstream [IQ2_XXS AVX2 rows](dot-v2-16.txt) reached 36.6 vs 30.6 GB/s.
  The new [Q3_K four-row path](dot-v2-11.txt) reached 36.5 vs 38.0 GB/s
  and remains disabled. The [CPU sweep](expert-sweep.txt) tested 1, 8,
  12, 14, 16, 24 and 32 threads on a synthetic expert. The best observed
  setting was 16. The sweep used a 64-row test block during the draft
  model load. Its rates are operator measurements only.

## Deployment and verification

The installed profile retains `--tp 1 --threads on --parallel 8 --experts 5`,
`--max-context 262144 --prefill-chunk 768 --cpu-threads 16`,
`--mmap-experts off --no-expert-cache --ssd-cache 0 --vision on`,
the profile, the non-BOS routing guard and the 32 GiB file-backed MFlashKV
store. Six experts is the pack's full-quality setting. Five was the
pre-existing service setting. The changes leave weights, quantization,
context capacity and the API authentication policy unchanged.

Build from the repository root on the ROCm host with the previous image
available locally.

```sh
docker build --network=none --pull=false --build-arg BUILD_ID="$(git rev-parse --short=9 HEAD)" \
  -t strata-gfx906:0.2.47-mi50-dsv41-perf1 -f deploy/mi50/Dockerfile.dsv41-perf .
```

Merge the keys in [dsv41-perf-env.json](../../../deploy/mi50/dsv41-perf-env.json)
into the existing server configuration's `env` object. Keep
`DS4_COPY_PIN=1`, `DS4_COPY_PIN_RO=1`, `DS4_FAT_ROWS=24`,
`DS4_CPIPE_K=auto`, the SSD settings and the pack path. The Q8_K
activation and IQ2_XXS row implementations check ggml at first use.
The CPU gate/up block has 48 rows. The GPU waits for CPU results just
before combining the down projection. The sampler copies one cohort of
token IDs at a time and falls back to serial sampling for active penalties.
Request statistics and verbose kernel diagnostics were only enabled in
the lab. To roll back, stop the new service gracefully, restore the saved
configuration and launcher and start the previous container. Keep the
SSD store intact.

The deployed binary was compiled using the flags in the [build recipe](../../../deploy/mi50/Dockerfile.dsv41-perf)
and copied into a child of the previous image. The recipe passed Docker's
build check. The only difference in the eight performance source files after the build
was an encoding fix in a comment. The live binary SHA-256 is
`e20e52f325174b8e2e6f63c8632ac936a42e44f3bc0911d7125aa13614b4ed4c`.
The upstream comparison binary SHA-256 is
`33cfbb99c76154ff5a7c50d8fb867670749ae442f8223839829750b48cc66282`.

[Independent wave64 checks](wave64.txt) passed on all four cards.
[Slot, SSD, routing and IQ checks](gpu-checks.log) passed on HIP.
[The eight-sequence check](multi-check.log) used 56 prompt IDs
(0 followed by 1000 + 19i for i=0..54), ten generated tokens per
sequence and four pipeline cohorts. Both batched modes reproduced
all 72 comparable rows of solo logits exactly. The ID test used the
text-only engine. A separate [HTTP check](smoke.jsonl) produced eight
correct Russian arithmetic answers. All eight hashes repeated with
mixed temperatures and fixed seeds, both with and without penalties.
This is sampled validation. It does not evaluate general model quality,
image input or every possible context length.

The SSD slot identity includes the engine version. The new engine
rejected 15 old cache entries at startup (0.1.84 to 0.1.99). Their
metadata and SSD store were backed up before the transition. An earlier restart of the old service had already
rejected seven cache entries during its usual startup scan. Old
prefixes need a fresh prefill on the updated service. Keep the two
versions' cache files and metadata together with their own version.

Windows server tests passed (632 passed, 4 skipped), as did the
167 concurrency tests. The Linux setup suite ran 1,493 tests with
two skips and six failures or errors also reproduced on upstream
(GBK adapter output, Qwen4 GGUF and macOS). The broad repository
check was not green. Several Windows stages exceeded shortened
timeouts. All seven documentation checks passed on rerun.

To repeat the service test, run the following from this directory on an
idle model host. Override `--config` or `--port` when needed. The scripts
read credentials locally and store response hashes without answer text.

```sh
python3 bench.py --levels 1 --repeat 1 --tokens 16
python3 bench.py
python3 bench.py --long 280 --levels 1 --repeat 2 --tokens 64
python3 smoke.py
python3 report.py
```

[report.py](report.py) reads the archived runs. It checks lengths, aggregate
arithmetic, paired hashes and the smoke tests. Always check `cache_n` before using a prompt
measurement as a cold result.
