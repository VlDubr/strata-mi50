# DeepSeek-V4.1-Flash 1214 IQ2_XS on four MI50s · prefill and expert transfers

2026-12-31 · Strata v0.2.47 · engine 0.1.99 · ROCm 10.0

## Live service results

Compare the [previous deployment](p4control.jsonl) with [the selected build](p4live.jsonl) using the same inputs. Each new prompt had zero cached tokens. The aggregate divides the total number of new prompt tokens by the sum of their prompt-phase times.

| Input | Prompt tokens | Before, tokens/s | After, tokens/s | Change | Time to first content, seconds before / after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Notebook | 3,401 | 292.42 | 301.00 | +2.9% | 11.647 / 11.311 |
| Python | 3,052 | 258.88 | 270.07 | +4.3% | 11.801 / 11.313 |
| Report | 2,941 | 255.73 | 265.60 | +3.9% | 11.512 / 11.084 |
| Long notebook | 8,442 | 363.17 | 376.64 | +3.7% | 23.266 / 22.434 |
| **All fresh inputs** | **17,836** | **306.64** | **318.01** | **+3.7%** | |

Total prompt time went from 58.166 to 56.087 seconds. A repeat with 8,441 of 8,442 tokens cached took 58.7 ms for the prompt phase, or **143,816 tokens/s effective** including cached tokens. This measures warm acceptance. The five 32-token outputs, including the repeated request, matched their individual control hashes.

### Short requests

The [before](../20261231-mi50x4-v0247-dsv41-perf3/perf3.jsonl) and [after](p4decode.jsonl) tests each take the median of three streaming HTTP runs with 128 generated tokens per stream. The throughput includes the time spent on the prompt. Repeats can use cached prefixes. The per-stream rate counts tokens between the first and last content events. The 45 generated sequences matched their controls.

| Concurrent requests | Decode per stream, before / after | Aggregate tokens/s, before / after | Aggregate change |
| ---: | ---: | ---: | ---: |
| 1 | 29.60 / 29.48 | 29.57 / 29.45 | -0.4% |
| 2 | 28.54 / 28.50 | 56.49 / 56.48 | -0.0% |
| 4 | 24.10 / 24.25 | 94.49 / 95.01 | +0.6% |
| 8 | 16.97 / 17.21 | 131.42 / 133.18 | +1.3% |

One short solo run after the long repeat took 17.00 seconds, or 7.49 tokens/s during generation. The next two gave 29.48 and 29.50 tokens/s. The median above includes the outlier. [A second sequence](p4retry.jsonl) with [a different opening word](p4retry.py) gave 29.43, 29.43 and 29.45 tokens/s after another fresh 8,442-token prompt and its cached repeat. The stall did not recur. Its cause is unknown.

### Simultaneous fresh prompts

[Additional test](p4parallel.jsonl) with [different first words](p4parallel.py), zero cached tokens and 32 generated tokens per request. The input rate here uses the whole batch wall time through the last output, including queueing and decode. The previous service has no corresponding long concurrent baseline.

| Concurrent requests | Total fresh tokens | Wall time, s | Fresh tokens per wall second | Maximum time to first content, s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2,543 | 10.52 | 241.65 | 9.30 |
| 2 | 5,088 | 20.02 | 254.13 | 18.75 |
| 8 | 20,349 | 78.60 | 258.88 | 76.63 |

All [40 smoke test rows](p4smoke.jsonl) passed the arithmetic and sampler checks. All three live test sets used the same saved profile as the isolated tests at startup. The server has its own new 32 GiB SSD cache. The previous cache, launcher, configuration, profile and stopped container remain available for rollback.

## Isolated transfer measurements

The instrumented baseline and the selected build use the same calibration and the same four fresh requests. The last column counts weight copies in the selected build. GB is decimal.

| Input | Prompt tokens | Baseline GB | Direct GB | Reduction | Copies |
| --- | ---: | ---: | ---: | ---: | ---: |
| Notebook | 3,401 | 59.814 | 45.005 | 24.76% | 3,913 |
| Python | 3,052 | 53.610 | 45.713 | 14.73% | 3,976 |
| Report | 2,941 | 62.623 | 52.499 | 16.17% | 4,568 |
| Long notebook | 8,442 | 123.701 | 67.606 | 45.35% | 5,872 |
| **Total** | **17,836** | **299.748** | **210.823** | **29.67%** | **18,329** |

[Original counters](p4base-counters.log) show 78,276 copies. [The direct implementation](p4full-counters.log) cut that count by 76.6%. It recorded 11,945 local hits and restored all 4,182 borrowed slots. The 40-slot setting requires an additional 18,255,052,800 bytes (17.0 GiB) of pinned host memory and the same amount of startup device-to-host traffic. The service had about 30 GiB of host memory available after loading. The four cards kept the same 10,643 resident experts. There is no extra expert allocation in VRAM.

| Trial | Four fresh prompts, seconds | Expert GB | Notes |
| --- | ---: | ---: | --- |
| [Instrumented reference](p4base.jsonl) | 59.575 | 299.75 | New settings off |
| [24 slots](p4reuse.jsonl) | 58.535 | 232.75 | Coalesced copies, earlier scheduling, sparse combine and ring reuse |
| [24 slots and specialized kernels](p4fast.jsonl) | 56.882 | 232.75 | Both new projection paths on |
| [40 slots and direct reads](p4full.jsonl) | 56.571 | 210.82 | Direct addressing, asynchronous final restores and no unused warm-up readback |

The first run included 13.604 s for the 3,401-token input versus 11.631 s on the already running control. The difference between the two fastest trials was only 0.31 s. The selected trial reduced traffic on every input and spent the least time in total. The 24-slot variant needed 10.2 GiB of additional pinned memory. It is an alternative for systems with less RAM. The two fastest trials differ in more than one setting, so the timings do not isolate the effect of the slot count.

## Remaining constraint

[Physical GPU activity](p4util.jsonl) was [sampled](p4util.py) about four times per second over each complete concurrent batch, including decode. A single 2,543-token input used four chunks across the four pipeline stages. Mean activity across the cards was 55.4% for one request, 57.6% for two and 57.1% for eight. All eight streams waited about 76.63 seconds for their first content. With the default [admission path](../../../engine/src/dsv41_mi50/ds4_main.cpp#L2541), the engine reads a whole prompt at a time. The optional read-in-pieces policy also runs one prompt piece at a time. At 768 rows and four stages, its default 3,072-token piece would cover each 2,543–2,544-token input. It was left off. In such a short pipeline, filling and draining the stages can leave cards idle. Aggregate activity also includes synchronization and other overhead. A busy percentage does not distinguish compute from memory stalls. The large drop in transferred bytes produced a smaller improvement in prompt time. This test does not establish a hardware ceiling. Changing the chunk split can change the per-expert arithmetic path and the order in which contributions are added.

## What changed

The deployment keeps the v0.2.47 MI50 fork, ROCm 10.0, four MI50 32 GB cards, EPYC 7302, 16 CPU workers, 768-token maximum chunk, 262,144-token context per conversation, vision, 32 GiB MFlashKV and eight parallel slots. The model still uses five routed experts per token per layer, the existing service setting. The full model default is six. No changes were made to weights, quantization, sampling or the placement profile used at startup. The profile is private to the server.

- `DS4_MI50_PROMPT=3` specializes the IQ2_XXS and IQ2_XS gate/up and Q3_K down projections for 1–16 rows. The kernel unpacks each sub-block once for a group of rows. `DS4_MI50_TILES=3` changes the input gather and LDS layout for the FP32 tiles. It retains the order of the FMAs. The server still uses its existing FP16 GEMM path at 24 or more rows when available.
- `DS4_PROMPT_COALESCE=1` transfers contiguous pinned weights in one copy. `DS4_PROMPT_OVERLAP=1` waits for the row bounds instead of waiting for all shared-expert GEMMs before the host schedules transfers. `DS4_PROMPT_SPARSE=1` visits only selected rows for small sets. One row owns all updates to a token in the set and follows the original pick order.
- `DS4_PROMPT_REUSE` sets the number of resident slots per layer eligible to hold streamed experts between chunks. The loader saves the originals once in pinned RAM. The implementation uses the static four-card GGUF path with one NUMA part, compatible layouts and sufficient memory. It keeps at least 12 GiB available at allocation time. With fewer than four chunks, layer-major scheduling or a skipped layer range, this cache stays inactive.
- A free slot can receive a new expert if at least two more chunks remain. Repeated selections raise its priority. A resident expert reclaims its original slot before use. The normal and cancellation paths drain GPU work and restore any remaining weights before decode. A failed drain or restore blocks further use of that engine instance.
- `DS4_PROMPT_DIRECT=1` adds a compact device address array to a batch only when it needs cached weights. Both projections and the busy-expert GEMMs can read the original slots. The batch boundaries, virtual slots and summation order stay the same. The older version uses device-to-device copies through the ring.
- The profiler now uses the upstream 16-stage sample buffer with a bounds check. The previous six entries could not hold all prompt stage indices. The trial counters use `DS4_FLOW_STATS=1`. Production disables the trial logging.

## How to check the measurements

Run `python verify.py` in this directory. It compares all five request and result hashes against the [live control](p4control.jsonl), sums the byte counters for all four cards including restores, and checks generation against [the previous release](../20261231-mi50x4-v0247-dsv41-perf3/perf3.jsonl). It also checks the operator and smoke test logs.

[The prompt generator](prefill4.py) sends two repetitive inputs, a code sample and a measurement report at temperature zero, then repeats the long input. It requests 32 output tokens each time. Run it beside [bench.py](bench.py) with `--config` pointing to the local service configuration and `--port` pointing to the HTTP endpoint. The script reads credentials at runtime. Start with empty slots for these inputs. Use `python bench.py --levels 1 2 4 8 --repeat 3` for the 128-token test and [smoke.py](smoke.py) for the arithmetic and sampler checks.

Each isolated engine starts from the same read-only copy of the balanced expert profile with a separate empty slot directory. A short 16-token warm-up precedes the measured prompts. The first long input can still incur initial kernel setup. Compare live service against live service for latency. The isolated baseline had a slower first input. Do not mix its timing with the live control. The controls and trials are sequential single measurements of each distinct fresh prompt. They are sensitive to load, input distribution and first-use overhead.

The transfer metric counts host-to-device expert payloads in the prompt flow and all borrowed-slot restores. It excludes unrelated activations, routing metadata, local device copies, one-time model startup and decode. The same 4,717 expert weights occupy 53.9 GB on the CPU side in each trial. The count of logical experts streamed still includes local hits. Use the byte counter to measure actual weight copies.

## Operator and recovery checks

The [initial run](p4reg-gpu.log) and [final run](p4gpu.log) each use the four physical GPUs in turn. On each card `ds4_iq_test --bench-mi50-prompt --dump` records 24 reference buffers with both kernel flags off. Run `--cmp` with flag pairs (3,0), (0,3) and (3,3). Each run covers both IQ2 formats, Q3_K, empty experts, odd counts and maximum rows 4, 8, 16, 17, 32 and 65. The final executable also repeats each operator with a device address table and an intentionally unusable fallback stride. Each run passed 288 reference comparisons and 28 sparse combine cases across the four boards. The [real tokenizer test](p4tokenizer.log) passed on the server.

The cancellation test closes a streaming socket seven seconds into a separate 8,441-token request, waits for the service to drain, and generates 128 tokens on one and eight streams. Compare [the ring copy variant](p4fast-disconnect.json) with [the direct variant](p4full-disconnect.json). Output hashes after disconnect matched the prior deployment on the sampled requests. These comparisons do not establish full-logit equality on arbitrary inputs. [Executable checksums](p4builds.sha256) identify the three builds. The [live engine checksum and settings](p4runtime.json) and [startup counters](p4startup.log) confirm the tested image, resident slot counts and pinned shadow. The engine sources come from commit `faf136643`. The two vendor files in the server build tree differed only in trailing whitespace.

The focused Windows test run covered the parallel service, 1214 pack, restore points, speed indicators and thinking batches. It passed 119 tests and 40 subtests. The pack-tokenizer test was skipped there and passed separately in the deployed software environment. This round did not repeat the [broader suite with known failures](../20261231-mi50x4-v0247-dsv41-perf3/README.md).
