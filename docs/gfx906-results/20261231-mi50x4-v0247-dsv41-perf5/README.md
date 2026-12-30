# Concurrent prompts on four MI50s with DeepSeek-V4.1-Flash 1214 IQ2_XS

2026-12-31 · Strata v0.2.47 · engine 0.1.99 · ROCm 10.0

## Selected service

[The running engine](p5runtime.json) uses perf5c from `ba4a22896`. The [launcher](../../../deploy/mi50/run-dsv41.sh) and [environment](../../../deploy/mi50/dsv41-perf-env.json) enable the scheduler. The server keeps its existing SSD store and slot directory. The previous container is stopped and retained for rollback. The configuration, startup profile and launcher have backups. Test-only counters are off.

[Short decode probes](p5cdecode.jsonl) used three repetitions per concurrency level. For each run, the per-stream measure divides 127 tokens by the interval from first to last content and takes the median across streams. Aggregate throughput divides all generated tokens by the wall time including prompt processing. The table gives medians across the three runs. All 45 response hashes matched the [previous service](../20261231-mi50x4-v0247-dsv41-perf4/p4decode.jsonl). Repeats can reuse cached prefixes.

| Concurrent requests | Decode per stream, tokens/s | Aggregate tokens/s |
| ---: | ---: | ---: |
| 1 | 29.55 | 29.52 |
| 2 | 28.51 | 56.42 |
| 4 | 24.06 | 94.34 |
| 8 | 17.11 | 132.20 |

[The live prompt test](p5live.jsonl) used different first words from the comparison trials. One fresh input of 2,545 tokens took 9.3444 s in the prompt phase for **272.36 new tokens/s real prefill**. With 2,544 tokens reused, the repeat took 56.9 ms for **44,728 tokens/s effective** including cached tokens. This measures warm acceptance. Only one token required computation on replay.

| Live group | Fresh tokens | Wall time, s | Slowest first content, s | Fresh tokens per wall second |
| --- | ---: | ---: | ---: | ---: |
| Eight, run 1 | 20,363 | 50.54 | 48.66 | 402.93 |
| Eight, run 2 | 20,365 | 55.49 | 53.51 | 367.03 |
| Eight, run 3 | 20,361 | 57.75 | 55.82 | 352.58 |
| 16 clients | 4,737 | 20.21 | 18.51 | 234.37 |

The three eight-request runs had medians of 55.49 s through the last response, 53.51 s until the slowest first content and 367.03 fresh input tokens per wall second. HTTP [admission times](p5arrival.jsonl) spanned 29.4, 40.8 and 46.2 ms in the three runs. [The sampler](p5arrival.py) reads admission events from the HTTP service. These timestamps precede the command writes to the engine. All 16 clients in the last run completed in 20.21 s using the same eight engine slots. Fresh and cached response hashes differed for the solo prompt and five of the eight repeated streams. After 16 unrelated requests and the disconnect test, [a second replay](p5again.jsonl) of those same nine inputs matched every first replay hash and cached count. [That check](p5again.py) tests output stability after slot replacement. A CPU build ran at the same time, so we exclude the second replay from timing comparisons.

## Comparisons with identical prompts

### Multiple chunks per request

The [perf4 service](../20261231-mi50x4-v0247-dsv41-perf4/p4parallel.jsonl) read a complete prompt at a time. [perf5](p5parallel.jsonl) first combined prompts of at least 768 tokens in the pipeline. [perf5b](p5bparallel.jsonl) also kept some streamed experts between prompts. [perf5c](p5cparallel.jsonl) lowered the minimum to 96 tokens, added a stop check between chunks and kept the existing policy for expert reuse inside each prompt. The total inputs at concurrency 1, 2 and 8 were 2,543, 5,088 and 20,349 tokens. All were uncached. Each stream generated 32 tokens.

| Build | Requests | Seconds to last response | Slowest first content, s | Fresh input tokens per wall second | Mean GPU busy |
| --- | ---: | ---: | ---: | ---: | ---: |
| perf4 | 1 | 10.52 | 9.30 | 241.65 | 55.4% |
| perf5c | 1 | 10.61 | 9.40 | 239.60 | 54.6% |
| perf4 | 2 | 20.02 | 18.75 | 254.13 | 57.6% |
| perf5c | 2 | 15.97 | 14.71 | 318.60 | 72.8% |
| perf4 | 8 | 78.60 | 76.63 | 258.88 | 57.1% |
| perf5 | 8 | 50.92 | 49.00 | 399.61 | 87.5% |
| perf5b | 8 | 51.61 | 49.66 | 394.30 | 87.9% |
| perf5c | 8 | 56.73 | 54.79 | 358.69 | 80.5% |

The [perf5c log](p5c-counters.log) shows two groups of four with 10,174 and 10,175 tokens. Four streams received first content at about 27 s. The remaining four had to wait until about 55 s. Both earlier trials took all eight in one group. An HTTP burst does not guarantee that all eight prompts reach the engine within the same 50 ms window. Request preparation, writes to the engine and slot saves all take time. The split alone does not establish a regression in the GPU workers. The lone request took 90 ms longer than on perf4. No speedup is claimed for a single long input.

### Single-chunk and mixed prompts

[perf5](p5sizes.jsonl) groups only inputs of at least 768 tokens. The [perf5c trial](p5csizes.jsonl) uses the engine's existing flow threshold of 96 tokens. It preserves the window path for shorter inputs. The first three groups each contain eight distinct prompts of the stated length. The mixed group contains four requests with 100, 300, 600 and 1,500 tokens. All fresh inputs had zero cached tokens. The two tables in this report use different controls because perf5 had already changed the handling of longer prompts.

| Input per request | Wall seconds before / after | Speedup | Slowest first content in seconds before / after |
| --- | ---: | ---: | ---: |
| 128 tokens | 13.50 / 5.93 | 2.27× | 11.76 / 4.18 |
| 384 tokens | 27.78 / 10.75 | 2.58× | 25.87 / 8.89 |
| 700 tokens | 44.84 / 17.36 | 2.58× | 42.80 / 15.42 |
| Mixed | 17.38 / 11.21 | 1.55× | 15.97 / 9.78 |
| Mixed replay | 1.61 / 1.62 | 0.99× | 0.18 / 0.20 |

All 32 response hashes, lengths, finish reasons and cached counts matched the corresponding reference. The mixed replay reads only the last token of each request and stays on the existing path. Its latency changed by 12 ms for the group.

### Expert transfers

| Long prompts | [Normal reuse](p5c-counters.log), GB | [Cross-prompt reuse](p5b-counters.log), GB | Copies before / after |
| --- | ---: | ---: | ---: |
| Two | 70.360 | 57.383 | 6,134 / 5,002 |
| Four mixed | 129.812 | 108.845 | 11,298 / 9,467 |
| Eight | 281.867 | 186.696 | 24,563 / 16,246 |

For eight requests the normal count totals both groups of four. It includes 12,244 local hits and 6,825 restored slots. The single group with cross-prompt reuse had 17,801 hits and restored all 4,065 borrowed slots. The reduction in transferred expert payload was 33.76% in decimal GB. Timing comparisons use the [first scheduler](p5-counters.log) as the control because it also grouped all eight. Across two, eight and four mixed prompts, time went from 90.01 to 90.43 s. The measured saving in traffic gave no consistent latency advantage. The deployed settings leave cross-prompt reuse off. They retain the existing 40 resident slots per layer for reuse between chunks and their 17.0 GiB pinned copy in host RAM.

### Slot independence, reuse and cancellation

For perf5c, 62 completed streams matched the corresponding reference outputs. This includes 32 size tests, 11 long simultaneous requests, 15 stress responses and four disconnect or recovery responses. The [serial control](p5serial.jsonl) ran on perf4. The [perf5c stress test](p5cstress.jsonl) finished four different inputs with 7,995 tokens in 23.13 s versus 47.28 s when sent serially. The same prompts took 1.64 s on replay and their follow-ups took 2.41 s. Comparisons against a serial client include the effect of concurrent decode.

Two of four mixed stress responses and one of four mixed size responses changed between the first read and replay, also on the corresponding control. Replay reuses all but one token and processes the last token on a different arithmetic path. We compare fresh to fresh, replay to replay and follow-up to follow-up. We do not assume that a warm turn is bit-identical to a cold turn.

- A client dropped a 2,278-token request. The first stage skipped all three chunks of that row. Both other requests completed. Retrying the dropped prompt read it from position zero and matched the control.
- The [second test](p5ccut.jsonl) gave a 4,237-token request a 20 ms lead and cut the stream after two seconds. All four clients were active. The engine log shows a standalone read stopped after 7.96 s and a separate group of three surviving prompts. Their responses and the clean retry matched [the serial run](p5cutref.jsonl). This case exercised a stop inside the single-prompt path. The CPU regression test also checks a partially dispatched row in a batch.
- After each disconnect suite the isolated engine generated 128 tokens on [one and eight streams](p5c-decode.jsonl). Those hashes matched perf4. The [live smoke test](p5csmoke.jsonl) covers 40 responses including repeated sampling and penalty checks.

### Live disconnect during prefill

In [a separate run](p5drop.jsonl) the [client](p5drop.py) closed the 5,558-token request after 2.00 s. All four requests were reading prompts and none had generated a token. The [engine log](p5drop-counters.log) records the stop at 7.90 s. The three remaining requests returned exactly the requested codes in 8.02 s through the last response. The retry read all 5,558 tokens without a cache hit and returned its own code in 17.63 s. The engine generation counter stayed unchanged. Production logging does not give the exact count of chunks sent before the stop.

## Admission when slot setup is slow

A second scheduler change in `c9104a7b0` takes a bounded snapshot of GEN lines that are already waiting at the end of the collection window. The engine admits at most the free slot count, stops if a reply is active, and never waits again. The zero-window behavior is unchanged. With a simulated 13 ms cost per slot, [the regression test](../../../tools/test_mi50_admission.py) reproduced two groups of four in the deployed revision. The candidate formed one group of eight and processed a pending QUIT before dispatch. All nine CPU tests passed with both GCC and Clang.

The running perf5c image predates that final change. The server built a [separate perf5d image](p5dbuild.sha256). The queue test establishes ordering under the simulated timing. No model throughput number in this report is attributed to perf5d. The SSD temperature alarm activated during one of the earlier cold loads. Supervised pauses let the drive cool when reading the weights for the selected service. We avoided a further cold restart for the queue experiment.

## Method and scope

The service uses DeepSeek-V4.1-Flash 1214 IQ2_XS on four 32 GB MI50s with an EPYC 7302, 107 GiB of RAM and ROCm 10.0. The v0.2.47 label refers to the compiled engine. The container retains the existing HTTP server and tokenizer from the v0.2.34 base image. It keeps the existing 10/10/10/10 layer split, eight independent slots, 262,144 tokens per slot, 768 tokens per chunk, vision, 16 CPU threads, 32 GiB of SSD KV and the same initial expert profile. The installed model routes five experts per token per layer. Its full default is six. No test in this round changes the weights, quantization or expert count.

The [previous measurements](../20261231-mi50x4-v0247-dsv41-perf4/README.md) include [the exact long prompts](../20261231-mi50x4-v0247-dsv41-perf4/p4parallel.py), [the streaming responses](../20261231-mi50x4-v0247-dsv41-perf4/p4parallel.jsonl) and [physical GPU samples](../20261231-mi50x4-v0247-dsv41-perf4/p4util.jsonl). The old engine already generated multiple answers in parallel. It read each full prompt before starting the next one. Its optional read-in-pieces policy also ran one piece at a time. At four stages and 768 tokens per chunk, the default piece covered each of the long requests in the table.

Each isolated trial had its own empty slot directory, a temporary 32 GiB SSD file and a read-only copy of the balanced launch profile. We sent a short warm-up first. Trial logging was enabled. The production server runs with logging of these extra counters disabled. All long tests request 32 generated tokens per stream at temperature zero. The end-to-end rate divides fresh tokens by elapsed time from the first request to the last response, including queueing and decode. The timing fields for simultaneous requests overlap. Summing those times would count work more than once. Time to first content is the slowest client in each group.

We sampled the four physical GPUs at about 250 ms intervals with [this script](p5util.py), changing the two file names for each run. The percentages include generation and transfers. A busy card can be waiting on memory. These samples do not measure arithmetic efficiency. The exact-input comparisons are single runs. Timing differences of a few percent can include run-to-run variance. The first scheduler run overlapped a CPU build for part of its eight-request measurement.

## Scheduler

- Set `STRATA_DS4_PROMPT_BATCH=1` for fresh text requests. The admission window ends 50 ms after the first eligible request starts, or sooner if all slots are occupied or an answer is running. `STRATA_DS4_PROMPT_BATCH_MS` accepts 0–250 ms. Zero only groups requests already queued.
- The [event loop](../../../engine/src/dsv41_mi50/ds4_main.cpp) allocates slots and checks restore points on the engine thread. Each [GPU worker](../../../engine/src/dsv41_mi50/ds4_model.cu) advances through the prompts in the same order. The first GPU can start another prompt while downstream GPUs finish earlier ones. Each device saves the checkpoints of its own layers before it reuses the scratch space. Final logits are kept per request for sampling on the engine thread.
- Each sequence has separate token and Engram histories, position, sliding windows, compressor buffers, compressed KV and index keys. The two staging buffers use one continuous transfer sequence across the group. The chunk sizes, local chunk indices, routed-expert order and sum order stay local to each prompt. The first stage commits blocks in order. A cancellation discards the unissued suffix. Other stages drain the committed transfers and restore borrowed expert slots. A failed stage releases the other host waits and invalidates the engine if its GPU state cannot be trusted.
- The path targets the four-stage gfx906 static placement without a drafter. Continued conversations, pictures, shared-prefix boundaries, explicit split reads, unsupported layouts and workloads that use the small-window path keep the existing handling. A lone eligible prompt still uses the original feed after the collection window. The engine starts decoding after the group has finished prefill. A very long request can therefore still delay the shorter members.
- `DS4_PROMPT_CARRY=1` is an optional extension to the existing per-prompt expert cache. It retains only expert weights across prompts within the same group. Resident weights are restored before use or when a stage drains. The transfer counters cover expert payloads including restores. They exclude model loading, activation transfers, routing metadata and decode.

## Reproduction

Run `python verify.py` here to check the archived responses, counters and rates. Use the [engine build recipe](../../../deploy/mi50/Dockerfile.dsv41-perf) with the engine sources at `ba4a22896` to reproduce the deployed perf5c binary's behavior. Building the engine at `c9104a7b0` includes the additional queue change. Use a distinct image tag for that build.

To repeat the HTTP experiment use [mi50_prompt_batch.py](../../../tools/mi50_prompt_batch.py) for the long prompts and [mi50_prompt_sizes.py](../../../tools/mi50_prompt_sizes.py) for the exact lengths. Both read the API key from the local service configuration. Use independent empty test slots for the same prompts across builds. The size test uses the server's token-count endpoint with thinking disabled, then checks each actual prompt length from its response.

For the live test, put the repository's `tools` directory on `PYTHONPATH`. Use a new output directory to keep the archived files intact. Start [p5arrival.py](p5arrival.py) first. Redirect the output of [p5live.py](p5live.py) to `p5live.jsonl` there. Run [p5drop.py](p5drop.py) and then [p5again.py](p5again.py) from the same directory. The latter uses `p5live.jsonl` as its replay reference.

The [admission and cancellation regression](../../../tools/test_mi50_admission.py) compiles the engine's event handlers and dispatch logic with simulated devices. It ran under both GCC and Clang. A local subset of the Python server tests passed 119 cases and 40 subtests. The tokenizer case skipped locally ran with the real pack in the [server image](p5tokenizer.log). The HTTP smoke test uses [the existing sampler checks](../20261231-mi50x4-v0247-dsv41-perf4/smoke.py). Response comparisons cover only the tested inputs. They do not prove equality for all contexts or distributions.
