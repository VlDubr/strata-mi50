# Faster short replies beside long prompts on four MI50s

2026-12-31 · DeepSeek-V4.1-Flash 1214 Uncensored IQ2_XS · Strata v0.2.47 · engine 0.1.99 · ROCm 10.0

## What changed

The [previous service](../20261231-mi50x4-v0247-dsv41-perf5/README.md) could overlap prompt processing on four GPUs. It waited for the entire group before returning any content. A new request also had to wait for an active long read to finish.

The [scheduler](../../../engine/src/dsv41_mi50/ds4_main.cpp) now lets a group of short text requests start answering first. With `STRATA_DS4_PROMPT_BATCH=1`, set `STRATA_DS4_SHORT_ROUNDS` to 1–64. The engine default is 0, which disables priority. The [MI50 environment](../../../deploy/mi50/dsv41-perf-env.json) selects 32. The 50 ms admission window is unchanged. The engine also checks for requests already queued at the end of that window. This last change was in `c9104a7b0` and first went live here.

- A short request has at most 256 uncached text tokens. Priority applies while a prompt with over 768 uncached tokens is waiting. The short group gets one budget of decode rounds. New arrivals cannot reset it. If the short requests finish sooner, the long group resumes immediately.
- During a fresh long read the input thread signals a new text command with at most 256 IDs. A free slot is required. Stage zero may stop issuing chunks before the first internal restore point. All other stages drain the issued work, restore borrowed expert slots and keep each conversation's KV, token and Engram state. The [pipeline](../../../engine/src/dsv41_mi50/ds4_model.cu) checks the prefix and continues on the original chunk boundaries. It does this for both single and grouped long prompts.
- A full server, a long wire request with a short uncached suffix, or a request after the first restore point can still wait. The input thread cannot decide prefix reuse. Images, explicit split reads, shared restore boundaries and unsupported layouts retain their own paths. These measurements cover text only.

## Matched requests

The [client](../../../tools/mi50_prompt_latency.py) sends requests to the local HTTP endpoint. It measures the time from each request's actual send to the first nonempty streamed content (TTFT) and to the end of its response. Group time runs from the first send to the last response, including the deliberate delay. Each long request generates 32 tokens. The short answers in this table each return their own five-digit code in three tokens. Sampling uses temperature zero, seed 42 and no reasoning.

[perf5c](p6pairs.jsonl) → [perf6b](p6bexact.jsonl). Each pair has identical inputs, no cache hits, identical token counts and the same output hashes for both requests. These are individual runs. The percentages describe these inputs.

| Long + short tokens | Short delay, ms | Short TTFT, s | Reduction | Short finish, s | Long TTFT, s | Group time, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3193 + 25 | 0 | 10.832 → 0.346 | 96.8% | 10.958 → 0.411 | 10.832 → 10.959 | 12.048 → 12.161 |
| 3193 + 160 | 0 | 11.031 → 1.931 | 82.5% | 11.157 → 2.001 | 11.031 → 12.563 | 12.247 → 13.774 |
| 3194 + 160 | 450 | 12.004 → 6.393 | 46.7% | 12.164 → 6.464 | 10.606 → 16.354 | 13.625 → 17.566 |

The scheduler trades some long-request latency for earlier short replies. The delayed case pays for draining and refilling the four stages. The group took 3.941 s longer.

## Why the first build was rejected

In the [first run](p6exact.jsonl) both simultaneous pairs matched. With a 160-token request arriving 450 ms after a 3,194-token request, the long output hash changed from `174a298ade96…` to `27bc132170ca…`. Both reads used zero cached tokens. The deployment check restored perf5c. Only the 3,225-token test record written at that shutdown was excluded from the SSD index before the retest. Its creation time, length, repeated prompt pattern and metadata checksum identified it. The model and user cache files were retained.

The first version resumed at the right token and chunk size but reset the expert ring position. The ring boundary determines where each group of CPU-resident experts ends and which GPU-resident contributions are summed next. Different grouping can change rounding. Each device now saves the ring position and speculative read counters in the conversation. The counters exclude a prediction for the unissued chunk. No outstanding copy or borrowed expert address survives the pause. The input of 3,194 tokens still runs as 639 + 639 + 639 + 639 + 638. The corrected build reproduced the original answer in the failing case. The comparison covers the emitted text on these inputs. It does not check every logit.

## Further checks on the live service

In the second comparison, [perf5c](p6base.jsonl) used the default opening and [perf6b](p6live.jsonl) used `--prefix Daily`. This kept all inputs fresh on a server with persistent conversation storage. The new label changed the token counts. Treat this as a workload comparison. Each row is a separate run. For two short requests the table uses the slower one.

| Short inputs beside long prompts | Arrival | Short TTFT, s | Short finish, s | Whole group, s |
| --- | --- | ---: | ---: | ---: |
| 23–24 tokens | Together | 10.75 → 0.33 | 10.88 → 0.39 | 11.97 → 12.27 |
| 158–159 tokens | Together | 10.95 → 1.83 | 11.08 → 1.90 | 12.17 → 13.73 |
| 22–23 tokens | 450 ms later | 10.40 → 4.85 | 10.56 → 4.92 | 12.07 → 15.98 |
| 158–159 tokens | 450 ms later | 12.01 → 6.43 | 12.17 → 6.50 | 13.63 → 17.57 |
| Two short and two long | Together | 18.03 → 2.16 | 18.20 → 2.25 | 19.33 → 20.89 |

[Two late requests](p6more.jsonl) of 21 and 157 tokens arrived 450 ms after two 3,191-token inputs. The short replies finished in 6.76 and 6.77 s from their own sends. The whole group took 25.00 s.

The same [streaming probes](p6more.jsonl) used three different short prompts alongside one long prompt each. The largest gap is measured between consecutive nonempty SSE content events. The 64-token stream shows why a fast first token is insufficient to describe the experience.

| Generated tokens on the short request | First content, s | Completion, s | Largest content gap, s |
| ---: | ---: | ---: | ---: |
| 16 | 0.345 | 0.894 | 0.041 |
| 32 | 0.359 | 1.409 | 0.036 |
| 64 | 0.347 | 13.754 | 11.036 |

The 32-round setting allows short replies to finish and bounds how long queued prompts wait for decoding. A stream that exceeds the budget can stall while the long read resumes. Raising the cap moves this boundary and delays the other requests. The engine reads the setting only at startup.

In the [eight-slot test](p6full.jsonl), seven long inputs of 3,191–3,192 tokens started together. A 23-token prompt arrived 450 ms later and took the last slot. Its first content arrived in 5.49 s and its answer finished in **5.55 s** from its own send. The seven long requests returned first content after about 63.05 s each. The group finished in 64.85 s. All eight inputs had zero cached tokens. This test does not measure a ninth client waiting for a slot.

The [disconnect test](p6drop.jsonl) started a 3,190-token prompt, sent two short prompts 450 ms later and closed the long request after 2 seconds. Both short requests returned their own codes. The long request then returned its own code on a fresh retry in 11.73 s. The [client](p6drop.py) checked that the engine generation stayed the same.

## Decode and prefill

All 45 [streamed answers](p6decode.jsonl) matched the [perf5c hashes](../20261231-mi50x4-v0247-dsv41-perf5/p5cdecode.jsonl). Each stream generated 128 tokens. Per-stream decode divides 127 by the interval between first and last content and takes the median across streams. Total throughput divides all output tokens by group wall time including prompt processing. The table shows medians of three runs at each concurrency. Repeats can reuse cached prefixes.

| Concurrent requests | Decode per stream | Total throughput |
| ---: | ---: | ---: |
| 1 | 29.43 tok/s | **29.40 tok/s** |
| 2 | 28.51 tok/s | **56.09 tok/s** |
| 4 | 24.32 tok/s | **95.19 tok/s** |
| 8 | 17.18 tok/s | **133.02 tok/s** |

The previous service measured 29.55 tokens/s for one stream and 132.20 tokens/s aggregate with eight. The changes at these two points are below 1% in magnitude. The [smoke tests](p6smoke.jsonl) checked 40 responses, including repetitions with sampling and penalties.

[Fresh and cached requests](p6extra.jsonl) used the same single prompt for the first two runs. A fresh 2,545-token prompt took 9.6022 s with no cached tokens, or **265.04 new tokens/s real prefill**. A repeat with 2,544 tokens cached took 74.7 ms, or **34,070 tokens/s effective** including reuse. Only one token required computation on replay. Their output hashes matched. Eight new prompts totaling 20,360 input tokens finished in 54.87 s including 32 generated tokens per stream. The slowest first content took 52.89 s. The previous three-run median of 55.49 s used different prompts of similar lengths. The single new run does not establish a throughput improvement.

## Hardware and reproduction

The service uses four 32 GB MI50s with ten layers per GPU, an EPYC 7302, 16 CPU threads and 107 GiB of RAM. It retains eight 262,144-token conversation slots, vision, 32 GiB of SSD KV and the previous 768-token chunk cap. It still routes five experts per token per layer. The full model default is six. The quantization and weights did not change. Both compared builds started from a copy of the same balanced expert placement profile. The v0.2.47 label describes the engine. The API and tokenizer use the existing v0.2.34 base image.

The [active service record](p6runtime.json) lists the binary hash, selected overrides and health checks. The [launcher](../../../deploy/mi50/run-dsv41.sh) uses the new image. The previous container is stopped and retained with configuration backups. Test-only counters are off. During the [corrected startup](p6startup.log) a supervisor temporarily paused model reads as the SSD warmed up. The highest sampled temperature was 72.85 °C against the device threshold of 74.85 °C. These pauses applied only during loading. No driver, power or thermal service settings changed.

After the final eight-slot test the composite reading reached 73.85 °C at idle. A [90-second follow-up](p6cool.jsonl) then recorded ten samples with no active requests. Composite fell from 71.85 to 63.85 °C. Sensor 1 fell from 102.85 to 86.85 °C. The device reported no composite alarm in those samples. The composite threshold does not describe the separate sensors. Check the drive cooling before repeated cold starts.

Run `python3 verify.py` in this directory to check the archived responses and recompute the measurements. For the two [scheduler](../../../tools/test_mi50_admission.py) and [resume](../../../tools/test_mi50_resume.py) regressions, use the repository root on Linux or WSL. Both GCC and Clang passed 18 tests each with GPU operations simulated. The resume test uses four worker threads and UBSan. It reproduces both one and two committed chunks for the 3,194-token case. The settings register passed 20 tests. The targeted Windows run passed 126 server tests and 40 subtests. The one skipped tokenizer test [passed in the deployed image](p6btokenizer.log) with the real tokenizer.

The full Windows `py-serve` run before the test fixture correction reported 3,797 passes, 88 failures and 97 skips. Six selected failures also reproduced using the `terminal` snapshot from `8e7644581`. They included locked temporary logs on Windows, an HTTP status expectation, a stale model list and a queue test whose stub did not accept `slot_held`. The [queue test stub](../../../terminal/serve/test_give_way_unread.py) now forwards the slot arguments to the real implementation. All seven tests in that file passed on rerun. No Python server implementation changed here. The other failures are unresolved, and the full suite was not rerun.

```sh
CXX=g++ UBSAN=1 python3 -m unittest tools.test_mi50_admission tools.test_mi50_resume
CXX=clang++ UBSAN=1 python3 -m unittest tools.test_mi50_admission tools.test_mi50_resume
```

For fresh HTTP comparisons use the [build recipe](../../../deploy/mi50/Dockerfile.dsv41-perf) with the previous engine at `ba4a22896` and the corrected engine at `7104e11df`. Use separate empty test slot stores and identical initial expert profiles. Warm each engine once with a different small input. Both the [perf5c warm-up](p6warm.jsonl) and the [perf6b warm-up](p6blaunch.jsonl) are outside the matched runs. Use an idle server and a new output directory. Set `ROOT` to the checkout and `RESULTS` to this directory. The scripts read the key from the local service configuration. Run the control with perf5c. Use the corrected build for the remaining commands.

```sh
export PYTHONPATH="$ROOT/tools"
python3 "$ROOT/tools/mi50_prompt_latency.py" --prefix Axle --cases tiny short late_short > control.jsonl
python3 "$ROOT/tools/mi50_prompt_latency.py" --prefix Axle --cases tiny short late_short --reference control.jsonl > candidate.jsonl
python3 "$ROOT/tools/mi50_prompt_latency.py" --prefix Daily > live.jsonl
python3 "$ROOT/tools/mi50_prompt_latency.py" --cases late_mixed stream16 stream32 stream64 > more.jsonl
python3 "$RESULTS/p6extra.py" > extra.jsonl
python3 "$RESULTS/p6drop.py" > drop.jsonl
python3 "$ROOT/tools/mi50_prompt_latency.py" --cases late_seven > full.jsonl
```

The [decode client](../20261231-mi50x4-v0247-dsv41-perf4/bench.py) used `--levels 1 2 4 8 --repeat 3`. The [sampling client](../20261231-mi50x4-v0247-dsv41-perf4/smoke.py) used its default workload. Keep any run with unexpected cache hits out of the fresh-input comparison.
