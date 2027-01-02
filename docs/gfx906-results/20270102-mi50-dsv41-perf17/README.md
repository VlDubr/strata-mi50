# DeepSeek V4.1 Flash 1214 on four MI50s, perf17

The [perf16e](../20270101-mi50-dsv41-cold16/README.md) service is the control for this series. The model is `deepseek-v4.1-flash-1214-uncensored-iq2_xs`. Four 32 GiB MI50s split the 40 layers. The EPYC 7302 has 16 CPU expert workers. The control places 4,719 experts on the host and 10,641 on the GPUs. All runs keep five routed experts, eight simultaneous conversations and a 262,144-token context. [Profiles](profiles.json) record the build digests and environment differences. A profile can change several settings together. We stopped K at the first answer check. Its [placement report](placement17.md) compares the four GPU budgets, the reordered prompts and the successful retest on KA.

## Latest complete main series

[KA measurements and verification](ka.md) cover the two decode passes, three cold lengths, concurrent arrivals and the 72-request KV replay. KA delivered 47.99 tokens/s for one stream and 256.20 tokens/s across eight. It retained the 0.2.47 frontend. The optional experiments added to the engine after this build were not part of KA.

## Decode and cold prefill through J

The [loopback client](../../../tools/mi50_gaps17.py) measured 128 output tokens per request. N1 is client decode speed after first content. The other columns give total output tokens divided by the wall time of each wave. All rates are tokens/s. Values are medians of five waves per level on the [control](p17base-decode.jsonl) and ten per level on A–J, pooled across two passes. The gap column includes every interval between consecutive nonempty SSE chunks. A chunk can hold several tokens. Each of the 1,500 timed answers on A–J matched the corresponding control hash and usage checks.

| Profile | N1 | Sum 2 | Sum 4 | Sum 8 | Max gap, ms | 131,072 TTFT, s | Cold hash |
|:--|--:|--:|--:|--:|--:|--:|:--|
| perf16e | 40.63 | 79.32 | 142.84 | 211.22 | 112 | 306.87 | Control |
| A | 40.37 | 78.88 | 142.45 | 211.17 | 129 | 293.69 | Same |
| B | 40.40 | 79.48 | 143.47 | 210.31 | 21,222 | 291.31 | Same |
| C | 40.45 | 79.62 | 143.74 | 212.50 | 87 | 288.91 | Changed |
| D | 40.72 | 79.97 | 144.19 | 214.45 | 83 | 289.11 | Same |
| E | 41.09 | 80.71 | 145.88 | 214.37 | 487 | 285.90 | Same |
| F | 42.36 | 83.20 | 150.28 | 222.07 | 96 | 278.48 | Same |
| G | 43.06 | 84.36 | 151.94 | 220.19 | 82 | 277.27 | Same |
| [H](p17h-decode.jsonl) | 44.63 | 87.29 | 156.36 | 229.91 | 110 | 273.73 | Same |
| [I](p17i-decode.jsonl) | 45.31 | 88.73 | 159.38 | 236.32 | 75 | 271.04 | Same |
| [J](p17j-decode.jsonl) | 45.98 | 90.26 | 162.87 | 243.35 | 117 | 269.80 | Same |

J increased N1 by 13.2% and eight-client throughput by 15.2% over the control recorded in this series. The earlier perf16e report pooled two passes and reported 40.33 and 213.13 tok/s. The separate [saturation and release tests](arrivals.md) show how late arrivals changed the gaps between chunks.

Decode used the standard 225 W per-card limit. Each cold test used 105 W per card. Cold means zero prompt tokens reused by the model. The server was already running, and the OS page cache could be warm. Each length was measured once per build with 96 output tokens. TTFT measures wall time from request start through first content. The server prefill rate excludes some client overhead. Client decode uses the remaining 95 tokens. See the [clock and power events](power-events.json) and the per-run thermal files. Power entries record the setting and restoration of the limit in microwatts. They do not measure energy.

| Input | perf16e TTFT, s | H, s | I, s | J, s | J change | Real prefill, perf16e → J | Decode, perf16e → J |
|--:|--:|--:|--:|--:|--:|--:|--:|
| [131,072](p17j-131072.jsonl) | 306.87 | 273.73 | 271.04 | 269.80 | −12.1% | 427.62 → 486.45 | 34.12 → 37.68 |
| [196,608](p17j-196608.jsonl) | 435.45 | 399.71 | 400.22 | 400.63 | −8.0% | 452.06 → 491.41 | 33.98 → 37.83 |
| [262,040](p17j-262040.jsonl) | 584.98 | 543.80 | 539.24 | 535.73 | −8.4% | 448.48 → 489.78 | 33.83 → 37.87 |

All nine answer hashes matched the three controls. The longest control included 2.07 s for cooling. H, I and J recorded zero cooling pauses on all three inputs. J took 0.41 s longer than I on the middle input. Single cold samples cannot resolve that difference. The model has room for 104 more tokens at the longest input. The [scheduler report](scheduling.md) also tests cold retrieval while serving other users, bursts of short arrivals, full pipelines and 512-token generation. Some latency metrics move in opposite directions. In H a second late request after a slot release waited 3.21 s versus 2.26 s on G.

## Checks and exceptions

* C changed the long chunk to 4,096 and produced a different answer on the 131,072 speed test. D returned to 3,072. The [kernel report](kernels.md) records the arithmetic and shape checks.
* F changed one response in each of four [sampling and penalty waves](p17f-smoke.jsonl). It also failed additional [seeded sampling](p17f-seed.jsonl) and [512-token tests](p17f-series.jsonl). The first saturation wave also contained changed answers. G restored the original reduction order in the QK kernel. G through J each match all 78 arithmetic, sampling, penalty and reordered-seed checks. The [small retrieval set](p17h-small.jsonl) still has one wrong answer out of 15, the same as the control. Hash equality covers only the tested inputs.
* [B](p17b-decode.jsonl) had a 21.22 s SSE gap. The [repeat](p17b-repeat-decode.jsonl) completed without a gap of that size. The full range includes the outlier. CPU and queue samples are in [cpu.py](cpu.py).
* A monitoring exception ended the first A wear attempt at startup. The successful retry is in the [storage report](storage.md). The first G cold run stopped after a transient GPU telemetry read failure. Its [partial record](p17g-partial-131072-thermal.json) is separate. The completed retry used the same binary and a cold prompt. Subsequent runs retry only transient telemetry reads and retain the thermal cutoffs.
* A separate continuous 38-wave late-arrival experiment on H reached the 100 °C junction guard at the standard limit. Its first seven waves are excluded. The comparison for this workload uses a 105 W cap on each card throughout.

The [Engram replay](egtrace17.md) compares 512 MiB, 2 GiB and 4 GiB
of cached row data. It separates the effect of the working set during
a run from the choice of rows to keep across a restart. The
[long retrieval tests](novels17.md) track actual worker reads, cooling
pauses and answers for documents with thousands of distinct records.
The [code and documentation replay](corpora17.md) shows the sharp
rise in misses when the working set just exceeds 4 GiB. Separate
[reader tests](egio17.md) measure the cost of direct I/O and varying
the number of threads.

## Which GPU should own each layer?

The [partition replay](split17.py) sums five timed intervals per layer
over the interior chunks of each [J run](p17j-counters.log). For each
of 85 ordered splits of 40 consecutive layers, with 8 to 12 layers per
GPU, the slowest stage sets the estimated cycle time. Keeping ten layers
on each card wins all four comparisons.

| Prompt tokens | Interior chunks × tokens | Current peak s | Next best peak s | Increase | Ideal fractional reduction |
|---:|---:|---:|---:|---:|---:|
| 131,072 | 41 × 3,049 | 236.727 | 243.848 | 3.01% | 2.61% |
| 131,072 with side requests | 41 × 3,049 | 233.180 | 248.200 | 6.44% | 1.06% |
| 196,608 | 62 × 3,072 | 366.313 | 375.336 | 2.46% | 2.50% |
| 262,040 | 84 × 3,047 | 499.121 | 500.909 | 0.36% | 2.85% |

The times include waits within the measured intervals. They exclude
pipeline fill and drain. Three alternatives tie for second place.
All give layer 29 to GPU3. The last column divides total work by
four, allowing arbitrary subdivision at zero communication cost.
These estimates assume each layer costs the same after a move.
The model excludes changes in power, expert placement and transfers.
Only the equal split ran on hardware.

```sh
python3 split17.py --layers
```

## From the first installation to J

[The original HTTP protocol](../20261230-mi50x4-v0247-dsv41/README.md)
uses one 16-token warm-up, then three waves at each client count.
Each client generates 128 tokens. Each cell gives median decode per
stream after first content and aggregate throughput over the whole wave.
All rates are tokens/s. This series has a different warm-up and sample
count from the ten-wave comparison above.

| Clients | As found | Same image after restart | perf16e | J | J aggregate vs restart |
|---:|---:|---:|---:|---:|---:|
| 1 | 21.47 / 21.48 | 23.98 / 23.97 | 40.15 / 40.05 | 45.84 / 45.71 | +90.67% |
| 2 | 18.44 / 36.68 | 21.63 / 42.94 | 40.13 / 79.32 | 45.49 / 89.86 | +109.30% |
| 4 | 14.29 / 56.37 | 16.74 / 65.98 | 36.92 / 143.45 | 41.88 / 160.33 | +142.98% |
| 8 | 9.01 / 70.78 | 10.90 / 85.15 | 27.82 / 212.71 | 31.69 / 241.96 | +184.16% |

The [J rerun](p17jhistory-decode.jsonl) matched all 45 token and reuse
counts from both December controls and perf16e. It matched 45 of 45
answer hashes from perf16e and none from either December control.
The December report also records changes after a restart. Differences
from December include deployment and placement changes. These numbers
cannot establish equal output quality across all releases.

Both [3,401-token requests](p17jhistory-long.jsonl) reused 3,400 tokens.
The server spent 39.7 ms and 41.6 ms on the prompt phase. Effective
prefill was 85,668 and 81,755 tokens/s including the reused prefix.
Only one new input token required evaluation per request. Use the
zero-reuse table above for real prefill. Both responses matched perf16e.

## Recheck the measurements

Run these commands from this directory in the checkout. The scripts use the Python standard library and local evidence files. Host-to-device byte counts refer to expert copies. Estimates for alternative slot counts come from replay of the same access order.

```sh
python3 -B original.py p17j
python3 -B overview.py p17a p17b p17c p17d p17e p17f p17g p17h p17i p17j
python3 -B overview.py --full --reject-changes p17h p17i p17j
python3 -B summary17.py p17h p17i p17j
python3 -B answers.py --seed --report p17f p17g p17h p17i p17j
python3 -B answers.py --seed p17g p17h p17i p17j
python3 -B mixed.py p17a p17b p17c p17d p17e p17f p17g p17h p17i p17j
python3 -B transfers.py --contexts p17h p17i p17j
python3 -B pipeline.py --contexts p17h p17i p17j
python3 -B waits.py p17j:131072 p17j:196608 p17j:262040
python3 -B storage.py p17a p17h
```

[Storage and RAM](storage.md) separates server writes during the timed replay from the final KV flush and whole-device write counters. Delayed writes can lose recent cache updates if the service crashes. The tests use orderly shutdowns. These counters do not measure physical NAND wear.
