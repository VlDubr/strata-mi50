# Serving late arrivals in builds H, I and J

**J served eight clients faster than I, with a trade-off after a slot opened.** On the 96-token release test, the longest pause on the seven continuing streams fell from 1,018 to 111 ms. The second late request waited 1.76 s for first content, up from 1.02 s.

## Short decode and cold prefill

These rows extend the [perf16e comparison](README.md#decode-and-cold-prefill-through-j). The 128-token runs combine five waves per level in each of two passes. All 150 responses per build matched the control's output hashes and usage. The 131,072-token cold runs each matched the control answer and recorded zero cooling pauses.

| Profile | N1 | Sum 2 | Sum 4 | Sum 8 | Max gap, ms | 131,072 TTFT, s | Cold hash |
|:--|--:|--:|--:|--:|--:|--:|:--|
| [I](p17i-decode.jsonl) | 45.31 | 88.73 | 159.38 | 236.32 | 75 | 271.04 | Same |
| [J](p17j-decode.jsonl) | 45.98 | 90.26 | 162.87 | 243.35 | 117 | 269.80 | Same |

Eight-client throughput rose 5.8% from H to J and 3.0% from I to J. J's two pass medians were 243.47 and [243.23 tok/s](p17j-repeat-decode.jsonl). Across all levels H, I and J recorded 2, 0 and 1 gaps of at least 100 ms respectively.

## Eight busy streams and two arrivals

The [saturation test](scheduling.md#eight-initial-streams-and-two-cold-arrivals) adds two cold 32-token requests after all eight cached 512-token streams have emitted 12 fragments. All 30 response hashes matched H in each build. TTFT uses each arrival's own start. Rates are medians of three waves. The gap p95 is the median of 24 initial streams' p95s. The last column counts streams with at least one such gap, counting each wave separately.

| Build | Initial / all ten tok/s | Six arrivals, median / max TTFT s | Initial gap p95 / max ms | Streams with a gap ≥100 ms |
|:--|--:|--:|--:|--:|
| [H](p17h-sat.jsonl) | 217.08 / 220.47 | 1.589 / 1.640 | 42.7 / 196.0 | 1/24 |
| [I](p17i-sat.jsonl) | 217.82 / 221.23 | 1.379 / 1.411 | 43.7 / 155.4 | 12/24 |
| [J](p17j-sat.jsonl) | 223.86 / 227.35 | 1.361 / 1.388 | 43.0 / 153.3 | 12/24 |

J cut median arrival latency by 228 ms from H. The worst gap shrank, but more streams paused for at least 100 ms. The three-wave [512-token replay without arrivals](p17j-series.jsonl) verified all 27 responses per build. The next table isolates sustained decode after the first content chunk. The maximum gap covers eight-client waves.

| Build | One client, tok/s | Eight clients, tok/s | Longest gap, ms |
|:--|--:|--:|--:|
| [H](p17h-series.jsonl) | 42.94 | 225.90 | 90.0 |
| [I](p17i-series.jsonl) | 43.47 | 230.74 | 76.8 |
| [J](p17j-series.jsonl) | 44.24 | 237.71 | 74.5 |

## When the second arrival follows a slot release

Seven clients requested 384 tokens each. An eighth released its slot after 96 or 72 tokens. Two cold arrivals used longer prompts of 84 and 83 tokens. Each row covers three waves. The second column describes the first arrival at the second send. The final column summarizes gaps on the seven continuing streams only.

| Build / release tokens | First arrival at second send | Median TTFT, first / second s | Seven continuing streams, tok/s | Longest gap ms |
|:--|:--|--:|--:|--:|
| [H / 96](p17h-tail.jsonl) | Still waiting for first content | 3.449 / 3.215 | 190.03 | 103.5 |
| [I / 96](p17i-tail.jsonl) | Finished 307–355 ms earlier | 1.755 / 1.015 | 180.98 | 1,017.7 |
| [J / 96](p17j-tail.jsonl) | Finished 295–304 ms earlier | 1.730 / 1.758 | 197.32 | 111.0 |
| [I / 72](p17i72-tail.jsonl) | Still waiting for first content | 2.930 / 3.070 | 175.93 | 1,128.0 |
| [J / 72](p17j72-tail.jsonl) | Still waiting for first content | 2.879 / 3.044 | 179.44 | 1,064.0 |

At 72, both builds kept the first arrival waiting when the second arrived. The [admission check](../../../engine/src/dsv41_mi50/ds4_main.cpp) closes the compact path if any full stream has fewer than 64 remaining tokens. By the twelfth fragment at most 60 of 72 tokens remained. In J, the first arrival produced its first content 988.7–992.1 ms after the short stream ended. The second produced its first content 961.2–966.0 ms after the first arrival ended. The seven continuing streams had maximum gaps between 1,061.1 and 1,064.0 ms per wave, even when the 72-token stream reused 35 prompt tokens in wave one. All 30 response hashes matched I at this release length.

At 96, I and J shared the completed-first-arrival window. J gained 9.0% on the seven continuing streams. In each I test, all 21 continuing streams across the three waves had a gap above one second. None did on J. The release prompt missed cache in waves two and three of both I tests and J at 72. It hit throughout H and J at 96. The gap summaries cannot locate a stall relative to a particular admission.

All 30 response hashes matched across H, I and J at 96. I's original run stopped when the overlap check rejected the completed first arrival. The [event log](power-events.json) records the successful resume, including the repeat, series and delayed sends. The separate 72-token replay restored overlap in all three waves and is excluded from the 96-token comparison.

## Staggered arrivals

Two waves per delay paired eight 512-token clients with two arrivals. All 60 responses per build matched H. Figures are medians, in order H / I / J. Delay runs from the first late send to the second. TTFT uses the arrival's own start.

| Delay | First arrival TTFT, s | Second arrival TTFT, s | First eight, tok/s | First eight p95 gap, ms |
|--:|--:|--:|--:|--:|
| [0 ms](p17j-delay0.jsonl) | 3.493 / 3.031 / 3.007 | 3.450 / 2.991 / 2.968 | 213.60 / 207.94 / 213.51 | 44.0 / 69.9 / 69.7 |
| [50 ms](p17j-delay50.jsonl) | 3.504 / 3.076 / 3.048 | 3.454 / 3.065 / 3.040 | 213.41 / 208.14 / 212.58 | 43.6 / 70.6 / 70.3 |
| [200 ms](p17j-delay200.jsonl) | 3.530 / 3.096 / 3.069 | 3.454 / 3.169 / 3.131 | 213.30 / 206.75 / 211.84 | 44.4 / 73.6 / 73.2 |

J recovered most of the first eight clients' throughput relative to H and shortened the second arrival's wait by 0.32–0.48 s. The median of the first eight clients' p95 gaps was still 26–29 ms higher.

## 38 waves at 105 W

The [edge client](../../../tools/mi50_prefix_edges17.py) repeats 19 cases twice. Eight streams generate 256 tokens each. One or two cold requests arrive once every initial stream has delivered at least 12 nonempty chunks. The client also checks truncated output boundaries. The TTFT columns pool the 12 individual arrivals and the 52 arrivals in pairs separately. The initial throughput is the median across 38 waves. The last column counts waves in which any of the eight initial streams had a gap of at least 150 ms.

| Profile | Initial tok/s | Solo TTFT, median / max s | Paired TTFT, median / max s | Initial p95 / max gap ms | Waves ≥150 ms |
|:--|--:|--:|--:|--:|--:|
| [H](p17h-edge105.jsonl) | 176.10 | 3.182 / 4.521 | 3.209 / 4.835 | 51.2 / 166.0 | 2 |
| [I](p17i-edge105.jsonl) | 173.20 | 1.670 / 2.330 | 2.690 / 4.036 | 77.9 / 453.4 | 26 |
| [J](p17j-edge105.jsonl) | 177.00 | 1.660 / 2.315 | 2.672 / 4.015 | 77.3 / 336.6 | 27 |

All 368 responses per candidate matched H. I and J improved arrival time. They also made long gaps more common on the initial streams. One wave in each had gaps over 300 ms on all eight. I saw that during the first 31/32 case. J saw it during the first 93 case. The cases identify the affected waves only. Without per-chunk timestamps, the trace cannot place the gaps relative to admission. The [thermal trace](p17j-edge105-thermal.json) records no cooling pause on J.

## Simultaneous cold prompts

The [32,768-token trial](p17j-many105.jsonl) validated the same 14 inputs, outputs and usage records as H and I. The time until all four 8,192-token clients had first content was 84.00 s on J and 82.95 s on I. With eight 4,096-token clients it was 87.32 s on J and 86.97 s on I. These are single waves.

**Exclude the first J wave from isolated comparisons.** With two 16,384-token clients it took 177.47 s. Extra work entered the service during this test. The first job's [timing](p17j-many105-thermal.json) includes no cooling pause. The client output remains available. Server-side counters for this mixed interval are withheld.

In a [separate retry](p17j-pairretry.jsonl), the server recorded
[exactly two requests and 32,768 input tokens](p17j-pairretry-counts.json).
The first content arrived at 40.77 s and 82.83 s. Both responses finished
by 84.46 s. Neither used KV, and [the monitor](p17j-pairretry-thermal.json)
recorded no cooling pause. The first words changed to Brass and Cedar to
prevent reuse. Both answer hashes changed. This retry checks isolated
timing only and does not replace the first wave in a paired comparison.

## Simultaneous cold prompts with 65,536 tokens in total

All 14 inputs, response hashes and usage records matched between I and J.
Each shape had one wave. The [J thermal log](p17j-many64x105-thermal.json)
shows no cooling pause. Times start at the earliest client send.

| Clients × input | First content I / J, s | Last client ready I / J, s | Wall I / J, s | Longest gap I / J, ms |
|---|---:|---:|---:|---:|
| 2 × 32,768 | 78.57 / 78.30 | 158.52 / 157.96 | 160.18 / 159.58 | 513 / 525 |
| 4 × 16,384 | 42.00 / 41.77 | 161.19 / 157.53 | 162.86 / 159.16 | 143 / 256 |
| 8 × 8,192 | 23.70 / 24.03 | 168.40 / 170.30 | 170.07 / 171.94 | 147 / 242 |

The [J counters](p17j-many64x105-counters.log) show four clients in
one 157.28 s feed. With eight clients the engine took seven in a
145.64 s feed, then one in 24.35 s. The first six spacings between
[client starts of content](p17j-many64x105.jsonl) had a median of
20.37 s. The last spacing was 24.38 s. That difference leaves much
of the 12.77 s gap between the four- and eight-client results unexplained.
The log does not show when the eighth prompt reached the scheduler.

## Recheck from this directory

```sh
python3 -B overview.py --reject-changes p17h p17i p17j
python3 -B answers.py --seed p17h p17i p17j
python3 -B saturation.py p17h p17i p17j
python3 -B saturation.py --series p17h p17i p17j
python3 -B tail.py --finished --overlap-reference p17h p17i p17j
python3 -B edges.py p17h p17i p17j
python3 -B many.py p17h p17i p17j
python3 -B many.py --total 65536 p17i p17j
python3 -B tail.py p17i72 p17j72
python3 -B tail.py p17h p17i p17j --delay 0 50 200 --waves 2
```
