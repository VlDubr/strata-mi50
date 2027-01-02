# DeepSeek V4.1 Flash 1214 on MI50 · profile KA

On four 32 GiB MI50s with an EPYC 7302, **KA delivered 47.99 tokens/s for one stream and 256.20 tokens/s for eight clients combined**. This compares KA with the control in the same perf17 campaign. The [December protocol](README.md#from-the-first-installation-to-j) used a different warm-up and three waves. J is the last profile tested with that protocol.

KA used the 0.2.47 frontend and an instrumented engine. Its 104 engine files match commit `7dc83dd9f` plus measurement changes to `ds4_gguf.cu`, `ds4_gguf.cuh`, `ds4_main.cpp` and `ds4_model.cu`. The [profile record](profiles.json) contains the source archive and executable digests and the configuration changes from perf16e. The [placement retest](placement17.md) explains why we excluded K. K and KA used the same executable. A reserve of 590 MiB in KA restored all four J budgets. The [assignment hash](p17ka-placement.log) was `5fd5fb2a5050af8a`. Multiple settings differ between J and KA, so no single kernel gets credit for the total change.

## Short requests

The client generated 128 tokens per request. At 225 W per card, each pass ran five waves at each client count. KA pools the [first](p17ka-decode.jsonl) and [second](p17ka-repeat-decode.jsonl) passes. The [control](p17base-decode.jsonl) has one pass. N1 measures decode after first content. For two or more clients, throughput includes the whole wave from submission to completion. The table shows medians in tokens/s.

| Clients | perf16e | J | KA | KA vs perf16e |
|---:|---:|---:|---:|---:|
| 1 | 40.63 | 45.98 | 47.99 | +18.1% |
| 2 | 79.32 | 90.26 | 93.93 | +18.4% |
| 4 | 142.84 | 162.87 | 170.06 | +19.1% |
| 8 | 211.22 | 243.35 | 256.20 | +21.3% |

All 150 KA outputs matched the control hashes and usage checks. The longest interval between nonempty SSE chunks was 72.60 ms. The [arithmetic](p17ka-check.jsonl), [sampling](p17ka-smoke.jsonl) and [reordered seed](p17ka-seed.jsonl) checks matched 78/78. The separate [small retrieval set](p17ka-small.jsonl) matched all 15 reference answers, including the same wrong answer on `text2`. Both builds scored 14/15. Repeated answers on these inputs cannot establish accuracy on unseen tasks.

## Long requests and reuse

All three inputs had zero cached KV tokens, with 96 output tokens and a 105 W power limit on each GPU. Each length ran once on an already loaded server. The OS and Engram could retain data. TTFT measures time to first content. Real prefill divides the fresh token count by the server prompt time. Decode measures the last 95 tokens at the client. A single sample cannot resolve small differences between profiles.

| Input | perf16e TTFT, s | J TTFT, s | KA TTFT, s | KA change vs perf16e | KA real prefill, tok/s | KA decode, tok/s | KA cooling, s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| [131,072](p17ka-131072.jsonl) | 306.87 | 269.80 | 268.62 | −12.46% | 488.63 | 39.31 | 0.00 |
| [196,608](p17ka-196608.jsonl) | 435.45 | 400.63 | 399.42 | −8.27% | 492.92 | 39.23 | 0.00 |
| [262,040](p17ka-262040.jsonl) | 584.98 | 535.73 | 533.88 | −8.73% | 491.48 | 39.32 | 0.00 |

All three input and output hashes matched their respective perf16e records. KA recorded no cooling pauses. The longest control included 2.07 s of cooling. The [power record](power-events.json) and the [131,072](p17ka-131072-thermal.json), [196,608](p17ka-196608-thermal.json) and [262,040](p17ka-262040-thermal.json) thermal records include the test boundaries and pauses.

On the [72-request KV replay](p17ka-wear.jsonl), the first 24 prompts were cold and the next 48 reused all but the last token. **Effective warm acceptance was 29,869 tokens/s** at 105 W per GPU. This is the median of `1000 × usage.prompt_tokens / timings.prompt_ms` across the 48 warm requests of length 1,152, 1,280 or 1,408. Each required just one fresh token. Median warm TTFT was 560 ms, which also includes time waiting for service. All 72 output hashes and cache lengths matched A.

The [cgroup samples](p17ka-wear-io.jsonl) report 100,179,968 bytes read and 204,800 bytes written during this window, zero major faults and a minimum 20,526,608,384 bytes of host memory available. The [A replay](p17a-wear-io.jsonl) recorded 682,098,688 bytes read and 949,018,624 written, including earlier dirty pages. Total time fell from 97.923 to 92.370 s. The two warm passes took 7.539 s in A and 5.303 s in KA. The window excludes shutdown. KA was left running. Its eventual flush and physical SSD wear are unknown. The [matched A and B shutdowns](storage.md) provide the comparison that includes deferred writes. An unclean shutdown can lose recent cache updates.

## Concurrent arrivals

* When [two short requests arrived during a new 131,072-token prompt](p17kamix-131072.jsonl), TTFT fell from 25.25 and 26.10 s to 1.305 and 1.518 s. The long request fell from 328.01 to 265.33 s. All answers were correct. On the [65,536-token burst test](p17kastress-65536.jsonl), all 15 answers were correct and the slowest short requests took 1.745, 2.454 and 4.134 s in bursts of two, four and eight.
* The [512-token series](p17ka-series.jsonl) gave 45.97 tokens/s solo and 249.65 combined with eight clients. All 27 answers matched J. In the [saturated test](p17ka-sat.jsonl), eight initial streams delivered 239.78 tokens/s. The two new requests per wave waited a median 0.946 s and at most 0.981 s over the three waves. The initial streams had a maximum gap of 119.24 ms. All 30 answers matched J.
* With two arrivals separated by [0](p17ka-delay0.jsonl), [50](p17ka-delay50.jsonl) or [200 ms](p17ka-delay200.jsonl), all 60 answers matched. Median worst TTFT in each pair was 2.021, 2.003 and 2.026 s respectively, with two waves per setting. The largest initial-stream gap across those settings was 143.57 ms.
* With a [release at 96 tokens](p17ka-tail.jsonl), the first new answer had already finished when the second request arrived in each wave. Their median TTFTs were 1.625 and 1.681 s. The [fragment trace](tracechunks17.md) contains 8,010 intervals across the 21 continuing streams. None reached 100 ms. This result is specific to the completed-first case. KA has no 72-token overlap test, full prefix-edge sweep or equal-total multi-prompt run.

## Transfers and isolated checks

At 131,072 input tokens KA transferred 405,298,391,040 expert bytes from host to GPU, down from 419,592,591,360 on J. With file-backed weights, the [per-layer replay](layerbudget17.md) predicted 35,145 logical transfers and 92,347 physical copies. Some experts need three separate matrix copies. These counts describe the GPU link, independent of SSD reads.

[Kernel checks](kernelproof17.md), [packet coverage](fatforecast17.md) and [projection checks](gemvbench17.md) measure individual operations. KA uses FAT17 mode 3. The extended FAT modes and the Q8 R layout did not run in this service. The [prompt fusion probe](p17k-prompt17m-error.log) failed on all four cards and stayed off. The down-projection [candidate scan](p17-fat17nscan-1.log) retained 84 exact observations and rejected 7,552. Each shared-expert scan at [3,049](p17-fat17shared17p-1.log), [3,047](p17-fat17shared17p-2.log) and [3,072](p17-fat17shared17p-3.log) rows rejected all 180 choices. No model speed claim follows from these scans.

## Recheck the archive

Run in this directory within the checkout. The commands read local files and do not contact the server.

```sh
python3 -B overview.py --full --reject-changes p17j p17ka
python3 -B answers.py --seed p17ka
python3 -B placement17.py --table p17ka
python3 -B saturation.py --series p17j p17ka
python3 -B saturation.py p17j p17ka
python3 -B tail.py p17g p17ka --delay 0 50 200 --waves 2
python3 -B tail.py --finished --overlap-reference p17g p17ka
python3 -B mixed.py p17ka
python3 -B storage.py p17a p17ka
python3 -B cpu.py p17ka
python3 -B transfers.py --contexts --expect-evict p17ka
python3 -B pipeline.py --contexts --expect-evict p17ka
python3 -B layerbudget17.py --live p17ka --table
```

Recompute the median warm rate in the same directory.

```python
import json
from pathlib import Path
from statistics import median

waves = map(json.loads, Path("p17ka-wear.jsonl").read_bytes().splitlines())
warm = [row for wave in waves if wave["pass_index"] > 0 for row in wave["rows"]]
assert len(warm) == 48
assert all(row["cache_n"] + 1 == row["usage"]["prompt_tokens"] for row in warm)
print(round(median(1000 * row["usage"]["prompt_tokens"] / row["timings"]["prompt_ms"]
                   for row in warm)))
```
