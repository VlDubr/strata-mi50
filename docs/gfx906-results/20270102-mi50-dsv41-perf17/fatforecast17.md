# FAT17 gate/up packet replay

**Test 4 first.** On GPU1 and GPU2, 80.5% and 76.1% of newly targeted pieces can be arranged into the four-size packets timed for mode 4. For the extra dispatches in mode 5, only 4.6% and 3.1% fit. The logs support a paired synthetic comparison on a subset. They do not measure service speedup.

Run beside [tiles.py](tiles.py), [fatcost.py](fatcost.py) and the published logs.

```sh
python3 -B fatforecast17.py --isolated
python3 -B fatforecast17_test.py
```

The script also accepts `--root DIR` for the data. Keep the helper modules importable. The [I](p17i-cold-counters.log), [J](p17j-cold-counters.log) and [KA](p17ka-cold-counters.log) inputs each contain one 131072-token batch, 43 chunks and 41 interior chunks. The script checks [FAT17=3](profiles.json), cold usage with 96 output tokens, matching input and output hashes and exact whole-expert and piece histograms on all four cards. It splits every whole count at 1024 rows and verifies the reconstruction. These are three reproductions of the same population. Counts are used once.

## What was measured

[GPU1](p17-fat17l-1.log) and [GPU2](p17-fat17l-2.log) each record ten packets for each of IQ2_XXS, IQ2_XS and IQ2_S. Each packet runs four distinct expert sizes sequentially on one stream with synthetic weights. Each gate/up path expands the weights, gathers rows, runs the product and applies SwiGLU. The down projection is checked outside the timed interval. Two seeds check equality and guards. Only the second pass measures time, with two ABBA and two BAAB rounds. Even the slowest recorded round improved by at least 11.51% for small packets and 8.96% for wide packets across these two GPUs. These are packet percentages at the tested sizes. The log headers identify the libraries and GPU architecture, but do not validate power, clock or temperature equivalence.

The archive compares the default gate/up product against the selected ID. Mode 3 uses the default on these sizes. Mode 4 adds 77–95. Mode 5 keeps those and adds 482–512, 577–640 and 673–1023. Thus 4→5 refers only to the extra wide sizes, conditional on unchanged dispatch elsewhere. The logs are not an end-to-end comparison of three builds.

## Coverage and modeled differences

Times below are **synthetic seconds per GPU for the grouped subset**. Positive differences favor the candidate.

| GPU | Change | Target | Suffix | Exact N | Grouped | Share | Paired s | Order/type range s | Median difference s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3→4 | 2241 | 12 | 2229 | 1804 | 80.5% | 0.9199 | 0.5709–0.9828 | 0.9760 |
| 1 | 4→5 | 1846 | 108 | 133 | 84 | 4.6% | 0.0483 | 0.0461–0.0502 | 0.0467 |
| 1 | 3→5 | 4087 | 120 | 2362 | 1888 | 46.2% | 0.9682 | 0.6169–1.0331 | 1.0227 |
| 2 | 3→4 | 2380 | 49 | 2331 | 1812 | 76.1% | 0.9851 | 0.5166–1.0222 | 1.0429 |
| 2 | 4→5 | 1695 | 249 | 109 | 52 | 3.1% | 0.0364 | 0.0338–0.0388 | 0.0364 |
| 2 | 3→5 | 4075 | 298 | 2440 | 1864 | 45.7% | 1.0216 | 0.5505–1.0610 | 1.0792 |

* **Target** counts pieces in the changed bands. Suffix pieces from experts above 1024 rows reuse expanded weights. They are excluded from exact N, which counts whole experts matching a timed size.
* **Grouped** is the largest number of those calls that could form complete measured size multisets, ignoring order, type and layer. It is an upper bound on structural coverage. Histograms cannot establish how often these homogeneous packets actually occurred. No live packet has verified joint size, type and sequence coverage. GPU0 and GPU3 have 4105 and 3960 target pieces but no matching device probe. Across all four GPUs the grouping ceiling is 3752 of 16227 targets (23.1%).
* Packets starting at 89 and 92 both use N=92. Maximize their combined count subject to available sizes, using each call at most once. Average the two extreme optimal allocations for the central estimate. All other packet counts equal the minimum frequency of their four sizes.
* **Paired** uses the baseline packet median in milliseconds times the median paired percentage divided by 100000 to obtain seconds. Take the median across the three type scenarios per packet and sum by packet count. This assumes a representative format, independent packet timing and comparable input locality. The replay has no per-size type mix. **Order/type range** varies each packet across the three types and the two reported order means and takes both allocation endpoints. It is a sensitivity range, not a confidence interval. **Median difference** substitutes baseline minus candidate medians. Neither estimator recovers raw paired time differences from aggregate percentages.

## Sensitivity to unsupported transfers

The script's `mapped` scenario spreads each synthetic packet delta equally among its four calls, averages both contributions at 92, fills every intervening unmeasured size in that packet's band and includes suffixes. This gives 1.1581/1.2971 s for 3→4 and 1.4160/1.3980 s for 4→5 on GPU1/GPU2. It assumes transfer to other shapes, formats and neighboring work on the same GPU. In particular the 769–1023 band has just four measured sizes. **Do not use these numbers as hardware results.**

The optional `--isolated` diagnostic replays the separate single-GEMM sweeps from [GPU0](p17-fat17next-0.log) and [GPU2](p17-fat17next-2.log) for small sizes and [GPU1](p17-fat17gu-1.log) and [GPU3](p17-fat17gu-3.log) for wide sizes. It shows each probe separately. The same grouped population gives 0.4946/0.4992 s for GPU1 small and 0.4960/0.5009 s for GPU2 small. The full wide population gives 0.5844/0.6298 s and 0.5854/0.6326 s. These estimates differ in timed operations, source GPU, launch order and working set. They are alternatives, never additive to packet savings.

For validation replay 3, 4 and 5 in balanced order with matched placement, power, clocks, input and response hashes. Record actual selected IDs and fallbacks, per-size type and suffix counts, packet order, MoE event times and wall separately. Prioritize a wider same-device probe on frequently used missing sizes before estimating the mode 5 increment. Concurrent GPU stages overlap. Do not sum cards or subtract synthetic differences from elapsed time.
