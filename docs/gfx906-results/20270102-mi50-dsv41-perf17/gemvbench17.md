# MI50 preparation and projection microbenchmarks

Run from the directory containing the published logs and scripts. Python 3.8+ with the standard library suffices. Use `--root DIR` for a separate log directory.

```sh
python3 -B gemvbench17_test.py
python3 -B gemvbench17.py --all-modes
```

The default checks all four MOE files, Q8 R on GPUs 0 and 2, and any additional R or W files present. Missing cards are listed. The optional `--require-all --require-w` gate requires all twelve files. It fails on this archive because R was measured only on GPUs 0 and 2 and W was never run. A malformed record, changed baseline, wrong device, duplicate or omitted shape, missing order, failed parity or guard status, or inconsistent MOE arithmetic exits with code 2. A measured slowdown is valid data.

## Published measurements on six files

MOE preparation passed 192/192 bit comparisons across four cards and two seeds. Only the second seed contributes timings. Across 96 records the minimum and median savings were 23.913% and 36.712%. On GPU1 they were 24.375% and 35.628% (31.370 and 58.194 µs saved). Median savings by format were 35.906% for IQ2_XXS, 33.094% for IQ2_XS and 40.648% for IQ2_S. The timed region covers the two weight expansions and activation gather, excluding BLAS.

Q8 R passed on GPUs 0 and 2 at `q8proj=3` with 118 timings per card. Median FP16 expansion savings were 71.922% for WQ_A and 70.060% for WKV. Each cell below gives median percent saved over four records (two cards × two seeds) using the fixed candidate choices in `PICKS`.

| T | 2 jobs | 3 jobs | 4 jobs |
|---|---:|---:|---:|
| 1 | 2.772 | 3.026 | 3.862 |
| 2 | −0.738 | 9.667 | 6.256 |
| 4 | 13.199 | 33.466 | 34.791 |
| 8 | 10.059 | 37.944 | 41.005 |

At T=2 with two jobs the candidate cost an extra 0.129 µs at the median. The worst record saved −0.905%, falling to −1.491% when including the two order summaries.

## Interpretation

Each record contributes one value of `100 × (1 − alt/base)` and one of `base − alt`. Minima and medians are computed independently for each metric without workload weighting. The MOE percentage check allows for rounding of both durations and the reported percentage plus float arithmetic. MOE uses ten retained alternating pairs after two warmup pairs. Q8 uses three ABBA and three BAAB rounds. The two order summaries are medians of within-round savings. They cannot be reconstructed from the overall arm medians. `order_floor` includes both order summaries and the recomputed record savings. The transcript exposes aggregate parity and guard outcomes only. Individual device outputs and raw event samples cannot be rechecked offline.

The validator expects a separate Q8 W parity replay to have an R header and a W footer reporting 90 groups, four paths, 16 dequant checks and zero guard failures. It would contribute no timings.

For L, first require the full replay and compare model outputs on the real execution paths. Measure the actual job mix and end-to-end latency, especially the two-job T=2 path. These synthetic timings do not establish a model speedup.
