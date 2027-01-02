# MI50 isolated kernel checks

Run `python -B kernelproof17.py --table` and `python -B kernelproof17_test.py` next to the logs. Both accept `--root DIR`. The default JSON includes both timing orders and individual wait cases. The [auditor](kernelproof17.py) checks complete schedules, device and seed labels where present, printed equality and guard records, positive timings and completion markers. [Mutation tests](kernelproof17_test.py) cover missing, duplicated and inconsistent records. Raw tensors and individual event samples are absent, so the checks cannot independently repeat arithmetic comparisons or reconstruct unprinted statistics.

Positive values mean less elapsed time. Each cell gives the median percentage across rows and its minimum to maximum. GPUs stay separate. These measurements do not predict request latency.

| Probe and measure | Rows per GPU | GPU 1 | GPU 2 |
|---|---:|---:|---:|
| FAT17L GU, 77–95 | 15 | +27.49 [15.62, 29.65] | +27.88 [13.31, 30.46] |
| FAT17L GU, wider packets | 15 | +13.11 [9.30, 14.88] | +12.66 [9.57, 15.12] |
| ATT17L att17_4 | 11 | −17.19 [−17.50, −16.54] | −17.12 [−17.76, −16.41] |
| ATT17L qk11 | 11 | −7.90 [−8.42, −7.66] | −7.84 [−8.31, −7.69] |
| ATT17L qkp4 | 11 | −2.95 [−3.23, −2.46] | −2.97 [−3.26, −2.50] |

[FAT17L GPU 1](p17-fat17l-1.log) and [GPU 2](p17-fat17l-2.log) cover ten four-size packets, 39 distinct sizes because 92 occurs twice, three IQ2 formats and two parity seeds. Only the second pass times the solution ID against the default hipBLAS gate/up path. Each GPU reports 60 parity packets and 30 timing rows. Neither a full size sweep nor a separate down timing is present.

[ATT17L GPU 1](p17-att17l-1.log) and [GPU 2](p17-att17l-2.log) report 31 guarded cases per mode and 11 timed slabs per candidate. The timing control is att17_3. The equality reference is packed8. Timed counts equal T × 64 × 512. The reported `median_pct` uses four alternating rounds for FAT17L and six for ATT17L. Each round computes 100 × (1 − candidate sum / control sum). The per-order values for these probes are means.

| Probe and measure | Rows per GPU | GPU 1 | GPU 3 |
|---|---:|---:|---:|
| FAT17Q ABBA | 42 | −17.96 [−97.89, −3.67] | −18.41 [−96.92, −3.15] |
| FAT17Q BAAB | 42 | −18.87 [−100.80, −3.81] | −18.55 [−100.74, −3.52] |
| WAITDN ready | 4 | +8.59 [5.45, 22.68] | +8.85 [5.35, 22.68] |
| WAITDN delayed | 12 | −2.18 [−10.70, 8.30] | −2.10 [−10.35, 7.96] |

[FAT17Q GPU 1](p17-fat17q-1.log) and [GPU 3](p17-fat17q-3.log) compare mode 3 with mode 0 for seven groups, three formats and two seeds. Each row reports 25 exact comparisons of the activation and final output, zero guard errors and separate ABBA and BAAB medians. Group counts and row sums are logged. Individual sizes inside a group cannot be recovered from those sums alone.

[WAITDN GPU 1](p17-waitdnprod17-1.log) and [GPU 3](p17-waitdnprod17-3.log) report 80 ready and 48 delayed checks per GPU for T=1. The table uses 100 × median paired microseconds saved / median control microseconds. The separate `median_ratio_pct` uses 100 × (1 − median test / median control). Ready measurements run 9 ABBA rounds of 32 calls per interval. Delayed measurements run 15 rounds of one call per interval and include waiting for host publication. At 15 µs both masks saved time, at 40 µs only mask 15 did, and at 60–500 µs both lost time on each GPU. Host delay is a target. The logs also report publication overshoot.

The optional `p17-att17large-1.log` is a separate rotating-order survey against att14. It reports 30 guarded cases per mode and 11 timed shapes. Its sign is reversed for the report. Larger chunks checked only their first and last slabs, even though the printed element count spans the full chunk.
