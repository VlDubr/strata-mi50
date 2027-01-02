# Routed GEMM priorities for the 131072-token cold run

Run from this directory.

```sh
python3 -B fatcost.py p17i-cold --study --path2 1 3 --detail
```

[Build I](p17i-cold-counters.log) recorded 41 interior chunks and 410 layer intervals per card.
The following times exclude the first and last chunks. GPU intervals overlap.
GPU2 spent 11.01 s in handoff and GPU1 spent 1.34 s there.

| GPU | Middle s | MoE s | Sampled experts | Gate/up share | Down share | Two expansions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 242.01 | 112.19 | 363 | 53.5% | 35.8% | 7.3% |
| 2 | 242.55 | 107.69 | 349 | 53.9% | 34.4% | 6.5% |

Shares use the six sampled event intervals as their denominator. Each layer samples at most one of the first 88 busy experts. Intervals include any stream starvation. Above 1024 rows the activation interval also includes following gate/up pieces.

## First experiment

At 65–95 rows the sampled gate/up mean was 1745/1718 µs on GPU1/2 (38/39 samples), falling to 1082/1097 µs at 96–128 (29/38). For 68–95, solution `-605559662` was exact on two seeds per card and faster in both orders at every size on [GPU0](p17-fat17next-0.log) and [GPU2](p17-fat17next-2.log). Keep the default at 65–67.

Multiply each isolated baseline minus candidate median by the actual interior gate/up piece count at that size, including split experts. Retain losses. Each pair below gives the two independent probe estimates.

| Gate/up size | Probe GPUs | GPU1 pieces | GPU1 delta s | GPU2 pieces | GPU2 delta s |
| --- | --- | ---: | ---: | ---: | ---: |
| 68–95 | 0/2 | 3504 | 0.767/0.772 | 3796 | 0.822/0.829 |
| 482–1023 | 1/3 | 2608 | 0.590/0.664 | 2318 | 0.597/0.664 |

The first row equals 0.32–0.34% of the respective middle intervals. The second uses [GPU1](p17-fat17gu-1.log) and [GPU3](p17-fat17gu-3.log) medians only. Both cards improved on 499 of 542 sizes. These estimates rank experiments. Clocks, adjacent kernels and pipeline overlap limit transfer to prompt time.

[Path2 GPU1](p17-fat17path2-1.log) and [GPU3](p17-fat17path2-3.log) passed parity. Switching both expansions to F16_ROWS increased IQ2_XXS chain time by 36.93/33.46% at 39 rows and reduced it by 2.87/4.40% at 110. Keep the global switch off. Test the expansions independently in homogeneous gate/up and down packets, matching the engine's projection order within each expert group.
