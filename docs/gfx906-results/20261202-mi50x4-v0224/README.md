# 4x MI50 32 GB, Strata v0.2.24 (engine 0.1.72), 2026-12-02

Upstream v0.2.24 (`03bb4f48b`) synchronization, build verification, and prefill/decode tuning on the deployed server
(`pc-ii`, `192.168.0.198`): AMD EPYC 7302, 107 GB RAM, Ubuntu (kernel 7.0.0-44), ROCm 10.0 in the container
(`mixa3607/rocm-gfx906:10.0-complete-20261018172427`), GPU DPM level `high`. Model: Qwen3.8-Flash-Next Unsloth
`UD-Q5_K_XL`, int8 KV cache, MTP speculative decoding (`--spec 2 --spec-min-p 0.8 --mtp-q4 head`, Cyrillic draft vocab),
layer split `12,24,36`, `--kv-resident 32768 --trim-stage-weights --resident-budget-gib 24 --max-context 262144`,
8 batch slots, vision on.

Images: `strata-gfx906:0.2.24-mi50` and `strata-gfx906:0.2.24-mi50-vision`.

## What was measured

- `v0224_bench.py`: four fixed greedy prompts (`chat`, `code`, `story` 500 tokens each, 2 reps; `long` 17.7K-token
  document 200 tokens, 1 rep) with fixed per-rep prefixes on a fresh container start (`cached_tokens: 0`), plus a 32x32
  PNG vision smoke test.
- `r3_runner.py`: clean deployed-stack sweep adding a 69.5K-token cold prompt (`cached_tokens: 0`, 128 output tokens)
  and `par_bench.py 10` (10 concurrent clients, greedy, streaming, 300 tokens each).
- `STRATA_PREFILL_TIMING=1` phase breakdowns captured per 3072 / 2560 / 2048 / 1536 chunk.

## Summary of rounds (all `cached_tokens: 0`)

| Variant | mean3 decode | chat / code / story | 17.7K prefill (real) | 69.5K prefill (real) | 10 clients agg | Notes |
|---|---:|---|---:|---:|---:|---|
| v0.2.24 baseline (`tuned.json`, `--prefill 3072`) | 83.90–84.12 | 85.5 / 87.5 / 79.1 | 1,179.6–1,181.9 | — | 116.6 | GPU3 borrows 510 slots (1.90 GiB) |
| `r1_prompt_f16` (`STRATA_HIP_PROMPT_F16=1`) | 84.53 | 87.7 / 87.3 / 78.6 | **1,367.0** (+15.9%) | — | — | HC/GDN/QSA GEMMs 1.2–2.2x faster on rocBLAS FP16 |
| `r1_prefill_exact` (GDN/CVEC/TOPK + W16 + PIPE) | 85.33 | 89.0 / 87.9 / 79.1 | 1,213.9 (+2.9%) | — | — | `gdn recurrence` 85 → 42 ms |
| `r2_dec_lfuse_no_sh` (`STRATA_LFUSE=1`) | 86.08 | 90.3 / 87.7 / 80.3 | 1,187.0 | — | — | +2.3% solo decode |
| `r2_dec_stream` (`LFUSE` + `SH_STREAM` + `ASYNC_LAUNCH`) | **88.00** (+4.6%) | **92.3 / 89.5 / 82.3** | 1,182.5 | — | — | Pure decode speedup (+4.6%) |
| `r2_combo_pf1536` (full stack, `--prefill 1536`) | 86.42 | 90.0 / 86.9 / 82.4 | 1,523.2 (+29.1%) | 1,807.9 (79.2 dec) | **124.8** | Zero loan on all 4 cards |
| **`r3_pf2048_par8` (deployed, `--prefill 2048`)** | **86.28–86.42** | **89.7 / 86.9 / 82.5** | **1,517.8–1,523.4** (+29%) | **1,888.1** (75.3 dec) | 112.8–122.3 | Zero loan, 24,576/24,576 experts, 42.5 GiB RAM |
| `r3_pf2048_par8_batchopt` (rejected) | 86.23 | 89.6 / 86.7 / 82.5 | 1,523.6 | 1,885.6 | 107.2 (-12%) | Batch switches regress 10-client on gfx906 |
| `r3_pf2048_par12` (rejected) | 86.32 | 85.8 / 92.5 / 80.7 | 1,440.9 | 1,792.9 (69.7 dec) | 129.5 | Evicts 340 experts (24,236/24,576) |

## Deployed configuration delta (on top of v0.2.19 `tuned.json`)

- `--prefill 2048` (was `3072`) + `STRATA_SPLIT_OWN=1`: eliminates GPU3's 510-slot borrow/restore (saves ~4 GiB pinned RAM, improves 4-stage pipeline overlap, cuts short-prompt TTFT from ~910 ms to ~695 ms).
- `STRATA_HIP_PROMPT_F16=1`: FP16 in/out prompt GEMMs on rocBLAS (gfx906 has 2x FP16 throughput vs FP32 and no native BF16; not bit-identical to the BF16/FP32 prompt path, matching upstream's RX 6000 / 780M default).
- `STRATA_GDN_HEAD=1`, `STRATA_GDN_PP=2`, `STRATA_GDN_CONVL2=2`, `STRATA_GDN_NOY=1`, `STRATA_CVEC_FUSE=1`, `STRATA_TOPK_REG_MIN_BLOCKS=4096`: exact GDN/prefill fusions (`gdn recurrence` 85 → 42 ms).
- `STRATA_LFUSE=1`, `STRATA_SH_STREAM=1`, `STRATA_VERIFY_ASYNC_LAUNCH=1`: decode launch fusion + concurrent shared-expert HIP stream (+4.6% solo decode on the default prompt path; +2.7% combined with FP16 prefill).

## DFlash2 vs MTP A/B (2026-12-03)

Tested Strata's tuned Qwen3.8-Flash-Next DFlash2 pack (`qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack`, 324 MiB, Q4_0 weights + Q4_0 selector codebooks, 564 MiB VRAM on GPU3 with `draft_vocab_cyrillic.bin`, `--draft-fallback none`, graphs captured in ~149 ms on ROCm 10 / `gfx906`) against the deployed MTP config (`r3_pf2048_par8`) and a no-drafter baseline (prompt-lookup only, `--pipeline-windows 2` off). Same deployed stack (`layer_split: "12,24,36"`, `parallel: 8`, `--prefill 2048`, `STRATA_HIP_PROMPT_F16=1`, GDN/decode env flags, `cached_tokens: 0`).

| Mode | mean3 decode | chat / code / story | Drafts accepted (chat / code / story) | 17.7K prefill (real) | 69.5K prefill (real) | 10 clients agg | Notes |
|---|---:|---|---|---:|---:|---:|---|
| No drafter (prompt-lookup only) | 35.95–36.55 | 33.5–35.0 / 38.4–38.6 / 35.4–36.1 | 2/12 · 65/129 · 32/81 | 1,602.9–1,604.0 | 1,948.5–1,959.2 | 97.8–107.4 | `--pipeline-windows 2` disabled |
| DFlash2 `--spec 6 --draft-conf 0.35` | 57.18 | 58.0 / 61.7 / 51.9 | 139/250 (56%) · 316/537 (59%) · 226/447 (51%) | 1,596.1 | 1,437.7 (outlier) | 109.3 | 53.9 / 59.0 dec at 17.7K / 69.5K |
| DFlash2 `--spec 6 --draft-conf 0.55` | 60.37 | 61.5 / 65.8 / 53.9 | 135/192 (70%) · 299/411 (73%) · 217/344 (63%) | 672.6 (outlier) | 1,954.9 | 105.0 | 57.3 / 52.7 dec at 17.7K / 69.5K |
| DFlash2 `--spec 6 --draft-conf 0.70` | **60.67** | **61.4 / 67.6 / 53.0** | **134/167 (80%) · 300/379 (79%) · 206/283 (73%)** | 1,602.9 | 1,958.5 | 101.7 | 0/0 drafts at 17.7K & 69.5K (21.3 / 36.7 dec) |
| DFlash2 `--spec 8 --draft-conf 0.55` | 51.17 | 51.8 / 48.6 / 53.1 | 136/199 (68%) · 303/440 (69%) · 216/350 (62%) | **1,610.9** | **1,959.0** | 106.7 | Wider verify window costs more MoE reads |
| **MTP (deployed `tuned.json`)** | **86.28–86.42** | **89.7 / 86.9 / 82.5** | **~86–90% (`--spec 2 --spec-min-p 0.8`)** | 1,517.8–1,523.4 | 1,888.1 | **112.8–124.8** | Keeps `--pipeline-windows 2` & `--batch-mtp` |

Why MTP wins decisively (+42% solo decode, higher 10-client throughput) on 4x MI50 layer split:
1. DFlash2 gathers hidden-state taps from all 4 stages onto GPU3 after each verify window, which architecturally disables `--pipeline-windows 2` (`engine/src/program/generate.cpp`): the 4 cards run sequentially instead of keeping 2 windows in flight across stages.
2. Wide verify windows (`--spec 6..8`) on MI50 multiply MoE expert reads across 48 layers per step (`--spec 8` regresses from 60.4 to 51.2 tok/s).
3. Under concurrent load (`parallel: 8`, 4 groups of 2), MTP drafts inside pipelined groups (`--batch-mtp` + `STRATA_PIPED_MTP=1`), whereas DFlash2 does not.
4. DFlash2's only gains — +4–5% cold prefill (skipping the MTP layer on GPU3: 1,603–1,611 vs 1,518–1,523 tok/s at 17.7K; 1,959 vs 1,888 tok/s at 69.5K), +~1 GiB extra free VRAM on GPU3, and ~40 s faster startup — do not offset −30% decode speed. Production stays on MTP.

## Not measured

Sampled decoding, KL divergence gate for `STRATA_HIP_PROMPT_F16=1` on MI50 (coherence verified on Russian/English/code/vision/69.5K prompts; deterministic hashes repeat identically across runs of the deployed config), long soak, MI60, other models, and the split / GLM images on v0.2.24.

## Files

- `v0224-ab.jsonl` — live baseline, Rounds 1–2, and final verification rows (including `STRATA_PREFILL_TIMING=1` breakdowns).
- `v0224-r3.jsonl` — Round 3 matrix (solo, 17.7K, 69.5K, 10 concurrent clients, VRAM logs).
- `v0224-dflash2-real.jsonl` — DFlash2 (`strata1.q4_0-selq4`, 4 variants, confirmed `df2_active: true`) A/B results.
- `v0224-nodraft.jsonl` — no-drafter (prompt-lookup only, `--pipeline-windows 2` off) baseline captured before enabling `drafting: "dflash2"`.
- `v0224_bench.py`, `r1-variants.json`, `r2-variants.json`, `r3_runner.py`, `df2_bench.py` — harnesses as run.
