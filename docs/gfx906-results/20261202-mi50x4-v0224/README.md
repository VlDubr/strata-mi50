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

## Not measured

Sampled decoding, KL divergence gate for `STRATA_HIP_PROMPT_F16=1` on MI50 (coherence verified on Russian/English/code/vision/69.5K prompts; deterministic hashes repeat identically across runs of the deployed config), long soak, MI60, other models, and the split / GLM images on v0.2.24.

## Files

- `v0224-ab.jsonl` — live baseline, Rounds 1–2, and final verification rows (including `STRATA_PREFILL_TIMING=1` breakdowns).
- `v0224-r3.jsonl` — Round 3 matrix (solo, 17.7K, 69.5K, 10 concurrent clients, VRAM logs).
- `v0224_bench.py`, `r1-variants.json`, `r2-variants.json`, `r3_runner.py` — harnesses as run.
