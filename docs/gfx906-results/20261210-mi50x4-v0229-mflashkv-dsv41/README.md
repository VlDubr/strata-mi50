# 4x MI50 32 GB, Strata v0.2.29 (engine 0.1.78), MFlashKV + DeepSeek-V4.1-Flash IQ2_XXS, 2026-12-10

Results captured on the deployed 4x MI50 server (`pc-ii`: AMD EPYC 7302, 107.7 GiB RAM, 4x AMD Instinct MI50 32 GB, Ubuntu
Linux `7.0.0-44-generic`, ROCm 10.0 inside `strata-gfx906:0.2.29-mi50-dsv41`, GPU DPM level `high`).

Images built cleanly with `STRATA_ENABLE_MFLASHKV=ON`:
`strata-gfx906:0.2.29-mi50`, `strata-gfx906:0.2.29-mi50-vision`, `strata-gfx906:0.2.29-mi50-dsv41`.

## Hardware Safety & Verification Scope

- `pc-ii` has a single NVMe SSD (`nvme0n1`, PCI `c3:00.0`) hosting the OS and `/data`.
- **`file:` (`O_DIRECT` 4 KiB) is hardware-verified on 4x MI50**: Qwen3.8-Flash-Next QSA KV streaming (`--kv-resident 4096 --kv-ssd file:...`) and DeepSeek-V4.1 persistent conversation slot spill across container restart (`STRATA_DS4_SLOT_KEEP=1 --kv-ssd file:...`).
- **`mflashkv:` RawLocal & `mflashkv_target.ko` are compile-and-URI-parse verified only**: `mflashkv_target.ko` (`601,520 B`) and `target_ctl` (`17,008 B`) compiled cleanly against `/lib/modules/7.0.0-44-generic/build` after adding the Linux `>= 6.12` `no_llseek` compatibility guard, and `mflashkv:` URI parsing passed in `mflashkv_store_test::test_parse`, without unbinding `c3:00.0` or loading the kernel module (`insmod`). Live `mflashkv:` RawLocal IOCTLs and kernel module execution were NOT tested on hardware or against a mock IOCTL device on this single-NVMe host.

## 1. Qwen3.8-Flash-Next MFlashKV A/B (`file:` `O_DIRECT`, 8,400-tok cold prompt)

File: [`qwen38-mflashkv-ab.json`](qwen38-mflashkv-ab.json)

Setup: `strata --serve` on 4x MI50 (`--layer-split 12,24,36 --kv int8 --max-context 16384 --kv-resident 4096 --prefill 2048 --spec 2 --mtp /data/mtp/rt --pipeline-windows 0 --greedy --deterministic --stats`), comparing pinned RAM streaming vs `--kv-ssd file:/data/mflashkv-qwen-test.bin --kv-ssd-gib 16 --kv-ssd-staging-mib 128`.

| Metric | Arm A (Pinned RAM) | Arm B (`file:` `O_DIRECT`) |
| --- | ---: | ---: |
| Output token IDs (42 tokens) | Identical (`42/42`) | **100% bit-identical (`42/42`)** |
| Real prefill (8,400 tok, `reused=0`) | 931.3 tok/s (`9,020.1 ms`) | 788.8 tok/s (`10,649.4 ms`) |
| Decode rate (42 tok) | 50.2 tok/s (`837.3 ms`) | 12.9 tok/s (`3,243.5 ms`, eager SSD streaming) |
| Drafts accepted | 16 / 34 | 16 / 34 |
| KV SSD traffic | — | 188,462 pages read (`4,308 ms`), 50,378 written (`1,489 ms`), 117,440,512 staging bytes |
| Pinned RAM saved / Pages leaked | — | **0.19 GiB saved** / **0 pages leaked on QUIT** |

## 2. DeepSeek-V4.1-Flash (`IQ2_XXS`) Core & `--serve` Tuning Sweeps

Model pack: `ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF` (`IQ2_XXS`, 40 layers x 384 experts, 6 used; 48,824 tensors in 8 files: routed experts 132.1 GB @ 1.94 bpw, Engram 110.81 GB, DSpark 7.97 GB, Vision 0.97 GB; `no GPU kernel: none`).

### 16-Arm Core CLI Sweep (`dsv41-sweep-core.json`, 4,072 tokens, `--max-context 131072 --n 256 --dspark on --vision off`)

Note: in `dsv41-sweep-core.json`, the sweep script's `layers [...]` regex summed GPUs 0–2 (`vram_experts`), omitting GPU 3 (`layers [30, 39] + head`). Total 4-GPU VRAM experts in `serve` logs for the winning stack: **13,903 / 15,744 (88.31%)** single-slot (`--vision on` lazy, `dsv41-sweep-serve.json`) and **13,830 / 15,744 (87.84%)** at `--parallel 4` (`dsv41-deploy-startup.txt`).

| Arm | Key changes | Cold Prefill (tok/s) | Decode (tok/s) | CPU hits (%) / ms | Prompt wait |
| --- | --- | ---: | ---: | ---: | ---: |
| `01_base_tp2_noprof_nocache` | Default `--tp 2`, no profile, no cache | 93.68 | 28.12 | 15.95% / 11.46 ms | 17,815 ms |
| `02_tp1_noprof_nocache` | `--tp 1` | 170.86 | 32.46 | 11.67% / 8.45 ms | 17,900 ms |
| `03_tp1_prof200_nocache` | `+ --expert-profile .../profile-2.00.bin --profile-readonly` | 176.53 | 32.76 | **2.26% / 2.04 ms** | 16,862 ms |
| `04_tp1_prof200_cache_on` | Dynamic cache ON (`4.3 MB/tok` disk) | 167.35 | 31.73 | 0.78% / 4.10 ms | 17,242 ms |
| `06_copy_pin` / `07_copy_pin_ro` | `--mmap-experts off`, `DS4_COPY_PIN=1`, `DS4_COPY_PIN_RO=1` | 174.38–174.60 | 33.79–33.85 | 2.26% / 1.87–1.88 ms | **0 ms** |
| `09_ring256_slab1024` | `+ DS4_RING_MB=256 DS4_ATTN_SLAB=1024` | 178.79 | 37.52 | 2.59% / 2.06 ms | 0 ms |
| **`11_chunk512` (Winner)** | **`+ --prefill-chunk 512 --ssd-cache 0`** | **205.22** | **38.37** | **2.39% / 1.98 ms** | **0 ms** |
| `12_dq_old1` | `+ DS4_DQ_OLD=1` | 202.98 | 38.43 | 2.39% / 1.91 ms | 0 ms |
| `13_sdma0` | `+ HSA_ENABLE_SDMA=0` | 197.66 | 38.44 | 2.39% / 1.83 ms | 0 ms |

### `--serve` DSpark Grid & Cold Prefill Scaling (`dsv41-sweep-serve.json`, winning `11_chunk512` + `--vision on`, `reused=0`)

- **100% greedy parity (`parity=true`) across all 9 DSpark grid arms** (`spec=0`: 204.93 prefill / 22.31 decode):
  - Best arm `03_conf050_cum00` (`dspark_conf=0.5`, `STRATA_DS4_DSPARK_CUM=0.0`): **225.60 tok/s prefill**, **38.83 tok/s decode** (+74% over DSpark OFF), 178/225 (**79.1%**) drafts accepted.
- **Cold (`reused=0`) prefill scaling (`dspark_conf=0.5`)**: 2,044 tok -> **176.94 tok/s** (`46.43` dec), 4,072 tok -> **225.42 tok/s** (`42.77` dec), 8,190 tok -> **256.08 tok/s** (`45.96` dec), 16,368 tok -> **263.49 tok/s** (`36.58` dec).

## 3. Live `strata-dsv41` API Deployment E2E (`dsv41-live-e2e.json`)

Deployed via [`deploy/mi50/run-dsv41.sh`](../../../deploy/mi50/run-dsv41.sh) (`dsv41-config-sanitized.json`: `--parallel 4 --vision on --kv-ssd file:/data/mflashkv-dsv41-slots.bin --kv-ssd-gib 32 --kv-ssd-staging-mib 128`). See [`dsv41-deploy-startup.txt`](dsv41-deploy-startup.txt): ready in 84.9 s, `/props` `total_slots: 4`, `/v1/status` `concurrency: {serving: 4, requested: 4}`, **13,830 / 15,744 (87.84%) VRAM experts**, `1,914` (`16.4 GB`) CPU pinned RO, `592–600 MiB` free per GPU.

| Check | Scope & Honest Metrics | Result |
| --- | --- | --- |
| 1. Health / Models / Slots | `/health` (`loaded: true, images: true`), `/props` (`total_slots: 4`), `/v1/status` (`serving: 4`) | PASS |
| 2. OpenAI chat | Math/Python (`57.6 tok/s`, `27/28` drafts), streaming (`41.4 tok/s`), Russian (`34.7 tok/s`) | PASS |
| 3. OpenAI DSML tool call | `get_weather("Tokyo")` JSON args parsed via DSML template | PASS |
| 4. Anthropic `/v1/messages` | Non-stream (`12`) + SSE stream (`text_delta`, `message_stop`) | PASS |
| 5. Cold long-context needles (`cached_tokens: 0`) | 16K (15,668 tok, `POLARIS-6274`): **270.8 tok/s** real prefill, 58.1 s wall; 32K (31,273 tok, `ANTARES-3819`): **275.9 tok/s** real prefill, 41.0 tok/s decode, 113.6 s wall | PASS |
| 6. Lazy Vision (`--vision on`) | 256x256 PNG (red square on blue background) identified accurately | PASS |
| 7. 4-way concurrent streaming | 4 simultaneous requests x 160 tok = **640 tok in 15.257 s = 41.95 tok/s aggregate** | PASS |
| 8. MFlashKV persistent slot spill (`docker restart -t 30`) | Turn 1 cold (`3,005` tok, `cached_tokens=0`, `14.931 s`, `207.3 tok/s` real prefill) -> restart wrote 3 conversations (`22,009` 4 KiB pages) to `O_DIRECT` file + 3 `DS4META3` `.meta` (`0` `.bin`) -> Turn 2 (`3,036` tok, **`cached_tokens=3,022`**, 14 new tok) restored from SSD (`0.0 s` rounded in engine log, `621.2 ms` new prompt read + `115.1 ms` decode = **`0.751 s` end-to-end HTTP wall**) -> **`HYPERION-5092`** | PASS |

## Files

- `dsv41-sweep-core.json` — 16-arm core CLI tuning sweep on 4x MI50
- `dsv41-sweep-serve.json` — `--serve` DSpark threshold grid, cold 2K–16K scaling, `--parallel 2/4` capacity probes
- `dsv41-live-e2e.json` — 8-check live HTTP API + 4-way concurrency + persistent MFlashKV SSD restart E2E results
- `qwen38-mflashkv-ab.json` — Qwen3.8-Flash-Next `file:` `O_DIRECT` vs pinned RAM 8,400-token bit-identity A/B
- `gpu-unit-tests.txt` — Linux 7.0 kmod compile check, 5 MI50 GPU native unit tests, Qwen3.8 v0.2.29 baseline regression, 639 container Python tests
- `dsv41-deploy-startup.txt` — sanitized production container startup log excerpt (`84.9 s` READY, 4-GPU expert totals `13,830 / 15,744`, `1,914` CPU RO, `O_DIRECT` MFlashKV open, `--parallel 4`)
- `dsv41-config-sanitized.json` — deployed `dsv41.json` config with `api_key` redacted
