<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">strata-mi50 · Strata for AMD Instinct MI50 / MI60 (gfx906)</h3>

<p align="center">
  Native wave64 inference for Qwen, GLM and DeepSeek on ROCm 10.
</p>

<p align="center">
  <a href="#highlights">Highlights</a> · <a href="#performance">Performance</a> ·
  <a href="#quick-start"><b>Quick start</b></a> · <a href="#all-cards-split-tensor-parallel">All-cards split</a> · <a href="#deepseek-v41-flash">DeepSeek</a> · <a href="#glm-53-flash">GLM-5.3-Flash</a> ·
  <a href="#tuning-for-mi50">Tuning</a> · <a href="#documentation">Docs</a> · <a href="#project-lineage">Lineage</a>
</p>

<p align="center"><b>English</b> · <a href="README.ru.md">Русский</a></p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/tag/v0.2.47"><img src="https://img.shields.io/badge/upstream-Strata_v0.2.47-0ab887" alt="Upstream Strata v0.2.47"></a>
  <img src="https://img.shields.io/badge/GPU-MI50_%2F_MI60_(gfx906)-ED1C24?logo=amd&logoColor=white" alt="AMD Instinct MI50 / MI60, gfx906">
  <img src="https://img.shields.io/badge/ROCm-10.0-475569" alt="ROCm 10.0">
  <img src="https://img.shields.io/badge/Qwen-262K_context-6f42c1" alt="262K-token context">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT license"></a>
</p>

**Upstream base · Strata v0.2.47 / `03bfd7fa6`** · engine 0.1.99 · llama.cpp / ggml pin `3cf03257` ·
branch [`mi50`](https://github.com/VlDubr/strata-mi50/tree/mi50)

[Strata](https://github.com/Niko1221/Strata) serves mixture-of-experts models. This fork extends upstream’s RDNA support to gfx906 with a native `STRATA_HIP_GFX906` build and [deployment scripts](deploy/mi50/).

## Highlights

| Model on 4× MI50 32 GB | Quantization | One request | Aggregate decode | Tested configuration |
| --- | --- | ---: | ---: | --- |
| [Qwen3.8-Flash-Next](#performance) | `UD-Q5_K_XL` | 86.4 tok/s | 112.8–124.8 tok/s · N=10 | 262,144 tokens per conversation |
| [GLM-5.3-Flash](#glm-53-flash) | `UD-Q4_K_XL` | 36 tok/s | 37 tok/s · N=4 | 131,072 tokens · vision and tools |
| [DeepSeek-V4.1-Flash](#deepseek-v41-flash) | `IQ2_XS` | 30.3 tok/s | **115.1 tok/s · N=8** | Stage 2B · vision and SSD KV cache |

> [!NOTE]
> Each row uses its own workload and release. N counts concurrent requests. All measurements used MI50 32 GB cards. Support for gfx906 is experimental and MI60 remains untested.

- **Qwen throughput.** Two tuning rounds raised mean decode across three fixed prompts from 55.9 to 86.4 tok/s (+55%) with byte-identical greedy output. Eight greedy prompts also matched byte for byte in solo and batch runs.
- **Qwen capacity.** Four groups of three slots keep all 24,576 experts in VRAM at full context. For one request, [tensor parallelism](#all-cards-split-tensor-parallel) reached 94–99 tok/s using direct writes between GPUs.
- **GLM on four cards.** The 320B model uses a multi-token prediction head and CPU experts. Single-request decode exceeded 3× llama.cpp throughput on the same hardware.
- **DeepSeek concurrency.** Overlapping successive decode steps raised eight-stream throughput from 77.8 to 115.1 tok/s. Maximum time to first token held at 2.82 s.

> [!TIP]
> Start with the [Qwen Docker guide](#quick-start) or jump to the [DeepSeek settings](#deepseek-v41-flash) or [GLM deployment](#glm-53-flash). Build for `gfx906` directly. Leave `HSA_OVERRIDE_GFX_VERSION` unset and avoid RDNA wheels.

## DeepSeek-V4.1-Flash

**Stage 2B · `IQ2_XS` · 2026-12-16**

`DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO`

Stage 2 pipelines micro-batches within one decode step. Stage 2B lets the next step start while other requests are still moving through the four GPUs. At N=8 each stream averaged **14.4 tok/s**.

The live HTTP test used eight diverse prompts, 220 tokens per request, `temp=0.3`, Vision and MFlashKV `O_DIRECT`. Rates are **per request / aggregate** in tok/s. TTFT is the longest wait for the first token at N=8. The earlier baseline used a different suite and configuration.

| Stage | N=1 | N=2 | N=4 | N=8 | Max TTFT |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | — | — / 24.5 | — / 33.9 | — / 27.3 | 20.9 s |
| Stage 1 | 27.9 | 17.8 / 35.6 | 10.7 / 42.7 | 6.2 / 49.8 | 4.37 s |
| Stage 2 | 30.2 | 21.2 / 42.4 | 14.5 / 57.9 | 9.7 / 77.8 | 2.82 s |
| **Stage 2B** | **30.3** | **26.2 / 52.4** | **21.2 / 84.8** | **14.4 / 115.1** | **2.82 s** |

**Cold prefill** processed 8,444 tokens in 22.92 s (**368.4 tok/s**). Decode then ran at 28.1 tok/s. **Warm restore** from the MFlashKV SSD took **0.13 s** for the same context (~67K tok/s effective, counting cached tokens).

<details>
<summary><b>Benchmark settings and deployed environment</b></summary>

The earlier run used `--experts 8 --parallel 4 --dspark on`. Stage 1 used `DS4_BATCH_ATTN=0`, `PIPE=0` and `--threads off`. Stage 2 enabled `--threads on` and the HIP defaults `DS4_BATCH_ATTN=1` and `DS4_PIPE_MB=auto`. Stage 2B added `DS4_CPIPE_K=auto` in the four-card configuration. The binary defaults to `0`.

**Deployed profile** · 4× AMD Instinct MI50 32 GB (gfx906), AMD EPYC 7302 (16 cores / 32 threads), 107 GB RAM, ROCm 10.0, DPM `high`. VRAM held 10,714 / 15,360 experts (69.8%, 79.6% on GPU 0). All 4,646 / 4,646 CPU experts occupied 53.2 GB of pinned RAM.

The arguments below show the measured settings. Replace `file:…` with the SSD path for the 32 GiB `O_DIRECT` cache.

```text
DS4_SPLIT=9,10,11,10
DS4_FAT_ROWS=24
DS4_BATCH_ATTN=1
DS4_PIPE_MB=auto
DS4_CPIPE_K=auto

--parallel 8 --dspark none --experts 5 --tp 1 --threads on
--cpu-threads 16 --prefill-chunk 768 --mmap-experts off
--no-expert-cache --ssd-cache 0 --vision on --kv-ssd file:…
```

</details>

<details>
<summary><b>How the four-GPU pipeline works</b></summary>

- **Foundation** [`b201a9afb`](https://github.com/VlDubr/strata-mi50/commit/b201a9afb) introduced `DS4_FAT_ROWS=24`, a 32-row prompt tile, int8 activation sums for `Q5_K`, `Q4_K` and `Q2_K`, `mv_kernel` specializations for `NC=2,6,8`, 2+2 DSpark drafting and bit-exact AVX2 multi-token `Q3_K`.
- **Stage 1** [`52661cce6`](https://github.com/VlDubr/strata-mi50/commit/52661cce6) parallelized `moe_win_group_kernel` across 128 threads and capped `DS4_WIN_NE` at a default of 4 on HIP. It skips unnecessary quantization using `active_k`, bypasses indexer projection and scoring when all compressed keys fit, truncates `draft_multi` at `max_k` and adds optional `DS4_PLACE_GLOBAL=1`.
- **Stage 2** [`91c40449c`](https://github.com/VlDubr/strata-mi50/commit/91c40449c) added HIP `__nanosleep` backoff to all five GPU spin waits. With that change, `--threads on` went from a 28% slowdown to the fastest multi-GPU path. The scheduler uses `kRing=256`, out-of-order `serve_lane()`, a mailbox bypass when all experts fit in VRAM and automatic `ahead_mode=0` when all CPU experts fit in RAM. Batched `attn_core_multi` reads `i_wq_b`, `i_wproj` and `i_wk` once per layer across conversations. Two slots overlap micro-batches within a step.
- **Stage 2B** [`843d96da4`](https://github.com/VlDubr/strata-mi50/commit/843d96da4) keeps four slots active across steps with `Dev::hand[4]`, `Src::x_stage[4]`, `eg_pipe[4]` and dedicated `sample_st` and `pipe_ev[4]` on `head_dev`. Each slot cycles through `FREE → IN_FLIGHT → READY → FREE`. The pipeline drains gracefully on `EOS`, `max_tokens`, `STOP`, `GEN` and `QUIT`.

</details>

<details>
<summary><b>Bitwise checks and live HTTP stress tests</b></summary>

With `--multi-check --n 20`, every row matched bit for bit (`max |d| = 0`).

- `--parallel 4` · **76/76** rows for K=2, K=3 (1+1+2) and K=4 (1+1+1+1).
- `--parallel 8` · **152/152** rows for K=3 (2+3+3) and K=4 (2+2+2+2). This check reached **105.85 tok/s**, 4.21× the solo rate of 25.17 tok/s.

In the same container, solo HTTP responses matched **4/4** concurrent responses character for character (N=4, `DS4_CPIPE_K=auto`), both without penalties and with `seed=42, presence_penalty=0.5, frequency_penalty=0.3`. Hardware tests also covered mid-flight `STOP`, staggered arrivals (2 → +4) and MFlashKV `O_DIRECT` transitions.

</details>

### Earlier DSpark baseline · IQ2_XXS

The v0.2.29 [DeepSeek launcher](deploy/mi50/run-dsv41.sh) ran `strata-dsv41` with 131,072 tokens of context, `--parallel 4`, DSpark, lazy Vision loading and DSML tool calls. The single-slot 4K greedy sweep reached **38.8 tok/s**. The live four-slot API delivered **33.4–57.6 tok/s** for one stream and **41.95 tok/s** total for four. Cold 16K–32K prefill reached **271–276 tok/s** (`cached_tokens: 0`).

> [!NOTE]
> `-DSTRATA_ENABLE_MFLASHKV=ON` enables SSD KV offload and persistent slots in 4 KiB blocks. Only `file:` with `O_DIRECT` was hardware-tested on four MI50s. For `mflashkv:` RawLocal, verification covered URI parsing and compilation of `mflashkv_target.ko` only. No live or mock IOCTL tests were run.

[Benchmark data](docs/gfx906-results/20261210-mi50x4-v0229-mflashkv-dsv41/README.md) · [v0.2.29](docs/GFX906.md#upstream-v0229-synchronization-2026-12-10)

## Performance

### Qwen3.8-Flash-Next

**4× MI50 32 GB, Unsloth UD-Q5_K_XL, engine 0.1.72 (Strata v0.2.24), 2026-12-02.** AMD EPYC 7302, 107 GB RAM, Ubuntu, ROCm 10.0
in the container, GPU DPM level `high`. Qwen3.8-Flash-Next, int8 KV cache, MTP speculative decoding, layer split
12 / 24 / 36, 8 batch slots with the vision encoders, all 24,576 experts resident in VRAM with zero prefill borrow on
all four cards.

| | Deployed (8 slots, tuned) |
| --- | ---: |
| Context per conversation | **262,144** |
| Decode, 1 request | **86.4 tok/s** (chat 89.6 · code 87.0 · story 82.7; 88.0 without FP16 prefill) |
| Decode after a 17.7K / 69.5K-token prompt | 85.6 / 75.3 tok/s |
| Decode, 10 at once, total | **112.8–124.8 tok/s** |
| Prefill, real | **1,518–1,523 tok/s** (17.7K doc) · **1,888 tok/s** (69.5K doc, `cached_tokens` 0) |
| Prefill, effective | equal to real: no K/V reuse in these runs |

<details>
<summary><b>Qwen · deployed flags and environment</b></summary>

The deployed config uses `--prefill 2048` and adds `STRATA_LFUSE=1`, `STRATA_SH_STREAM=1`,
`STRATA_VERIFY_ASYNC_LAUNCH=1`, `STRATA_HIP_PROMPT_F16=1`, `STRATA_GDN_HEAD=1`, `STRATA_GDN_PP=2`,
`STRATA_GDN_CONVL2=2`, `STRATA_GDN_NOY=1`, `STRATA_CVEC_FUSE=1`, `STRATA_TOPK_REG_MIN_BLOCKS=4096` and
`STRATA_SPLIT_OWN=1` on top of `STRATA_PW_WITH_BATCH=1`, `STRATA_PIPED_MTP=1` and `--batch-mtp`.

</details>

<details>
<summary><b>How it was measured, and what was not</b></summary>

- **Solo decode**: four fixed greedy prompts (chat/code/story 500 tokens, 2 reps; a 17.7K-token document 200 tokens, 1
  rep) on fresh container starts with `cached_tokens` 0. `mean3` is 86.28–86.42 tok/s (+2.7% vs v0.2.24 baseline
  83.90–84.12); with `STRATA_LFUSE=1` + `STRATA_SH_STREAM=1` + `STRATA_VERIFY_ASYNC_LAUNCH=1` alone (default BF16/FP32
  prompt path), `mean3` reaches **88.00 tok/s** (+4.6%).
- **10 at once**: `par_bench.py 10` (10 different prompts at once, greedy, streaming, 300 tokens each): 112.8–124.8 tok/s
  vs 116.6 tok/s baseline. *Total* is all output tokens divided by wall time from first send to last token.
- **Real prefill**: new prompt tokens per second of prompt processing (`prompt_read / prompt_ms`), `cached_tokens` 0.
  17.7K cold document jumped from **1,180 to 1,518–1,523 tok/s (+29%)** and a 69.5K cold document ran at **1,888 tok/s**.
  **Effective prefill** counts reused tokens too; with no reuse it equals the real rate.
- **Exactness**: deterministic hashes repeat identically across runs of the deployed config (`chat`, `code`, `story`,
  `long`); `STRATA_HIP_PROMPT_F16=1` changes prompt rounding bits (same as upstream's RX 6000 / 780M default).
- **Not measured**: sampled decoding, formal KL gate on MI50 for `STRATA_HIP_PROMPT_F16=1`, long soak, MI60, other
  models, the split and GLM images on v0.2.24.
- The v0.2.24 checks and tuning rounds, with raw payloads, phase profiles and harnesses:
  [docs/gfx906-results/20261202-mi50x4-v0224](docs/gfx906-results/20261202-mi50x4-v0224/README.md) and
  [docs/GFX906.md](docs/GFX906.md#upstream-v0224-synchronization-2026-12-02). Earlier v0.2.19 (84.3 solo / 1,187
  real prefill, engine 0.1.65) and v0.2.12 results are kept in
  [docs/GFX906.md](docs/GFX906.md#upstream-v0219-synchronization-2026-11-22).

</details>

### How 12 requests share four cards

```mermaid
flowchart LR
    clients["Clients<br/>OpenAI and Anthropic API, web chat"] --> server["terminal/serve/server.py<br/>12 batch slots = 4 groups of 3"]
    server --> g0
    subgraph split["Layer split: each card owns 12 of the 48 layers"]
        direction LR
        g0["MI50 0<br/>layers 0–11"] --> g1["MI50 1<br/>layers 12–23"] --> g2["MI50 2<br/>layers 24–35"] --> g3["MI50 3<br/>layers 36–47"]
    end
```

The four slot groups move through the cards like a pipeline, so each card works on a different group at the same
time. Each card keeps its own layers, experts and K/V. With `--kv-resident 32768`, each conversation keeps 32,768 K/V
cells per attention layer in VRAM and the rest in pinned host RAM. That cuts a slot's VRAM cost from 0.50 to 0.29 GiB
per card, so all experts stay in VRAM even with 12 slots at 262,144 tokens.

## Quick start

**Qwen3.8-Flash-Next · Unsloth `UD-Q5_K_XL`**

### Requirements

| | |
| --- | --- |
| **GPUs** | 4× AMD Instinct MI50 32 GB for the profiles below |
| **Host** | Linux with the `amdgpu` kernel driver (`/dev/kfd`, `/dev/dri`) and Docker. The image brings ROCm 10. |
| **CPU / RAM** | x86-64 with AVX2; tested with 92 GB RAM (the parallel profile uses 63 GB) |
| **Disk** | about 170 GB for the model data: the UD-Q5_K_XL download is 158 GB, MTP files and the pack add about 8 GB |

### 1. Build the image

```sh
git clone --branch mi50 https://github.com/VlDubr/strata-mi50.git
cd strata-mi50
docker build -t strata-mi50 -f deploy/mi50/Dockerfile .
```

The image is [`mixa3607/rocm-gfx906`](https://hub.docker.com/r/mixa3607/rocm-gfx906) (ROCm 10 built for gfx906) plus
the Strata engine compiled with `-DSTRATA_HIP_GFX906=ON` for `gfx906`.

### 2. First start: download and prepare the model

```sh
export STRATA_API_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
SETUP_ARGS="--family unsloth --model UD-Q5_K_XL --gpus 0,1,2,3 --kv int8 --host 0.0.0.0 --api-key $STRATA_API_KEY" \
  deploy/mi50/run.sh
docker logs -f strata-mi50
```

The first start runs Strata's setup inside the container. Setup downloads the model into `~/strata-data`, prepares it,
writes the config to `~/strata-data/config/strata-unsloth-ud-q5_k_xl.json` and starts the server. Later starts skip
setup and take about three minutes. `run.sh` takes `DATA`, `PORT`, `IMAGE` and `NAME` from the environment.

### 3. Choose a profile

Edit `~/strata-data/config/strata-unsloth-ud-q5_k_xl.json` and restart with `deploy/mi50/run.sh`. Keep the other keys
that setup wrote (`api_key`, `tokenizer`, `log` and so on).

| Profile | Use it for | One request | Ten at once |
| --- | --- | ---: | ---: |
| **Parallel** (the tested deployment) | several users, agents, batch jobs | 84 tok/s | 117–121 tok/s total |
| **Solo** | one user who wants the fastest single answer | 84 tok/s | 79 tok/s total, queued |

The parallel profile's `STRATA_PW_WITH_BATCH=1` keeps the solo path's pipeline overlap when batch slots are on
(62.9 → 84.3 tok/s for one request); `STRATA_PIPED_MTP=1` with `--batch-mtp` gives each slot its own MTP draft
state in the pipelined groups. Both were measured on v0.2.19 ([Performance](#performance)).

**Parallel profile:**

```json
{
  "args": [
    "--pack", "/data/packs/unsloth-ud-q5_k_xl",
    "--native", "/data/models/unsloth-UD-Q5_K_XL/Qwen3.8-Flash-Next-UD-Q5_K_XL-00001-of-00006.gguf",
    "--expert-profile", "/opt/strata/data/expert-profile.bin",
    "--expert-cache", "auto",
    "--mtp", "/data/mtp/rt",
    "--kv", "int8",
    "--prefill", "3072",
    "--spec", "2",
    "--spec-min-p", "0.8",
    "--mtp-q4", "head",
    "--mtp-draft-vocab", "/opt/strata/data/draft_vocab_cyrillic.bin",
    "--pipeline-windows", "2",
    "--max-context", "262144",
    "--kv-resident", "32768",
    "--trim-stage-weights",
    "--resident-budget-gib", "24",
    "--batch-mtp"
  ],
  "env": { "STRATA_PW_WITH_BATCH": "1", "STRATA_PIPED_MTP": "1" },
  "gpu": [0, 1, 2, 3],
  "layer_split": "12,24,36",
  "parallel": 12
}
```

<details>
<summary><b>Solo profile</b>: the differences from the parallel profile</summary>

- `--max-context 131072` and `--resident-budget-gib 48`.
- Remove `--kv-resident 32768` and `--trim-stage-weights`.
- `"layer_split": "auto"`, and remove `"parallel"`.

With batch slots on, the engine turns `--pipeline-windows 2` off for a single request, which is why one request is
faster in the solo profile.

</details>

### 4. Pin the GPU clocks (host)

At the default DPM level `auto`, decode on MI50 is about 13% slower. This service sets every card to `high` at boot and
waits for the cards to appear first (`EXPECT` cards, 4 by default).

```sh
sudo install -m 0755 deploy/mi50/host/amdgpu-perf-high.sh /usr/local/sbin/
sudo install -m 0644 deploy/mi50/host/amdgpu-perf-high.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now amdgpu-perf-high.service
cat /sys/class/drm/card*/device/power_dpm_force_performance_level   # expect "high" for each card
```

### 5. Connect

| | |
| --- | --- |
| Web chat | `http://<host>:8095/` |
| OpenAI API | `http://<host>:8095/v1` |
| Anthropic API | `http://<host>:8095/v1/messages` |
| Slots in use | `http://<host>:8095/v1/status` (`concurrency.serving`) |

```sh
curl http://<host>:8095/v1/chat/completions \
  -H "Authorization: Bearer $STRATA_API_KEY" -H "Content-Type: application/json" \
  -d '{"model": "qwen3.8-flash-next-unsloth-ud-q5_k_xl",
       "messages": [{"role": "user", "content": "Hello!"}]}'
```

> [!WARNING]
> `--host 0.0.0.0` opens the server on every network interface. Always use a strong API key and a firewall. The config
> file holds the key: never publish it.

<details>
<summary><b>Build without Docker</b></summary>

[deploy/mi50/Dockerfile](deploy/mi50/Dockerfile) is the build recipe. On a host with ROCm for gfx906 in `/opt/rocm`:

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -c "import setup; print(setup.get_llama_cpp())"     # the pinned llama.cpp source
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906 \
  -DSTRATA_PORTABLE=ON -DSTRATA_PREFILL_MMQ=OFF -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DSTRATA_GGML_DIR="$PWD/third_party/llama.cpp"
cmake --build build --target strata
```

Then copy the engine to `engine/` and write `engine/BUILD.json` as the Dockerfile's stamp step does. Setup reuses an
engine stamped this way. Without the stamp, `setup.sh --experimental-gfx906` builds the fork's older wave64 backend
(`STRATA_ENABLE_HIP`), which is deprecated for deployment; the `hip-gfx906` CMake preset builds that backend too and is
kept for its tests. Never set `HSA_OVERRIDE_GFX_VERSION`.

</details>

## All-cards split (tensor parallel)

For Qwen3.8-Flash-Next there is a third way to run the model: `strata-split` gives every card a share of every layer, so all four cards
read weights at once instead of one at a time. It answers one person faster than either profile above. The layer split still wins for
many users and long contexts.

**4× MI50 32 GB, UD-Q5_K_XL, 2026-11-07 and 2026-11-08 (Strata v0.2.12, engine 0.1.58).** The layer split's rows for 4 and 10 requests are
the v0.2.12 two-profile round ([docs/GFX906.md](docs/GFX906.md#upstream-v0212-synchronization-2026-11-08)); the v0.2.19 deployed numbers are in
[Performance](#performance). The rest are the fixed greedy prompts; a range covers the runs of both days.

| | Layer split, solo | Layer split, parallel | All-cards split |
| --- | ---: | ---: | ---: |
| Context per conversation | 131,072 | **262,144** | 131,072 |
| Decode, 1 request | 87 tok/s | 63 tok/s | **94-99 tok/s** |
| Decode, 4 at once, total | 79 tok/s | **119 tok/s** | 88-120 tok/s |
| Decode, 8 at once, total | not measured | not measured | 100-120 tok/s |
| Decode, 10 at once, total | 79 tok/s | **172 tok/s** | at most 8 slots |
| Prefill, 17.7K tokens | **1,060 tok/s** | **1,073 tok/s** | 770-900 tok/s |
| Load | 2-3 min | 2-3 min | 1-2.5 min |

The split engine supports images. On 17 checked prompts the answers were right as often as the layer split's, and 11 were identical to the character. Three
fresh starts under load gave the same answers and no stall.

```sh
deploy/mi50/run.sh                                 # once: setup downloads the model and writes the config
docker build --build-arg BASE=strata-mi50 -t strata-mi50-split -f deploy/mi50/Dockerfile.split .
docker stop strata-mi50 && deploy/mi50/run-split.sh
docker stop strata-split && deploy/mi50/run.sh     # back to the layer split
```

The first start writes `~/strata-data/config/split.json` from the Qwen config. The API, the port and the model name stay the same.

**Limits.** All conversations share one K/V pool of 225,024 positions, so four full 131,072-token conversations do not fit at once. The
image was tested with the picture-reader Qwen image as `BASE`. `FNX_PRECAP=0` in the config is required: without it, a prompt could wait
about 5 minutes on several slots. [docs/SPLIT_ENGINE.md](docs/SPLIT_ENGINE.md#mi50-gfx906) has the details.

**P2P.** The cards reach each other directly: 12-24 GB/s for stores into a peer's VRAM, with no wrong word. The split engine uses this for
its sums. The layer split gains nothing from it: the hand-off between cards is not what limits it.

## GLM-5.3-Flash

GLM-5.3-Flash (GGUF architecture `glm5-next`, 320B parameters, 288 experts) runs on Strata's DeepSeek engine path
(`strata-dsv41`), built for gfx906. The model does not fit in 128 GB of VRAM: the most-used experts stay on the cards and the
rest run on the CPU from RAM. Its image holds both engines, and only one model runs at a time.

**4× MI50 32 GB, Unsloth UD-Q4_K_XL (199.7 GB), 2026-11-08, Strata v0.2.12.** AMD EPYC 7302, six DDR4-3200 DIMMs, 91 GB RAM, context 131,072,
four conversations, multi-token head with two drafts, picture tower on. Sampled at the model card's settings, API rates.

| | llama.cpp b11786 | Strata |
| --- | ---: | ---: |
| Decode, one answer | 10.8 tok/s | **36 tok/s** |
| Decode, two answers at once, total | not measured | 31 tok/s |
| Decode, four answers at once, total | not measured | 37 tok/s |
| Prefill, 14K tokens | not measured | **183-192 tok/s** |
| Prefill, 28K tokens | not measured | 185-191 tok/s |
| 14K-token prompt with a new end, from a restore point | not measured | 10 s instead of 180 s |
| Load | about 14 min | about 3 min |

Prefill is measured with `--prompt-ring 16`: a prompt's experts that are not in VRAM go to the cards over PCIe
instead of being computed on the CPU. Without it, 14K tokens read at 78 tok/s. [docs/GLM5.md](docs/GLM5.md#prompts) has the details.

What works: the OpenAI and Anthropic APIs, streaming, tool calls, pictures, thinking off (`reasoning_effort: none`,
`enable_thinking: false`, or Anthropic `thinking: disabled`), restore points. Against llama.cpp on the same weights, greedy
tokens match until a near-tie of the top two tokens. With drafts on and off the tokens are the same. Conversations together give
the same logits bit for bit as each alone.

### Requirements

| | |
| --- | --- |
| **GPUs** | 4× AMD Instinct MI50 32 GB |
| **RAM** | tested with 91 GB: the model locks 76 GB and about 12 GB stay free |
| **Disk** | 200 GB for the GGUF files; the pack adds about 6 MB, as it reads the GGUF files in place |
| **Docker** | `--cap-add SYS_ADMIN`, which `run-glm5.sh` passes: `--ram-stripe` reads the frames of its pages |

### Start it

Build the [Qwen image](#1-build-the-image) first, then the GLM image over it. The tested image used the Qwen image with the
vision encoders as its base; `BASE` selects another one.

```sh
docker build --build-arg BASE=strata-mi50 -t strata-gfx906:0.2.12-mi50-glm5 -f deploy/mi50/Dockerfile.glm5 .
```

1. Put the GGUF files and `mmproj-BF16.gguf` in one folder, then write the pack with `tools/dsv41/pack_glm5.py`.
2. Add an expert profile. Without one the CPU takes 33% of the expert picks instead of about 21%.
3. Write `~/strata-data/config/glm5.json`. Do not name it `strata-*.json`, or the Qwen image's setup takes it.
4. Run `deploy/mi50/run-glm5.sh`.

[docs/GLM5.md](docs/GLM5.md#deployment) has the exact commands, the config and how to make the profile.

The API is on the same port as Qwen, and the model's name is `glm-5.3-flash`:

```sh
curl http://<host>:8095/v1/chat/completions \
  -H "Authorization: Bearer $STRATA_API_KEY" -H "Content-Type: application/json" \
  -d '{"model": "glm-5.3-flash", "reasoning_effort": "none",
       "messages": [{"role": "user", "content": "Hello!"}]}'
```

### Switch between the models

Both models take every GPU and port 8095, so stop one before you start the other. Stopping GLM frees its 76 GB of RAM.

```sh
docker stop strata-mi50 && deploy/mi50/run-glm5.sh    # Qwen to GLM
docker stop strata-glm5 && deploy/mi50/run.sh         # GLM to Qwen
```

`run-glm5.sh` refuses to start beside the Qwen container. `run.sh` has no such check: with GLM running, Qwen does not start
because the port is taken.

### Limits

- **`--ram-stripe 33.5,65.5` fits one machine.** The numbers are where that machine's RAM regions end, in GiB. Find your own
  bounds with the method in [docs/GLM5.md](docs/GLM5.md#deployment), or leave the switch out. The experts then read from the
  page cache, at about 30 tok/s on this machine.
- **Two answers at once are slower in total than one alone.** The head drafts only while one conversation is answering.
- **Start other large workloads first.** While it loads, the model takes all the RAM it can for a moment. If the RAM is not
  free, it falls back to the page cache.
- **Prefill is slow:** the CPU's share of the experts limits it.
- **No video or audio, no tensor parallel.** A fifth conversation takes the seat used longest ago, and the conversation that
  leaves is read again from its first token.

## Tuning for MI50

Each setting below was measured on the 4× MI50 machine of [Performance](#performance). Details and raw records are in
[docs/GFX906.md](docs/GFX906.md).

<details>
<summary><b>Qwen · measured settings and switches to avoid</b></summary>

| Setting | What it does | Measured effect |
| --- | --- | --- |
| `--mtp-draft-vocab …/draft_vocab_cyrillic.bin` | Draft-head token subset that includes Cyrillic. Setup's default subset has almost none. | +15% decode, +23% on Russian text |
| `--spec 2 --spec-min-p 0.8` | Short verify windows of at most two draft rows | +3 to +5% with the Cyrillic subset |
| `--mtp-q4 head` | Draft head as Q4_0 copies; the verified text is unchanged | +1% |
| `--pipeline-windows 2` | Overlaps verify windows across the layer-split cards | the serial loop is 13% slower |
| `--kv-resident 32768` | 32K K/V cells per layer in VRAM, the rest in pinned RAM | slot cost 0.50 → 0.29 GiB per card |
| `--trim-stage-weights` | Each card allocates only its own layers' dense weights (needs an explicit `layer_split`) | about 3 GiB per card freed |
| `"parallel": 12` with `"layer_split": "12,24,36"` | 12 slots that `--batch-groups auto` runs as 4 groups of 3 | 170.4 tok/s total for 10 requests; 10 slots run as 2 groups of 5 and give 128.1 |
| GPU DPM level `high` | Fixed GPU clocks | `auto` is about 13% slower |
| `HSA_ENABLE_SDMA=0` | Copies by shader instead of the SDMA engines | [why](docs/GFX906.md#why-the-t5810-deployment-runs-hsa_enable_sdma0-2026-10-11) |

**Keep these off on MI50:**

| Switch | Result on MI50 |
| --- | --- |
| The opt-in batch switches of [docs/BATCHING.md](docs/BATCHING.md) (`STRATA_BATCH_GDN_GROUPS`, `STRATA_QSA_SLOTS`, `STRATA_SLOT_COPY_DIRECT` and the rest) | 10 requests fell to 57.5 tok/s total, some to 2–7 tok/s |
| `STRATA_MTP_STAGE0=1` (draft layer on the first card) | −10% |
| `STRATA_SIDE_MIXER`, `STRATA_DF_BRANCH=1` | −2% to −14% |
| `STRATA_HC_Q8=1` | different output text, −1% |
| `STRATA_NORM_ROPE=1` | fails `rope_parity` on gfx906 |
| `--resident-budget-gib 40` instead of 24 (parallel profile) | no gain (160.4 tok/s) |

Upstream's other engine switches and their gfx906 status:
[startup parameters added in v0.1.45](docs/GFX906.md#startup-parameters-added-in-v0145),
[docs/DETAILS.md](docs/DETAILS.md) and `./engine/strata --help`.

</details>

## Troubleshooting

- **Decode is about 13% slow.** Check the DPM level (step 4). The cards can appear after an early boot service runs;
  the service in `deploy/mi50/host/` waits for them.
- **A shell in the image.** Pass `--entrypoint sh` to `docker run`. The default entry point runs setup, and without
  the data volume it can start a full model download into an anonymous volume.
- **Logs.** `docker logs strata-mi50` for the server, `~/strata-data/logs/strata-unsloth-ud-q5_k_xl.log` for the engine.
- **GLM decodes at about 30 tok/s, not 36.** Its experts are in the page cache. Check the `--ram-stripe` line in
  `~/strata-data/logs/strata-glm5.log`: it names the GiB in huge pages by region. Free the RAM and restart.
- **gfx906 is rejected.** Setup needs `--backend hip --experimental-gfx906`; the container's entry point passes both.
  Do not spoof another GPU and do not install RDNA wheels.
- **Anything else.** See upstream's [troubleshooting guide](docs/TROUBLESHOOTING.md). For a report, name the fork commit,
  the GPU, the exact model files and what you did not test ([how](docs/COMMUNITY_BENCHMARKS.md)).

## Documentation

| Document | What is in it |
| --- | --- |
| [docs/GFX906.md](docs/GFX906.md) | The fork's log: every upstream merge and its conflicts, every measurement, every decision |
| [docs/gfx906-results/20261210-mi50x4-v0229-mflashkv-dsv41/](docs/gfx906-results/20261210-mi50x4-v0229-mflashkv-dsv41/README.md) | v0.2.29 4× MI50 results: MFlashKV `file:` `O_DIRECT` A/B + DeepSeek-V4.1 `IQ2_XXS` tuning & live E2E |
| [docs/GLM5.md](docs/GLM5.md) | GLM-5.3-Flash: design, deployment, tests, where the decode time goes |
| [docs/gfx906-results/](docs/gfx906-results/) | Raw results and scripts behind the numbers |
| [docs/SPLIT_ENGINE.md](docs/SPLIT_ENGINE.md) | The all-cards split engine, MI50 section included |
| [docs/BATCHING.md](docs/BATCHING.md) | Batch slots, slot groups and their switches |
| [docs/MULTI_GPU.md](docs/MULTI_GPU.md) | Layer split across several GPUs |
| [docs/AMD_HIP.md](docs/AMD_HIP.md) | Upstream's AMD scope |
| [docs/DETAILS.md](docs/DETAILS.md) | The engine, the API and all settings |
| [docs/MODELS.md](docs/MODELS.md) | Model choices, sizes and memory needs |
| [AGENTS.md](AGENTS.md) | Development rules of this fork |

Upstream's README describes the desktop app, the prebuilt engines and the RDNA defaults; on MI50 use the steps above
instead.

## Project lineage

```mermaid
flowchart LR
    up["Niko1221/Strata<br/>upstream"] -->|fork, gfx906 port| wz["webzone/strata-gfx906<br/>branch gfx906"]
    wz -->|continued, history kept| mi["VlDubr/strata-mi50<br/>branch mi50"]
    up -.->|reviewed merges| mi
```

- **`mi50`** (default branch): the gfx906 port, the MI50 work and the merged upstream releases.
- **`main`**: a mirror of upstream Strata.
- **Upstream merges** are reviewed merge commits, never a rebase. In a conflict the fork's gfx906 behaviour wins and is
  rebuilt on upstream's new structure; each conflict and the post-merge checks are recorded in
  [docs/GFX906.md](docs/GFX906.md). Merged so far: v0.1.30 (the original port) through v0.2.0-beta+, v0.2.3.1,
  v0.2.6, v0.2.10, v0.2.12, v0.2.19, v0.2.24, v0.2.29, v0.2.34 and v0.2.47.

### Status and limits

- **Validated:** MI50 32 GB with the upstream `STRATA_HIP_GFX906` text engine, Qwen3.8-Flash-Next, single and
  multi-GPU layer split. GLM-5.3-Flash and DeepSeek-V4.1-Flash (`IQ2_XS`, `IQ2_XXS`) on 4× MI50 32 GB with `strata-dsv41`
  (`STRATA_ALLOW_DSV41=1` opt-in in container). Opt-in MFlashKV `file:` (`O_DIRECT` 4 KiB) for Qwen KV streaming and
  DeepSeek persistent conversation slots (`deploy/mi50/run-dsv41.sh`).
- **Not validated:** MI60, other models on gfx906, and `mflashkv:` RawLocal live NVMe binding / `insmod mflashkv_target.ko`
  (`mflashkv:` URI parsing passed and `mflashkv_target.ko` compiled cleanly against Linux `7.0.0-44-generic`, but live IOCTLs / kernel module execution were not tested on hardware or against a mock IOCTL device — never loaded on the single-NVMe host).
- **Experimental:** the all-cards split on MI50: one day of tests, no long soak.
- **Experimental:** the fork's HIP GPU image encoder (`--vision gpu`), not part of the Docker image; see
  [its limits](docs/GFX906.md#experimental-hip-vision-on-v0139).

## Credits

Upstream Strata is by [Niko1221](https://github.com/Niko1221/Strata). The original gfx906 port is
[webzone/strata-gfx906](https://github.com/webzone/strata-gfx906). [Qwen](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)
made the model; [Unsloth](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) and
[ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) made the GGUF quantizations. Unsloth also
made the GLM-5.3-Flash GGUF. The engine uses [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp); the image builds on
[mixa3607/rocm-gfx906](https://hub.docker.com/r/mixa3607/rocm-gfx906). More acknowledgments:
[upstream credits and licenses](docs/DETAILS.md#credits-and-licenses).

## License

Strata is open source under the [MIT License](LICENSE). Third-party components and model files can have their own
licenses; see their notices and source pages.
