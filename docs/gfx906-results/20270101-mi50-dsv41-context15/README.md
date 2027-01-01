# DeepSeek-V4.1-Flash 1214 on four MI50s at 128K to 256K

**IQ2_XS · 2027-01-01 · EPYC 7302 · ROCm 10.0 · v0.2.47 HTTP server**

## What the clients saw

With three cached histories open together, output throughput increased
from 32.68 to **78.81 tok/s**. The longest wait for first content
in each group fell from 5.946 to **0.863 s**. These are medians of
five groups, each streaming 96 tokens per conversation. Aggregate rates
ranged from 29.15–33.85 tok/s before to 73.65–80.82 tok/s after.
The wall clock covers all 288 output tokens from the start of the first
request to the end of the last one. Median group time fell from 8.811 s
to 3.654 s. The median of per-group decode medians increased from
30.78 to 34.13 tok/s. Most of the end-to-end gain came before the
first token. The initial group binds the histories to their slots. Its
answers count toward verification only.
See [control](p15control-concurrent.jsonl) and [selected](p15c-concurrent.jsonl).

The [perf14b](../20270101-mi50-dsv41-context14/README.md) control
and the selected perf15b image use identical input tokens, output
budgets and cache counts at the six depths below. Times to the first
streamed content include the HTTP and tokenization costs. The last
column counts only the tokens actually processed by the engine divided
by its reported prompt time. Each extension was measured once.

| Total input | Reused | Processed | First content, s | Change | Processed tok/s |
|---:|---:|---:|---:|---:|---:|
| 122,880 | 114,176 | 8,704 | 23.56 → 22.30 | -5.35% | 374.60 → 391.86 |
| 131,072 | 122,368 | 8,704 | 23.66 → 21.70 | -8.29% | 373.29 → 402.99 |
| 188,416 | 179,712 | 8,704 | 24.85 → 21.96 | -11.62% | 357.47 → 398.41 |
| 196,608 | 187,904 | 8,704 | 25.06 → 22.09 | -11.83% | 354.90 → 396.34 |
| 253,952 | 245,248 | 8,704 | 26.14 → 22.62 | -13.46% | 341.86 → 387.56 |
| 262,040 | 253,440 | 8,600 | 26.19 → 22.56 | -13.85% | 337.29 → 383.98 |

Between 122,880 and 253,952 input tokens, the change in first-token
latency for the same 8,704-token workload was +10.94% on perf14b and
+1.43% on perf15b. The final request leaves space for 96 output
tokens and the eight tokens reserved by the HTTP server. Its 8,600
processed tokens include the 512-token rewind. A full uncached 128K or
256K prompt was outside this comparison.

### Single-client replay

| Input | First content on replay, s | Decode, tok/s | Decode change |
|---:|---:|---:|---:|
| 131,072 | 0.61 → 0.23 | 34.84 → 35.17 | +0.94% |
| 196,608 | 0.92 → 0.29 | 34.59 → 35.20 | +1.77% |
| 262,040 | 1.21 → 0.60 | 34.31 → 35.03 | +2.11% |

For each target depth, these are medians of three immediate replays.
One input token was recomputed. Decode divides the 95 intervals between
output tokens by the time from the first to the last streamed content.
Across this range, replay decode changed by -1.54% before and
-0.40% after.

### Independent uncached request and short responses

The [8K test](p15c-8192.jsonl) used a fresh notebook. **Real prefill**
was **421.03 tok/s** (8,192 new, zero reused, 19,456.9 ms). The
first token arrived after 19.485 s. On immediate replay, **effective
warm acceptance** was **22,201 tok/s** (8,191 reused and one new,
369.0 ms). This counts the entire prompt including cache hits.
These two observations give absolute rates for the selected image.

| Clients | Median decode per client, tok/s | Change | Total throughput, tok/s | Change |
|---:|---:|---:|---:|---:|
| 1 | 40.69 → 40.57 | -0.30% | 40.60 → 40.48 | -0.31% |
| 2 | 40.19 → 40.15 | -0.10% | 79.45 → 79.35 | -0.13% |
| 4 | 36.81 → 36.89 | +0.21% | 142.72 → 143.51 | +0.55% |
| 8 | 27.71 → 27.96 | +0.90% | 212.06 → 213.79 | +0.82% |

The short [HTTP test](p15c-decode.jsonl) uses five groups at each
concurrency with 128 output tokens per client. Per-client values are
medians of the group medians. Small differences can reflect run-to-run
variation. The two builds were tested in sequence on the same host.

## Server and validation

The image is `strata-gfx906:0.2.47-mi50-dsv41-perf15b`. The two
trials use the same executable and tokenizer. The files named
`p15c-*` describe the selected settings, whereas `p15b-*` describe
the rejected checkpoint experiment. The [runtime snapshot](p15c-runtime.json)
and [acceptance log](p15caccept.log) identify the deployed version.
The previous launcher and profile were kept for rollback. The model
was reloaded between configurations, interrupting service. GPU and
NVMe temperature checks allowed cooling time outside measured calls.
The last reload took about 21 minutes, including 110 pauses during
model loading for the NVMe drive to cool down. This affects availability
when switching builds.

All runs use the same starting placement profile, eight 262,144-token
slots, vision, 32 GiB of SSD KV storage, 16 CPU expert workers, five
routed experts per token per layer and `DS4_CPIPE_K=auto`.
The [environment overrides](../../../deploy/mi50/dsv41-perf-env.json)
retain the perf14b settings. The model is
`deepseek-v4.1-flash-1214-uncensored-iq2_xs`.

The control extends a 65,536-token history to 262,040 across 25 depths.
For each target the candidate first restores a control checkpoint at
114,688, 180,224 or 245,760 tokens. The next extension generates 16
tokens. The target extension and subsequent replays generate 96 each.
This isolates the cost of each pair of extensions at the same depth.
The candidate inherits the earlier KV state. Generating every earlier
checkpoint on the candidate would be a different test.

All 33 corresponding long answers matched by SHA-256, including the
three intermediate extensions, three target extensions, nine individual
replays and 18 concurrent replays. The control itself can give different
answers on an extension and its cached replay. We compare like for like.
All 75 short answers, eight arithmetic answers, 40 smoke-test answers
and eight warm-up responses also matched. These checks apply to the sampled
inputs. We did not grade answer quality.

### Expert scheduling and index counters

The [process counters](p15c-counters.log) cover the first six qualifying
single-prompt feeds on each GPU, with at least four chunks starting at
or above position 98,304. Across the 24 samples, the copy stream issued
24,922 of 91,080 (72.64% skipped) free-slot waits relative to a wait per revisited
slot. The compute stream issued 19,419 of 24,970 (22.23% skipped) fill waits relative
to one per active batch. The remaining batches reused all their weights.
These counts measure stream calls. They do not measure stall duration
or bytes saved. The recorded H2D totals include prefetches and restores.

The resident reply counter reached 1,024 during short-request testing. Each
reply represents a request with one or two rows. Logging stops at that
milestone. This is a lower bound across the process and cannot be assigned
to one particular long-context request.

For index scoring, the first three eligible prefill and three decode
checks sampled 49,145 keys on the integer path. The sampled scores
matched the reference. All six samples came from the first anchor and
its next extension. Later depths were checked by response digest.

## Tokenization in the HTTP image

The installed 0.2.47 image included an older `strata_tokenizer.py`
without the newline resume points and concurrent cold-encode lock
from upstream change `ecf00f7ff`. The perf15b image copies the
repository module, keeping the server, pack vocabulary, chat template
and model unchanged. No tokenizer training or retokenization of the
model weights is involved.

In the [CPU test](p15tokensrun.log), three threads encoded the
same nested inputs as the HTTP test. The first pass took 5.532 s
with the old module and 0.601 s with the new one. The median of
the next three passes went from 6.515 s to 0.019 s. The token
counts and ID digests matched, and a separate plain encode agreed
with each final incremental result. To repeat this test, run
[tokenizer.py](tokenizer.py) from the image's `/opt/strata/terminal`
directory with paths to the model's tokenizer directory and the
generated notes directory. Run it in both images without GPU work.
The local tokenizer unit suite ran 18 tests, 15 passed and three
skipped without the Qwen vocabulary fixture.

## What changed

* `DS4_MI50_INDEX15=1` uses packed signed dot products for the index
  scores. Each query group is checked for an exact conversion. On a
  safe key the sum of absolute products, expressed at the smallest
  scale, is at most 12,582,912. This fits the FP32 significand. The
  weighted ReLU order is unchanged. Other keys use the FP32 path.
  Selection uses three radix passes and preserves the original
  position order for ties. Keep the 14b dispatch and long top-k flags.
* `DS4_MI50_INDEX_SLAB=1` uses the attention Q/O buffers before the
  attention projections run on the same stream. A configured 262,144
  tokens gave the indexer 32 rows per slab. The new path can score
  96 full-context rows at the upper limit, 192 half-context rows or
  256 rows with a short candidate list. It keeps the original groups
  of 32 GEMM rows and reconstructs each weight tile once for a slab.
  Capacity checks cover queries, scores and candidate maxima.
* `DS4_MI50_FLOW15=1` groups the DMA ring's free and filled events
  across one compute batch. A batch that reuses every weight from
  earlier chunks can skip the fill event pair. The host still waits
  for staging slots, records releases, and drains both streams on
  resume. Concurrent decode can disable reuse.
* `DS4_MI50_DRAIN15=1` lets the CPU coordinator respond to a different
  stage between tiles if all five selected experts are resident.
  It updates the same hit counters and publishes the normal response.
  It leaves requests requiring CPU work, ordered tracing, speculative
  reads and the queue head to the main loop. It handles one or two rows
  per request with a single NUMA pool, HC_POST and HC_WAIT enabled and
  the dynamic expert cache off. A single sequential decode offers few
  opportunities to help.
* `DS4_MI50_INDEX15_CHECK=1` compares up to six samples per process
  with the previous kernel. Each sample checks up to four windows
  from one row. A failed check disables the new index path.
  `DS4_MI50_FLOW15_CHECK=1` records counters for the first six
  qualifying long feeds per device. No prompt text is logged.

## Rejected tail checkpoint

The image also contains an opt-in `DS4_MI50_APPEND15=1` path. It can
add a mark 32 tokens before the end of long text in addition to the
usual 512-token checkpoint. It reuses capacity within the mark limit,
which can evict an older non-shared mark earlier. Images, window reads,
full mark plans and histories shorter than 65,536 tokens skip it.

In trial `p15b`, the next extension read 480 fewer tokens, changing the
starting position and the prefill chunk boundaries. All three 16-token
controls that still processed the original rows matched. At all three
target sizes, both the first 96-token answer and its three replays
differed from their corresponding perf14b answers. All 18 simultaneous
replays differed as well. This is a reproducibility failure even though
answer quality was not graded. The deployed settings leave this option
**off**. Reproduce the comparison with the same driver using
`--candidate-tail 32` for `p15b` only. The default comparison requires
the original 512-token rewind.

## Operator and CPU checks

On GPUs 1 and 2, the [HIP probe](../../../tools/mi50_index15.py)
compared the final kernels against perf14b in one executable.
Each GPU passed 47 score, 58 selection and 68 partition guard cases.
For widths of at least 65,536, the median reduction in kernel time
was 62.03% for score and 7.76% for selection at one or two rows.
For the larger row batches it was 70.62% and 21.18%. These samples
use synthetic FP4 scales. See [GPU 1](p15-index15final-1.log),
[GPU 2](p15-index15final-2.log) and [diagnostics](p15index15finalrun.log).
The other operator logs capture experiments with FP32 tiles, signed
dot products, scale outliers, and radix widths during development.

On the EPYC, the [host probe](../../../tools/mi50_drain15.cpp) started
one CPU job with three requests already ready in VRAM. Median reply
time across three runs fell from 341.592 to 37.409 microseconds.
It checks profile updates and result rows, with an empty-queue control.
This isolates the cost of head-of-line blocking under a specific queue
state. It cannot measure average waiting time in the live API.
[Host results](p15drainbrun.log). Smaller CPU tiles and a different
division of the intermediate quantization work had mixed results.
The [reproduction patch](p15-cpu-probes.patch) covers those tests
([partitioning](p15cpurun.log), [tile sizes](p15cputrun.log)).

## Reproduction

Run `python3 -B docs/gfx906-results/20270101-mi50-dsv41-context15/server.py`
from the repository root to verify the saved data. The [engine build](p15a-build.log)
identifies the executable built from `25a869b7f`. The [final image](p15bbuild.log)
adds only the incremental tokenizer. ROCm emitted warnings,
including a signed comparison in the score kernel's tile bound.
To rebuild the engine and tokenizer together from this revision,
set the base explicitly to preserve the installed 0.2.47 API. Use a
separate tag for the rebuild.

```sh
docker build -f deploy/mi50/Dockerfile.dsv41-perf \
  --build-arg BASE=strata-gfx906:0.2.47-mi50-dsv41-perf14b \
  --build-arg BUILD_ID="$(git rev-parse --short HEAD)" \
  -t strata-gfx906:mi50-dsv41-context15-rebuild .
```

The host tests use GCC and Clang with UBSan. Each compiler passed
84 discovered tests, the mark tests and the five checks below.

```sh
tmp=$(mktemp -d)
for c in g++ clang++; do
  CXX="$c" UBSAN=1 python3 -B -m unittest discover -s tools -p 'test_mi50*.py'
  "$c" -O2 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all \
    -std=c++17 -Iengine/src/dsv41_mi50 engine/tests/dsv41/marks_test.cpp -o "$tmp/marks"
  "$tmp/marks"
  for f in gemv12_check q8_proj_check post12_test expert13_check wait13_test; do
    CXX="$c" UBSAN=1 python3 -B "tools/mi50_$f.py"
  done
done
python3 -B tools/mi50_index15.py --emit "$tmp/index15.cu"
hipcc -O3 -std=c++17 --offload-arch=gfx906 -x hip \
  -DSTRATA_USE_HIP=1 -DSTRATA_EXPERIMENTAL_GFX906=1 \
  -Iengine/include/strata/hip_compat -Iengine/include \
  -Iengine/src/dsv41_mi50 -Iengine/third_party/ggml \
  "$tmp/index15.cu" -o "$tmp/index15"
for gpu in 1 2; do
  HSA_FORCE_FINE_GRAIN_PCIE=1 DS4_MI50_INDEX15_CHECK=$((2-gpu)) "$tmp/index15" "$gpu"
done
```

Use the same model, frozen placement profile and server settings on
both sides. Start with the [perf14b](../20270101-mi50-dsv41-context14/README.md)
65,536-token notebook cached. Generate inputs with the local tokenizer.
For each size in `DEPTHS`, run `tools/mi50_context15.py --directory DIR
--size N --prepare` once. Remove `--prepare` for the HTTP measurement.
Keep the temperature and idle checks between requests. The control
visits all 25 depths in order. Run `--directory DIR --concurrent` after
the last size. The input directory must contain only generated test data.

For the candidate, prime only the three anchor histories in a clean
benchmark store, including the original tail checkpoints. Replay each
anchor with `--replay`, then send its two successive extensions without
that flag. Finish with `--concurrent`. The two sides use identical
request hashes and output budgets. The synthetic input files stay on
the test machine. This repository keeps the generator and the API
measurements with SHA-256 digests. The short decode benchmark uses the
[same HTTP driver](../20261231-mi50x4-v0247-dsv41-perf4/bench.py)
and options as perf14b. For the fresh and warm 8K pair, run
`python3 -B tools/mi50_context14.py --size 8192 --variant 2` on a
server without that notebook in its cache.
