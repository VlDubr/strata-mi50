# DeepSeek-V4.1-Flash 1214 on four MI50s with long prompts

**2027-01-01 · IQ2_XS · EPYC 7302 · ROCm 10.0 · perf13a → perf14b**

## Client measurements

With 16,384 uncached tokens, time to first content fell by 8.27%.
Real prefill rose from 425.56 to 463.90 tok/s. The server measured
38,500.2 and 35,318.1 ms respectively. The immediate replay used
16,383 cached tokens and read one. Effective warm acceptance rose
from 215,013 to 302,847 tok/s (76.2 vs 54.1 ms). This measures cache
reuse and includes the full prompt in the numerator. The first
streamed content on that replay arrived at 138.2 and 115.4 ms.

| Total tokens | Reused | New | First token, s | Change | Decode after initial read, tok/s | Replay decode, tok/s |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 0 | 512 | 4.41 → 4.61 | +4.59% | 36.36 → 36.96 | 36.58 → 37.58 |
| 2,048 | 0 | 2,048 | 8.09 → 7.52 | -6.97% | 33.31 → 35.19 | 34.08 → 35.35 |
| 4,096 | 0 | 4,096 | 12.24 → 11.57 | -5.51% | 34.69 → 36.04 | 34.36 → 36.32 |
| 8,192 | 0 | 8,192 | 21.16 → 19.82 | -6.33% | 34.43 → 34.80 | 35.01 → 36.26 |
| 16,384 | 0 | 16,384 | 38.55 → 35.36 | -8.27% | 34.21 → 35.70 | 34.59 → 36.05 |
| 32,768 | 15,872 | 16,896 | 41.76 → 37.57 | -10.02% | 33.41 → 35.50 | 34.31 → 35.69 |
| 40,960 | 32,256 | 8,704 | 24.13 → 21.77 | -9.77% | 34.05 → 35.73 | 33.85 → 35.57 |
| 49,152 | 40,448 | 8,704 | 24.61 → 22.21 | -9.75% | 33.82 → 35.57 | 33.62 → 35.36 |
| 57,344 | 48,640 | 8,704 | 24.66 → 22.17 | -10.10% | 33.68 → 35.48 | 33.83 → 35.63 |
| 65,536 | 56,832 | 8,704 | 25.00 → 22.53 | -9.88% | 33.49 → 35.30 | 33.69 → 35.34 |

Adding the same 8,704 tokens at the last four depths took a combined
98.40 s before and 88.68 s after, measured to first content. From 40K
to 64K the wait changed by 3.60% on perf13a and 3.48% on perf14b.
These observations include request overhead and some timing noise.
At 65,536 tokens, replay decode improved by 4.90%.

The two 4,096-token clients received their first tokens after 12.57
and 23.57 s on perf13a, then 11.62 and 21.87 s on perf14b. Median
combined replay throughput rose from 66.29 to 68.67 tok/s. All 51
context answers matched across the two builds at equal cache state.

The first 512-token uncached run took 4.609 s on perf14b, versus
4.407 s on perf13a. After the main sequence we occupied all eight
slots with short requests, then sent the identical 512-token input.
Three such checks with confirmed zero reuse took 3.957, 3.963 and
3.957 s. There is only one matching baseline. These extra runs show
the initial delay did not persist. They do not establish its cause.

Between 16,384 and 65,536 tokens, median replay decode fell 2.60%
on perf13a and 1.95% on perf14b. From 32,768 to 65,536 the decrease
was 1.79% and 0.98% respectively. The endpoint comparison is
sensitive to run variation. Input processing remains the dominant
delay for a large new turn.

## Test design

The [HTTP client](../../../tools/mi50_context14.py) constructs a
notebook of measurements, sizes it with the installed tokenizer
and requests 96 output tokens with seed 42, temperature 0 and
reasoning disabled. It times the first streamed content from the
client. Decode measures the 95 intervals from first to last token.
The server reports the prompt phase separately. A fresh request
must report zero cached tokens. A replay must reuse all but one.

The initial pass and its replay can produce different answers even
on perf13a. The [comparison](../../../tools/mi50_context_compare.py)
pairs the same input and the same cache state across builds. It
also checks the finish reason, token totals and hashes. The long
sequence first reads a 16,384-token notebook and then appends to
it. At 32,768 tokens it reused 15,872 and processed 16,896. Each
of the next four extensions reused the previous length minus
512 and processed 8,704 new tokens. There was **no uncached
65,536-token run**. All four cards served the tests on the same
host. Each build has one timed initial request at each length.
Token counting, model loading and intervals for cooling are
outside these measurements. Variation in clocks and dynamic
expert placement can affect the measurements.

A single client and a pair of simultaneous 4,096-token requests
used different notebooks. The pair swapped admission order across
builds. Its latency columns use the faster and slower first tokens
in each run. Request and response hashes are compared by client ID.
The 512, 2,048, 4,096, 8,192, 16,384, 32,768 and 65,536 single-client
cases and the pair each have three additional replay samples.
Their reported replay decode is the median of those three, with
the initial replay reserved for the immediate cache check. At
40,960 through 57,344 there is only one replay. A separate set of
512-token follow-ups checks the startup effect.

The reference was the running perf13a service. The candidate
started with the same initial placement file, after a service
restart. Only metadata for complete token-for-token synthetic
matches created in this experiment was excluded from reuse
before the candidate started. The 22 matching records covered
the saved longer examples. The 512-token examples were below
the slot persistence threshold. Both builds used the same
weights and tokenizer.

## Short-answer and service checks

The comparison uses the [archived perf13a reference](../20270101-mi50-dsv41-decode13/p13a-decode.jsonl).
Each side had one 16-token warm-up with eight requests, then five
128-token runs per concurrency. All 75 timed outputs matched on
response SHA256, token use and cache counts. The table gives medians.
Total throughput includes the prompt phase and all clients. Some
single runs were slower. These small changes are a regression check.

| Clients | Decode per stream, before → after | Total, before → after | Total change |
|---:|---:|---:|---:|
| 1 | 40.18 → 40.69 | 40.10 → 40.60 | +1.27% |
| 2 | 39.41 → 40.19 | 77.92 → 79.45 | +1.98% |
| 4 | 36.57 → 36.81 | 142.29 → 142.72 | +0.31% |
| 8 | 27.48 → 27.71 | 210.17 → 212.06 | +0.90% |

All rates are tokens per second. Eight arithmetic and 40 smoke-test
outputs also matched the prior build. The [runtime snapshot](p14b-runtime.json)
lists the active flags and profile digest. The engine serves eight
262,144-token slots, with vision, 32 GiB of SSD KV storage, 16 CPU
expert workers and five routed experts per token per layer. The API
and tokenizer were unchanged. The model was loaded with the same
initial expert placement profile. No GPU or SSD limits were changed.

## What changed

The engine build uses the opt-in gfx906 backend. Four controls add
the following work to the perf13a configuration.

- `DS4_MI50_INDEX14=1` reuses a decoded key across 32 heads. When
  every key and candidate block fits, the selector writes the
  identity list and skips the score projections. The cache still
  receives all keys needed by future tokens. In chunk prefill all
  devices agree at load time about omitting the candidate buffer
  from transfers before its producer and through the block cutoff.
  The hidden state, pre values, key indices, acknowledgements and
  layer-major spills retain their original layout.
- `DS4_MI50_LONG_TOPK=1` partitions rows of at least 16,384 positions
  for one or two decode rows. The first pass preserves source order
  among local winners. The merge emits strictly greater keys followed
  by the earliest ties. It checks scratch capacity and overlap before
  using the same stream's block-score workspace. Short rows, larger
  batches and unsupported layouts use the regular selector.
- `DS4_MI50_ATTN_PROMPT=1` stages up to 16 queries in the existing
  attention scratch. The full 128 + 512 window shares data across
  four heads. Partial windows use two heads. The 16-query standalone
  timing in the sweep bypasses the production size gate and is
  excluded from the reported range.
- `DS4_MI50_PROMPT14=3` covers the 17–24 row expert tail with a
  24-row tile. For smaller groups Q3_K shares two planes of Q8
  activations in LDS. IQ2 uses vector reads and sign extraction.
  The existing five-expert routing and FP32 accumulation stay in use.

Upstream `0ad1f3d24` was already an ancestor. The single-device
YOCO shortcut did not provide an equivalent four-stage path with
the same ordering of contributions from resident and streamed
experts. It was left disabled. The API still uses v0.2.47.

## Hardware checks

Both MI50s matched the reference on 56 score and 428 selection
cases per card, including 358 checks with partitioning. Cases cover
mixed row lengths, masks, ties and scratch guards. The device suite
uses the model's limit of 512 and shorter identity lists. Both
cards also passed 23 attention cases and 21 grouped expert cases.
The checked device indices were 1 and 2. All four cards ran the
model tests. Every number in this section measures a component.

| One row, key count | Score + selection before, µs | After, µs |
|---:|---:|---:|
| 4,096 | 125.39 | 35.07 |
| 16,384 | 174.43 | 70.17 |
| 32,768 | 241.68 | 98.20 |
| 65,536 | 419.12 | 149.10 |
| 262,144 | 1,310.90 | 446.80 |

These are sums of the individual GPU 1 medians. The extra long
selection pass alone saved 17.55–85.23% versus the new single-pass
selector on the 20 eligible shapes across both GPUs. Staged attention
reduced time by a median 35.52%. The 24-row tile saved 12.22% and
small Q3_K groups saved 39.96% at the median. Small IQ2 groups
saved a median 1.34%, with a worst case 1.23% slower. The separate
QK and PV launches and a denser IQ2 kernel stayed experimental.
An early partition prototype failed the 513-key ordering test. The
final merge checks the original width before using the identity path.

## Reproduce

From the repository root, run these checks on the archived records.

```sh
res=docs/gfx906-results/20270101-mi50-dsv41-context14
python3 -B "$res/server.py"
python3 -B tools/mi50_context_compare.py "$res/p14control" "$res/p14b"
for c in g++ clang++; do
  CXX="$c" UBSAN=1 python3 -B -m unittest discover -s tools -p 'test_mi50*.py'
done
```

All 81 host tests passed under both compilers. The separate GEMV12,
Q8 projection, HC post, expert13 and mailbox checks also passed.
The [build summary](p14b-build.log) records the incremental ROCm 10
build and binary digest. The compiler emitted warnings, including
a signed comparison in the score tile's range check. The checked
widths and candidate counts are nonnegative. The deployed binary
is from commit `0a3fc2e1e`.

For the final HIP probes use idle gfx906 cards on ROCm 10. The
other logs include development experiments. The three generators
below reproduce the selected source used by the final probes.

```sh
tmp=$(mktemp -d)
python3 -B tools/mi50_index14.py --emit "$tmp/index14bfinal.cu"
python3 -B tools/mi50_att14.py --emit "$tmp/att14g.cu"
python3 -B tools/mi50_chunk14.py --selected --emit "$tmp/chunk14bfinal.cu"
for op in index14bfinal att14g chunk14bfinal; do
  hipcc -O3 -std=c++17 --offload-arch=gfx906 -x hip \
    -DSTRATA_USE_HIP=1 -DSTRATA_EXPERIMENTAL_GFX906=1 \
    -Iengine/include/strata/hip_compat -Iengine/include \
    -Iengine/src/dsv41_mi50 -Iengine/third_party/ggml \
    "$tmp/$op.cu" -o "$tmp/$op"
  for gpu in 1 2; do
    HSA_FORCE_FINE_GRAIN_PCIE=1 "$tmp/$op" "$gpu"
  done
done
```

Use the [MI50 build recipe](../../../deploy/mi50/Dockerfile.dsv41-perf),
[environment](../../../deploy/mi50/dsv41-perf-env.json) and a copy of
the same frozen expert profile for both sides. For perf13a use the
[previous environment](../20270101-mi50-dsv41-decode13/p13a-runtime.json).
Start with no slots matching the test inputs. Tokenization and cooling
are outside the measurement. Run a single series at a time and monitor
the cards. For example, with the local API on port 8095 and the default
config path, run this sequence for each prefix.

```sh
tag=p14control  # use p14b for the candidate
bench="$res/../20261231-mi50x4-v0247-dsv41-perf4/bench.py"
python3 "$bench" --levels 8 --tokens 16 --repeat 1 > "$tmp/$tag-warm.jsonl"
python3 "$bench" --levels 1 2 4 8 --tokens 128 --repeat 5 > "$tmp/$tag-decode.jsonl"
notebook() {
  key=$1
  shift
  size=${key%pair}
  clients=1
  variant=0
  if [ "$key" = 4096pair ]; then clients=2; variant=2; fi
  if [ "$size" -ge 32768 ]; then set -- "$@" --extend; fi
  extra=
  if [ "${1:-}" = --warm-only ]; then extra=warm; fi
  python3 -B tools/mi50_context14.py --size "$size" --variant "$variant" \
    --clients "$clients" "$@" > "$tmp/$tag-$extra$key.jsonl"
}
for key in 512 2048 4096 8192 4096pair 16384; do notebook "$key"; done
for key in 512 2048 4096 8192 4096pair 16384; do notebook "$key" --warm-only --replays 2; done
notebook 32768
notebook 32768 --warm-only --replays 2
for key in 40960 49152 57344 65536; do notebook "$key"; done
notebook 65536 --warm-only --replays 2
# Extra checks after the main candidate sequence
if [ "$tag" = p14b ]; then
  for i in 0 1 2; do
    tag=p14b-follow$i
    python3 "$bench" --levels 8 --tokens 16 --repeat 1 > "$tmp/$tag-reset.jsonl"
    notebook 512
  done
fi
```

The [arithmetic](../20261231-mi50x4-v0247-dsv41-perf9/p9check.py)
and [sampling](../20261231-mi50x4-v0247-dsv41-perf4/smoke.py)
checks use the same local API. The timing files contain request
and response hashes, usage and timings. The notebook generator
reconstructs the synthetic inputs without storing user prompts.
