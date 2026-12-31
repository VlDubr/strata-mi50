# DeepSeek 1214 decode operator trials, 2027-01-01

These tests use synthetic IQ2_XXS gate and up weights, Q3_K down
weights and Q8_K activations. The CPU was a Ryzen 7 9800X3D under
Ubuntu on WSL with eight visible cores. The MI50 service uses an EPYC
7302. The tests cover CPU operators and offline HIP compilation. They
do not establish new generation rates for the service.

## Time per CPU expert group

The [one-worker](p11-lane-one.log) and [eight-worker](p11-lane-final.log)
trials use the engine's persistent CPU pool. Each group runs gate, up,
SwiGLU, hidden activation quantization and down. The input activation
is already quantized. The test rotates over 17 or 34 experts, dropping
a partial group at the end of each pass. It uses 48 gate rows and 64
down rows per job. Each entry is one expert and the tokens routed to
it. A worker count measures CPU parallelism. Tokens per expert do not
measure concurrent client requests.

| Workers | Tokens per expert | Entries | Control µs | AVX2 only µs | Selected µs | Time change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 1072.83 | 1039.70 | 1039.70 | −3.09% |
| 1 | 1 | 2 | 2131.69 | 2076.21 | 2066.27 | −3.07% |
| 1 | 2 | 1 | 1528.44 | 1495.29 | 1495.29 | −2.17% |
| 1 | 2 | 2 | 3075.74 | 3005.21 | 2983.13 | −3.01% |
| 8 | 1 | 1 | 181.48 | 178.31 | 178.31 | −1.75% |
| 8 | 1 | 2 | 354.79 | 344.22 | 334.28 | −5.78% |
| 8 | 1 | 4 | 694.01 | 680.13 | 665.38 | −4.13% |
| 8 | 1 | 8 | 1366.31 | 1331.43 | 1322.60 | −3.20% |
| 8 | 2 | 1 | 218.67 | 215.19 | 215.19 | −1.59% |
| 8 | 2 | 2 | 425.68 | 420.66 | 407.26 | −4.33% |
| 8 | 2 | 4 | 836.44 | 822.15 | 806.06 | −3.63% |
| 8 | 2 | 8 | 1650.75 | 1625.60 | 1601.20 | −3.00% |

GCC 15.2 built the Release benchmark. Each number is the median
of four runs. Each run takes the median of 13 or 31 measured passes
after warm-up. The two schedules alternate within each run. The
kernel order is 0, 1, 1, 0, 1, 0, 0, 1. The selected column uses the
new kernel with the split schedule for one entry and per-entry
quantization for two or more. Each timed pass checks all the final
rows against ggml. [An exploratory run](p11-lane.log) used only two
runs per mode and showed higher variance during development.

The separate bulk test creates new threads per phase and uses the
best time of each run. The first single-token implementation gave
−1.54% at [256 MB](p11-host-performance.log) and +0.89% at
[768 MB](p11-host-large.log) in eight-worker bandwidth. With the
final one- and two-token code the medians rose by 5.74% and 3.28%
in [22-expert](p11-256-final.log) and [68-expert](p11-768-final.log)
runs. The one-worker increases were 2.88% and 3.35%. These are
indicative results on this host. The short trials vary between runs.

The [response reduction](p11-lanesum.log) used ordinary host RAM.
It completed 29–65% faster in 128 comparisons across four compiler
configurations. These are sub-microsecond savings for some shapes.
The previous [tiled loop](p11-lanesum-tile.log) slowed down for
five or more experts with GCC. The selected version specializes
all one to eight picks. [Ten builds](p11-lanesum-check.log) each
checked 384 mixed windows, signed zero, contraction and fallbacks.

## Runtime controls

All six controls are off unless explicitly set to `1`. The shipped
service profile and image tag are unchanged.

- `DS4_XXS_ZEN2` selects 5120-wide IQ2_XXS rows for one or two tokens.
  The two-token path shares grid lookups, signs and scales. Both
  paths must match the linked ggml dot bit for bit at first use.
- `DS4_IQ_PIPELINE` lets the worker that finishes an expert's gate
  rows quantize its output. Down jobs can then start without waiting
  for other experts. One NUMA node, 2–16 entries and 5120 × 2304
  IQ2_XXS or IQ2_XS with Q3_K down are required. Separate phases
  remain in use for profiling or more workers than hardware threads.
  The benchmark can force either schedule to study these limits.
  The [GCC](p11-host-check.log) and [Clang](p11-clang-check.log)
  stress checks include deliberate oversubscription at 16 workers.
- `DS4_MI50_LANE_SUM` accumulates CPU expert contributions in slot
  order and writes each response element once. It requires the
  experimental HIP build, AVX2 and normal floating-point semantics.
- `DS4_MI50_DIRECT_PRE` writes the next attention coefficients in
  place after the current attention has consumed them. MTP and
  sublayer dumps keep the copy.
- `DS4_MI50_DIRECT_MULTI` transfers up to four compressed KV or
  index segments through the existing mapped staging area without
  a local gather or scatter copy. The slot acknowledgements stay in place.
- `DS4_MI50_FUSE_PUBLISH` combines routing and CPU request publication
  in one block for one or two rows of 384 experts. All mapped-memory
  writers fence before the sequence number changes. Larger windows
  keep the separate kernel.

The last three controls also require a real gfx906 device and a
non-GLM GGUF pack. Clang 21 compiled the changed HIP units and
the mailbox probe for gfx906 with local HIP 7.1 development files.
[Assembly metadata](p11-gfx906-asm.log) covers three router kernels
and 130 expert test specializations, all wave64 without register
spills. The two fused routing kernels use 3,268 and 6,408 bytes of
shared memory. No change to GPU expert geometry is selected from
compilation alone.

## Reproduce

Run from the repository root on Linux. Use a fresh output directory.
[verify.py](verify.py) checks the archived timings and counts. The
thread sanitizer also ran the synthetic pipeline callbacks with
eight workers and both completion modes.

```sh
res="$PWD/docs/gfx906-results/20270101-mi50-dsv41-decode"
python3 "$res/verify.py"
for cc in g++ clang++; do
  CXX="$cc" UBSAN=1 python3 -B -m unittest discover -s tools -p 'test_mi50*.py'
done
tmp=$(mktemp -d)
cmake -S engine -B "$tmp/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=OFF -DSTRATA_PORTABLE=ON \
  -DSTRATA_BUILD_DSV41=ON -DSTRATA_DSV41_MI50=ON \
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=ON
cmake --build "$tmp/build" --target ds4_gg_bench
(cd "$tmp" && WORKERS=8 sh "$res/cpu.sh" "$tmp/build/ds4_gg_bench")
for cc in clang++ g++; do
  "$cc" -std=c++17 -O3 tools/mi50_lane_sum.cpp -o "$tmp/reduce"
  DS4_MI50_LANE_SUM=1 "$tmp/reduce" --bench
done
```

On an idle gfx906 device, use the HIP build of the updated engine
and the actual device number. Set `OBJ` to the directory containing
its kernel object. The mailbox probe checks the response **before**
stream synchronization. The CPU replay cannot verify PCIe visibility.

```sh
hipcc -O3 -std=c++17 --offload-arch=gfx906 -Iengine/src/dsv41_mi50 \
  -Iengine/include/strata/hip_compat tools/mi50_publish_hip.cpp \
  "$OBJ/ds4_kernels.cu.o" -o "$tmp/publish"
"$tmp/publish" 0
python3 tools/mi50_gpu11_tune.py --root . --device 0 --samples 7 --launches 48
python3 tools/mi50_gpu11_tune.py --root . --device 0 --quad --samples 7 --launches 48
```

For service acceptance, start each build with identical initial
expert profiles, independent empty KV stores and matching thermal
conditions. Capture one run per build with the same client. Compare
only matching prompts, output hashes, usage and cache counts. The
first rate is the median per-client decode rate. The second includes
the prompt phase and all clients over wall time.

```sh
python3 "$res/../20261231-mi50x4-v0247-dsv41-perf4/bench.py" \
  --levels 1 2 4 8 --tokens 128 --repeat 3 > "$tmp/control.jsonl"
# Repeat with the candidate build and write candidate.jsonl.
python3 tools/mi50_decode_compare.py "$tmp/control.jsonl" "$tmp/candidate.jsonl"
```
