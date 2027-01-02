# Which reads belong in the Engram hot path?

The [long-request audit](novels17.md) found 26.47 storage bytes
charged to the reader threads per byte requested on the first
262,040-token retrieval. We tested the same IQ4_NL shard on the
server to see whether bypassing the Linux page cache helps.

## Direct and buffered reads

**Keep buffered reads.** With 16 workers, direct reads reduced the
kernel's storage byte counter by about 83% on the initial visits but
took longer for all nine sampled seeds. On revisits the page cache
satisfied all measured buffered reads. Bypassing that cache was costly.

| Rows per pass | Initial buffered ms | Initial direct ms | Median direct / buffered time | Direct / buffered storage bytes | Revisit buffered ms | Revisit direct ms |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 91.70 | 103.64 | 1.123 | 0.169 | 1.43 | 138.21 |
| 16,384 | 360.37 | 408.67 | 1.134 | 0.169 | 4.43 | 552.77 |
| 50,000 | 1,107.53 | 1,233.97 | 1.113 | 0.168 | 13.53 | 1,230.43 |

The [raw results](p17-egprobe17s.jsonl) cover twelve ABBA cycles.
Each cycle assigns disjoint 4 KiB pages to four passes in the order
buffered, direct, direct, buffered. Each pass has the stated row count.
A persistent team divides the work by thread index. The test verifies
256 separate rows byte for byte before each cycle. It uses 144-byte
buffered requests and 512- or 1,024-byte aligned direct requests.
The rows span all 32 possible 16-byte offsets within a sector. Each
first visit uses a new seed without evicting any OS pages. An immediate
revisit uses the same plan on the first seed at each size.

Times are the mean of the two passes for each method, then the median
of three seeds on the first visit. Ratios are computed within each
cycle before taking the median. The single repeat per size measures
a warm revisit. We retained an outlier on seed 1702 with 4,037 and
4,907 ms respectively on the first visit. Kernel accounting, including
`read_bytes`, cannot tell how many physical NAND bytes were read or
written. These are isolated read times. The inference pipeline can
overlap reads with computation.

Run the checks from this directory.

```sh
python3 -B egprobe17s.py --table
python3 -B egprobe17s_test.py
```

The [probe source](../../../tools/mi50_engram_io17.cpp) accepts a
read-only path to the exact unmodified third shard. It checks the
file geometry and GGUF magic. The calling account needs read and
no-atime access. The executable has no thermal controls. Our external
controller checked service idleness and drive sensors between runs and
aborted on a drive alarm or thermal limit. The largest sampled
composite and second sensor values were 57.85 °C and 87.85 °C.

```sh
g++ -std=c++17 -O3 -pthread -Wall -Wextra -Werror ../../../tools/mi50_engram_io17.cpp -o /tmp/egio17
/tmp/egio17 "$PART3" --threads 16 --count 4096 --seed 1701
```

## Reader count for buffered batches

The [reader probe](../../../tools/mi50_engram_scale17.cpp) uses the
engine's actual queue, workers, reads and completion signal. A local
wrapper checks the file and requests random access on each opened
descriptor. Each process runs one measured batch. The controller checks
that all reads succeeded, the reader accounted for one call per row,
and the workers reported zero storage writes. After the measurement
the probe verifies 256 evenly spaced rows against separate reads.

| Rows | 8 readers ms | 16 ms | 32 ms | 48 ms | 64 ms | 64 vs 16 time | 64 vs 16 CPU time |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 122.03 | 93.57 | 76.15 | 66.75 | 61.59 | −34.2% | +24.4% |
| 32,768 | 951.43 | 722.74 | 589.61 | 512.00 | 462.67 | −36.1% | +20.0% |

These medians cover the first visit to each page set. The last two
columns show the median within-seed change. Reads charged to the
process changed by +0.9% and −0.1% respectively. The [80 batches](p17-egscale17t.jsonl)
use two balanced four-position orders, with 8, 16, 32 and 64 workers
in the first series and 16, 32, 48 and 64 in the second. Each group
of four uses disjoint pages from the same seed. Thread counts 8 and
48 have four first visits each per size. The others have eight.
An immediate second visit follows each pass of the first seed in
each series. In those 16 samples, some workers could finish their
jobs before others opened a descriptor.

A larger pool is a candidate for inference. CPU time increased,
so the net effect depends on overlap with other work. The probe
excludes CPU experts, prompt tokenization and GPU execution.

```sh
python3 -B egscale17.py --table
python3 -B egscale17_test.py
```

The [shared page planner](../../../tools/mi50_engram_probe17.hpp)
defines the access pattern for both probes. The command below runs
the first sample of the reader comparison. Use the same supervision
as for the direct read trial.

```sh
g++ -std=c++17 -O3 -pthread -Wall -Wextra -Werror -I../../../engine/src/dsv41_mi50 ../../../tools/mi50_engram_scale17.cpp -o /tmp/egscale17
/tmp/egscale17 "$PART3" --threads 8 --count 4096 --seed 1820 --pass 1
```

## Small batches with data resident in RAM

The [small-batch test](../../../tools/mi50_engram_small17.cpp) ran the
production reader over a sealed in-memory file. It checked the status
and contents of each read and used `mincore` to check residency. Six
rounds used all six orders for the 16, 32 and 64 worker pools. Each
case has 384 timed events. The [108 records](p17-egsmall17u.jsonl)
cover one or two batches, with and without a short pause between
events.

| Rows in each of two batches | 16 workers p50 µs | 64 workers p50 µs | 16 workers p95 µs | 64 workers p95 µs |
|---:|---:|---:|---:|---:|
| 1 | 26.7 | 27.4 | 34.7 | 35.5 |
| 4 | 33.3 | 34.1 | 47.4 | 52.2 |
| 8 | 45.5 | 49.6 | 72.3 | 74.9 |
| 16 | 75.5 | 98.0 | 102.3 | 114.8 |
| 24 | 96.8 | 150.4 | 118.9 | 170.5 |

These cases have no inter-event pause. At 24 rows, the larger pool
issued 48 separate wakeups for two submissions. The 16-worker pool
broadcast twice. The slower median of the larger pool is an extra
53.6 µs per event. Cache hits that avoid submission incur neither
cost. These measurements exclude storage latency and model execution.

```sh
python3 -B egsmall17.py --table
python3 -B egsmall17_test.py
g++ -std=c++17 -O3 -Wall -Wextra -Werror -pthread -I../../../engine/src/dsv41_mi50 ../../../tools/mi50_engram_small17.cpp -o /tmp/egsmall17
/tmp/egsmall17 --iters 64
```
