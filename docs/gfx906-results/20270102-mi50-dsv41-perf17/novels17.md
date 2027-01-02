# Long Engram retrieval audit

[novels17.py](novels17.py) compares a single long retrieval with an ordinary
notebook prompt at equal input length. Both must have zero reused KV tokens.
The generator changes the opening word across deployments and preserves the
body for a given size and seed. Engram rows, imported snapshots and OS pages
may already be warm. The ordinary task emits 96 tokens. Retrieval allows up to
16 and can miss the dispatch code. Compare prefill and TTFT across tasks.
Full response times and decode workloads differ.

## What stays in RAM during a long conversation

On J the IQ4_NL Engram table holds 768,022,850 rows of 144 bytes.
That is 103.0 GiB of row data on a host with 107.65 GiB of total RAM.
The service also keeps CPU experts and prompt buffers resident. It
fetches missing rows with 16 readers and stores up to 2 GiB of row
payload in a compact RAM cache. Index and allocator memory are extra.
The tests did not clear the operating system's file cache.

The [long generator](../../../tools/mi50_engram_long17.py) produced
3,992 distinct notes at 131,072 tokens and 7,994 at 262,040 tokens.
J read each body once, then read both again in the same process with
new opening words (JR). All four responses returned the expected code
and all four prompts reported zero KV reuse. The service counters
cover exactly [one 128K request](p17jrnovel-131072-requests.json) and
[one 256K request](p17jrnovel-262040-requests.json) in the two repeat
intervals. Each run used 105 W per GPU.

| Tokens | Run | First content s | Real prefill tok/s | Worker reads | Storage bytes charged to workers | Peak NVMe °C | Pause s |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 131,072 | [J](p17jnovel-131072.jsonl) | 292.11 | 449.14 | 2,542,631 | 9,828,704,256 | 62.85 | 0 |
| 131,072 | [JR](p17jrnovel-131072.jsonl) | 290.23 | 452.07 | 143 | 540,672 | 59.85 | 0 |
| 262,040 | [J](p17jnovel-262040.jsonl) | 622.41 | 421.39 | 3,170,849 | 12,087,332,864 | 69.85 | 35.16 |
| 262,040 | [JR](p17jrnovel-262040.jsonl) | 582.22 | 450.50 | 93 | 385,024 | 62.85 | 0 |

For these two bodies, retaining rows in RAM saved almost all reads.
The 128K gain was 1.89 s. The 256K gain was 40.19 s, of which
[35.16 s](p17jnovel-262040-thermal.json) coincided with a cooling pause
in the first run. The [progress samples](p17jnovel-262040-progress.json)
bracket the entire pause between 158,444 and 164,538 prompt tokens
processed (361 and 409 s elapsed). The pause total includes the time
to pause and resume the container. Subtracting it leaves 5.03 s.
That difference includes other variation, since the changed header
can change routing. Even the repeat took 46.49 s longer than the ordinary
262,040-token input. A single pair cannot separate all causes.

The [first 256K worker records](p17jnovel-262040-egcounts.jsonl)
cover 456,602,256 logical bytes. Kernel storage accounting was 26.47
times as large. The [direct read trial](egio17.md) measured the cost
of bypassing the file cache. On the [repeat](p17jrnovel-262040-egcounts.jsonl) the
readers requested 13,392 bytes. They reported zero storage writes in
all four windows. These counters do not measure physical NAND wear.
No trial moved the complete Engram table into host memory.

## Reproduce

Run from the perf17 results directory in the checkout. The offline checks
use [the original generator](../../../tools/mi50_engram_long17.py),
[the cold comparator](../../../tools/mi50_cold16_compare.py) and
[the worker counter reader](engram17.py). No tokenizer service is required.

```sh
python3 -B novels17_test.py
python3 -B novels17.py --controls-only
python3 -B novels17.py --size 131072 p17j
python3 -B novels17.py --json p17j p17jr
```

Choose only completed tags and lengths. J must come first. Use `--root DIR`
for a staging directory with the records. The perf16e reference stays in
the checkout. The optional event date denotes local midnight on the first
day of each selected run. Supply the actual date and UTC offset. Run
separate comparisons if event dates differ. The J measurements started on January 2 in UTC+03.

For each selected length N the script expects the ordinary `p17j-N.jsonl`
and `p17j-N-thermal.json`. Additional ordinary pairs are optional. Each
selected novel workload needs `TAGnovel-N.jsonl`, `TAGnovel-N-egcounts.jsonl`
and `TAGnovel-N-thermal.json`. Missing or inconsistent required records stop
the report. When available, keep a single process lifetime per counter log.

## Checked ordinary J measurements

| Prompt tokens | TTFT s | Server prefill tokens/s | Device MiB read | Peak GPU edge / hotspot / memory °C | Peak NVMe °C | Pauses |
|---:|---:|---:|---:|---:|---:|---:|
| [131072](p17j-131072.jsonl) | 269.80 | 486.45 | [189.51](p17j-131072-thermal.json) | 74 / 85 / 77 | 58.85 | 0 |
| [262040](p17j-262040.jsonl) | 535.73 | 489.78 | [1.34](p17j-262040-thermal.json) | 77 / 90 / 82 | 62.85 | 0 |

The ordinary model, input and response hashes must match perf16e at that
length. The old server prints prompt milliseconds and tokens/s to tenths.
Their rounding intervals must overlap. All rates use 1000 times input
tokens divided by prompt milliseconds. The table rounds only for display.
The GPU checks follow the ordinary comparator. The NVMe sanity range of
1–125 °C catches unit errors. It is not a thermal operating recommendation.
Pause totals cover the harness and remain in the measured timings.

## Interpreting the comparison

* `vsOrdJ%` compares novel prefill with ordinary J. `vsOwn%` compares
  with the same tag's ordinary run when present. `vsNewJ%` compares
  with the matching novel body on J. Each change is 100 × (trial / reference
  − 1). Negative prefill changes mean a slowdown. JSON adds TTFT changes
  in seconds and percent. A positive TTFT change means longer latency.
* The generator check reproduces the seed 41 code, every note, the middle
  insertion and trailing padding. It checks the SHA-256 of the entire body
  and tries the eleven allowed header padding lengths against the message
  hash. Prefix sets must be distinct across tags and consistent across
  sizes. J uses zero. The token counts come from the client after validation
  against usage. A wrong answer retains its timing only when both logs agree
  and its digest is consistent with the retrieval flag.
* Worker snapshots bracket one request including decode and sampling
  overhead. Sixteen workers must report exactly 144 logical bytes per read.
  Worker reads represent row fetches after cache lookup and batch deduplication.
  They can include re-reads after eviction. Linux `read_bytes` records charged
  storage traffic. The amplification factor divides worker storage bytes by
  logical bytes and is undefined without reads. Neither page-cache hits nor
  unique physical operations can be recovered from this ratio. Device totals
  span the harness and can include unrelated work.
* Optional `TAG-novel-counters.log` records cumulative `ds4 egcache17`
  counters. The script differences the first and last samples strictly
  inside the monotonic request bounds. Equal read counters can still cover
  RAM hits. Without clock bounds, only samples strictly inside the worker
  read range qualify. This assumes one worker read per issued IQ4_NL row,
  no competing requests and a common process lifetime. Two interior
  observations and a positive row delta are required for percentages.
  J has no engine split.
* In that interior interval, issued reads, resident hits (`hits − dup`)
  and batch duplicates sum to all row requests. Cache growth counts newly
  occupied slots until capacity. It misses replacements at capacity and
  can lag issuance. `read_cov` divides interior issued reads by the outer
  worker read delta. It is undefined when the latter is zero. JSON gives
  both log line numbers, the original sample counters, accumulated wait
  and I/O seconds. Concurrent work can overlap. These seconds cannot be
  subtracted from TTFT to isolate an Engram cost.
* For ordinary runs, `--event-midnight` enables optional `TAG-egio.jsonl`
  samples strictly inside matching begin and timing events in
  [power-events.json](power-events.json). The observer can start late
  and suppress unchanged samples. Its worker write filter makes worker
  writes unknown. Optional `TAG-counters.log` uses only the interior
  read range of those observations. Missing coverage stays unavailable.
  The two workloads have different observation boundaries. Avoid comparing
  their raw read totals as if the windows were identical.

The [J monitor](p17j-egio.jsonl) retains 742 samples. We excluded 66
observations during overlapping activity from 11:44:55 through 11:51:09
UTC and the final sample after the reader threads exited. Do not use
differences across that gap to attribute reads to a benchmark. The
ordinary 262,040-token window spans 535.20 seconds of interior samples
with 1,917 worker reads and 0.32 MiB charged to those threads. The
ordinary 131,072-token run lacks sufficient interior coverage. The
dedicated retrievals above have their own before and after counters.

```sh
python3 -B novels17.py --event-midnight 2027-01-02T00:00:00+03:00 p17j p17jr
python3 -B engram17.py --tag p17j --prefix-set 0 --event-midnight 2027-01-02T00:00:00+03:00
```

One run per workload cannot identify an independent effect of storage,
snapshot import, prompt composition, power or scheduling. The measured
changes describe those runs together.
