# Engram cache replay

**Two GiB held the repeated field log.** At 262,040 tokens, changing its header
led to 142 misses with either 2 or 4 GiB. With 512 MiB the same request
missed 3,006,047 times. A larger cache helped when alternating two long
streams of uniform random token IDs. Those streams stress capacity and do
not represent normal traffic.

The [generator](../../../tools/mi50_engram_trace17.py) recorded [input
hashes](p17trace17-meta.jsonl) using the deployed tokenizer. The [C++
probe](../../../tools/mi50_engram_trace17.cpp) read only the model's Engram
index and used the engine's compact CLOCK cache. One byte stands in for
each 144-byte IQ4_NL row. Capacity in the table refers to row payload.
The index and other metadata also consume RAM in the service.

Each serial batch contains up to 3,072 tokens. Each layer inserts its
misses before the next layer starts. Hits, requests for rows already pending
in that batch, and misses are disjoint. They sum to 48 lookups per token
across two tables, three n-gram orders and eight heads.
The [replay](p17trace17.jsonl) measures row counts. It cannot measure
storage reads, wall time or wear.

## Short inputs with changing headers

The [serial client](../../../tools/mi50_engram_load17.py) ran A, B,
A2 and B2 for each length on J at 105 W per GPU. Each letter pair
preserves the body and changes the header. All twelve requests used
zero KV tokens and returned the expected dispatch code. These are
first observations in this test, after other activity on the same
engine. The Engram cache and the operating system could already hold rows.

| Tokens | A → A2 reads | A → A2 storage MiB | A → A2 first content s |
|---:|---:|---:|---:|
| [1,024](p17jeng-1024-egcounts.jsonl) | 28,560 → 240 | 108.875 → 0.930 | 6.667 → 6.195 |
| [8,192](p17jeng-8192-egcounts.jsonl) | 98,970 → 192 | 376.441 → 0.730 | 23.764 → 23.691 |
| [16,384](p17jeng-16384-egcounts.jsonl) | 115,392 → 208 | 436.535 → 0.785 | 42.523 → 42.811 |

Over the twelve requests the sixteen workers requested 33.72 MiB
of row data. Linux charged 931.80 MiB of storage reads to them, or
27.63 times the row payload. The workers recorded zero storage writes.
The sampling interval includes the response. A repeated body greatly
reduced the number of reads. The 16K repeat still took 0.29 s longer.
Use [the 128K and 256K checks](novels17.md) for larger working sets.

## Misses by workload

| Input and frame index | 512 MiB | 2 GiB | 4 GiB |
|---|---:|---:|---:|
| 131,072 tokens, empty start (0) | 2,574,154 | 2,574,154 | 2,574,154 |
| 262,040 tokens, seed 41 (1) | 3,302,756 | 3,182,522 | 3,182,522 |
| New header on the same body (2) | 3,006,047 | 142 | 142 |
| Fifth additional seed, 46 (7) | 3,315,696 | 1,795,530 | 1,774,679 |
| Exact replay of frame 1 (8) | 3,315,380 | 0 | 0 |
| Replay of frame 8 after a warm restart (10) | 3,166,519 | 852,172 | 2,591,006 |
| Random stream A after A, B (14) | 12,516,241 | 12,173,150 | 0 |
| Random stream B after A, B, A (15) | 12,515,989 | 12,172,785 | 0 |
| Replay of frame 15 after a warm restart (17) | 12,515,926 | 8,964,275 | 8,942,950 |

## Restart selection

At frame 7, the 2 GiB cache evicted 1,282,219 rows. The 4 GiB cache
held 2,221.22 MiB without any evictions. Both retained all rows needed
for frame 8. At frame 9 the probe selected a subset with the same
[restart limit](../../../engine/src/dsv41_mi50/ds4_egwarm17.hpp) in both cases.
A 512 MiB image holds a 120-byte header, a 32-byte digest and up to
3,532,044 records of 152 bytes each. That is 485.05 MiB of row payload.

The original selection gives priority to rows with a CLOCK reference bit.
Eviction clears some of these bits. Without eviction the bits can retain
old hits from the start of the process. The 4 GiB cache supplied a less
useful subset for frame 10. Neither cache evicted rows during that frame.

The probe clears the cache at frame 11. The random streams that follow
occupy 3,398.54 MiB together in the 4 GiB cache. On the last restart both
larger caches again restore the same number of rows. Most of the second
stream no longer fits in the saved subset.

## Favouring recent rows

In the [recent-row trial](p17trace17-recent.jsonl), frame 10 missed
812,548 times at both 2 and 4 GiB. The corresponding original counts
were 852,172 and 2,591,006. Frame 17 stayed unchanged. The optional
selector tracks recent references until CLOCK starts recycling slots.
An alternative [trial](p17trace17-keep.jsonl) kept tracking through
eviction. Its results on a [broader corpus](corpora17.md) were mixed.

## Recheck

Run the [validator](egtrace17.py) from this directory.

```sh
python3 -B engram17.py --tag p17j --prefix-set 0
python3 -B egtrace17_test.py
python3 -B egtrace17.py
python3 -B egtrace17.py --compare p17trace17-recent.jsonl
python3 -B egtrace17.py --compare p17trace17-keep.jsonl
```

With `--compare FILE` the validator requires the same counters on frames
0–8 and 12–15. It reports changes after restoring the bounded image at
frames 10 and 17.
