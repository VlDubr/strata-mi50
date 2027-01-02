# How much Engram data fits in RAM?

A 4 GiB cache almost eliminated second-pass misses for four documents.
For eight documents it fell short by just 18.78 MiB and still missed
21.76 million times. The source of that jump is replacement under
pressure. As the second pass proceeds, inserting a missing row can
evict one needed later.

We used the [public corpus generator](../../../tools/mi50_engram_corpus17.py)
on 921 code and documentation files from commit
`5b6973afd7eec0efb0423f82b47ee3f454760936` (12,582,615 input bytes).
Each run takes the first 4, 8 or 15 disjoint documents. Each document
has 262,040 tokens. It appears once in order, then once in the same
order with a different header. Only the header changes. The final
request repeats the last document after a simulated restart.

## While the engine is running

| Documents | Distinct rows across both passes | Payload MiB | New rows in pass two | Misses at 512 MiB | Misses at 2 GiB | Misses at 4 GiB |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 21,225,761 | 2,914.91 | 184 | 23,541,700 | 17,117,585 | 184 |
| 8 | 29,962,929 | 4,114.78 | 242 | 36,478,578 | 29,187,814 | 21,763,443 |
| 15 | 45,914,533 | 6,305.40 | 301 | 62,455,438 | 48,179,999 | 39,216,611 |

The three rightmost columns count second-pass misses in the actual
compact CLOCK implementation. The fourth column gives a lower bound
for an unlimited cache. It uses a separate exact set of row indices.
Values in MiB count 144 bytes per IQ4_NL row. The [trace
probe](../../../tools/mi50_engram_trace17.cpp) stores a one-byte
placeholder for each payload and skips reading the weights. A live
cache also requires the hash table, slot metadata and reference bits.

This test measures the demand for rows. Linux can supply a miss from
its page cache. Only [worker measurements](novels17.md) on the running
model can show storage traffic and time to first content. None of these
miss counts is a measure of SSD writes.

## After a restart

The simulated restart keeps at most 3,532,044 rows. The [original
selection](egtrace17.md) and `DS4_MI50_EGRECENT17=1` gave identical
counts in all nine combinations of capacity and corpus size. In this
workload every cache at or below 4 GiB either reached eviction or
retained all recent rows with the same priority.

A separate experimental selector kept history through CLOCK eviction.
It read the same rows up to restart but its choices afterwards varied
by workload. At 2 GiB it increased fourth-document misses from
2,899,065 to 3,875,389 and fifteenth-document misses from 2,494,254
to 3,412,518. It improved the eight-document case from 1,369,483 to
1,041,562. We excluded this variant from deployment. The `-keep`
traces record this rejected trial.

## Recheck

Run from this directory. The validator checks the frame order, document
and token hashes, capacity, row accounting, the set union and agreement
before restart for the alternative selectors.

```sh
python3 -B corpora17_test.py
python3 -B corpora17.py --table --require-recent --require-keep --require-size p17corpus4 p17corpus8 p17corpusall
```

To reconstruct the base replay, supply the local tokenizer directory
as `TOKENIZER` and the model's DSE1 index as `INDEX`. Use a private RAM
directory for temporary files. The JSON bundle SHA-256 is
`3dd731f6cf241aa151d9514209426fc709849b44cac846b35cf6d951f90e6a0a`.
The [metadata](p17corpusall-meta.jsonl) also records the digest of
the corpus contents. The deployed tokenizer must be on the Python path.

```sh
work=$(mktemp -d /dev/shm/mi50-corpus.XXXXXXXX)
tool=../../../tools/mi50_engram_corpus17.py
python3 -B "$tool" pack --repo ../../.. --rev 5b6973afd7eec0efb0423f82b47ee3f454760936 --out "$work/input.json"
g++ -std=c++17 -O3 -pthread -I../../../engine/src/dsv41_mi50 -I../../../engine/include ../../../tools/mi50_engram_trace17.cpp -o "$work/trace"
for n in 4 8 15
do
    python3 -B "$tool" emit "$TOKENIZER" --corpus "$work/input.json" --documents "$n" --cycle > "$work/frames" 2> "$work/$n-meta.jsonl"
    "$work/trace" "$INDEX" 512 2048 4096 < "$work/frames" > "$work/$n.jsonl"
    "$work/trace" "$INDEX" --recent17 512 2048 4096 < "$work/frames" > "$work/$n-recent.jsonl"
    "$work/trace" "$INDEX" --footprint17 < "$work/frames" > "$work/$n-size.jsonl"
done
```
