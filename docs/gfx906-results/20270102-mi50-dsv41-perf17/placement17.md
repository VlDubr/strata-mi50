# Expert placement and repeatable output differences

[J](p17j-decode.jsonl) and [K](p17k-decode.jsonl) matched on 45 of 75 output SHA-256 values. All 75 usage records matched. Each client had one stable answer per run across every wave and concurrency level that included it. These are repeated observations of eight prompts. Answer hashes do not measure quality.

| Concurrent clients | Matching rows | Changed client IDs |
|---:|---:|---|
| 1 | 5/5 | None |
| 2 | 10/10 | None |
| 4 | 10/20 | 2, 3 |
| 8 | 20/40 | 2, 3, 4, 6 |

The standard one- and two-client groups contain only IDs 0 and 1. In [nine extra groups](p17k-drift.jsonl) the recorded order maps local index `i` to prompt ID `ids[i]`. All 26 responses matched K and five matched J. IDs 2 and 3 still matched K when sent individually. The other two changed IDs also matched K in a two-client group. This rules out a requirement for four concurrent clients in this sample.

## Observed memory budgets

The [J](p17j-short-counters.log) and [K](p17k-short-counters.log) startup logs report a 600 MiB reserve on each card. K had 10 MiB less free per card before placement. The expert budget fell by the same amount. K had one fewer resident expert on each card. The CPU expert payload grew from 53,867,059,200 to 53,912,401,920 bytes.

| GPU | Budget J, bytes | Budget K, bytes | Resident J / K | Expert bytes K minus J |
|---:|---:|---:|---:|---:|
| 0 | 30,331,109,376 | 30,320,623,616 | 2701 / 2700 | -11,151,360 |
| 1 | 30,461,132,800 | 30,450,647,040 | 2679 / 2678 | -11,151,360 |
| 2 | 30,528,241,664 | 30,517,755,904 | 2634 / 2633 | -11,151,360 |
| 3 | 30,073,159,680 | 30,062,673,920 | 2627 / 2626 | -11,888,640 |

Neither startup recorded a placement hash. Counts and byte totals alone cannot identify individual experts. The [profiles](profiles.json) also differ in binary, source package and 12 configuration entries, including publication, quantization and shadow layout. These observations cannot attribute the output change to placement or any single flag.

## Restoring the four budgets

[KA](p17ka-short-counters.log) ran the same binary as K. Its 590 MiB
reserve restored all four J budgets exactly, with 10,641 experts on
the GPUs and 4,719 on the CPU. The [placement
hash](p17ka-placement.log) was `5fd5fb2a5050af8a`. The 600 MiB reserve
remains the engine default. Reducing the reserve in another build
could change the assignment again.

KA matched J for all 75 hashes and usage records. The arithmetic and
smoke tests also matched the earlier control for 8/8 and 40/40
answers. The first 128-token pass gave 48.25 tokens/s for one client
and 94.09, 170.02 and 256.13 total tokens/s for two, four and eight.
K is excluded from throughput comparisons because its output differed.

Two other observations matter when interpreting the result.

* File-backed CPU weights passed the placement guard on KA. Linux
  reported 9,927 read-only, shared and locked regions totalling
  53,908,094,976 bytes at 13:54 UTC. All were resident. This agrees
  with the registration counters, including 41,035,776 bytes of page
  rounding. The final CPU summary line in this experimental binary
  printed incorrect byte and thread counts due to a format mismatch.
  Use the payload, registration and per-layer residency counters above
  it. The [regression test](../../../tools/test_mi50_filepin17.py)
  covers the corrected summary.
* K imported no Engram rows. It [saved 50,112 at
  shutdown](p17k-stop-counters.log) in 17.78 ms. KA imported 50,112 in
  22.54 ms. A private, swap-disabled tmpfs held the image. Rebooting
  the host loses these rows. The [KV store](p17k-store.json) reported
  zero pages written during K's short run. This says nothing about
  writes by other processes.

The change in placement coincided with both file registration and
Engram import. The result identifies a matching configuration but does
not isolate any one change as the cause. The tests use greedy answers
from a small fixed corpus.

## A ceiling for the next builds

`DS4_MI50_PLACE_CAP17_MIB` accepts four comma-separated MiB ceilings
in layer-group order. J and KA used 28,926, 29,050, 29,114 and 28,680 MiB.
The corresponding input is `28926,29050,29114,28680`. The loader applies
the smaller of the ordinary placement budget and the ceiling to both
the profile plan and the final fill. A ceiling cannot force an allocation
when the device has less room. Invalid lists leave all groups unchanged.

The experimental option requires the Linux gfx906 HIP path and four
single-device groups. The report checks all four ceilings against the
profile, the original budget and the actual bytes of resident experts.
In these runs the group indices equal the GPU indices. Other orders
need a separate mapping. A fixed budget alone cannot reproduce a different
expert profile or a different numerical path.

## Reproduce or extend

```sh
python -B placement17_test.py
python -B placement17.py --table p17ka
python -B placement17.py --root .
```

Append further complete tags as positional arguments. [The validator](placement17.py) always includes J and K. Each control needs five waves at N = 1, 2, 4 and 8 with 128 output tokens and one fresh prompt token. Client 4 reuses 36 tokens and all other clients reuse 35. The script rejects unstable control hashes and inconsistent usage. A valid difference between runs or in a permutation is reported as a mismatch. The K permutation series is required. Other tags may include the same nine groups.

The report checks the four placement budgets against `reserve_mib` (600 when absent), counts 384 experts per layer and checks payloads when the load counters are present. Per-card weight totals use [the public expert types](../20261231-mi50x4-v0247-dsv41-perf3/types.txt). Overlapping startup records in short, main and stop logs must agree. Slack means budget minus allocated expert bytes. Ready free memory is measured later. A dash in the flag columns means no entry relative to perf16e. Missing telemetry does not establish that a feature was disabled.

The default JSON includes full client digests, group mappings, per-card allocation deltas and pairwise profile differences. For any follow-up, compare both controls, record the actual placement hash when available, check the fresh and reused token counts, and report warm imports independently. Keep each profile's throughput separate when outputs differ.
