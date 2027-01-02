# SSD writes and host RAM in perf17 A–H

**B reduced full-run mflashkv writes by 532,680,704 bytes (43.84%) relative to A**, including clean shutdown. The two warm passes took 7.539 s in A and 5.668 s in B. [Several settings changed together](profiles.json), so these figures describe the complete profiles. Each row represents one run.

## Replay

Run from this directory in the checkout. [storage.py](storage.py) uses the [wear validator](../../../tools/mi50_wear17_compare.py). The other commands check [startup phases](startup.py), [cold prefill](pipeline.py) and [host sampling](cpu.py).

```sh
python3 -B storage.py p17a p17b --reload p17c --stop p17a p17b p17c p17d p17e p17f p17g p17h
python3 -B storage.py p17a p17d
python3 -B storage.py p17a p17e
python3 -B storage.py p17a p17f
python3 -B storage.py p17a p17g
python3 -B storage.py p17a p17h
python3 -B startup.py p17a p17b p17c p17d p17e p17f p17g p17h
python3 -B pipeline.py p17d p17e p17f p17g
python3 -B pipeline.py --contexts p17h
python3 -B cpu.py p17e p17f p17g p17h
```

## Matched 72-request window

Each pass used three groups of eight synthetic prompts. The first 24 had zero cached tokens. Both repeats reused all but the last prompt token in every request, giving 48 hits. The prompts contained 1,152, 1,280 or 1,408 tokens and each completion used eight. Input and output SHA-256, token counts and prefix lengths matched A across all 72 rows. Times sum group wall durations. TTFT is the median across 48 warm requests. The cgroup samples bracket all three passes and include the gaps between groups.

| Requests | Total s | Warm s | Warm TTFT ms | Cgroup read B | Cgroup write B | Min host available GiB |
|---|---:|---:|---:|---:|---:|---:|
| [A](p17a-wear.jsonl) | 97.923 | 7.539 | 880 | 682,098,688 | 949,018,624 | 28.59 |
| [B](p17b-wear.jsonl) | 95.452 | 5.668 | 569 | 101,253,120 | 135,168 | 28.24 |
| [D](p17d-wear.jsonl) | 95.431 | 5.817 | 584 | 84,201,472 | 139,264 | 26.24 |
| [E](p17e-wear.jsonl) | 94.117 | 5.707 | 579 | 101,253,120 | 143,360 | 26.23 |
| [F](p17f-wear.jsonl) | 93.797 | 5.591 | 567 | 0 | 188,416 | 26.23 |
| [G](p17g-wear.jsonl) | 93.351 | 5.586 | 551 | 100,208,640 | 139,264 | 22.76 |
| [H](p17h-wear.jsonl) | 93.004 | 5.417 | 542 | 49,152 | 188,416 | 22.77 |

The [B samples](p17b-wear-io.jsonl) end before shutdown. A low write count here includes the effect of delaying writes. These counters cover all I/O charged to the cgroup in that window. They cannot isolate KV traffic.

H has three overlapping instruments. The [wear cgroup interval](p17h-wear-io.jsonl) spans 101.221 s. The [CPU sampler](p17h-cpu.json) covers 92.11 s inside the case, with 49,152 B read and 151,552 B written. The [whole NVMe recorder](p17h-wear-thermal.json) covers 93.4523 s and counted 0.05859375 MiB read (61,440 B). It provides no write count here. Differences between these windows cannot be assigned to any individual process.

## Whole run through clean shutdown

Each [mflashkv record](p17b-store.json) counts 4,096-byte pages from opening the store through the final flush. Capacity was 8,388,608 pages (32 GiB). The flush column counts conversations written at exit. The [stop recorder](p17b-stop.json) samples the entire NVMe from the last pre-stop sample through at least two seconds after exit. All exits returned zero. The scopes overlap. Adding these columns would double count writes. Neither measurement gives physical NAND wear.

| Store | Read B | Written B | Pages held at exit | Flushed | Stop s | Whole NVMe writes during stop B |
|---|---:|---:|---:|---:|---:|---:|
| [A](p17a-store.json) | 10,674,622,464 | 1,214,918,656 | 2,630,889 | 8 | 10.341 | 195,846,144 |
| [B](p17b-store.json) | 10,093,883,392 | 682,237,952 | 2,630,889 | 31 | 11.179 | 699,437,056 |
| [D](p17d-store.json) | 10,093,883,392 | 682,237,952 | 2,630,889 | 31 | 11.172 | 701,931,520 |
| [E](p17e-store.json) | 10,093,883,392 | 682,237,952 | 2,630,889 | 31 | 11.744 | 710,397,952 |
| [F](p17f-store.json) | 10,093,883,392 | 682,237,952 | 2,630,889 | 31 | 11.637 | 709,533,696 |
| [C reload](p17c-store.json) | 10,432,311,296 | 343,810,048 | 2,630,889 | 3 | 11.399 | 361,017,344 |
| [G extended](p17g-store.json) | 10,093,883,392 | 771,661,824 | 2,652,721 | 32 | 12.423 | 798,519,296 |
| [H extended](p17h-store.json) | 10,183,307,264 | 1,293,737,984 | 2,802,013 | 40 | 13.658 | 1,311,465,472 |

Only A and B have the same baseline set of jobs in this shutdown comparison. C used a restart replay. D and E included [saturation](p17d-sat.jsonl). F had [seed](p17f-seed.jsonl) and [series](p17f-series.jsonl) jobs. G included extra cold prompts of [73,728](p17gblas-73728.jsonl) and [81,920](p17gblas-81920.jsonl) tokens with 96 output tokens each, plus [longer generations](p17g-series.jsonl). Their full-run totals have different workload coverage. The matched wear window above still applies to G and H.

H also ran 196,608 and 262,040 tokens, mixed and stress cases and additional client probes. Its [stop window](p17h-stop.json) lasted 16.748 s and excluded 9,633,792 B written between the first and last pre-stop samples. The device total during stop exceeded the full-run KV page total by 17,727,488 B. The counters have different scopes and cannot identify the cause of that difference.

In B through H, pages read plus pages written equal pages held at exit. Assuming every initially held page passed the full scan and no unread reservations remained, this leaves no evidence of newly written pages freed again during these runs. A larger dirty budget would have little room to save more writes by coalescing those generations.

### H checkpoint redundancy

The [shutdown scan](p17h-stop-counters.log) covered 40 successfully flushed snapshots with no skipped or invalid records. Their 1,293,666,096 logical bytes occupied 315,854 pages after rounding each snapshot separately. This accounts for all recorded KV page writes in H. The scan took 0.298 s within shutdown.

| DS4SLOT1 fields | Logical B |
|---|---:|
| Headers and tokens | 3,630,032 |
| Current windows and partial groups | 109,117,440 |
| Compressed KV and index sources with row counts | 820,828,960 |
| 132 checkpoints with roles and positions | 360,089,664 |

No full page was zero. The 915 repeated pages within individual snapshots gave an estimated saving of 2,899,968 B after page references and padding. A separate hypothetical codec (`mark64`) would store each checkpoint raw or as changed 64-byte blocks against the final or preceding image. Including a bitmap, selector and per-slot overhead, it estimated 989,290,496 B, a reduction of 304,447,488 B (23.53%). That encoding requires reader support. Neither estimate measures writes avoided in H.

The [compatible writer experiment](../../../engine/src/dsv41_mi50/ds4_model.cu) uses `DS4_MI50_MARK17=1`. A fresh prompt can copy role 1 into role 2 with `pin()`. Only when both positions match and every serialized window and partial group matches byte for byte can it omit role 1. Keeping anchor 2 preserves the restore point after the next feed replaces role 1. DS4SLOT1 accepts the missing role, the unique positions stay unchanged and DS4META3 covers the actual serialized length and checksum. [Host tests](../../../tools/test_mi50_samemark17.py) exercise both forms. The exact-payload deduplicator can miss once across the transition.

H counted 40 consecutive equal checkpoint images and zero matches to the final image. It did not check role pairs or position equality for that count. At most 40 eligible pairs would remove 40 x 2,727,952 = 109,118,080 logical bytes. This is a separate bound from `mark64`. A continued dialogue can have different anchors. Future `ds4 mark17` counts cover successful in-memory serializations including those superseded before flush. Verify committed writes with the store totals.

## RAM policy and recovery

A inherited `STRATA_DS4_SLOT_KEEP=1` and `STRATA_DS4_SLOT_CAP=8` with count-based eviction. B through H raised the cap to 128 and set `DS4_MI50_SLOT_DIRTY_MIB=3072`. The default minimum was 1,024 tokens. [Pressure handling](../../../engine/src/dsv41_mi50/ds4_save16.hpp) spills the least recently used dirty state on either limit. A single oversized snapshot bypasses retention. Snapshot construction, metadata and staging can exceed the payload cap.

[The writer](../../../engine/src/dsv41_mi50/ds4_main.cpp) replaces a shorter dirty prefix when a newer state extends it. A shutdown drains pending work and flushes dirty slots. A crash can lose every update still held only in RAM. During replacement the earlier durable prefix stays protected until the new extent has been synced and its metadata committed. Unrelated durable entries can be evicted to make space. Runs A through H tested orderly stops.

C through H added an independent [clean cache](../../../engine/src/dsv41_mi50/ds4_slot_ram17.hpp) with `DS4_MI50_SLOT_READ_MIB=2048` and at most 256 entries. [Warm admission](../../../engine/src/dsv41_mi50/ds4_slot_warm17.hpp) considers recent snapshots up to 512 MiB each and retains bytes during full startup validation. D through G retained 34 snapshots totalling 2,145,264,628 bytes. Each recorded zero clean-cache hits. [H](p17h-counters.log) retained 30 verified snapshots totalling 2,139,551,652 bytes with the pipelined startup checksum enabled. Its [clean cache](p17h-store.json) recorded zero hits and zero misses. The 48 warm prompt hits in the matched window can therefore occur without clean-cache hits.

### Restart C

C reused B's store. Its [24-request reload](p17c-reload.jsonl) matched B's first warm pass on input, output, usage and cached length. Group times summed to 2.952 s with median TTFT 581 ms. [Reload sampling](p17c-reload-io.jsonl) counted 16,347,136 read bytes and 61,440 written bytes in the cgroup.

[C's startup](p17c-counters.log) retained 54 verified snapshots totalling 2,142,337,556 bytes. The clean cache counted 48 hits, including lookups for deduplication. The writer reused 24 identical durable snapshots covering 290,329,440 logical bytes after matching tokens, checkpoints, all payload bytes and durable metadata. Those avoided bytes are already reflected in C's write total.

## Expert pages across restarts

All runs copied 4,719 CPU experts (53.9 GB) into RAM with 16 CPU lane threads. E through H have detailed page observations. [LOAD17](../../../engine/src/dsv41_mi50/ds4_model.cu) hints away completed GPU source ranges. The pinned CPU copies and prompt shadows disappear at exit. Linux may retain clean model pages across restarts on the same backing files. A clean page-cache drop removes this benefit.

| Startup log | Process reads GB | After model ready GB | Initially cold expert GB | Expert reads GB | Excess GB | CPU source lost before copy GB | CPU source resident at first request GB |
|---|---:|---:|---:|---:|---:|---:|---:|
| [E](p17e-counters.log) | 172.735 | 10.138 | 152.873 | 155.546 | 2.673 | 1.842 | 24.814 |
| [F](p17f-counters.log) | 169.922 | 10.094 | 151.329 | 152.790 | 1.462 | 0.482 | 21.714 |
| [G](p17g-counters.log) | 171.711 | 10.138 | 153.779 | 154.638 | 0.859 | 0 | 16.085 |
| [H](p17h-counters.log) | 176.263 | 10.183 | 159.056 | 160.033 | 0.976 | 0 | 18.487 |

GB here means 10⁹ bytes. Process deltas run from model start to the first request and include the post-ready interval with slot verification. Expert reads sum the GPU and CPU copy intervals. Excess bounds possible rereads only with accurate `mincore` permissions, stable external cache state and isolated I/O. It cannot identify a page read twice. The lost column measures a separate view of the same traffic. Thermal pauses and instrumentation affect startup wall times.

In H the cgroup read counter rose from 4,292,608 to 176,267,558,912 B between model start and first request. Its delta of 176,263,266,304 B matches the process reading. The 10,183,311,360 B after model readiness include startup verification. The log does not separate KV pages within that interval. H recorded zero read bytes while copying prompt shadows.

G added LOAD17C hints for 1,735 completed CPU jobs (19.505 GB), leaving 34.362 GB outside those hints. Cache retention remains subject to reclaim. G also raised prompt reuse from 40 to 48 slots per layer. Pinned shadow payload rose from 18.255 to 21.906 GB with zero process read bytes in both shadow intervals.

The first standalone cold 131,072-token request in D through H used 43 chunks and 41 interior samples per layer. The [E](p17e-cpu.json), [F](p17f-cpu.json) and [G](p17g-cpu.json) interior scenario samples recorded zero swap use and zero major fault deltas. Minimum host `MemAvailable` across their sampled scenarios was 26.12, 26.17 and 22.68 GiB respectively. It already includes reclaimable pages. Adding file-cache bytes would overstate headroom.

## H cold contexts

The [interior cgroup measurements](p17h-cpu.json) cover only part of each test interval. The whole-device read counters below cover the thermal recorder's longer window. Each row has a different prompt length and a 96-token answer. No row measures a shutdown flush. Converting the linked `nvme_read_mib` fields to bytes uses a factor of 1,048,576.

| Cold tokens | Cgroup s | Cgroup read B | Cgroup write B | Device s | NVMe read B |
|---|---:|---:|---:|---:|---:|
| [131,072](p17h-131072-thermal.json) | 276.36 | 0 | 655,360 | 277.1361 | 495,616 |
| [196,608](p17h-196608-thermal.json) | 400.52 | 6,627,328 | 122,880 | 403.3749 | 14,098,432 |
| [262,040](p17h-262040-thermal.json) | 546.75 | 9,076,736 | 131,072 | 547.8173 | 10,276,864 |

All three cold interiors recorded zero major faults. H's ten sampled scenarios had zero swap use and a minimum host `MemAvailable` of 21.89 GiB. Repeat decode recorded three major faults and wear recorded two. The wear cgroup interval includes the same two faults.
