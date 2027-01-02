# MI50 kernel measurements through J

Use [profiles.json](profiles.json) for each binary digest and its environment changes from perf16e. The table lists selected changes from the preceding letter. Flags use the `DS4_MI50_` prefix unless written in full. Commit IDs identify the implementation to inspect with `git show`. Each run combines several changes.

| Run | Selected changes | Implementation |
|---|---|---|
| A | `DS4_Q3K_ZEN17=2` for CPU Q3_K with at least two rows | `4e3275a93`, [startup check](p17a-counters.log) |
| B | `IQ17=1` for Q3_K lookahead, `ATTN17=1` for full windows, `EG17=1 EGEMM17=1` for Engram | `c7031155a`, `f9d262af3`, `8793ebb5c` |
| C | `LONG_CHUNK16=4096` changes the prompt shapes | `b3351f991` |
| D | Removes the 4096 override, enables `FUSE_PUBLISH=2` | `04a710802` |
| E | `SUB8=2 ATTN17=2 FAT17=1` | `eb8686db1`, `bebfda570`, `22a16e734` |
| F | `ATTN17=3 DENSE17=1 QKRING17=1 SUBMIT17=2` | `de9eb6c5b`, `eb54f396a`, `e3308bf5d`, `2b73645c1` |
| G | Corrected `QKRING17=1`, `QSLICE17=1 WOA17=1 FAT17=2 EGUNIQUE17=1 CPU_TAIL17=1` | `511dd7617`, `279bbf725`, `e19844ca2`, `7469040a1`, `b2f2154c8`, `7bb060fa7` |
| H | `WOA17=2 QOPT17=1 SWIG17=1 DENSE17=2 SUBMIT17=3` | `7f5addf7e`, `ce4ca13da`, `bacf15b11`, `90bdd2a37`, `dff7f4a32` |
| I | `RT17=1 WIN17=1 FAT17=3 DENSE17=3 EGUNIQUE17=2` | [I profile and source package digest](profiles.json) |

Compare timings inside each linked probe. The GPU, power state, input seed and launch order can vary between files. The 131072-token thermal logs for [F](p17f-131072-thermal.json), [G](p17g-131072-thermal.json) and [H](p17h-131072-thermal.json) recorded no pauses. The kernel probes provide no common power trace. Adding the savings across probes would ignore overlap and fallback paths.

## Decode

Times are microseconds per call. T counts rows. The rotation and packing measurements exclude the following matrix product.

| Operation and case | Reference | Candidate | Evidence |
|---|---:|---:|---|
| Publish T=1, resident / one CPU row | 20.626 / 26.954 | 16.091 / 18.299 | [fused512 to v4lead](p17-pub17prod-1.log) |
| Publish T=2, zero / one / two CPU rows | 22.456 / 28.853 / 29.445 | 17.990 / 21.538 / 21.780 | [separate to v4lead](p17-pub17prod-1.log) |
| Q5_K WQ_B T=1, 32768 × 1280 | 48.298 | 45.458 | [SUB8 mode 2](p17-wq17prod-0.log) |
| WO_A inverse rotation and pack, T=1 / paired T=2, rotary width 64 | 15.255 / 19.145 | 4.085 / 5.395 | [single](p17-woa17prod-1.log), [paired](p17-woa2prod-1.log) |
| Query normalization and pack, T=1 / T=2, rotary width 64 | 16.840 / 17.100 | 6.195 / 6.285 | [ordered-swz](p17-qopt17b-0.log) |
| Shared SwiGLU and Q8 pack, T=1 / T=2, limit 8 | 10.682 / 10.725 | 4.705 / 3.035 | [1,792 full buffer comparisons](p17-swig17-2.log) |

Simple fusion alone took 31.818 µs for two CPU rows. [The publication sweep](p17-pub17prod-1.log) separates aligned vector copies from parallel winner selection. The [SUB8 control at T=2](p17-wq17prod-0.log) moved from 47.480 to 47.822 µs. The [short attention probe](p17-attdec17-0.log) also showed a regression at 43 keys, from 17.360 µs with att13 to 35.587 µs with p256-8.

## F answer mismatch and the QKRING17 fix in G

[The first QKRING17 production probe](p17-qkring17prod-1.log) passed 840 cases per mode. At position 63 with rotary width 64 the combined query rotation, KV normalization and ring update took 5.323 µs versus 21.407 µs for four launches at T=1, and 6.460 versus 25.672 µs for two independent rows. [GPU3](p17-qkring17prod-3.log) also passed the 840 cases. These timings describe the original implementation.

Against perf16e, A through E matched 48/48 each. In [F smoke](p17f-smoke.jsonl) request 6 changed its hash in both sampling and both penalty waves. [F seed](p17f-seed.jsonl) reproduced the change in all eight waves across N=1, 2, 4 and 8. Lengths and finish reasons stayed equal. [G smoke](p17g-smoke.jsonl) and [G seed](p17g-seed.jsonl) passed, as did [H smoke](p17h-smoke.jsonl) and [H seed](p17h-seed.jsonl). The combined check covers 78 responses per run including eight arithmetic answers.

The stress test compared the unrolled accumulation with the dynamic loop in `finish_kernel`. On [GPU1](p17-qkring17round-1.log), seed 1214, row 1923, position 132995, a normalization difference reached the stored KV value (`3f60` versus `3f50`). The single-row replay reproduced it. Counts below are affected rows out of 262,144 per GPU.

| Stress run | Legacy normalization | Legacy extended KV | Legacy ring | Ordered and looped, all three fields |
|---|---:|---:|---:|---:|
| [GPU1](p17-qkring17round-1.log) | 16,182 | 1,271 | 1,271 | 0 |
| [GPU2](p17-qkring17round-2.log) | 16,160 | 1,298 | 1,298 | 0 |

G kept the same switch. Commit `511dd7617` made [the two FMA steps](../../../engine/src/dsv41_mi50/ds4_qkring17.inc) explicit so the first square rounds before the second accumulation. The kernel replay isolates a real numerical defect. Several other switches changed in G, so the answer comparison alone cannot isolate its cause. The [QOPT control](p17-qopt17b-0.log) independently reproduced `be9e3df6` in the legacy path and the reference `be9e3df5` with ordered accumulation.

## Prompt slabs

[Full-window attention](p17-att17planes-2.log) reports microseconds per chunk, including the final partial slab. Each mode passed 21 guarded cases. The [mode 2 probe](p17-att17pv8-1.log) tested eight-row value tiles. Mode 3 stages selected BF16 values by lane.

| Position | Offset | Rows | R | ATTN17=1 | ATTN17=2 | ATTN17=3 |
|---:|---:|---:|---:|---:|---:|---:|
| 131072 | 0 | 768 | 1 | 18834.959 | 16189.279 | 15088.399 |
| 258968 | 2304 | 753 | 2 | 18478.318 | 15920.800 | 14795.680 |

The [earlier search](p17-att17next-3.log) found that `bk4` cost 32.82% more at 255 rows. [QSLICE17](p17-qslice17prod-0.log) rotated only the active query slice at 768 rows and rotary width 64, reducing 1154.402 µs to 140.160 µs. The [combined output experiment](p17-slabfuse17-2.log) failed the O16 byte check at three rows. [IQ2_XS half conversion](p17-dqopt17-0.log) also changed signed zero. [Q5_K reuse](p17-dequant17-2.log) saved 0.950401 ms paired on unpack alone and 0.294079 ms with GEMM included.

## BLAS dispatch limits

The [dispatch code](../../../engine/src/dsv41_mi50/ds4_fat17.hpp) requires FAT17, gfx906, dimensions 5120 and 2304, and rocBLAS `5.6.0.8d1ae90eff7`. Inspect the H-era ranges with `git show 7f5addf7e:engine/src/dsv41_mi50/ds4_fat17.hpp`. Later changes extend the table. Rerun parity on the target build before selecting signed solution IDs.

* [Down projection](p17-fat17e-0.log) matched 458/458 sizes from 24 through 481 with `-605559675`. All 30 sizes from 482 through 511 differed. This sweep was untimed. [Gate/up](p17-fat17e-1.log) at 24–48 gave a median 1.977× default-to-candidate ratio with `-605559662`. [The repeat](p17-fat17v-0.log) matched through 64, enabled by FAT17=2. [At 1024](p17-fat17e-2.log), `-605559681` gave 1.155×.
* DENSE17=1 selects `-605559663` for full WQ_B tiles with M=6528, N=768, K=1280 and output stride 32768. The [GPU0](p17-fat17densev-0.log) and [GPU3](p17-fat17densev-3.log) repeats gave 1.272× and 1.269×. The 128-column remainder uses the default path.
* DENSE17=2 combined three 256-row Engram groups into one 768-row default product per tile. The [20-tile test](p17-fat17ep-1.log) went from 59.15918 to 25.83466 ms. [H counters](p17h-cold-counters.log) show 2,580 Engram tiles each on GPU0 and GPU1, zero on GPU2 and GPU3. All four report 6,435 query tiles and zero WQ_A and WKV overrides.
* The 3072-row WQ_A and WKV probes reported median savings of 8.822% and 12.039% on [GPU1](p17-fat17wo-1.log), 10.127% and 12.740% on [GPU3](p17-fat17wo-3.log). Both probes retained default WO_A and WO_B. [The 131072 split](p17-fat17ext-0.log) has 3049-row chunks and a 3014-row tail. Extrapolating Engram coalescing to every partial slab is unsafe. Both direct and padded tests failed at [673](p17-fat17ep3-1.log) and [675](p17-fat17ep3-2.log) rows.

## CPU work while the GPU runs

[CPU_TAIL17](p17-cputail.log) saved 2.13% paired at one row with no gap (15/15 wins) and 0.26% at two rows (8/15). The second result gives little evidence of a stable gain.

Filter [F](p17f-counters.log) and [H](p17h-cold-counters.log) for `scope=bounds calls=384 rows=1170816`. Each GPU drained all 384 times. Ranges are seconds per worker across four GPUs.

| Profile | SUBMIT17 | Thread CPU | Wall |
|---|---:|---:|---:|
| F | 2 | 199.72–228.49 | 199.72–228.49 |
| H | 3 | 10.90–12.38 | 196.94–222.50 |

Mode 2 could spend nearly the entire wait spinning inside event synchronization. [Mode 3](../../../engine/src/dsv41_mi50/ds4_model.cu) polls with a 100 µs sleep after the queue drains for T ≥ 768 and keeps the final synchronization. This comparison measures CPU occupancy during bounds waits. The wall times include concurrent work and the profiles differ in other flags.

## H to I

[The I profile](profiles.json) enables RT17 and WIN17. It retains FUSE_PUBLISH=2, WOA17=2 and ATTN17=3. [Smoke](p17i-smoke.jsonl) and [answer checks](p17i-check.jsonl) match perf16e on 48/48 responses. A flag permits a dispatch when all guards match. Neither those answers nor the isolated timings count how often it ran in service.

* [RT17](../../../engine/src/dsv41_mi50/ds4_kernels.cu) checks alignment and buffer overlap before the early FFN hyper-connection and router path. The exploratory runs on [rt17new GPU0](p17-rt17new-0.log), [rt17new GPU2](p17-rt17new-2.log) led to the production comparison below. Each mode reports 40 exact cases at each T.
* [WIN17](../../../engine/src/dsv41_mi50/ds4_iq.cu) uses [direct pairing](../../../engine/src/dsv41_mi50/ds4_iq_hip_mi50.inc) at T=2 with five picks per row, IQ2_XS or IQ2_XXS gate/up and Q3_K down. The initial [GPU0](p17-win217probe-0.log) and [GPU3](p17-win217probe-3.log) variants explored different pairings. Each production probe checked 42 maps per type including gaps and repeated picks, with FP32 intermediates, Q8 and scales. The times include grouping, both quantizations and both expert products.

| Operation | GPU and case | Reference µs | Candidate µs |
|---|---|---:|---:|
| RT17 early | [GPU1](p17-router17prod-1.log) T=1 / 2 | 36.252 / 34.456 | 30.439 / 28.976 |
| RT17 early | [GPU3](p17-router17prod-3.log) T=1 / 2 | 36.180 / 34.464 | 30.406 / 28.985 |
| WIN17 direct | [GPU0](p17-win217prod-0.log) IQ2_XS with 0 / 5 pairs | 258.856 / 169.368 | 248.560 / 158.176 |
| WIN17 direct | [GPU0](p17-win217prod-0.log) IQ2_XXS with all ten picks in one group | 165.488 | 213.064 |

On [GPU2](p17-win217prod-2.log) the ordinary 0, 1, 3 and 5 pair cases saved 10.360 µs at one IQ2_XS pair and 13.264 µs at five IQ2_XXS pairs. The repeated-pick case above shows why the mix matters.

### Prompt products in I

[FAT17=3](../../../engine/src/dsv41_mi50/ds4_fat17.hpp) narrows the signed overrides to gate/up at 1024 rows and down at 33–48, 65–128 and 193–384. The [gate/up sweeps on GPU1](p17-fat17gu-1.log) and [GPU3](p17-fat17gu-3.log) each recorded 946 exact and 30 differing cases. The rotated sweeps ([fat17hz GPU1](p17-fat17hz-1.log), [fat17hz GPU3](p17-fat17hz-3.log)) each checked 558 cases. Other searches covered [large sizes](p17-fat17wide-0.log), a [repeat](p17-fat17wide-2.log) and additional solutions ([fat17next GPU0](p17-fat17next-0.log), [fat17next GPU1](p17-fat17next-1.log), [fat17next GPU2](p17-fat17next-2.log), [fat17next GPU3](p17-fat17next-3.log)). These are different workloads. The first path logs ([fat17path GPU1](p17-fat17path-1.log), [fat17path GPU3](p17-fat17path-3.log)) contain only headers. In the follow-up ([fat17path2 GPU1](p17-fat17path2-1.log), [fat17path2 GPU3](p17-fat17path2-3.log)), the GPU3 IQ2_XXS 39-row `pair` trial used both signed IDs and took 1.270237 ms against 0.878718 ms. Its explicit gate ID differs from the I filter at 39 rows.

DENSE17=3 admits selected fourth slabs and the corresponding WQ_A and WKV chunk lengths ([splits](p17-fat17ext-0.log), [repeat](p17-fat17ext-2.log)). Engram keeps the last 161 or 163 rows separate at the two failing sizes above. The exact `split512` trials reported 29.503% and 33.916% lower median time at [673](p17-fat17ep3-1.log) and [675](p17-fat17ep3-2.log) rows. Independently, [EGUNIQUE17=2](../../../engine/src/dsv41_mi50/ds4_model.cu) checks whole 768-row groups for duplicate IQ4_NL projections, leaves the token gate intact and preserves the partial slab's starting row.

The [GPU0](p17-fat17eg-0.log) and [GPU1](p17-fat17eg-1.log) synthetic duplicate maps each passed six cases. At 4096 rows, 2150 unique inputs required 2304 projected rows. This example does not predict the repeat rate in prompts. For 512 rows the default fused Engram product gave 53.613% and 48.277% lower median times on [GPU1](p17-fat17ep2-1.log) and [GPU3](p17-fat17ep2-3.log). The exact unpadded trials at [731 rows](p17-fat17ep3-0.log) and [706 rows](p17-fat17ep3-3.log) reported 51.658% and 54.675%. The [dispatch](../../../engine/src/dsv41_mi50/ds4_fat17.hpp) uses the actual 731 rows even though that sweep recommended padding.

## Standalone experiments for J

These are candidate measurements outside I. Times below compare variants within a single file. They provide no server throughput estimate. The logs preserve shapes, checks and timings. Replaying a standalone GPU experiment also requires its original probe source and build environment.

| Probe | Measurement and scope |
|---|---|
| WO_B ([wob17prod GPU0](p17-wob17prod-0.log), [wob17prod GPU2](p17-wob17prod-2.log), then [wob17check GPU0](p17-wob17check-0.log), [wob17check GPU2](p17-wob17check-2.log)) | GPU0 quad production candidate 47.693 → 45.280 µs at T=1 and 50.747 → 50.107 µs at T=2. Both GPUs reported 24/24 at each T. The events include HC postprocessing and exclude Q8. An [earlier WO_B trial](p17-out17-1.log) gave a paired −0.10% at T=2. |
| Publication ([pubwave17 GPU0](p17-pubwave17-0.log), [pubwave17 GPU2](p17-pubwave17-2.log)) | GPU2 resident T=2 took 18.090 µs with v4lead and 11.485 with stage384min. At T=1 with one CPU pick, wave64 took 25.870 against 18.397 with v4lead and 14.048 with stage384min. Checks include ties, NaNs, infinities and unaligned dimensions. |
| Grouped decode ([decg17 GPU0](p17-decg17-0.log), [decg17 GPU2](p17-decg17-2.log)) | GPU0 seed 28937, T=2, four jobs, 2816 rows. The 128-2-2-5-0 variant took 24.658 against 26.484 µs. Its prefetch variant took 90.627 µs. |
| Decode index ([decix17 GPU1](p17-decix17-1.log), [decix17 GPU3](p17-decix17-3.log)) | Each reports 26 score and 103 pick checks and 824 split checks. GPU1 seed 2701 T=2 with 131072 and 131065 keys took 49.691 → 40.651 µs for the front pick variant. |
| Decode attention ([attw17 GPU1](p17-attw17-1.log), [attw17 GPU2](p17-attw17-2.log), [shortatt17 GPU0](p17-shortatt17-0.log), [shortatt17 GPU3](p17-shortatt17-3.log)) | At 128 window + 512 selected rows, GPU1 T=1 including unpack took 85.013 → 77.907 µs with s256-64-2-256-16-4. Separately, with 43 keys and identity picks plus candidates, T=1 R=1, the wave variant took 39.533 → 27.687 µs on GPU0 and 39.593 → 27.760 on GPU3. Each short run checked 420 cases per mode. |
| Prompt scores ([ix17duo GPU1](p17-ix17duo-1.log), [ix17duo GPU2](p17-ix17duo-2.log), [attn17plan GPU1](p17-attn17plan-1.log), [attn17plan GPU2](p17-attn17plan-2.log)) | At T=32 and 2048 keys GPU1 index14, index16 and duo1 took 102.73, 42.94 and 48.99 µs. In the later pair sweep at 16381 keys and R=2, GPU1 took 726.439 → 210.879 µs and GPU2 733.638 → 213.039. Each reports 165 bitwise cases and 35 timed shapes. |
| Large index ([bigix17 GPU2](p17-bigix17-2.log), [bigix17 GPU3](p17-bigix17-3.log)) | GPU2 T=192, 128250 keys, R=1. Index16 scoring took 9640.140 µs and pack128 took 7435.264. The wide pick alone took 890.798. Each run checked 27 cases including ties. |
| Prompt attention ([pair](p17-att17pair-3.log), [att17t128 GPU1](p17-att17t128-1.log), [att17t128 GPU2](p17-att17t128-2.log), [attlayout17 GPU0](p17-attlayout17-0.log), [attlayout17 GPU1](p17-attlayout17-1.log)) | The pair run uses ATTN17=2 as reference. Against mode 3, GPU1 t128p8s22 took 38.86% longer at position 258968, offset 2304, T=768, R=2. GPU0 p16r took 1.14% longer at position 131072, T=768, R=1. |
| WO_A staging ([fat17woastage GPU0](p17-fat17woastage-0.log), [fat17woastage GPU1](p17-fat17woastage-1.log), [fat17woastage GPU2](p17-fat17woastage-2.log), [fat17woastage GPU3](p17-fat17woastage-3.log)) | Two seeds per GPU, T=3047 or 3049. The batch521 plan used eight dequantizations and twelve GEMMs. Median reductions ranged from 10.656% to 11.602%. |
| WO_B reuse ([fat17slabreuse GPU0](p17-fat17slabreuse-0.log), [fat17slabreuse GPU1](p17-fat17slabreuse-1.log), [fat17slabreuse GPU2](p17-fat17slabreuse-2.log), [fat17slabreuse GPU3](p17-fat17slabreuse-3.log)) | At the same lengths the tiled663 plan with M=1024 gave 17.506–18.145% median reductions. GPU0 rejected wide, wide3, wide679 and wide663 on output differences. |

### Q5_K rounding failure

[GPU1 seed 1710](p17-outdq17-1.log) and [GPU3 seed 1712](p17-outdq17-3.log) stopped at [WQ_B tile 0, mode 0, v4](p17-outdq17-fail.log). The offsets include 256 guard words. Replaying the two inputs explains both one-bit differences. The [reference](../../../engine/src/dsv41_mi50/ds4_iq.cu) rounds the subtraction to FP32 before converting to FP16. Rounding the exact difference directly to FP16 reproduces v4. The generated GPU instructions remain unverified.

| Offset | Product minus minimum, hexadecimal FP32 operands | FP32 intermediate | Reference FP16 | v4 FP16 |
|---:|---|---|---|---|
| 5297 | `0x1.cb2f4p+1 - 0x1.e7ep-12` | `0x1.cb2p+1` | `432c` | `432d` |
| 3879 | `0x1.c48ebp+3 - 0x1.babcp-7` | `0x1.c42p+3` | `4b10` | `4b11` |

An explicit `v_sub_f32` is a proposed test. No GPU result for that change is included here. Keep the existing dequantization path.

### CPU controls

[CPU step ordering](p17-cpusteps.log) at two rows and gap 300 gave −0.42% paired for mode 2. [XXS packing](p17-xxpack.log) mode 2 at two rows with no gap took 37.76% longer. [RAM striping](p17-ramstripe.log) reported identical outputs and zero swap delta. The [THP probe](p17-thp17.log) skipped with code 77 because it found no initial huge pages.


## Stage costs in J

J enabled DECIX17, SHORT_ATT17 and ATW17. It retained FUSE_PUBLISH mode 2. A conservative check rejected mode 3 because the first parser expected only timing records between the headings and the footer. The [GPU 0 log](p17-pubcheck17-0.log) also contained parity records. Both record types are retained for review. The [four CPU scheduling candidates](p17-lane17m.log) changed the paired median by −0.59% to +0.80% across 16 combinations of group size, delay and mode. None won consistently. They were disabled during the model tests.

The [J counters](p17j-counters.log) cover 86 chunks at 262,040 tokens. Wall and handoff columns cover the 84 interior chunks. The transfer column covers all 86 chunks. All four stages run concurrently. Handoff is included in wall time and can overlap GPU work. A lower handoff time on a stage can indicate that it has more work to do.

| GPU | Stage wall, s | Handoff, s | Expert GPU events, s | Output path, s | Expert H2D, GB | Wait samples | Mean excess over control, µs | Longest sampled wait, µs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 493.10 | 0.00 | 220.09 | 178.89 | 112.38 | 1,145 | 6.54 | 27.52 |
| 1 | 505.19 | 1.09 | 236.38 | 188.44 | 265.41 | 2,143 | 6.62 | 28.96 |
| 2 | 506.74 | 21.66 | 224.09 | 186.29 | 294.54 | 2,414 | 7.33 | 1,126.24 |
| 3 | 506.81 | 72.40 | 213.02 | 184.03 | 211.24 | 1,858 | 6.71 | 25.12 |

The H2D payload was 883,569,346,560 bytes. The engine reused 85,112 expert entries and made 76,653 copies, with 16,732 fills and 12,949 restores. Transfers can overlap compute. Only one of 7,560 measured dependency waits exceeded 1 ms. The timing sample does not include every transfer or all sources of latency. These data point to the expert math and the attention output on GPU 1 as targets for the next experiment.

```sh
python3 -B pipeline.py --contexts p17j
python3 -B transfers.py --contexts p17j
python3 -B waits.py p17j:262040
```

## One CPU expert with one or two tokens

The [server microbenchmark](p17-cpufuse17s.log) compares two pool
dispatches per expert with a single dispatch. The last producer
quantizes the intermediate values before the down projection. A
second variant uses the existing pipeline. All nine processes
completed successfully. Every output matched the original for
the tested inputs. These tests use synthetic weights and a pool
on 16 physical EPYC cores.

The table reports median time saved by the single dispatch across
three seeds. Each comparison alternates ABBA and BAAB for ten rounds
with 32 calls per block. Negative values mean slower execution.

| Weight type | Tokens | One hot set | 16 sets | 16 sets with 300 µs gaps |
|---|---:|---:|---:|---:|
| IQ2_XXS | 1 | 0.362% | −0.153% | −0.174% |
| IQ2_XXS | 2 | 0.312% | −0.105% | −0.160% |
| IQ2_XS | 1 | 0.434% | −0.027% | −0.455% |
| IQ2_XS | 2 | 0.289% | 0.116% | −0.069% |

With rotating weights only three of 24 comparisons improve in both
orders, and 12 regress at p95. The pipeline improves in both orders
in zero of 24. Keep the two original dispatches. The bank offset
also changes with block order, so per-order differences include
both effects.

The [probe generator](mi50_cpufuse_probe17.py) reconstructs the
measured C++ source using the [harness](mi50_cpufuse_probe17.inc)
and checked engine fragments. It verifies the complete SHA-256
before writing. Use the same engine revision as this report if a
later kernel change invalidates the fragments.

```sh
python3 -B mi50_cpufuse_probe17.py --out /tmp/cpufuse17s.cpp
g++ -std=c++17 -O3 -march=native -pthread /tmp/cpufuse17s.cpp -o /tmp/cpufuse17s
taskset -c 0-15 /tmp/cpufuse17s 10 32 16 1214 0
```

The example runs the first block. The validator lists all nine
combinations in launch order. Recheck the recorded trial from this
directory with the successful shell status.

```sh
python3 -B cpufusedata17.py --exit-code 0 --report-only
```

## Recheck from this directory

[kernel17.py](kernel17.py) checks the source links, summarizes the router, expert and slab trials and replays the two rounding failures from their input fields. The fields come from reproducing the seeded maps. The archived failure log records offsets and outputs only.

[answers.py](answers.py) uses the [perf16e smoke responses](../20270101-mi50-dsv41-cold16/p16e-smoke.jsonl) and [checks](../20270101-mi50-dsv41-cold16/p16e-check.jsonl). Use report mode for F to retain its known mismatches. [blas.py](blas.py) audits the initial solution ranges and repeats. Its timing summary for gate/up covers 24–48.

```bash
python3 answers.py p17a p17b p17c p17d p17e
python3 answers.py --seed --report p17f
python3 answers.py --seed p17g p17h
python3 answers.py p17i
python3 kernel17.py
python3 blas.py --repeat
grep '^TOTAL' p17-qkring17round-{1,2}.log
grep 'scope=bounds calls=384 rows=1170816' p17f-counters.log p17h-cold-counters.log
```
