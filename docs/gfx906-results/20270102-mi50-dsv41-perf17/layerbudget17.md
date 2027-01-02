# Layer budgets and physical H2D calls

The [KA cold run](p17ka-cold-counters.log) transferred **405,298,391,040 bytes** for [131,072 input tokens](p17ka-131072.jsonl). The layer replay predicts 35,145 logical expert transfers. KA recorded 92,347 physical H2D calls. All six counters matched the replay on each GPU after accounting for the activated source layout. The [J run](p17j-counters.log) transferred 419,592,591,360 bytes on this input. The difference is 14,294,200,320 bytes. Neither the byte difference nor the call count establishes a latency improvement.

| KA GPU | H2D bytes | Logical transfers | Physical H2D calls | Local hits | Fills | Restores | Evictions | Early restores |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 48,082,452,480 | 4,288 | 10,526 | 10,280 | 1,558 | 1,169 | 389 | 861 |
| 1 | 119,399,546,880 | 10,416 | 27,154 | 11,504 | 2,447 | 2,047 | 400 | 1,718 |
| 2 | 139,868,098,560 | 11,906 | 31,962 | 11,791 | 2,497 | 1,878 | 619 | 1,563 |
| 3 | 97,948,293,120 | 8,535 | 22,705 | 9,352 | 2,098 | 1,450 | 648 | 1,192 |
| Total | 405,298,391,040 | 35,145 | 92,347 | 42,927 | 8,600 | 6,544 | 2,056 | 5,334 |

## Accounting

The [engine](../../../engine/src/dsv41_mi50/ds4_model.cu) tests whether the source pointers form a single contiguous expert in the expected layout. In the I and J configurations a non-hit load uses one coalesced copy. With the KA file mapping the gate, up and down matrices require three calls. The validator uses the startup `ds4 filepin17 active=1` record. A request flag or a successful probe alone does not select three calls. An absent activation or fallback selects the coalesced prediction for these profiles. A different layout would require a separate check of the actual contiguity guard.

A shadow restore uses one contiguous copy on either stream. For each GPU, with `L` logical transfers and `R` restores, KA therefore requires `3*(L-R)+R` calls. Restores already contribute to H2D. Early restoration changes scheduling. Its 5,334 copies and 61,138,759,680 bytes are a subset of the 6,544 restores and 74,909,859,840 replayed restore bytes. The validator checks the first/later split, reason counts and whether the early bytes can be assembled from the available per-layer restore sizes. Aggregate telemetry cannot identify each restored expert.

## Selection and validation

[The script](layerbudget17.py) uses [allocation.py](allocation.py) and [transfers.py](transfers.py). It reads the 40 layers at all eight capacities in each of five [I replay groups](p17i-counters.log). Each live group must cover ten layers per GPU, a 3,072-token chunk limit and consistent cumulative prompt deltas. The long client's input and output hashes must match I. Intervening small batches have their own submission accounting.

Only I cold 131,072, mixed 131,072 and stress 65,536 enter the search. For each GPU, the solver tries counts within 16 slots of J in steps of eight. Each card must stay within both its J slot count and its J shadow bytes. Neither H2D nor restore bytes may increase on any training group. The objective minimizes the sum of `(H2D + restore bytes) / chunks` across training groups. The extra restore term is a selection penalty. Integer weights 22, 22 and 43 implement the objective exactly for 43, 43 and 22 chunks. Ties prefer less slot movement, then fewer bytes, then lexicographically larger counts. The resulting 40 allocations must match the logged layer vectors. The total shadow payload falls from 25,580,666,880 to 25,491,456,000 bytes.

| Standalone tokens | Role | J replay and measured B | Layer replay B | Predicted savings B |
|---:|---|---:|---:|---:|
| 131,072 | Fit | 419,592,591,360 | 405,298,391,040 | 14,294,200,320 |
| 196,608 | Held out | 654,339,409,920 | 632,011,991,040 | 22,327,418,880 |
| 262,040 | Held out | 883,569,346,560 | 849,317,806,080 | 34,251,540,480 |

The two longest cases never enter scoring, feasibility checks or tie breaking. They test transfer across lengths within the same benchmark family. This split cannot establish generalization to unrelated prompts or exclude earlier manual tuning. Only the first layer-plan row has a cold KA measurement in this report.

## Mixed workloads

The I replay reproduces all five I groups. The J plan reproduces all three standalone J groups on all GPUs. Under concurrent activity, observed J H2D exceeded the J replay by 57,231,360 bytes in mix and 95,846,400 in stress. Five card/group combinations differ. The engine can restore borrowed slots when a stage parks for side work. These logs alone do not establish which interruption caused a given difference.

The report lists signed deltas for H2D, physical calls, hits, fills, restores and evictions per card. Mixed J and subsequent mixed runs must still balance fills, restores and evictions and preserve the underlying non-restore logical requests plus hits. Their wire bytes must fit the available expert sizes. No numerical tolerance is applied to any standalone case or I group. Use `--strict-mixed` to reject any mixed difference as well. This intentionally fails on the published J mix group.

## Reproduce

```sh
python -B layerbudget17_test.py
python -B layerbudget17.py --table
python -B layerbudget17.py --root . --live p17ka-cold
```

With a complete chronological KA log and all five client records, use `python -B layerbudget17.py --live p17ka --table`. Without `--table` the JSON contains all per-card measurements, both replay plans and the differences. The [tests](layerbudget17_test.py) cover missing layers, wrong activation, orphan early counters, per-field corruption and the holdout boundary.
