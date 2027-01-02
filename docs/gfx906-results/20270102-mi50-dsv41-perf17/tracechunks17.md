# SSE arrival traces for turn and prefix tests

Run from the perf17 results directory in the checkout. The reader uses Python's standard library and the existing tail.py, edges.py and saturation.py validators with their matching tools. The [KA turn trace](p17ka-tail.jsonl) includes fragment timestamps. The first short request had finished at the second send in all three waves. Across 21 continuing streams and 8,010 intervals the longest gap was 90.181 ms. No interval reached 100 ms. The archived I and J summaries lack fragment timestamps. The KA edge sweep did not run.

```sh
python3 -B tracechunks17.py --summary p17ka-tail.jsonl
python3 -B tracechunks17_test.py
```

Record turn tests with mi50_tail_turn17.py --gap-trace --repeat 3. Use --record-finished to preserve the completed-first category at 96. Record the full mi50_prefix_edges17.py sweep with --gap-trace --warm --repeat 2 and the default byte cuts. Edge mode expects 19 ordered cases per pass, 38 waves by default, plus the completion record. Use --repeat for other supported counts. The reader emits one JSON object per input file only after every file validates. The files are independent. Compare hashes against other builds separately with tail.py or edges.py.

## Reading a report

All event and interval fields ending in _ms use milliseconds relative to the first client send in that wave or durations in milliseconds. monotonic_start is the client monotonic origin in seconds. Never align it to a wall clock without a separate clock mapping. The observations include scheduling, buffering, network stack and client overhead. They cannot establish GPU execution time, a scheduler branch, a cache operation or a thermal cause.

* streams gives each request's start, first content, TTFT, end, cache count, fragment count, peak gap and all consecutive content gaps at least 100 ms. TTFT is a separate interval from request start to first content. The trailer after the last content fragment also stays outside gap counts. after_chunk is one-based. A fragment may contain a different number of tokens on different streams.
* events_ms marks the gate and each important request's start, first content, last content and client return. R is the releasing row 7 in turn mode. A and B are rows 8 and 9. Edge mode has eight continuing rows, no R and either one or two arrivals. A and B identify row order even when B is sent first.
* Each pause records which events lie in its half-open interval. start_minus_ms gives the signed offset from each send, first content and end to the pause start. Add duration_ms for the offset to its end. Negative values begin before that event. Equal rounded times cannot establish order.
* continuing covers rows 0 through 6 in turn mode and 0 through 7 in edge mode. ge_100_ms, ge_200_ms, ge_500_ms and ge_1000_ms count intervals at or above each threshold cumulatively. affected counts streams with at least one such 100 ms gap. A shared interval is an exact intersection of qualifying gaps on every continuing stream. A fragment boundary splits adjacent intersections. A shared interval can be shorter than 100 ms. shared_ge_100_ms counts only those intersections reaching 100 ms.
* windows clips the shared intervals to each arrival's TTFT and the indicated end-to-first ranges. signed_ms retains the sign when an arrival has already emitted content by the earlier request's end. shared_ms and longest_shared_ms are null for nonpositive spans. Positive spans with no shared intersection give zero. Windows can overlap, so avoid adding them.
* groups separates the first pass from later passes. Turn repeats 1 and 2 correspond to waves two and three. Check cache_n before calling these warm. R can lose reuse while the seven others retain it. In edge mode the first pass covers all 19 cases, even with client warmup. The median of wave peaks describes that mix. Use the same case and repeat for matched comparisons. --summary keeps per-wave phases, late TTFTs, windows, cache counts and peaks while omitting individual intervals.

## Release diagnosis

At 72 test whether A is still waiting for its first fragment when B starts. If so, inspect R_end_to_A_first and A_end_to_B_first separately. A common pause near each boundary would support two serialized reads. At 96 check whether A has already finished, then inspect R_end_to_B_first. A longer B TTFT can coexist with continued progress on every other stream. Classify using phase and the observed events. A_waiting, A_streaming and A_finished refer to the B send. Release length alone cannot establish this phase. Check shared gaps outside these windows too.

## Validation and tests

The reader requires ordered waves without overlapping monotonic origins, nondecreasing integer microsecond arrivals, exact rounded endpoints and gates, compatible send counts, and per-row nearest-rank gap statistics. Turn mode also checks pooled continuing gaps. Rounded endpoints allow a one-microsecond difference in a gap. Thresholds use the stored integer differences. Sends and arrivals tied within a rounded tick allow either ordering subject to the original client flags. An incomplete sweep, malformed trace, changed repeat signature, unexpected cold-tail reuse or failed reference flag rejects the input. Edge records with valid reference flags are independently checked as a standalone baseline after testing flag consistency. The reader does not load an external reference, host counters or thermal reports.

The tests synthesize fragment clocks in memory on top of the archived I and J row metadata and recalculate gap statistics. They also inject known shared intervals, rounding ties and invalid records. These fixtures exercise the reader only. No measured pause locations can be recovered from historical quantiles.
