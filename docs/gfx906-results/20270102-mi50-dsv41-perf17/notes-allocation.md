# Choosing a prompt reuse layout for J

The training example is the first standalone cold 131072-token batch in
[p17i-cold-counters.log](p17i-cold-counters.log). Four GPUs own ten consecutive
layers each. Run from this directory and inspect the plan with `budget=56`.

```sh
python -B waits.py --expect-evict p17i-cold
python -B pipeline.py p17h p17i-cold
python -B allocation.py p17i-cold --groups --protect-edges --count-budget --mem-gib 24 --middle-weight 2 --gpu1-weight 3
```

All 320 layer/capacity records have `ok=1 valid=1` for 43 chunks. The probe
checks owner parity at 48 and the reader reconciles all six live counters
per GPU. The live totals are 40,324 copies, 37,091 hits and 7,593 fills
balanced by 5,887 restores and 1,706 evictions. Wire totals already include
67.340 GB of live restores and 0.737 GB of speculation. Only uniform 48 ran
on hardware in I. The other rows replay the same route and observed speculative
work. A changed schedule could change the speculative work.

| Slots on GPUs 0/1/2/3 | Pinned bytes | H2D GB | GPU1 GB | GPU2 GB | Copies | Restores |
|---|---:|---:|---:|---:|---:|---:|
| 48/48/48/48 | 21,906,063,360 | 464.775 | 139.821 | 168.283 | 40,324 | 5,887 |
| 56/56/56/56 | 25,557,073,920 | 424.122 | 127.896 | 156.874 | 36,773 | 6,546 |
| 48/56/64/56 | 25,586,565,120 | 415.490 | 127.896 | 141.937 | 36,054 | 6,659 |
| 48/56/72/48 | 25,598,361,600 | 418.188 | 127.896 | 133.621 | 36,301 | 6,651 |
| **48/64/64/48** | **25,580,666,880** | **419.593** | **120.984** | **141.937** | **36,415** | **6,653** |

The three nonuniform plans minimize weighted H2D over the measured eight-slot
grid with mean at most 56, a 24 GiB ceiling and each outer GPU capped at its
live 48 traffic. In table order the GPU weights are 1/1/1/1, 1/2/2/1 and
1/3/2/1. Remove both weight arguments or just the GPU1 override to reproduce
the first two. The weights express priorities. With an exact uniform-56 byte
limit instead, removing `--count-budget` gives uniform 56 for equal weights
and 48/56/64/48 for the last two objectives.

**Candidate for J** — 48/64/64/48 reduces traffic on each of the 20 middle
layers relative to uniform 56. GPU1 saves 6.911 GB and GPU2 saves 14.937 GB.
Extra traffic on the edges reduces the net saving to 4.529 GB (1.07%).
The reduction from live 48 is 9.72%. Reserve the longer contexts for validation
with the same training selector and add `--test p17i-cold:196608 p17i-cold:262040`
once those batches are in the log.

## Memory and timing checks

This candidate costs 22.5 MiB above uniform 56. At I's first request
`MemAvailable` was 25,492,701,184 bytes. Subtracting the added 3,674,603,520
bytes over live 48 leaves 20.32 GiB. Even charging another 5 GiB for clean
and dirty caches leaves 15.32 GiB. Some clean storage may already be included.
This estimate uses a single host sample. Check effective cgroup headroom,
the actual startup plan line and minimum available RAM under load before
accepting J. The engine requires 12 GiB after allocation and can fall back.

| GPU | Interior worker s | Handoff s | GPU event sum s | MoE s | Control / dependency mean µs | Dependency samples / eligible |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 233.121 | 0 | 231.835 | 105.379 | 5.83 / 12.36 | 508 / 2069 |
| 1 | 242.013 | 1.338 | 239.075 | 112.194 | 6.04 / 12.64 | 1062 / 4247 |
| 2 | 242.547 | 11.013 | 236.192 | 107.686 | 5.86 / 12.93 | 1218 / 4962 |
| 3 | 242.545 | 28.101 | 224.687 | 103.702 | 5.95 / 12.63 | 829 / 3384 |

For the 41 interior chunks GPU1 has the highest GPU event sum and MoE time
in both H and I. GPU2 carries the most H2D. Workers overlap, handoff lies
inside worker time and GPU events can overlap handoff. The sampled dependency
maximum was 30.08 µs with zero invalid events. Control and dependency work
mixes differ. These samples cannot establish DMA bandwidth or predict elapsed
savings. The [H](p17h-131072.jsonl) and [I](p17i-131072.jsonl) requests match
in input and output hashes and usage. H2D fell from 506.448 to 464.775 GB
while wall went from 276.297 to 273.581 s. Each profile has one cold observation
here and several settings changed. Confirm timing separately on matched runs.
