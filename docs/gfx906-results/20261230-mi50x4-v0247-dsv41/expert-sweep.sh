#!/bin/bash
set -euo pipefail
export DS4_QUANT_ROWS=16 DS4_GG_Q8K_AVX2=1
for n in 1 8 12 14 16 24 32;do
    /w/b-fork/ds4_gg_bench --expert --type 16 --dtype 11 --threads "$n" --nt 1 --mb 192 --reps 4 --exact
done
for t in 16 17 22;do
    /w/b-fork/ds4_gg_bench --expert --type "$t" --dtype 11 --threads 16 --nt 2 --mb 96 --reps 4 --exact
done
