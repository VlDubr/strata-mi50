#!/bin/sh
# Usage: taskset -c 0-15 sh tools/mi50_cpu12.sh /path/to/ds4_gg_bench 16
# One full sweep covers six expert configurations in eight alternating runs
# plus direct Q3_K rows. All runs check the final bits against linked ggml.
set -eu
bench=${1:?specify the path to ds4_gg_bench}
threads=${2:-16}
mb=${3:-192}
reps=${4:-17}
export DS4_GG_IQ256=1 DS4_GG_Q8K_AVX2=1 DS4_GG_VERBOSE=1 DS4_POOL_BATCH_DONE=1
export DS4_XXS_ZEN2=1 DS4_QUANT_ROWS=16,17
unset DS4_Q3_ZEN2
lscpu | grep -E '^Model name:|^CPU\(s\):|^L3 cache:'
for nt in 1 2 3; do
    DS4_Q3_PAIR=1 "$bench" --down --nt "$nt" --type 11 --threads "$threads" --mb "$mb" --reps "$reps" --exact
done
for sw in 0 1 1 0 1 0 0 1; do
    export DS4_Q3_PAIR=$sw
    for type in 16 17; do
        for ne in 1 2 4; do
            echo "pair=$sw type=$type"
            "$bench" --lane "$ne" --threads "$threads" --nt 2 --type "$type" \
                --dtype 11 --exact --mb "$mb" --reps "$reps"
        done
    done
done
