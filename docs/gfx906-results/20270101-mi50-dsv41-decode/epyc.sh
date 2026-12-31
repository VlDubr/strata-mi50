#!/bin/sh
# Usage: taskset -c 0-15 sh epyc.sh /path/to/ds4_gg_bench 16 21
# Use an idle CPU set. Run the server workload separately.
set -eu
bench=${1:?specify the path to ds4_gg_bench}
threads=${2:-16}
reps=${3:-21}
export DS4_GG_IQ256=1 DS4_GG_Q8K_AVX2=1 DS4_GG_VERBOSE=1 DS4_POOL_BATCH_DONE=1
lscpu | grep -E '^Model name:|^CPU\(s\):|^L3 cache:'
for sw in 0 1 1 0 1 0 0 1; do
    if [ "$sw" = 1 ]; then
        export DS4_XXS_ZEN2=1 DS4_QUANT_ROWS=16,17
    else
        export DS4_XXS_ZEN2=0 DS4_QUANT_ROWS=16
    fi
    for type in 16 17; do
        for nt in 1 2; do
            for ne in 1 2 4; do
                echo "switch=$sw type=$type"
                "$bench" --lane "$ne" --threads "$threads" --nt "$nt" --type "$type" \
                    --dtype 11 --exact --mb 192 --reps "$reps"
            done
        done
    done
done
