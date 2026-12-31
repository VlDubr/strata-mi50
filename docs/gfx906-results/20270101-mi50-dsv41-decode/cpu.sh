#!/bin/sh
# The first argument is the absolute path to the Release ds4_gg_bench.
# Set WORKERS to the number of available cores, e.g. 16 on the EPYC.
set -eu
bench="${1:?missing ds4_gg_bench path}"
workers=${WORKERS:-8}
export DS4_GG_IQ256=1 DS4_QUANT_ROWS=16 DS4_GG_Q8K_AVX2=1 DS4_GG_VERBOSE=1
export DS4_GG_IQ512=0 DS4_POOL_BATCH_DONE=1
for threads in 1 "$workers"; do
    if [ "$threads" = 1 ]; then
        sizes="1 2"
        mb=192
        reps=13
        name=one
    else
        sizes="1 2 4 8"
        mb=384
        reps=31
        name=final
    fi
    (
        for flag in 0 1 1 0 1 0 0 1; do
            for nt in 1 2; do
                for n in $sizes; do
                    echo "switch=$flag"
                    DS4_XXS_ZEN2=$flag "$bench" --lane "$n" --exact --threads "$threads" --nt "$nt" \
                        --type 16 --dtype 11 --mb "$mb" --reps "$reps"
                done
            done
        done
    ) > "p11-lane-$name.log" 2>&1
done
for mb in 256 768; do
    reps=13
    if [ "$mb" = 256 ]; then reps=15; fi
    (
        for flag in 0 1 1 0 1 0 0 1; do
            for threads in 1 "$workers"; do
                echo "switch=$flag threads=$threads"
                DS4_XXS_ZEN2=$flag "$bench" --expert --exact --threads "$threads" --nt 1 \
                    --type 16 --dtype 11 --mb "$mb" --reps "$reps"
            done
        done
    ) > "p11-$mb-final.log" 2>&1
done
