// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.1.17).
// Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE); changes are in the git history of this file.
// src/dsv41_mi50/vendor/moe_win.cu - the window's expert grouping kernel.
// Extracted from Project Maya's src/kernels/cuda/glm_fast.cu (MIT, see third_party/project-maya/NOTICE.md).
#include "../ds4_launch.h"   // strata_ds4_launch: <<<>>> on CUDA and HIP, a dispatch on Metal
#include "strata/dsv41/moe_win.hpp"
#include <cstdio>
#include <cstdlib>

namespace strata::dsv41k::glmf {
namespace {
constexpr int kWinEnt = kMaxWinTokens * 8;

// the entries grouped by expert slot (in order of first appearance), each group's members in entry order (t * 8 + i)
// (the tables in shared memory: as locals they were a 2.6 KB stack a thread, which the driver reserves for every thread
// the device can hold - ~420 MB on a V100 - and a launch failed "out of memory" once the expert pool had the rest)
__global__ void moe_win_group_kernel(const __grid_constant__ MoeWin w) {
    __shared__ unsigned long long ptr[kWinEnt];
    __shared__ int first_idx[kWinEnt], rank_in_grp[kWinEnt], first_flag[kWinEnt], gid_of_first[kWinEnt], grp_cnt[kWinEnt];
    __shared__ int fill[kWinEnt + 1];
    const int tid = threadIdx.x;
    const int n_ent = w.T * 8 < kWinEnt ? w.T * 8 : kWinEnt;
    ptr[tid] = (tid < n_ent && (tid & 7) < w.k) ? w.plan_ptr[tid] : 0ull;
    first_idx[tid] = -1;
    rank_in_grp[tid] = 0;
    first_flag[tid] = 0;
    __syncthreads();
    if (tid < n_ent && ptr[tid] != 0ull) {
        int f = tid, rk = 0;
        for (int j = 0; j < tid; ++j)
            if (ptr[j] == ptr[tid]) {
                if (f == tid) f = j;
                ++rk;
            }
        first_idx[tid] = f;
        rank_in_grp[tid] = rk;
        first_flag[tid] = (f == tid) ? 1 : 0;
    }
    __syncthreads();
    if (tid == 0) {
        int ng = 0;
        for (int e = 0; e < n_ent; ++e)
            if (first_flag[e] == 1) {
                gid_of_first[e] = ng;
                w.grp_ptr[ng] = ptr[e];
                grp_cnt[ng] = 0;
                ++ng;
            }
        for (int e = 0; e < n_ent; ++e)
            if (first_idx[e] >= 0) ++grp_cnt[gid_of_first[first_idx[e]]];
        fill[0] = 0;
        for (int g = 0; g < ng; ++g) {
            w.grp_start[g] = fill[g];
            fill[g + 1] = fill[g] + grp_cnt[g];
        }
        w.grp_start[ng] = fill[ng];
        *w.n_groups = ng;
    }
    __syncthreads();
    if (tid < n_ent && first_idx[tid] >= 0) {
        const int g = gid_of_first[first_idx[tid]];
        w.grp_ent[fill[g] + rank_in_grp[tid]] = tid;
    }
}
}  // namespace

void moe_win_group(const MoeWin& w, cudaStream_t s) {
    strata_ds4_launch(moe_win_group_kernel, 1, kWinEnt, 0, s, w);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "dsv41: moe_win_group: %s\n", cudaGetErrorString(e));
        std::abort();
    }
}
}  // namespace strata::dsv41k::glmf
