#pragma once
#include "mflashkv/cuda_link.hpp"
#if defined(MFLASHKV_CUDA_HIP)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif
#include <cstdint>

namespace mflashkv::cuda::detail {

// ---- portable CTA helpers (HIP wave64 and CUDA SM70-89) ----------------------------------------------------
// The portable path runs one uniform CTA of kPortableThreads threads per link: thread 0 owns the queue state and
// doorbells, every thread cooperates on the page copies. No warp shuffle / laneid asm (NVIDIA-only) is used here.
inline constexpr uint32_t kPortableThreads = 64;

__device__ __forceinline__ uint64_t portable_now() {
#if defined(__HIPCC__)
#if defined(__HIP_DEVICE_COMPILE__)
    return wall_clock64();   // ticks at DeviceLink::wall_clock_hz
#else
    return 0;   // host pass: device-only builtin, never executed here
#endif
#else
    uint64_t v;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));   // ns, SM70+
    return v;
#endif
}

// timeout_ns expressed in the device's portable clock ticks (HIP wall_clock64 rate, or 1 GHz ns on CUDA).
__device__ __forceinline__ uint64_t portable_deadline(const DeviceLink* q) {
    return portable_now() + q->timeout_ns / 1000000000ULL * q->wall_clock_hz +
           (q->timeout_ns % 1000000000ULL) * q->wall_clock_hz / 1000000000ULL;
}

__device__ __forceinline__ void nvme_doorbell_portable(uint64_t addr, uint32_t value) {
    __threadfence_system();   // publish every preceding SQ / data store to the SSD before the MMIO doorbell
    *reinterpret_cast<volatile uint32_t*>(addr) = value;
}

__device__ __forceinline__ uint64_t acquire_cqe_portable(const uint64_t* p) {
#if defined(__HIPCC__)
#if defined(__HIP_DEVICE_COMPILE__)
    // The CQE is DMA'd into host DRAM over PCIe (outside the GPU agent): a volatile system-scope read plus a
    // system fence after it orders the subsequent payload reads behind the CQE and refreshes stale staging lines.
    const uint64_t v = *reinterpret_cast<const volatile uint64_t*>(p);
    __threadfence_system();
    return v;
#else
    return 0;   // host pass
#endif
#else
    uint64_t v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
#endif
}

// CTA-cooperative 4 KiB page copy: 16-byte coalesced uint4 when both ends are aligned, byte loop otherwise.
__device__ __forceinline__ void copy_page_cta(uint32_t rank, uint32_t size, uint8_t* dst, const uint8_t* src) {
    if (((uintptr_t(dst) | uintptr_t(src)) & (alignof(uint4) - 1)) == 0) {
        for (uint32_t i = rank; i < kBlockBytes / sizeof(uint4); i += size)
            reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
    } else {
        for (uint32_t i = rank; i < kBlockBytes; i += size)
            dst[i] = src[i];
    }
}

#if !defined(__HIPCC__)
// ---- NVIDIA warp helpers (the Hopper SM90+ TMA path) -------------------------------------------------------
// Each CTA dedicates a warp to one link; its leader updates the queue doorbells.
struct Lanes {
    unsigned mask;
    uint32_t rank, size, leader;
};
__device__ __forceinline__ Lanes group() {
    uint32_t lane;
    asm("mov.u32 %0, %%laneid;" : "=r"(lane));
    const uint32_t size = blockDim.x >= 32 ? 32u : blockDim.x;
    return {size == 32 ? 0xffffffffu : (1u << size) - 1u, lane, size, 0u};
}
__device__ __forceinline__ void sync(const Lanes& L) {
    __syncwarp(L.mask);
}
// A broadcast is also a memory barrier among the lanes: the leader's queue
// updates that precede it are visible to the others afterwards (a shuffle
// alone orders execution, not memory).
__device__ __forceinline__ int bcast(const Lanes& L, int v) {
    sync(L);
    return __shfl_sync(L.mask, v, L.leader);
}
__device__ __forceinline__ uint64_t bcast(const Lanes& L, uint64_t v) {
    sync(L);
    return __shfl_sync(L.mask, (unsigned long long)v, L.leader);
}
__device__ inline uint64_t now_ns() {
    uint64_t v;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));
    return v;
}
#endif   // !__HIPCC__

__device__ inline nvme::Command block_command(const DeviceLink* q, Operation op, uint32_t slot,
                                              uint64_t block) {
    const auto& nv = q->remote.nvme;
    nvme::Command cmd{};
    nvme::fill_rw(cmd, op == Operation::Write ? nvme::kWrite : nvme::kRead,
                  nvme::advance_cid(q->state.nvme.next_cid, slot), nv.nsid, q->remote.memory.data_dma[slot],
                  nv.first_block + block, kBlockBytes / nv.lba_bytes);
    return cmd;
}

enum class WaveResult { Success, NvmeError, TransportError };

#if !defined(__HIPCC__)
// Consume the valid prefix of this snapshot. CIDs, including wrapped ones,
// identify request slots independently of completion order.
template <class Load, class OnSuccess>
__device__ inline bool consume_cq(DeviceLink* q, const Lanes& L, const SubmitState& wave, uint32_t* seen,
                                  IoStatus* results, uint32_t& completed, uint32_t& errors, Load load,
                                  OnSuccess on_success) {
    auto& state = q->state.nvme;
    const uint32_t depth = q->remote.nvme.depth, head = state.cq_head, phase = state.cq_phase;
    uint32_t advance = 0;
    const uint32_t span = wave.count - completed;
    for (uint32_t round = 0; round < span; round += L.size) {
        const uint32_t pos = round + L.rank;
        uint64_t cqe = 0;
        if (pos < span)
            cqe = load(pos);
        const uint32_t status = cqe >> 48;
        const unsigned live =
            __ballot_sync(L.mask, pos < span && (status & 1) == (phase ^ (head + pos >= depth)));
        const unsigned prefix = ~live ? __ffs(~live) - 1 : 32u;
        const bool take = L.rank < prefix;
        const uint32_t i = nvme::cid_slot(uint16_t(cqe >> 32), wave.base_cid);
        bool bad = take &&
                   (uint16_t(cqe >> 16) != q->remote.nvme.qid || uint16_t(cqe) >= depth || i >= wave.count);
        if (take && !bad) {
            const uint32_t bit = 1u << (i % 32);
            bad = (atomicOr(&seen[i / 32], bit) & bit) != 0;
        }
        if (__any_sync(L.mask, bad)) {
            sync(L);
            return false;
        }
        if (take && (status >> 1))
            results[i] = {IoCode::NvmeError, uint8_t((status >> 9) & 7), uint8_t(status >> 1), 0};
        on_success(i, take && !(status >> 1));
        errors += __popc(__ballot_sync(L.mask, take && (status >> 1)));
        advance += prefix;
        if (prefix < L.size)
            break;
    }
    completed += advance;
    sync(L);
    if (!L.rank) {
        state.cq_head = nvme::ring_advance(head, advance, depth);
        state.cq_phase = phase ^ (head + advance >= depth);
    }
    sync(L);
    return true;
}
#endif   // !__HIPCC__

} // namespace mflashkv::cuda::detail
