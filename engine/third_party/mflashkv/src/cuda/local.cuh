#pragma once
#include "queue.cuh"

namespace mflashkv::cuda::detail {
__device__ inline uint8_t* slot_address(const DeviceLink* q, uint32_t slot) {
    return reinterpret_cast<uint8_t*>(q->remote.memory.data.addr) + slot * kBlockBytes;
}

// The Hopper finish kernel's copy-worker warp count and total thread count (the portable path uses
// kPortableThreads instead). Kept unconditionally so the host launch code can name them on every backend.
inline constexpr unsigned kLocalReadWarps = 16;
inline constexpr unsigned kFinishThreads = 32 * kLocalReadWarps;

// The Hopper finish kernel's dynamic shared-memory scratch. The struct itself is plain data (no TMA asm), so it
// is defined unconditionally: the host launch code takes sizeof() of it in the host pass, where __CUDA_ARCH__ is
// not defined. Only the functions that drive mbarrier / cp.async.bulk are Hopper-guarded below.
struct LocalReadScratch {
    alignas(128) uint8_t pages[kLocalReadWarps][kBlockBytes];
    uint64_t barriers[kLocalReadWarps];
    uint32_t slots[32], count, completed;
    const IoRequest* requests;
};

#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
// ---- upstream Hopper SM90+ TMA path (preserved untouched) --------------------------------------------------

// The application page can begin at any byte address.
__device__ inline void copy_page(const Lanes& lanes, uint8_t* dst, const uint8_t* src) {
    if (((uintptr_t(dst) | uintptr_t(src)) & (alignof(uint4) - 1)) == 0) {
        for (uint32_t i = lanes.rank; i < kBlockBytes / sizeof(uint4); i += lanes.size)
            reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
    } else {
        for (uint32_t i = lanes.rank; i < kBlockBytes; i += lanes.size)
            dst[i] = src[i];
    }
}

// Called by the leader after all SQ/data stores (or CQ reads) have joined the warp.
__device__ inline void nvme_doorbell(uint64_t addr, uint32_t value) {
    asm volatile("fence.acq_rel.sys;\n\tst.global.mmio.relaxed.sys.u32 [%0], %1;" ::"l"(addr), "r"(value)
                 : "memory");
}

__device__ inline bool post_local(DeviceLink* q, const Lanes& lanes, Operation op, const IoRequest* req,
                                  uint32_t n, IoStatus* results, uint32_t tail) {
    const auto& nv = q->remote.nvme;
    bool bad = false;
    for (uint32_t i = lanes.rank; i < n; i += lanes.size)
        bad |= req[i].block_id >= nv.block_count;
    if (__any_sync(lanes.mask, bad) || q->state.fault)
        return false;
    const bool write = op == Operation::Write;
    if (write)
        for (uint32_t i = 0; i < n; ++i)
            copy_page(lanes, slot_address(q, i), req[i].address);
    auto* sq = reinterpret_cast<nvme::Command*>(q->remote.memory.sq.addr);
    for (uint32_t i = lanes.rank; i < n; i += lanes.size) {
        const uint32_t pos = nvme::ring_advance(q->state.nvme.sq_tail, i, nv.depth);
        sq[pos] = block_command(q, op, i, req[i].block_id);
        results[i] = {IoCode::Pending};
    }
    sync(lanes);
    if (!lanes.rank)
        nvme_doorbell(q->remote.memory.sqdb.addr, tail);
    return true;
}

__device__ inline LocalReadScratch& local_read_scratch() {
    extern __shared__ LocalReadScratch scratch[];
    return scratch[0];
}

__device__ inline void init_read_barriers(LocalReadScratch& scratch) {
    if (threadIdx.x < kLocalReadWarps) {
        const uint32_t barrier = __cvta_generic_to_shared(&scratch.barriers[threadIdx.x]);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n\tfence.proxy.async.shared::cta;"
                     :: "r"(barrier) : "memory");
    }
    __syncthreads();
}

// The queue owner and copy workers arrive from different instruction sites.
template <unsigned Id> __device__ inline void read_barrier() {
    asm volatile("barrier.sync %0, %1;" :: "n"(Id), "n"(kFinishThreads) : "memory");
}

template <bool Pipelined>
__device__ inline void copy_slots(DeviceLink* q, const Lanes& lanes, LocalReadScratch& scratch,
                                  const uint32_t* seen) {
    const unsigned warp = threadIdx.x / 32;
    const uint32_t page = __cvta_generic_to_shared(scratch.pages[warp]);
    const uint32_t barrier = __cvta_generic_to_shared(&scratch.barriers[warp]);
    const bool skip_completed = !Pipelined && scratch.completed != 0;
    for (unsigned i = warp; i < scratch.count; i += kLocalReadWarps) {
        if (skip_completed && (seen[i / 32] & (1u << (i % 32))))
            continue;
        const uint32_t slot = Pipelined ? scratch.slots[i] : i;
        if (!lanes.rank) {
            uint64_t token;
            asm volatile("fence.proxy.async;\n\t"
                         "mbarrier.arrive.expect_tx.shared::cta.b64 %0, [%1], %2;\n\t"
                         "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
                         "[%3], [%4], %2, [%1];"
                         : "=&l"(token) : "r"(barrier), "r"(kBlockBytes), "r"(page), "l"(slot_address(q, slot))
                         : "memory");
            uint32_t done;
            do {
                asm volatile("{ .reg .pred p; mbarrier.try_wait.shared::cta.b64 p, [%1], %2; "
                             "selp.u32 %0, 1, 0, p; }"
                             : "=r"(done) : "r"(barrier), "l"(token) : "memory");
            } while (!done);
        }
        sync(lanes);
        copy_page(lanes, scratch.requests[slot].address, scratch.pages[warp]);
        sync(lanes);
    }
}

template <bool Pipelined>
__device__ inline void local_read_worker(DeviceLink* q, LocalReadScratch& scratch, const uint32_t* seen) {
    const auto lanes = group();
    for (;;) {
        read_barrier<1>(); // The owner publishes the next copy count, or zero to stop.
        if (!scratch.count)
            return;
        copy_slots<Pipelined>(q, lanes, scratch, seen);
        read_barrier<2>(); // Every destination is ready before the owner publishes success.
    }
}

template <bool Pipelined>
__device__ inline void dispatch_slots(DeviceLink* q, const Lanes& lanes, LocalReadScratch& scratch,
                                      const IoRequest* req, unsigned count, const uint32_t* seen = nullptr,
                                      unsigned completed = 0) {
    if (!lanes.rank) {
        scratch.count = count;
        scratch.completed = completed;
        scratch.requests = req;
        q->statistics.data_reads += count - completed;
    }
    read_barrier<1>();
    copy_slots<Pipelined>(q, lanes, scratch, seen);
    read_barrier<2>();
}

template <bool Pipelined>
__device__ inline WaveResult finish_local(DeviceLink* q, const Lanes& lanes, const SubmitState& wave,
                                          const IoRequest* req, IoStatus* results, uint32_t* seen) {
    LocalReadScratch& scratch = local_read_scratch();
    const bool read = wave.op == Operation::Read;
    const auto* cq = reinterpret_cast<const nvme::Completion*>(q->remote.memory.cq.addr);
    __shared__ uint64_t snapshot[kQueueDepth]; // Fused uses the status/CID half of each CQE.
    for (uint32_t i = lanes.rank; i < (wave.count + 31) / 32; i += lanes.size)
        seen[i] = 0;
    sync(lanes);
    uint32_t completed = 0, errors = 0;
    while (completed < wave.count) {
        if (bcast(lanes, now_ns()) > wave.deadline_ns)
            return WaveResult::TransportError;
        const uint32_t head = q->state.nvme.cq_head;
        if (!lanes.rank)
            ++q->statistics.cq_reads;
        auto acquire_cqe = [&](uint32_t pos) {
            const auto* cqe = cq + nvme::ring_advance(head, pos, q->remote.nvme.depth);
            uint64_t entry;
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                         : "=l"(entry)
                         : "l"(reinterpret_cast<const uint64_t*>(cqe) + 1)
                         : "memory");
            return entry;
        };
        if (!Pipelined && read) {
            // Copy the slots still pending from the previous snapshot before consuming this one.
            for (uint32_t i = lanes.rank; i < wave.count - completed; i += lanes.size)
                snapshot[i] = acquire_cqe(i);
            dispatch_slots<false>(q, lanes, scratch, req, wave.count, seen, completed);
        }
        auto load = [&](uint32_t pos) { return !Pipelined && read ? snapshot[pos] : acquire_cqe(pos); };
        auto complete = [&](uint32_t slot, bool success) {
            if (Pipelined && read) {
                const unsigned ready = __ballot_sync(lanes.mask, success);
                if (ready) {
                    if (success)
                        scratch.slots[__popc(ready & ((1u << lanes.rank) - 1))] = slot;
                    dispatch_slots<true>(q, lanes, scratch, req, __popc(ready));
                }
            }
            if (success)
                results[slot] = {IoCode::Success};
        };
        if (!consume_cq(q, lanes, wave, seen, results, completed, errors, load, complete))
            return WaveResult::TransportError;
    }
    if (!lanes.rank) {
        nvme_doorbell(q->remote.memory.cqdb.addr, q->state.nvme.cq_head);
        ++q->statistics.cq_doorbells;
    }
    sync(lanes);
    return errors ? WaveResult::NvmeError : WaveResult::Success;
}
#endif   // Hopper SM90+ TMA path

// ---- portable CTA path (HIP wave64, CUDA SM70-89) ----------------------------------------------------------
// One uniform CTA of kPortableThreads threads per link. Thread 0 owns SQ/CQ state, CID assignment, CQ phase,
// the deadline and the doorbells; all threads cooperate on copy_page_cta. Every __syncthreads() is reached by
// all kPortableThreads threads (no threadIdx.x < 32 vs >= 32 split), so wave64 (one wavefront) and warp32
// (two warps) both run it without divergent barriers.

// Submit one wave. Returns false on a bad block id or a faulted link (the caller marks the rest NotCompleted).
__device__ inline bool post_local_portable(DeviceLink* q, Operation op, const IoRequest* req, uint32_t n,
                                           IoStatus* results, uint32_t tail) {
    const uint32_t tid = threadIdx.x;
    const auto& nv = q->remote.nvme;
    __shared__ uint32_t s_bad;
    if (tid == 0)
        s_bad = 0;
    __syncthreads();
    bool bad = false;
    for (uint32_t i = tid; i < n; i += kPortableThreads)
        bad |= req[i].block_id >= nv.block_count;
    if (bad)
        atomicOr(&s_bad, 1u);
    __syncthreads();
    if (s_bad || q->state.fault)
        return false;
    if (op == Operation::Write) {
        for (uint32_t i = 0; i < n; ++i)
            copy_page_cta(tid, kPortableThreads, slot_address(q, i), req[i].address);
        __threadfence_system();   // the SSD must see every payload store before the SQ doorbell
    }
    __syncthreads();
    if (tid == 0) {
        auto* sq = reinterpret_cast<nvme::Command*>(q->remote.memory.sq.addr);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t pos = nvme::ring_advance(q->state.nvme.sq_tail, i, nv.depth);
            sq[pos] = block_command(q, op, i, req[i].block_id);
            results[i] = {IoCode::Pending};
        }
        nvme_doorbell_portable(q->remote.memory.sqdb.addr, tail);
    }
    __syncthreads();
    return true;
}

// Finish one wave: thread 0 polls and validates the CQ (same protocol checks as consume_cq), publishes the
// confirmed read slots in shared memory, and all threads copy them to the caller's pages. state_flag:
// 0 = poll again, 1 = copy_slots, 2 = done, 3 = error/timeout.
__device__ inline WaveResult finish_local_portable(DeviceLink* q, const SubmitState& wave, const IoRequest* req,
                                                   IoStatus* results, uint32_t* seen) {
    const uint32_t tid = threadIdx.x;
    const bool read = wave.op == Operation::Read;
    const auto* cq = reinterpret_cast<const nvme::Completion*>(q->remote.memory.cq.addr);
    const uint32_t depth = q->remote.nvme.depth, qid = q->remote.nvme.qid;
    __shared__ uint32_t s_flag, s_count, s_completed, s_errors;
    __shared__ uint32_t s_slot[kQueueDepth];
    if (tid == 0) {
        s_flag = 0;
        s_count = 0;
        s_completed = 0;
        s_errors = 0;
        for (uint32_t i = 0; i < (wave.count + 31) / 32; ++i)
            seen[i] = 0;
    }
    __syncthreads();
    // CTA-uniform snapshots of the shared state. Every thread branches on its own register copy, never on
    // s_flag/s_count/s_errors directly: thread 0 republishes them on the next poll, and a warp that loops back
    // first must not change the value another warp is still branching on.
    uint32_t flag = 0, count = 0, errors = 0;
    for (;;) {
        if (tid == 0) {
            uint32_t cnt = 0;
            bool fault = false;
            auto& state = q->state.nvme;
            while (s_completed < wave.count) {
                if (portable_now() > wave.deadline_ns) {
                    fault = true;
                    break;
                }
                const uint32_t head = state.cq_head, phase = state.cq_phase;
                const uint32_t span = wave.count - s_completed;
                uint32_t advance = 0;
                ++q->statistics.cq_reads;
                for (uint32_t pos = 0; pos < span; ++pos) {
                    const auto* cqe = cq + nvme::ring_advance(head, pos, depth);
                    const uint64_t entry =
                        acquire_cqe_portable(reinterpret_cast<const uint64_t*>(cqe) + 1);
                    const uint32_t status = uint32_t(entry >> 48);
                    const uint32_t want_phase = phase ^ (head + pos >= depth ? 1u : 0u);
                    if ((status & 1u) != want_phase)
                        break;   // no further valid completion in this snapshot
                    const uint16_t sq_id = uint16_t(entry >> 16), sq_head = uint16_t(entry);
                    const uint32_t i = nvme::cid_slot(uint16_t(entry >> 32), wave.base_cid);
                    if (sq_id != qid || sq_head >= depth || i >= wave.count) {
                        fault = true;
                        break;
                    }
                    const uint32_t bit = 1u << (i % 32);
                    if (seen[i / 32] & bit) {
                        fault = true;   // duplicate completion
                        break;
                    }
                    seen[i / 32] |= bit;
                    if (status >> 1) {
                        results[i] = {IoCode::NvmeError, uint8_t((status >> 9) & 7), uint8_t(status >> 1), 0};
                        ++s_errors;
                    } else if (read) {
                        // Leave Pending until the payload is actually copied below; a later fault in this wave
                        // must not report Success for a page that was never copied.
                        s_slot[cnt++] = i;
                    } else {
                        results[i] = {IoCode::Success};   // write: the payload was staged at submit, no copy here
                    }
                    ++advance;
                }
                state.cq_head = nvme::ring_advance(head, advance, depth);
                state.cq_phase = phase ^ (head + advance >= depth ? 1u : 0u);
                s_completed += advance;
                if (fault || advance == 0)
                    break;   // poll again (or fault) rather than spin inside the snapshot scan
            }
            s_count = cnt;
            if (fault)
                s_flag = 3;
            else if (cnt > 0)
                s_flag = 1;
            else if (s_completed >= wave.count)
                s_flag = 2;
            else
                s_flag = 0;
        }
        __syncthreads();
        flag = s_flag;
        count = s_count;
        errors = s_errors;
        if (flag == 1) {
            // Every thread walks the same confirmed slots; all kPortableThreads cooperate on each 4 KiB page.
            for (uint32_t i = 0; i < count; ++i)
                copy_page_cta(tid, kPortableThreads, req[s_slot[i]].address, slot_address(q, s_slot[i]));
            __syncthreads();
            if (tid == 0) {
                for (uint32_t i = 0; i < count; ++i)
                    results[s_slot[i]] = {IoCode::Success};   // payload copied: now publish success
                q->statistics.data_reads += count;
            }
            __syncthreads();
        } else if (flag == 2 || flag == 3) {
            break;   // uniform: the snapshot is identical in every thread, so all leave on the same iteration
        }
        // Hold every warp here until all have consumed this poll's snapshot. Without it warp 0 can loop back
        // into the poll and overwrite s_flag while warp 1 is still branching on it, so the two warps would
        // take different arms and mismatch the copy barriers above (deadlock).
        __syncthreads();
    }
    if (tid == 0 && flag == 2) {
        nvme_doorbell_portable(q->remote.memory.cqdb.addr, q->state.nvme.cq_head);
        ++q->statistics.cq_doorbells;
    }
    __syncthreads();
    if (flag == 3)
        return WaveResult::TransportError;
    return errors ? WaveResult::NvmeError : WaveResult::Success;
}
} // namespace mflashkv::cuda::detail
