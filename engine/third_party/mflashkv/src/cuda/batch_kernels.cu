#include "mflashkv/cuda.hpp"
#include "local.cuh"
#ifndef MFLASHKV_CUDA_LOCAL_ONLY
#include "batch.cuh"
#endif
#if defined(MFLASHKV_CUDA_HIP)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif

namespace mflashkv::cuda {
namespace {

#if !defined(__HIPCC__)
// ---- Hopper SM90+ submit/finish wave templates (warp-owner + TMA copy workers) -----------------------------
template <auto Post>
__device__ bool submit_wave(DeviceLink* q, const detail::Lanes& lanes, Operation op, const IoRequest* items,
                            uint32_t n, IoStatus* results) {
    auto& state = q->state.nvme;
    const uint32_t tail = nvme::ring_advance(state.sq_tail, n, q->remote.nvme.depth);
    if (!Post(q, lanes, op, items, n, results, tail))
        return false;
    if (!lanes.rank) {
        const uint16_t cid = state.next_cid;
        state.next_cid = nvme::advance_cid(cid, n);
        state.sq_tail = tail;
        q->state.submit = {n, cid, op, detail::now_ns() + q->timeout_ns};
        q->statistics.nvme_submitted += n;
        ++q->statistics.sq_doorbells;
        ++q->statistics.batches;
    }
    detail::sync(lanes);
    return true;
}

template <auto Post> __device__ void issue_link(const IoBatch& b, Operation op) {
    const auto lanes = detail::group();
    auto* q = static_cast<DeviceLink*>(b.link);
    const uint32_t count = *b.requests.count;
    const uint32_t wave = nvme::wave_size(count, q->remote.nvme.depth);
    if (!lanes.rank)
        q->state.submit.count = 0;
    uint32_t issued = 0;
    if (wave && count <= b.requests.capacity &&
        submit_wave<Post>(q, lanes, op, b.requests.items, wave, b.results))
        issued = wave;
    const auto code = q->state.fault ? IoCode::TransportError : IoCode::NotCompleted;
    for (size_t i = size_t(issued) + lanes.rank; i < min(count, b.requests.capacity); i += lanes.size)
        b.results[i] = {code, 0, 0, 0};
}

template <auto Post, auto Complete>
__device__ void finish_link(const IoBatch& b, uint32_t* seen) {
    const auto lanes = detail::group();
    auto* q = static_cast<DeviceLink*>(b.link);
    SubmitState wave = q->state.submit;
    if (!wave.count)
        return;
    const uint32_t total = *b.requests.count;
    uint32_t first = 0;
    for (;;) {
        auto* results = b.results + first;
        const auto status =
            Complete(q, lanes, wave, b.requests.items + first, results, seen);
        if (status == detail::WaveResult::TransportError) {
            if (!lanes.rank) {
                q->state.fault = 1;
                ++q->statistics.failures;
            }
            for (uint32_t i = lanes.rank; i < wave.count; i += lanes.size)
                if (results[i].code == IoCode::Pending)
                    results[i] = {IoCode::TransportError, 0, 0, 0};
        }
        first += wave.count;
        if (status != detail::WaveResult::Success || first == total)
            break;
        const uint32_t next = nvme::wave_size(total - first, q->remote.nvme.depth);
        if (!submit_wave<Post>(q, lanes, wave.op, b.requests.items + first, next, b.results + first))
            break;
        wave = q->state.submit;
    }
    if (!lanes.rank)
        q->state.submit.count = 0;
}
#endif   // !__HIPCC__ (Hopper templates)

// The Hopper kernels stay declared in every pass (the host launch code names them); their TMA bodies compile
// only for SM90+. On a portable device the host launches issue_portable / finish_portable instead.
__global__ void issue(const IoBatch* batches, Operation op) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const auto b = batches[blockIdx.x];
#ifndef MFLASHKV_CUDA_LOCAL_ONLY
    if (static_cast<DeviceLink*>(b.link)->transport == LinkTransport::RoCE) {
        issue_link<detail::post_roce>(b, op);
        return;
    }
#endif
    issue_link<detail::post_local>(b, op);
#else
    (void) batches;
    (void) op;
#endif
}

template <bool Pipelined>
__global__ void __launch_bounds__(detail::kFinishThreads) finish(const IoBatch* batches) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __shared__ uint32_t seen[(kQueueDepth + 31) / 32];
    const auto b = batches[blockIdx.x];
#ifndef MFLASHKV_CUDA_LOCAL_ONLY
    if (static_cast<DeviceLink*>(b.link)->transport == LinkTransport::RoCE) {
        if (threadIdx.x < 32)
            finish_link<detail::post_roce, detail::finish_roce<Pipelined>>(b, seen);
        return;
    }
#endif
    auto& scratch = detail::local_read_scratch();
    detail::init_read_barriers(scratch);
    if (threadIdx.x >= 32) {
        detail::local_read_worker<Pipelined>(static_cast<DeviceLink*>(b.link), scratch, seen);
        return;
    }
    finish_link<detail::post_local, detail::finish_local<Pipelined>>(b, seen);
    if (!threadIdx.x)
        scratch.count = 0;
    detail::read_barrier<1>();
#else
    (void) batches;
#endif
}

// ---- portable CTA kernels (HIP wave64, CUDA SM70-89): one uniform 64-thread CTA per link -------------------
__device__ void issue_link_portable(const IoBatch& b, Operation op) {
    auto* q = static_cast<DeviceLink*>(b.link);
    const uint32_t tid = threadIdx.x;
    const uint32_t count = *b.requests.count;
    const uint32_t depth = q->remote.nvme.depth;
    const uint32_t wave = nvme::wave_size(count, depth);
    if (tid == 0)
        q->state.submit.count = 0;
    __syncthreads();
    uint32_t issued = 0;
    if (wave && count <= b.requests.capacity && !q->state.fault) {
        const uint32_t tail = nvme::ring_advance(q->state.nvme.sq_tail, wave, depth);
        if (detail::post_local_portable(q, op, b.requests.items, wave, b.results, tail)) {
            if (tid == 0) {
                auto& state = q->state.nvme;
                const uint16_t cid = state.next_cid;
                state.next_cid = nvme::advance_cid(cid, wave);
                state.sq_tail = tail;
                q->state.submit = {wave, cid, op, detail::portable_deadline(q)};
                q->statistics.nvme_submitted += wave;
                ++q->statistics.sq_doorbells;
                ++q->statistics.batches;
            }
            issued = wave;
        }
    }
    __syncthreads();
    const auto code = q->state.fault ? IoCode::TransportError : IoCode::NotCompleted;
    const uint32_t cap = count < b.requests.capacity ? count : b.requests.capacity;
    for (uint32_t i = issued + tid; i < cap; i += detail::kPortableThreads)
        b.results[i] = {code, 0, 0, 0};
}

__device__ void finish_link_portable(const IoBatch& b, uint32_t* seen) {
    auto* q = static_cast<DeviceLink*>(b.link);
    const uint32_t tid = threadIdx.x;
    SubmitState wave = q->state.submit;
    if (!wave.count)
        return;
    const uint32_t total = *b.requests.count;
    uint32_t first = 0;
    for (;;) {
        auto* results = b.results + first;
        const auto status =
            detail::finish_local_portable(q, wave, b.requests.items + first, results, seen);
        if (status == detail::WaveResult::TransportError) {
            if (tid == 0) {
                q->state.fault = 1;
                ++q->statistics.failures;
            }
            __syncthreads();
            for (uint32_t i = tid; i < wave.count; i += detail::kPortableThreads)
                if (results[i].code == IoCode::Pending)
                    results[i] = {IoCode::TransportError, 0, 0, 0};
        }
        first += wave.count;
        if (status != detail::WaveResult::Success || first == total)
            break;
        const uint32_t next = nvme::wave_size(total - first, q->remote.nvme.depth);
        const uint32_t tail = nvme::ring_advance(q->state.nvme.sq_tail, next, q->remote.nvme.depth);
        if (!detail::post_local_portable(q, wave.op, b.requests.items + first, next, b.results + first, tail))
            break;
        if (tid == 0) {
            auto& state = q->state.nvme;
            const uint16_t cid = state.next_cid;
            state.next_cid = nvme::advance_cid(cid, next);
            state.sq_tail = tail;
            q->state.submit = {next, cid, wave.op, detail::portable_deadline(q)};
            q->statistics.nvme_submitted += next;
            ++q->statistics.sq_doorbells;
            ++q->statistics.batches;
        }
        __syncthreads();
        wave = q->state.submit;
    }
    if (tid == 0)
        q->state.submit.count = 0;
    __syncthreads();
}

__global__ void __launch_bounds__(detail::kPortableThreads)
issue_portable(const IoBatch* batches, Operation op) {
    issue_link_portable(batches[blockIdx.x], op);
}

__global__ void __launch_bounds__(detail::kPortableThreads) finish_portable(const IoBatch* batches) {
    __shared__ uint32_t seen[(kQueueDepth + 31) / 32];
    finish_link_portable(batches[blockIdx.x], seen);
}

int launch_status(cudaError_t e) {
    if (e == cudaSuccess)
        return 0;
    if (e == cudaErrorStreamCaptureInvalidated || e == cudaErrorStreamCaptureUnsupported)
        return -ECANCELED;
    return -EIO;
}

// The portable path is the only one on HIP; on CUDA it serves devices below SM90 (the Hopper TMA path needs
// SM90+). Queried per launch from the current device, which the store sets before calling.
bool portable_device() {
#if defined(MFLASHKV_CUDA_HIP)
    return true;
#else
    int dev = 0, major = 0;
    if (cudaGetDevice(&dev) != cudaSuccess)
        return true;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess)
        return true;
    return major < 9;
#endif
}
} // namespace

namespace detail {
cudaError_t configure_finish_kernels() {
#if defined(MFLASHKV_CUDA_HIP)
    return cudaSuccess;   // the portable finish kernel uses zero dynamic shared memory
#else
    int dev = 0, major = 0;
    cudaError_t e = cudaGetDevice(&dev);
    if (e != cudaSuccess)
        return e;
    e = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    if (e != cudaSuccess)
        return e;
    if (major < 9)
        return cudaSuccess;   // below SM90 the portable finish kernel is launched: no dynamic smem to opt into
    constexpr int bytes = sizeof(LocalReadScratch);
    const auto status = cudaFuncSetAttribute(finish<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (status != cudaSuccess)
        return status;
    return cudaFuncSetAttribute(finish<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
#endif
}
} // namespace detail

int submit_batches(const IoBatch* batches, uint32_t n, cudaStream_t stream, Operation op) {
    if (!n)
        return 0;
    if (!batches || (op != Operation::Read && op != Operation::Write))
        return -EINVAL;
    if (portable_device())
        issue_portable<<<n, detail::kPortableThreads, 0, stream>>>(batches, op);
    else
        issue<<<n, 32, 0, stream>>>(batches, op);
    return launch_status(cudaGetLastError());
}

int finish_batches(const IoBatch* batches, uint32_t n, cudaStream_t stream, ReadPolicy policy) {
    if (!n)
        return 0;
    if (!batches || (policy != ReadPolicy::Fused && policy != ReadPolicy::Pipelined))
        return -EINVAL;
    if (portable_device()) {
        // The portable path polls the CQ and copies confirmed reads in one uniform CTA; Fused and Pipelined are
        // the same protocol here (no TMA prefetch), so both launch finish_portable with zero dynamic smem.
        finish_portable<<<n, detail::kPortableThreads, 0, stream>>>(batches);
        return launch_status(cudaGetLastError());
    }
    switch (policy) {
    case ReadPolicy::Fused:
        finish<false><<<n, detail::kFinishThreads, sizeof(detail::LocalReadScratch), stream>>>(batches);
        break;
    case ReadPolicy::Pipelined:
        finish<true><<<n, detail::kFinishThreads, sizeof(detail::LocalReadScratch), stream>>>(batches);
        break;
    default:
        return -EINVAL;
    }
    return launch_status(cudaGetLastError());
}
} // namespace mflashkv::cuda
