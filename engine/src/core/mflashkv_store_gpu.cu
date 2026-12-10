// src/core/mflashkv_store_gpu.cu - GPU pack/unpack between the non-contiguous QsaAttnPools slot arrays and a
// packed 4 KiB-strided device staging buffer, plus the file-backend DMA + O_DIRECT transfer.
//
// Wave64-safe: the pack/unpack kernels use a flat cooperative byte copy (uint4 fast path) with no warp shuffle
// and no divergent __syncthreads(), so one CTA runs identically on gfx906 (64-lane wavefronts) and NVIDIA
// (32-lane warps). Every CUDA/HIP call is checked.
//
// `items` is a HOST array: the kernels never dereference it. The per-item physical_slot values are uploaded to
// a small device buffer first; logical_block is read on the host for the file offsets.
#include "strata/core/mflashkv_store.hpp"
#include "strata/kernels/kv_q4.hpp"

#include <cuda_runtime.h>
#include <cerrno>
#include <cstring>
#include <string>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

namespace strata::core::mflashkv_gpu {

namespace {

constexpr int kPackThreads = 256;   // 4 wavefronts on gfx906, 8 warps on NVIDIA; no cross-thread barrier needed

struct PackArgs {
    const uint8_t* part_ptr[4];   // pool base for each part (read source or write destination)
    uint32_t part_len[4];
    uint32_t part_off[4];
    int n_parts;
    uint32_t pages_per_block;
    uint32_t total_bytes;
};

__device__ __forceinline__ void copy_bytes(uint8_t* dst, const uint8_t* src, uint32_t len, uint32_t tid,
                                           uint32_t nt) {
    if (((uintptr_t(dst) | uintptr_t(src)) & 15u) == 0) {
        const uint32_t n16 = len / 16;
        for (uint32_t j = tid; j < n16; j += nt)
            reinterpret_cast<uint4*>(dst)[j] = reinterpret_cast<const uint4*>(src)[j];
        for (uint32_t j = n16 * 16 + tid; j < len; j += nt)
            dst[j] = src[j];
    } else {
        for (uint32_t j = tid; j < len; j += nt)
            dst[j] = src[j];
    }
}

// stage[item_idx * pages_per_block * 4096 + part_off[p]] <- pool_p[physical_slot * part_len[p]]
__global__ void pack_kernel(PackArgs a, const int64_t* slots, uint8_t* stage) {
    const uint32_t i = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
    const size_t slot = size_t(slots[i]);
    uint8_t* base = stage + size_t(i) * a.pages_per_block * 4096;
    for (int p = 0; p < a.n_parts; ++p)
        copy_bytes(base + a.part_off[p], a.part_ptr[p] + slot * a.part_len[p], a.part_len[p], tid, nt);
    for (uint32_t j = a.total_bytes + tid; j < a.pages_per_block * 4096; j += nt)
        base[j] = 0;   // zero storage padding to the page boundary
}

// pool_p[physical_slot * part_len[p]] <- stage[item_idx * pages_per_block * 4096 + part_off[p]]
__global__ void unpack_kernel(PackArgs a, const int64_t* slots, const uint8_t* stage) {
    const uint32_t i = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
    const size_t slot = size_t(slots[i]);
    const uint8_t* base = stage + size_t(i) * a.pages_per_block * 4096;
    for (int p = 0; p < a.n_parts; ++p)
        copy_bytes(const_cast<uint8_t*>(a.part_ptr[p]) + slot * a.part_len[p], base + a.part_off[p], a.part_len[p],
                   tid, nt);
}

bool gpu_err(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess)
        return true;
    err = std::string("mflashkv gpu: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

// Switches the current device for the launch and restores the caller's device on every exit path (a store
// shared across GPUs 0..3 in a layer split must not leave the current device changed).
struct DeviceGuard {
    int prev = 0;
    bool ok = true;
    bool restore = false;
    explicit DeviceGuard(int dev) {
        if (cudaGetDevice(&prev) != cudaSuccess) {
            ok = false;
            return;
        }
        if (cudaSetDevice(dev) != cudaSuccess) {
            ok = false;
            return;
        }
        restore = prev != dev;
    }
    ~DeviceGuard() {
        if (restore)
            cudaSetDevice(prev);
    }
};

// The pool base pointer of each snapshot part for `fmt` (order matches MFlashKvLayout / conversation_snapshot).
void part_pointers(const kernels::QsaAttnPools& pools, int fmt, const uint8_t* out[4]) {
    out[0] = out[1] = out[2] = out[3] = nullptr;
    switch (fmt) {
    case kernels::kKvF16:
        out[0] = reinterpret_cast<const uint8_t*>(pools.k_pool);
        out[1] = reinterpret_cast<const uint8_t*>(pools.v_pool);
        break;
    case kernels::kKvInt8:
        out[0] = reinterpret_cast<const uint8_t*>(pools.k_q);
        out[1] = reinterpret_cast<const uint8_t*>(pools.v_q);
        out[2] = reinterpret_cast<const uint8_t*>(pools.k_scale);
        out[3] = reinterpret_cast<const uint8_t*>(pools.v_scale);
        break;
    case kernels::kKvQ4:
        out[0] = reinterpret_cast<const uint8_t*>(pools.k_q4);
        out[1] = reinterpret_cast<const uint8_t*>(pools.v_q4);
        break;
    case kernels::kKvHybrid:
        out[0] = reinterpret_cast<const uint8_t*>(pools.k_q);
        out[1] = reinterpret_cast<const uint8_t*>(pools.v_q4);
        out[2] = reinterpret_cast<const uint8_t*>(pools.k_scale);
        break;
    default:
        break;
    }
}

PackArgs make_args(const kernels::QsaAttnPools& pools, const MFlashKvLayout& layout) {
    PackArgs a{};
    part_pointers(pools, layout.fmt, a.part_ptr);
    a.n_parts = layout.n_parts;
    a.pages_per_block = layout.pages_per_block;
    a.total_bytes = layout.total_bytes;
    for (int p = 0; p < 4; ++p) {
        a.part_len[p] = layout.part_len[p];
        a.part_off[p] = layout.part_off[p];
    }
    return a;
}

// Fill the caller-owned host slot buffer. The caller MUST keep it alive until the stream is synchronized:
// unlike NVIDIA CUDA, ROCm hipMemcpyAsync does not guarantee a pageable host source is consumed before it
// returns, so a local vector destroyed right after the async copy would be a use-after-free on gfx906.
void fill_slots(const MFlashBlockTransfer* items, size_t n, std::vector<int64_t>& h) {
    h.resize(n);
    for (size_t i = 0; i < n; ++i)
        h[i] = items[i].physical_slot;
}

bool upload_slots(const std::vector<int64_t>& h, size_t n, int64_t* d_slots, cudaStream_t stream,
                  std::string& err) {
    return gpu_err(cudaMemcpyAsync(d_slots, h.data(), n * sizeof(int64_t), cudaMemcpyHostToDevice, stream),
                   "upload slots", err);
}

// O_DIRECT transfer of one chunk's pages between the bounce buffer and the file, per item at its media offset.
bool file_io(int fd, bool write, uint8_t* bounce, const MFlashBlockTransfer* items, size_t chunk_count,
             uint32_t pages_per_block, uint64_t base_media_page, std::string& err) {
    const size_t block_bytes = size_t(pages_per_block) * 4096;
    for (size_t j = 0; j < chunk_count; ++j) {
        const uint64_t media_page = base_media_page + uint64_t(items[j].logical_block) * pages_per_block;
        const off_t off = off_t(media_page * 4096);
        uint8_t* p = bounce + j * block_bytes;
        size_t done = 0;
        while (done < block_bytes) {
            ssize_t n = write ? pwrite(fd, p + done, block_bytes - done, off + off_t(done))
                              : pread(fd, p + done, block_bytes - done, off + off_t(done));
            if (n < 0) {
                if (errno == EINTR)
                    continue;
                err = std::string("mflashkv: ") + (write ? "pwrite" : "pread") + " failed: " + std::strerror(errno);
                return false;
            }
            if (n == 0) {
                err = write ? "mflashkv: pwrite short (EOF)" : "mflashkv: pread short (EOF)";
                return false;
            }
            done += size_t(n);
        }
    }
    return true;
}

}  // namespace

bool pack(int device, void* stream, const kernels::QsaAttnPools& pools, const MFlashKvLayout& layout,
          const MFlashBlockTransfer* items, size_t count, void* stage, std::string& err) {
    if (!count)
        return true;
    DeviceGuard g(device);
    if (!g.ok)
        return gpu_err(cudaGetLastError(), "cudaSetDevice", err);
    int64_t* d_slots = nullptr;
    if (!gpu_err(cudaMalloc(&d_slots, count * sizeof(int64_t)), "cudaMalloc slots", err))
        return false;
    PackArgs a = make_args(pools, layout);
    std::vector<int64_t> h_slots;   // lives until after the sync below (pageable H2D source)
    fill_slots(items, count, h_slots);
    bool ok = upload_slots(h_slots, count, d_slots, cudaStream_t(stream), err);
    if (ok) {
        pack_kernel<<<unsigned(count), kPackThreads, 0, cudaStream_t(stream)>>>(a, d_slots,
                                                                                reinterpret_cast<uint8_t*>(stage));
        ok = gpu_err(cudaGetLastError(), "pack_kernel", err);
    }
    // the kernel reads d_slots asynchronously: synchronize before freeing it (and before h_slots dies)
    const cudaError_t se = cudaStreamSynchronize(cudaStream_t(stream));
    if (ok && se != cudaSuccess)
        ok = gpu_err(se, "pack sync", err);
    cudaFree(d_slots);
    return ok;
}

bool unpack(int device, void* stream, const kernels::QsaAttnPools& pools, const MFlashKvLayout& layout,
            const MFlashBlockTransfer* items, size_t count, const void* stage, std::string& err) {
    if (!count)
        return true;
    DeviceGuard g(device);
    if (!g.ok)
        return gpu_err(cudaGetLastError(), "cudaSetDevice", err);
    int64_t* d_slots = nullptr;
    if (!gpu_err(cudaMalloc(&d_slots, count * sizeof(int64_t)), "cudaMalloc slots", err))
        return false;
    PackArgs a = make_args(pools, layout);
    std::vector<int64_t> h_slots;   // lives until after the sync below (pageable H2D source)
    fill_slots(items, count, h_slots);
    bool ok = upload_slots(h_slots, count, d_slots, cudaStream_t(stream), err);
    if (ok) {
        unpack_kernel<<<unsigned(count), kPackThreads, 0, cudaStream_t(stream)>>>(
            a, d_slots, reinterpret_cast<const uint8_t*>(stage));
        ok = gpu_err(cudaGetLastError(), "unpack_kernel", err);
    }
    const cudaError_t se = cudaStreamSynchronize(cudaStream_t(stream));
    if (ok && se != cudaSuccess)
        ok = gpu_err(se, "unpack sync", err);
    cudaFree(d_slots);
    return ok;
}

bool write_file(int device, void* stream, const kernels::QsaAttnPools& pools, const MFlashKvLayout& layout,
                const MFlashBlockTransfer* items, size_t count, void* stage, size_t stage_bytes, void* bounce,
                size_t bounce_bytes, int fd, uint64_t base_media_page, std::string& err) {
    if (!count)
        return true;
    const size_t block_bytes = size_t(layout.pages_per_block) * 4096;
    const size_t chunk_cap = (stage_bytes < bounce_bytes ? stage_bytes : bounce_bytes) / block_bytes;
    if (chunk_cap == 0) {
        err = "mflashkv: staging buffer smaller than one block";
        return false;
    }
    DeviceGuard g(device);
    if (!g.ok)
        return gpu_err(cudaGetLastError(), "cudaSetDevice", err);
    int64_t* d_slots = nullptr;
    if (!gpu_err(cudaMalloc(&d_slots, chunk_cap * sizeof(int64_t)), "cudaMalloc slots", err))
        return false;
    PackArgs a = make_args(pools, layout);
    std::vector<int64_t> h_slots;   // reusable pageable H2D source; alive across every chunk's sync
    bool ok = true;
    for (size_t off = 0; off < count && ok; off += chunk_cap) {
        const size_t n = count - off < chunk_cap ? count - off : chunk_cap;
        fill_slots(items + off, n, h_slots);
        ok = upload_slots(h_slots, n, d_slots, cudaStream_t(stream), err);
        if (!ok)
            break;
        pack_kernel<<<unsigned(n), kPackThreads, 0, cudaStream_t(stream)>>>(a, d_slots,
                                                                            reinterpret_cast<uint8_t*>(stage));
        if (!gpu_err(cudaGetLastError(), "pack_kernel", err)) {
            ok = false;
            break;
        }
        if (!gpu_err(cudaMemcpyAsync(bounce, stage, n * block_bytes, cudaMemcpyDeviceToHost, cudaStream_t(stream)),
                     "memcpy D2H", err)) {
            ok = false;
            break;
        }
        if (!gpu_err(cudaStreamSynchronize(cudaStream_t(stream)), "stream sync", err)) {
            ok = false;
            break;
        }
        if (!file_io(fd, true, reinterpret_cast<uint8_t*>(bounce), items + off, n, layout.pages_per_block,
                     base_media_page, err)) {
            ok = false;
            break;
        }
    }
    cudaFree(d_slots);
    return ok;
}

bool read_file(int device, void* stream, const kernels::QsaAttnPools& pools, const MFlashKvLayout& layout,
               const MFlashBlockTransfer* items, size_t count, void* stage, size_t stage_bytes, void* bounce,
               size_t bounce_bytes, int fd, uint64_t base_media_page, std::string& err) {
    if (!count)
        return true;
    const size_t block_bytes = size_t(layout.pages_per_block) * 4096;
    const size_t chunk_cap = (stage_bytes < bounce_bytes ? stage_bytes : bounce_bytes) / block_bytes;
    if (chunk_cap == 0) {
        err = "mflashkv: staging buffer smaller than one block";
        return false;
    }
    DeviceGuard g(device);
    if (!g.ok)
        return gpu_err(cudaGetLastError(), "cudaSetDevice", err);
    int64_t* d_slots = nullptr;
    if (!gpu_err(cudaMalloc(&d_slots, chunk_cap * sizeof(int64_t)), "cudaMalloc slots", err))
        return false;
    PackArgs a = make_args(pools, layout);
    std::vector<int64_t> h_slots;   // reusable pageable H2D source; alive across every chunk's sync
    bool ok = true;
    for (size_t off = 0; off < count && ok; off += chunk_cap) {
        const size_t n = count - off < chunk_cap ? count - off : chunk_cap;
        if (!file_io(fd, false, reinterpret_cast<uint8_t*>(bounce), items + off, n, layout.pages_per_block,
                     base_media_page, err)) {
            ok = false;
            break;
        }
        if (!gpu_err(cudaMemcpyAsync(stage, bounce, n * block_bytes, cudaMemcpyHostToDevice, cudaStream_t(stream)),
                     "memcpy H2D", err)) {
            ok = false;
            break;
        }
        fill_slots(items + off, n, h_slots);
        ok = upload_slots(h_slots, n, d_slots, cudaStream_t(stream), err);
        if (!ok)
            break;
        unpack_kernel<<<unsigned(n), kPackThreads, 0, cudaStream_t(stream)>>>(
            a, d_slots, reinterpret_cast<const uint8_t*>(stage));
        if (!gpu_err(cudaGetLastError(), "unpack_kernel", err)) {
            ok = false;
            break;
        }
        if (!gpu_err(cudaStreamSynchronize(cudaStream_t(stream)), "stream sync", err)) {
            ok = false;
            break;
        }
    }
    cudaFree(d_slots);
    return ok;
}

}  // namespace strata::core::mflashkv_gpu
