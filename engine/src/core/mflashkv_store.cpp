// src/core/mflashkv_store.cpp - see include/strata/core/mflashkv_store.hpp.
//
// Two transports behind one 4 KiB-page extent store:
//   file:     POSIX O_DIRECT backing file, page-0 header (magic/version/role/UUID/page_count), flock lifetime
//             lock, statvfs free-space floor, posix_fallocate growth, bounded aligned host staging.
//   mflashkv: hardware MFlashKV local NVMe IoLink (GPU-initiated 4 KiB DMA, dedicated offline NVMe).
//
// Linux-only POSIX I/O; this translation unit is built only when STRATA_ENABLE_MFLASHKV is on (a GPU backend).
// The public header is Windows-safe to include; no POSIX appears there.
#include "strata/core/mflashkv_store.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"

#include "mflashkv/cuda.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <map>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

namespace strata::core {

// ---- GPU pack/unpack + file DMA (src/core/mflashkv_store_gpu.cu) -------------------------------------------
namespace mflashkv_gpu {
bool pack(int device, void* stream, const kernels::QsaAttnPools& pools, const MFlashKvLayout& layout,
          const MFlashBlockTransfer* items, size_t count, void* stage, std::string& err);
bool unpack(int device, void* stream, const kernels::QsaAttnPools& pools, const MFlashKvLayout& layout,
            const MFlashBlockTransfer* items, size_t count, const void* stage, std::string& err);
bool write_file(int device, void* stream, const kernels::QsaAttnPools& pools, const MFlashKvLayout& layout,
                const MFlashBlockTransfer* items, size_t count, void* stage, size_t stage_bytes, void* bounce,
                size_t bounce_bytes, int fd, uint64_t base_media_page, std::string& err);
bool read_file(int device, void* stream, const kernels::QsaAttnPools& pools, const MFlashKvLayout& layout,
               const MFlashBlockTransfer* items, size_t count, void* stage, size_t stage_bytes, void* bounce,
               size_t bounce_bytes, int fd, uint64_t base_media_page, std::string& err);
}  // namespace mflashkv_gpu

namespace {

constexpr uint64_t kDefaultStagingBytes = uint64_t(16) << 20;   // opts.staging_bytes == 0
constexpr uint64_t kMaxStagingBytes = uint64_t(512) << 20;      // opts.staging_bytes clamp ceiling
constexpr uint32_t kHeaderVersion = 1;
constexpr char kMagic[8] = {'M', 'F', 'L', 'S', 'H', 'K', 'V', '1'};
constexpr uint64_t kDefaultPages = 4096;   // 16 MiB default minimum when no capacity is given

#pragma pack(push, 1)
struct FileHeader {
    char magic[8];
    uint32_t version;
    uint32_t role;
    uint8_t uuid[16];
    uint64_t page_count;
    uint8_t reserved[4096 - 8 - 4 - 4 - 16 - 8];
};
#pragma pack(pop)
static_assert(sizeof(FileHeader) == 4096, "header occupies exactly page 0");

bool parse_u32(const std::string& s, uint32_t& out) {
    if (s.empty())
        return false;
    for (char c : s)
        if (c < '0' || c > '9')
            return false;
    errno = 0;
    char* end = nullptr;
    const unsigned long v = std::strtoul(s.c_str(), &end, 10);
    if (errno || !end || *end || v > 0xffffffffUL)
        return false;
    out = uint32_t(v);
    return true;
}

std::vector<std::string> split_colon(const std::string& s) {
    std::vector<std::string> out;
    size_t start = 0;
    for (;;) {
        const size_t pos = s.find(':', start);
        if (pos == std::string::npos) {
            out.push_back(s.substr(start));
            break;
        }
        out.push_back(s.substr(start, pos - start));
        start = pos + 1;
    }
    return out;
}

}  // namespace

uint64_t MFlashKvStore::fnv1a64(const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ULL;   // FNV-1a-64 offset basis 0xcbf29ce484222325
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

bool MFlashSpec::parse(const std::string& spec, MFlashSpec& out, std::string& err) {
    out = MFlashSpec{};
    if (spec.rfind("file:", 0) == 0) {
        out.transport = MFlashTransport::FileDirect;
        out.path = spec.substr(5);
        if (out.path.empty()) {
            err = "mflashkv spec: empty file path";
            return false;
        }
        return true;
    }
    if (spec.rfind("mflashkv:", 0) == 0) {
        const auto parts = split_colon(spec.substr(9));
        if (parts.empty() || parts[0].empty()) {
            err = "mflashkv spec: empty device path";
            return false;
        }
        out.transport = MFlashTransport::RawLocal;
        out.path = parts[0];
        if (parts.size() == 2) {
            if (!parse_u32(parts[1], out.qid) || out.qid < 1) {
                err = "mflashkv spec: bad qid '" + parts[1] + "'";
                return false;
            }
        } else if (parts.size() == 3) {
            if (!parse_u32(parts[1], out.target_index)) {
                err = "mflashkv spec: bad index '" + parts[1] + "'";
                return false;
            }
            if (!parse_u32(parts[2], out.qid) || out.qid < 1) {
                err = "mflashkv spec: bad qid '" + parts[2] + "'";
                return false;
            }
        } else if (parts.size() != 1) {
            err = "mflashkv spec: too many ':' suffixes";
            return false;
        }
        return true;
    }
    err = "mflashkv spec: expected 'file:<path>' or 'mflashkv:<dev>[:<index>[:<qid>]]'";
    return false;
}

bool MFlashKvLayout::compute(const kernels::QsaShapes& s, int fmt, MFlashKvLayout& out, std::string& err) {
    if (s.n_head_kv <= 0 || s.page_size <= 0 || s.head_dim <= 0) {
        err = "mflashkv layout: invalid QsaShapes";
        return false;
    }
    const uint64_t rows = uint64_t(s.n_head_kv) * uint64_t(s.page_size);
    const uint64_t hd = uint64_t(s.head_dim);
    uint64_t len[4] = {0, 0, 0, 0};
    int n = 0;
    switch (fmt) {
    case kernels::kKvF16:
        n = 2;
        len[0] = rows * hd * 2;
        len[1] = len[0];
        break;
    case kernels::kKvInt8:
        if (hd % kernels::KV_Q8_GROUP) {
            err = "mflashkv layout: int8 head_dim must be a multiple of 64";
            return false;
        }
        n = 4;
        len[0] = rows * hd;
        len[1] = len[0];
        len[2] = rows * (hd / kernels::KV_Q8_GROUP) * 2;
        len[3] = len[2];
        break;
    case kernels::kKvQ4:
        if (hd % kernels::QK4_0) {
            err = "mflashkv layout: q4 head_dim must be a multiple of 32";
            return false;
        }
        n = 2;
        len[0] = rows * kernels::kv_q4_bytes_per_head(int(s.head_dim));
        len[1] = len[0];
        break;
    case kernels::kKvHybrid:
        if (hd % kernels::KV_Q8_GROUP) {
            err = "mflashkv layout: hybrid head_dim must be a multiple of 64";
            return false;
        }
        n = 3;
        len[0] = rows * hd;
        len[1] = rows * kernels::kv_q4_bytes_per_head(int(s.head_dim));
        len[2] = rows * (hd / kernels::KV_Q8_GROUP) * 2;
        break;
    default:
        err = "mflashkv layout: unknown KV format";
        return false;
    }
    uint64_t off = 0;
    for (int p = 0; p < n; ++p) {
        if (len[p] > 0xffffffffULL - off) {
            err = "mflashkv layout: block byte count overflow";
            return false;
        }
        off += len[p];
    }
    out = MFlashKvLayout{};
    out.fmt = fmt;
    out.n_parts = n;
    uint32_t o = 0;
    for (int p = 0; p < n; ++p) {
        out.part_off[p] = o;
        out.part_len[p] = uint32_t(len[p]);
        o += uint32_t(len[p]);
    }
    out.total_bytes = uint32_t(off);
    out.pages_per_block = uint32_t((off + kMFlashPageBytes - 1) / kMFlashPageBytes);
    return true;
}

// ---- Impl --------------------------------------------------------------------------------------------------
struct MFlashKvStore::Impl {
    struct Free {
        uint64_t first, count;
    };

    MFlashTransport transport = MFlashTransport::None;
    MFlashOpenOptions opts;
    std::array<uint8_t, 16> uuid{};
    uint64_t total_pages = 0;
    std::vector<Free> free_list;   // sorted by first, disjoint
    mutable std::mutex mtx;
    MFlashStats stats;

    int fd = -1;
    bool direct_io = false;
    std::string path;
    uint64_t staging_limit = kDefaultStagingBytes;   // hard cap across host_staging + bounce + all dev_stage buffers
    uint64_t host_stage_cap = 0;
    uint64_t bounce_cap = 0;
    uint64_t dev_stage_cap = 0;
    uint64_t host_stage_bytes = 0;
    uint64_t bounce_bytes = 0;
    void* host_staging = nullptr;   // posix_memalign(4096), host_stage_bytes

    mflashkv::cuda::IoLink link;
    uint64_t raw_first_block = 0;

    void* bounce = nullptr;                 // one pinned portable host bounce (bounce_bytes)
    std::map<int, void*> dev_stage;         // per-device packed staging buffer (dev_stage_cap each)
    std::vector<int> dev_stage_lru;         // eviction order across GPUs under staging_limit

    ~Impl() { close_all(); }

    void compute_stage_slices(MFlashTransport t) {
        host_stage_cap = 0;
        bounce_cap = 0;
        dev_stage_cap = 0;
        if (t == MFlashTransport::RawLocal) {
            // RawLocal never uses pinned bounce, but DSV41 write_blob/read_blob require host_staging alongside
            // GPU dev_stage within the same total staging_limit budget.
            if (staging_limit < 2 * kMFlashPageBytes) {
                dev_stage_cap = staging_limit;   // 4 KiB floor: GPU-only staging (host blobs fail closed)
                return;
            }
            auto align_down_4k = [](uint64_t x) { return (x / kMFlashPageBytes) * kMFlashPageBytes; };
            host_stage_cap = std::max<uint64_t>(kMFlashPageBytes, align_down_4k(staging_limit / 4));
            dev_stage_cap = staging_limit - host_stage_cap;
            return;
        }
        if (staging_limit <= 2 * kMFlashPageBytes) {
            // Sub-12 KiB budgets (unit tests for tiny staging limits) dedicate the whole budget to host staging.
            host_stage_cap = staging_limit;
            return;
        }
        if (staging_limit < 8 * kMFlashPageBytes) {
            host_stage_cap = kMFlashPageBytes;
            bounce_cap = kMFlashPageBytes;
            dev_stage_cap = kMFlashPageBytes;
            return;
        }
        auto align_down_4k = [](uint64_t x) { return (x / kMFlashPageBytes) * kMFlashPageBytes; };
        host_stage_cap = std::max<uint64_t>(kMFlashPageBytes, align_down_4k(staging_limit / 8));
        bounce_cap = std::max<uint64_t>(kMFlashPageBytes, align_down_4k(staging_limit / 4));
        dev_stage_cap = std::max<uint64_t>(kMFlashPageBytes, align_down_4k(staging_limit / 8));
    }

    bool evict_oldest_dev_stage() {
        for (size_t i = 0; i < dev_stage_lru.size(); ++i) {
            const int victim = dev_stage_lru[i];
            auto it = dev_stage.find(victim);
            if (it == dev_stage.end()) {
                dev_stage_lru.erase(dev_stage_lru.begin() + ptrdiff_t(i));
                --i;
                continue;
            }
            if (it->second == nullptr) {
                dev_stage.erase(it);
                dev_stage_lru.erase(dev_stage_lru.begin() + ptrdiff_t(i));
                return true;
            }
            int prev = 0;
            const bool have_dev = cudaGetDevice(&prev) == cudaSuccess;
            const bool freed = (cudaSetDevice(victim) == cudaSuccess) && (cudaFree(it->second) == cudaSuccess);
            if (have_dev)
                (void)cudaSetDevice(prev);
            if (freed) {
                if (stats.staging_bytes >= dev_stage_cap)
                    stats.staging_bytes -= dev_stage_cap;
                else
                    stats.staging_bytes = 0;
                dev_stage.erase(it);
                dev_stage_lru.erase(dev_stage_lru.begin() + ptrdiff_t(i));
                return true;
            }
        }
        return false;
    }

    void close_all() {
        // A store that never opened owns no CUDA resource. Calling the runtime here would spin up a driver
        // context (or tear one down) for nothing, which is unsafe from a destructor running after main().
        if (transport == MFlashTransport::None && fd < 0 && !host_staging && !bounce && dev_stage.empty() &&
            link.transport == mflashkv::cuda::LinkTransport::None)
            return;
        int prev = 0;
        const bool have_dev = cudaGetDevice(&prev) == cudaSuccess;
        if (transport == MFlashTransport::RawLocal)
            (void)mflashkv::cuda::close_link(&link);   // [[nodiscard]]; cleanup error is not actionable here
        for (auto& kv : dev_stage) {
            if (kv.second) {
                cudaSetDevice(kv.first);   // free each device's staging on its own device
                cudaFree(kv.second);
            }
        }
        dev_stage.clear();
        dev_stage_lru.clear();
        if (bounce) {
            cudaFreeHost(bounce);
            bounce = nullptr;
        }
        if (host_staging) {
            std::free(host_staging);
            host_staging = nullptr;
        }
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
        if (have_dev)
            cudaSetDevice(prev);
        transport = MFlashTransport::None;
        direct_io = false;
        total_pages = 0;
        free_list.clear();
        host_stage_bytes = 0;
        bounce_bytes = 0;
        host_stage_cap = 0;
        bounce_cap = 0;
        dev_stage_cap = 0;
        stats.staging_bytes = 0;   // a reopen must not double-count the staging footprint
    }

    uint64_t free_sum() const {
        uint64_t s = 0;
        for (const auto& f : free_list)
            s += f.count;
        return s;
    }

    uint64_t media_page(uint64_t p) const {
        return transport == MFlashTransport::FileDirect ? p + 1 : raw_first_block + p;
    }

    bool ensure_host_staging(std::string& err) {
        if (host_staging)
            return true;
        if (host_stage_cap == 0) {
            err = "mflashkv: host staging disabled under staging budget";
            return false;
        }
        while (stats.staging_bytes + host_stage_cap > staging_limit && evict_oldest_dev_stage()) {
        }
        if (stats.staging_bytes + host_stage_cap > staging_limit) {
            err = "mflashkv: staging budget exhausted before host staging";
            return false;
        }
        if (posix_memalign(&host_staging, 4096, host_stage_cap) != 0 || !host_staging) {
            host_staging = nullptr;
            err = "mflashkv: host staging allocation failed";
            return false;
        }
        host_stage_bytes = host_stage_cap;
        stats.staging_bytes += host_stage_cap;
        return true;
    }

    void* dev_stage_for(int device, std::string& err) {
        auto it = dev_stage.find(device);
        if (it != dev_stage.end()) {
            dev_stage_lru.erase(std::remove(dev_stage_lru.begin(), dev_stage_lru.end(), device), dev_stage_lru.end());
            dev_stage_lru.push_back(device);
            return it->second;
        }
        if (dev_stage_cap == 0) {
            err = "mflashkv: staging budget too small for GPU transfers (need >= 12 KiB)";
            return nullptr;
        }
        while (stats.staging_bytes + dev_stage_cap > staging_limit && evict_oldest_dev_stage()) {
        }
        if (stats.staging_bytes + dev_stage_cap > staging_limit) {
            err = "mflashkv: staging budget exhausted before device staging";
            return nullptr;
        }
        int prev = 0;
        if (cudaGetDevice(&prev) != cudaSuccess) {
            err = "mflashkv: cudaGetDevice failed";
            return nullptr;
        }
        if (cudaSetDevice(device) != cudaSuccess) {
            err = "mflashkv: cudaSetDevice failed";
            return nullptr;
        }
        void* p = nullptr;
        const cudaError_t e = cudaMalloc(&p, dev_stage_cap);
        cudaSetDevice(prev);
        if (e != cudaSuccess || !p) {
            err = std::string("mflashkv: device staging allocation failed: ") + cudaGetErrorString(e);
            return nullptr;
        }
        dev_stage[device] = p;
        dev_stage_lru.push_back(device);
        stats.staging_bytes += dev_stage_cap;
        return p;
    }

    bool ensure_bounce(std::string& err) {
        if (bounce)
            return true;
        if (bounce_cap == 0) {
            err = "mflashkv: staging budget too small for GPU transfers (need >= 12 KiB)";
            return false;
        }
        while (stats.staging_bytes + bounce_cap > staging_limit && evict_oldest_dev_stage()) {
        }
        if (stats.staging_bytes + bounce_cap > staging_limit) {
            err = "mflashkv: staging budget exhausted before pinned bounce allocation";
            return false;
        }
        const cudaError_t e = cudaHostAlloc(&bounce, bounce_cap, cudaHostAllocPortable);
        if (e != cudaSuccess || !bounce) {
            bounce = nullptr;
            err = std::string("mflashkv: pinned bounce allocation failed: ") + cudaGetErrorString(e);
            return false;
        }
        bounce_bytes = bounce_cap;
        stats.staging_bytes += bounce_cap;
        return true;
    }

    // ---- extent allocator (caller holds mtx) ----
    bool allocate(uint64_t n, MFlashExtent& out, std::string& err) {
        if (n == 0) {
            err = "mflashkv: zero-page allocation";
            return false;
        }
        for (size_t i = 0; i < free_list.size(); ++i) {
            if (free_list[i].count >= n) {
                out.first_page = free_list[i].first;
                out.page_count = n;
                free_list[i].first += n;
                free_list[i].count -= n;
                if (free_list[i].count == 0)
                    free_list.erase(free_list.begin() + size_t(i));
                return true;
            }
        }
        err = "mflashkv: no free extent of " + std::to_string(n) + " pages";
        return false;
    }

    bool reserve_exact(const MFlashExtent& e, std::string& err) {
        if (!e.valid() || e.first_page > total_pages || e.page_count > total_pages - e.first_page) {
            err = "mflashkv: extent outside capacity";
            return false;
        }
        const uint64_t first = e.first_page, end = first + e.page_count;
        // every page of [first,end) must be free: it must be covered by the free regions
        uint64_t covered = first;
        for (const auto& f : free_list) {
            if (f.first + f.count <= covered)
                continue;
            if (f.first > covered)
                break;   // a used gap before the next free region
            covered = f.first + f.count < end ? f.first + f.count : end;
            if (covered == end)
                break;
        }
        if (covered != end) {
            err = "mflashkv: extent overlaps used pages";
            return false;
        }
        std::vector<Free> rebuilt;
        for (const auto& f : free_list) {
            const uint64_t f_end = f.first + f.count;
            if (f_end <= first || f.first >= end) {
                rebuilt.push_back(f);
                continue;
            }
            if (f.first < first)
                rebuilt.push_back({f.first, first - f.first});
            if (f_end > end)
                rebuilt.push_back({end, f_end - end});
        }
        free_list = std::move(rebuilt);
        return true;
    }

    bool pin_extent(const MFlashExtent& e, std::string& err) {
        if (!e.valid() || e.first_page > total_pages || e.page_count > total_pages - e.first_page) {
            err = "mflashkv: extent outside capacity";
            return false;
        }
        const uint64_t first = e.first_page, end = first + e.page_count;
        std::vector<Free> rebuilt;
        rebuilt.reserve(free_list.size() + 1);
        for (const auto& f : free_list) {
            const uint64_t f_end = f.first + f.count;
            if (f_end <= first || f.first >= end) {
                rebuilt.push_back(f);
                continue;
            }
            if (f.first < first)
                rebuilt.push_back({f.first, first - f.first});
            if (f_end > end)
                rebuilt.push_back({end, f_end - end});
        }
        free_list = std::move(rebuilt);
        return true;
    }

    void release(const MFlashExtent& e) {
        if (!e.valid() || e.first_page > total_pages || e.page_count > total_pages - e.first_page)
            return;
        std::vector<Free> all = free_list;
        all.push_back({e.first_page, e.page_count});
        std::sort(all.begin(), all.end(), [](const Free& a, const Free& b) { return a.first < b.first; });
        std::vector<Free> out;
        for (const auto& f : all) {
            if (!out.empty() && out.back().first + out.back().count >= f.first) {
                const uint64_t end = f.first + f.count > out.back().first + out.back().count
                                         ? f.first + f.count
                                         : out.back().first + out.back().count;
                out.back().count = end - out.back().first;
            } else {
                out.push_back(f);
            }
        }
        free_list = std::move(out);
    }

    // ---- aligned page I/O with EINTR / short-transfer loops ----
    bool io_pages(bool write, uint64_t media_page0, uint64_t page_count, void* buf, std::string& err) {
        const size_t bytes = size_t(page_count) * kMFlashPageBytes;
        const off_t base = off_t(media_page0 * kMFlashPageBytes);
        uint8_t* p = static_cast<uint8_t*>(buf);
        size_t done = 0;
        while (done < bytes) {
            const ssize_t n = write ? pwrite(fd, p + done, bytes - done, base + off_t(done))
                                  : pread(fd, p + done, bytes - done, base + off_t(done));
            if (n < 0) {
                if (errno == EINTR)
                    continue;
                err = std::string("mflashkv: ") + (write ? "pwrite" : "pread") + ": " + std::strerror(errno);
                return false;
            }
            if (n == 0) {
                err = write ? "mflashkv: pwrite hit EOF" : "mflashkv: pread hit EOF";
                return false;
            }
            done += size_t(n);
        }
        return true;
    }

    // raw NVMe transfer of `pages` contiguous logical pages into/from device staging (opts.device, default stream)
    bool raw_transfer(bool write, uint64_t logical, uint64_t pages, void* stage, std::string& err) {
        using namespace mflashkv;
        const uint32_t n = uint32_t(pages);
        int prev = 0;
        if (cudaGetDevice(&prev) != cudaSuccess) {
            err = "mflashkv: cudaGetDevice failed";
            return false;
        }
        if (cudaSetDevice(opts.device) != cudaSuccess) {
            err = "mflashkv: cudaSetDevice failed";
            return false;
        }
        IoRequest* d_req = nullptr;
        IoStatus* d_res = nullptr;
        uint32_t* d_count = nullptr;
        IoBatch* d_batch = nullptr;
        bool ok = false;
        std::vector<IoStatus> h_res(n);
        do {
            if (cudaMalloc(&d_req, n * sizeof(IoRequest)) != cudaSuccess ||
                cudaMalloc(&d_res, n * sizeof(IoStatus)) != cudaSuccess ||
                cudaMalloc(&d_count, sizeof(uint32_t)) != cudaSuccess ||
                cudaMalloc(&d_batch, sizeof(IoBatch)) != cudaSuccess) {
                err = "mflashkv: raw request allocation failed";
                break;
            }
            std::vector<IoRequest> h_req(n);
            for (uint32_t i = 0; i < n; ++i) {
                h_req[i].block_id = logical + i;
                h_req[i].address = static_cast<uint8_t*>(stage) + size_t(i) * kMFlashPageBytes;
                h_req[i].lkey = 0;
            }
            if (cudaMemcpy(d_req, h_req.data(), n * sizeof(IoRequest), cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_count, &n, sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "mflashkv: raw request upload failed";
                break;
            }
            IoBatch hb{};
            hb.link = link.device;
            hb.requests.items = d_req;
            hb.requests.count = d_count;
            hb.requests.capacity = n;
            hb.results = d_res;
            if (cudaMemcpy(d_batch, &hb, sizeof(IoBatch), cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "mflashkv: raw batch upload failed";
                break;
            }
            const Operation op = write ? Operation::Write : Operation::Read;
            int rc = cuda::submit_batches(d_batch, 1, nullptr, op);
            if (rc == 0)
                rc = cuda::finish_batches(d_batch, 1, nullptr);
            if (rc != 0) {
                err = "mflashkv: raw submit/finish failed (" + std::to_string(rc) + ")";
                break;
            }
            if (cudaMemcpy(h_res.data(), d_res, n * sizeof(IoStatus), cudaMemcpyDeviceToHost) != cudaSuccess) {
                err = "mflashkv: raw result download failed";
                break;
            }
            ok = true;
            for (uint32_t i = 0; i < n; ++i) {
                if (h_res[i].code != IoCode::Success) {
                    err = "mflashkv: raw I/O error at page " + std::to_string(logical + i) + " code " +
                          std::to_string(uint32_t(h_res[i].code)) + " sct " + std::to_string(h_res[i].nvme_sct) +
                          " sc " + std::to_string(h_res[i].nvme_sc);
                    ok = false;
                    break;
                }
            }
        } while (false);
        if (d_req)
            cudaFree(d_req);
        if (d_res)
            cudaFree(d_res);
        if (d_count)
            cudaFree(d_count);
        if (d_batch)
            cudaFree(d_batch);
        cudaSetDevice(prev);
        return ok;
    }

    // page I/O dispatch (caller holds mtx). dst/src are 4096-aligned host buffers.
    bool pages_io(bool write, uint64_t logical, uint64_t page_count, void* buf, std::string& err) {
        if (transport == MFlashTransport::FileDirect)
            return io_pages(write, media_page(logical), page_count, buf, err);
        void* stage = dev_stage_for(opts.device, err);
        if (!stage)
            return false;
        int prev = 0;
        if (cudaGetDevice(&prev) != cudaSuccess) {
            err = "mflashkv: cudaGetDevice failed";
            return false;
        }
        if (cudaSetDevice(opts.device) != cudaSuccess) {
            err = "mflashkv: cudaSetDevice failed";
            return false;
        }
        const uint64_t cap = dev_stage_cap / kMFlashPageBytes;
        uint8_t* p = static_cast<uint8_t*>(buf);
        uint64_t done = 0;
        bool ok = true;
        while (done < page_count && ok) {
            const uint64_t n = page_count - done < cap ? page_count - done : cap;
            if (write) {
                if (cudaMemcpy(stage, p + done * kMFlashPageBytes, n * kMFlashPageBytes, cudaMemcpyHostToDevice) !=
                    cudaSuccess) {
                    err = "mflashkv: raw H2D copy failed";
                    ok = false;
                    break;
                }
                if (!raw_transfer(true, logical + done, n, stage, err))
                    ok = false;
            } else {
                if (!raw_transfer(false, logical + done, n, stage, err))
                    ok = false;
                if (ok && cudaMemcpy(p + done * kMFlashPageBytes, stage, n * kMFlashPageBytes,
                                     cudaMemcpyDeviceToHost) != cudaSuccess) {
                    err = "mflashkv: raw D2H copy failed";
                    ok = false;
                }
            }
            done += n;
        }
        cudaSetDevice(prev);
        return ok;
    }

    // arbitrary LOGICAL-byte read/write through aligned staging (read-modify-write for partial pages). `logical_byte`
    // is in the store's logical page space; pages_io applies media_page() exactly once. Every media page transfer
    // goes through the 4096-aligned host_staging so O_DIRECT alignment always holds.
    bool bytes_io(bool write, uint64_t logical_byte, uint64_t len, uint8_t* buf, std::string& err) {
        if (!ensure_host_staging(err))
            return false;
        uint64_t done = 0;
        while (done < len) {
            const uint64_t cur = logical_byte + done;
            const uint64_t page = cur / kMFlashPageBytes;
            const uint64_t intra = cur % kMFlashPageBytes;
            const uint64_t take = kMFlashPageBytes - intra < len - done ? kMFlashPageBytes - intra : len - done;
            if (write) {
                if (intra != 0 || take != kMFlashPageBytes) {
                    if (!pages_io(false, page, 1, host_staging, err))   // read-modify-write a partial page
                        return false;
                }
                std::memcpy(static_cast<uint8_t*>(host_staging) + intra, buf + done, size_t(take));
                if (!pages_io(true, page, 1, host_staging, err))
                    return false;
            } else {
                if (!pages_io(false, page, 1, host_staging, err))
                    return false;
                std::memcpy(buf + done, static_cast<uint8_t*>(host_staging) + intra, size_t(take));
            }
            done += take;
        }
        return true;
    }

    bool grow_file(uint64_t new_total_pages, std::string& err) {
        const uint64_t want_bytes = (new_total_pages + 1) * kMFlashPageBytes;
        struct stat st{};
        if (fstat(fd, &st) != 0) {
            err = std::string("mflashkv: fstat: ") + std::strerror(errno);
            return false;
        }
        if (uint64_t(st.st_size) >= want_bytes)
            return true;
        struct statvfs vfs{};
        if (fstatvfs(fd, &vfs) != 0) {
            err = std::string("mflashkv: fstatvfs: ") + std::strerror(errno);
            return false;
        }
        const uint64_t avail = uint64_t(vfs.f_bavail) * vfs.f_frsize;
        const uint64_t need = want_bytes - uint64_t(st.st_size);
        if (avail < need || avail - need < opts.free_floor_bytes) {
            err = "mflashkv: free-space floor would be breached (" + std::to_string(avail) + " avail, need " +
                  std::to_string(need) + ", floor " + std::to_string(opts.free_floor_bytes) + ")";
            return false;
        }
        const int rc = posix_fallocate(fd, 0, off_t(want_bytes));   // returns the error code; does not set errno
        if (rc != 0) {
            err = std::string("mflashkv: posix_fallocate: ") + std::strerror(rc);
            return false;
        }
        return true;
    }

    bool write_header(std::string& err) {
        if (!ensure_host_staging(err))
            return false;
        FileHeader h{};
        std::memcpy(h.magic, kMagic, 8);
        h.version = kHeaderVersion;
        h.role = uint32_t(opts.role);
        std::memcpy(h.uuid, uuid.data(), 16);
        h.page_count = total_pages;
        std::memcpy(host_staging, &h, sizeof(h));   // O_DIRECT needs a 4096-aligned buffer, not the packed stack struct
        return io_pages(true, 0, 1, host_staging, err);
    }
};

// ---- public API --------------------------------------------------------------------------------------------
MFlashKvStore::MFlashKvStore() : impl_(new Impl) {}
MFlashKvStore::~MFlashKvStore() = default;

bool MFlashKvStore::open(const MFlashSpec& spec, const MFlashOpenOptions& opts, std::string& err) {
    std::lock_guard<std::mutex> g(impl_->mtx);
    if (impl_->transport != MFlashTransport::None) {
        err = "mflashkv: store already open";
        return false;
    }
    impl_->opts = opts;
    // Page-align and clamp the staging budget before anything allocates from it. Clamping first keeps the
    // round-up from overflowing on an absurd opts.staging_bytes.
    uint64_t limit = opts.staging_bytes ? opts.staging_bytes : kDefaultStagingBytes;
    if (limit > kMaxStagingBytes)
        limit = kMaxStagingBytes;
    impl_->staging_limit = (limit / kMFlashPageBytes) * kMFlashPageBytes +
                           (limit % kMFlashPageBytes ? kMFlashPageBytes : 0);
    if (impl_->staging_limit < kMFlashPageBytes)
        impl_->staging_limit = kMFlashPageBytes;
    impl_->compute_stage_slices(spec.transport);
    if (spec.transport == MFlashTransport::FileDirect) {
        // Staging is allocated only once the file is known good (write_header / the header read below), so a
        // rejected open never leaves a buffer sized for this call's staging_bytes behind for the next one.
        // Create exclusively first: only a file this call actually created may be initialized. Anything that
        // already exists is opened without O_CREAT and must carry a valid header - a short or foreign file is
        // never overwritten.
        int flags = O_RDWR | O_NOFOLLOW | O_CLOEXEC | O_DIRECT;
        int fd = -1;
        bool created_new = false;
        if (opts.create_if_missing) {
            fd = ::open(spec.path.c_str(), flags | O_CREAT | O_EXCL, 0600);
            if (fd < 0 && errno == EINVAL && (flags & O_DIRECT)) {
                flags &= ~O_DIRECT;   // O_DIRECT unsupported here (e.g. tmpfs): buffered, still 4096-aligned
                fd = ::open(spec.path.c_str(), flags | O_CREAT | O_EXCL, 0600);
            }
            if (fd >= 0) {
                created_new = true;
            } else if (errno != EEXIST) {
                err = "mflashkv: create '" + spec.path + "': " + std::strerror(errno);
                return false;
            }
        }
        if (fd < 0) {   // EEXIST, or create_if_missing == false: open the existing file only
            fd = ::open(spec.path.c_str(), flags, 0600);
            if (fd < 0 && errno == EINVAL && (flags & O_DIRECT)) {
                flags &= ~O_DIRECT;
                fd = ::open(spec.path.c_str(), flags, 0600);
            }
            if (fd < 0) {
                err = "mflashkv: open '" + spec.path + "': " + std::strerror(errno);
                return false;
            }
        }
        impl_->fd = fd;
        impl_->direct_io = (flags & O_DIRECT) != 0;
        impl_->path = spec.path;
        impl_->transport = MFlashTransport::FileDirect;
        // Past this point a failure must also remove a file this call created, so a failed open never leaves
        // a zero-length stub behind. A pre-existing file is never unlinked.
        auto fail = [&](std::string msg) {
            err = std::move(msg);
            impl_->close_all();
            if (created_new)
                ::unlink(spec.path.c_str());
            return false;
        };
        if (flock(fd, LOCK_EX | LOCK_NB) != 0)
            return fail("mflashkv: file locked by another process: " + std::string(std::strerror(errno)));
        struct stat st{};
        if (fstat(fd, &st) != 0)
            return fail(std::string("mflashkv: fstat: ") + std::strerror(errno));
        if (!S_ISREG(st.st_mode))
            return fail("mflashkv: '" + spec.path + "' is not a regular file");
        if (created_new) {
            uint64_t seed = uint64_t(::getpid()) * 6364136223846793005ULL + uint64_t(st.st_ino) + 1;
            for (int i = 0; i < 16; ++i) {
                seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
                impl_->uuid[i] = uint8_t(seed >> 56);
            }
            impl_->total_pages = opts.capacity_bytes ? opts.capacity_bytes / kMFlashPageBytes : kDefaultPages;
            if (impl_->total_pages == 0)
                impl_->total_pages = 1;
            if (!impl_->grow_file(impl_->total_pages, err) || !impl_->write_header(err))
                return fail(err);
        } else {
            if (uint64_t(st.st_size) < kMFlashPageBytes)
                return fail("mflashkv: '" + spec.path + "' pre-exists with " + std::to_string(st.st_size) +
                            " bytes (< one 4096-byte page); refusing to overwrite a short or foreign file");
            if (!impl_->ensure_host_staging(err))
                return fail(err);
            FileHeader h{};
            if (!impl_->io_pages(false, 0, 1, impl_->host_staging, err))   // aligned buffer for O_DIRECT
                return fail(err);
            std::memcpy(&h, impl_->host_staging, sizeof(h));
            if (std::memcmp(h.magic, kMagic, 8) != 0 || h.version != kHeaderVersion)
                return fail("mflashkv: bad header magic/version");
            if (h.role != uint32_t(opts.role))
                return fail("mflashkv: role mismatch (file " + std::to_string(h.role) + ", requested " +
                            std::to_string(uint32_t(opts.role)) + ")");
            // compare in pages (st.st_size >= 4096 here): a corrupt huge page_count must not overflow the byte product
            if (h.page_count == 0 || uint64_t(st.st_size) / kMFlashPageBytes - 1 < h.page_count)
                return fail("mflashkv: header page_count inconsistent with file size");
            std::memcpy(impl_->uuid.data(), h.uuid, 16);
            impl_->total_pages = h.page_count;   // existing stores never auto-grow or rewrite page 0
        }
        impl_->free_list.push_back({0, impl_->total_pages});
        return true;
    }
    if (spec.transport == MFlashTransport::RawLocal) {
        // Bound the region instead of defaulting to the whole namespace: an explicit block count wins, else the
        // byte capacity rounded up to whole 4 KiB pages (overflow-free). Both zero leaves the remainder to the link.
        uint64_t requested_blocks = opts.raw_block_count;
        if (requested_blocks == 0 && opts.capacity_bytes > 0)
            requested_blocks = opts.capacity_bytes / kMFlashPageBytes +
                               (opts.capacity_bytes % kMFlashPageBytes != 0 ? 1ULL : 0ULL);
        mflashkv::cuda::LocalLinkOptions lo{};
        lo.gpu = opts.device;
        lo.target_device = spec.path.c_str();
        lo.index = spec.target_index;
        lo.qid = spec.qid;
        lo.first_block = opts.raw_first_block;
        lo.block_count = requested_blocks;
        int prev = 0;
        const bool have_dev = cudaGetDevice(&prev) == cudaSuccess;
        const int rc = mflashkv::cuda::open_local_link(lo, &impl_->link);   // sets the current device
        if (have_dev)
            cudaSetDevice(prev);
        if (rc != 0) {
            err = "mflashkv: open_local_link failed (" + std::to_string(rc) + ")";
            return false;
        }
        const auto& nv = impl_->link.remote.nvme;
        // The link must have honoured the request: the device-side bound check is block_id < nvme.block_count,
        // so a silently wider region would let the allocator hand out pages past the intended budget.
        if (requested_blocks > nv.block_count) {
            err = "mflashkv: raw region of " + std::to_string(requested_blocks) + " blocks at " +
                  std::to_string(opts.raw_first_block) + " exceeds the link range (" +
                  std::to_string(nv.block_count) + " blocks)";
            impl_->close_all();
            return false;
        }
        impl_->transport = MFlashTransport::RawLocal;
        impl_->raw_first_block = opts.raw_first_block;
        impl_->total_pages = requested_blocks ? requested_blocks : nv.block_count;
        // Deterministic non-zero UUID bound to the controller/namespace identity AND the role and region, so
        // ds4_slotmeta rejects cross-target, cross-namespace, cross-role and cross-region restores. RawLocal has
        // no on-media header and the target fd is library-owned, so this role-bound identity - not flock - is
        // what keeps a QsaScratch region from being restored as Ds4Persistent over the same blocks.
        const std::string raw_id = "|" + spec.path + "|" + std::to_string(spec.target_index) + "|" +
                                   std::to_string(spec.qid) + "|" + std::to_string(uint32_t(opts.role)) + "|" +
                                   std::to_string(opts.raw_first_block) + "|" + std::to_string(impl_->total_pages) +
                                   "|" + std::to_string(nv.ssd_id) + "|" + std::to_string(nv.nsid) + "|" +
                                   std::to_string(nv.qid) + "|" + std::to_string(nv.lba_bytes) + "|" +
                                   std::to_string(nv.ns_lbas) + "|" + std::to_string(nv.depth) + "|" +
                                   std::to_string(nv.buffer_slots) + "|" + std::to_string(nv.first_block) + "|" +
                                   std::to_string(nv.block_count);
        const std::string raw_id_0 = "mflashkv-raw-v2-a" + raw_id;
        const std::string raw_id_1 = "mflashkv-raw-v2-b" + raw_id;
        const uint64_t h0 = MFlashKvStore::fnv1a64(raw_id_0.data(), raw_id_0.size());
        const uint64_t h1 = MFlashKvStore::fnv1a64(raw_id_1.data(), raw_id_1.size());
        std::memcpy(impl_->uuid.data(), &h0, 8);
        std::memcpy(impl_->uuid.data() + 8, &h1, 8);
        bool all_zero = true;
        for (uint8_t b : impl_->uuid)
            if (b != 0) all_zero = false;
        if (all_zero) impl_->uuid[0] = 1u;
        impl_->free_list.push_back({0, impl_->total_pages});
        return true;
    }
    err = "mflashkv: no transport in spec";
    return false;
}

void MFlashKvStore::close() {
    std::lock_guard<std::mutex> g(impl_->mtx);
    impl_->close_all();
}

bool MFlashKvStore::is_open() const { return impl_->transport != MFlashTransport::None; }
bool MFlashKvStore::is_gpu_native() const { return impl_->transport == MFlashTransport::RawLocal; }
bool MFlashKvStore::is_direct_io() const { return impl_->direct_io; }
MFlashTransport MFlashKvStore::transport() const { return impl_->transport; }
const std::array<uint8_t, 16>& MFlashKvStore::uuid() const { return impl_->uuid; }
uint64_t MFlashKvStore::total_pages() const { return impl_->total_pages; }
uint64_t MFlashKvStore::used_pages() const {
    std::lock_guard<std::mutex> g(impl_->mtx);
    return impl_->total_pages - impl_->free_sum();
}
uint64_t MFlashKvStore::free_pages() const {
    std::lock_guard<std::mutex> g(impl_->mtx);
    return impl_->free_sum();
}

bool MFlashKvStore::allocate(uint64_t page_count, MFlashExtent& out, std::string& err) {
    std::lock_guard<std::mutex> g(impl_->mtx);
    if (!is_open()) {
        err = "mflashkv: not open";
        return false;
    }
    return impl_->allocate(page_count, out, err);
}

bool MFlashKvStore::reserve_exact(const MFlashExtent& extent, std::string& err) {
    std::lock_guard<std::mutex> g(impl_->mtx);
    if (!is_open()) {
        err = "mflashkv: not open";
        return false;
    }
    return impl_->reserve_exact(extent, err);
}

bool MFlashKvStore::pin_extent(const MFlashExtent& extent, std::string& err) {
    std::lock_guard<std::mutex> g(impl_->mtx);
    if (!is_open()) {
        err = "mflashkv: not open";
        return false;
    }
    return impl_->pin_extent(extent, err);
}

bool MFlashKvStore::can_allocate_with(uint64_t page_count, const std::vector<MFlashExtent>& candidates) const {
    std::lock_guard<std::mutex> g(impl_->mtx);
    if (!is_open() || page_count == 0 || page_count > impl_->total_pages)
        return false;
    std::vector<Impl::Free> all = impl_->free_list;
    all.reserve(all.size() + candidates.size());
    for (const auto& e : candidates) {
        if (e.valid() && e.first_page <= impl_->total_pages && e.page_count <= impl_->total_pages - e.first_page)
            all.push_back({e.first_page, e.page_count});
    }
    std::sort(all.begin(), all.end(), [](const Impl::Free& a, const Impl::Free& b) { return a.first < b.first; });
    uint64_t cur_first = 0;
    uint64_t cur_end = 0;
    bool have = false;
    for (const auto& f : all) {
        const uint64_t f_end = f.first + f.count;
        if (!have) {
            cur_first = f.first;
            cur_end = f_end;
            have = true;
        } else if (cur_end >= f.first) {
            if (f_end > cur_end)
                cur_end = f_end;
        } else {
            if (cur_end - cur_first >= page_count)
                return true;
            cur_first = f.first;
            cur_end = f_end;
        }
    }
    return have && (cur_end - cur_first >= page_count);
}

void MFlashKvStore::release(const MFlashExtent& extent) {
    std::lock_guard<std::mutex> g(impl_->mtx);
    impl_->release(extent);
}

bool MFlashKvStore::read_pages(const MFlashExtent& extent, uint64_t page_offset, uint64_t page_count,
                               void* aligned_host_dst, std::string& err) {
    std::lock_guard<std::mutex> g(impl_->mtx);
    if (!is_open()) {
        err = "mflashkv: not open";
        return false;
    }
    if (!extent.valid() || page_offset > extent.page_count || page_count > extent.page_count - page_offset) {
        err = "mflashkv: read_pages range outside extent";
        return false;
    }
    if ((uintptr_t(aligned_host_dst) & (kMFlashPageBytes - 1)) != 0) {
        err = "mflashkv: read_pages buffer not 4096-aligned";
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (!impl_->pages_io(false, extent.first_page + page_offset, page_count, aligned_host_dst, err))
        return false;
    impl_->stats.ssd_read_blocks += page_count;
    impl_->stats.ssd_read_ms +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool MFlashKvStore::write_pages(const MFlashExtent& extent, uint64_t page_offset, uint64_t page_count,
                                const void* aligned_host_src, std::string& err) {
    std::lock_guard<std::mutex> g(impl_->mtx);
    if (!is_open()) {
        err = "mflashkv: not open";
        return false;
    }
    if (!extent.valid() || page_offset > extent.page_count || page_count > extent.page_count - page_offset) {
        err = "mflashkv: write_pages range outside extent";
        return false;
    }
    if ((uintptr_t(aligned_host_src) & (kMFlashPageBytes - 1)) != 0) {
        err = "mflashkv: write_pages buffer not 4096-aligned";
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (!impl_->pages_io(true, extent.first_page + page_offset, page_count, const_cast<void*>(aligned_host_src), err))
        return false;
    impl_->stats.ssd_write_blocks += page_count;
    impl_->stats.ssd_write_ms +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool MFlashKvStore::read_blob(const MFlashExtent& extent, uint64_t exact_bytes, std::vector<uint8_t>& out,
                              std::string& err) {
    std::lock_guard<std::mutex> g(impl_->mtx);
    if (!is_open() || !extent.valid()) {
        err = "mflashkv: not open or invalid extent";
        return false;
    }
    const uint64_t pages = (exact_bytes + kMFlashPageBytes - 1) / kMFlashPageBytes;
    if (pages > extent.page_count) {
        err = "mflashkv: blob larger than extent";
        return false;
    }
    out.resize(size_t(exact_bytes));
    if (exact_bytes == 0)
        return true;
    if (!impl_->ensure_host_staging(err))
        return false;
    uint64_t done = 0;
    while (done < exact_bytes) {
        const uint64_t chunk = exact_bytes - done < impl_->host_stage_bytes ? exact_bytes - done : impl_->host_stage_bytes;
        const uint64_t cp = (chunk + kMFlashPageBytes - 1) / kMFlashPageBytes;
        if (!impl_->pages_io(false, extent.first_page + done / kMFlashPageBytes, cp, impl_->host_staging, err))
            return false;
        std::memcpy(out.data() + done, impl_->host_staging, size_t(chunk));
        done += chunk;
    }
    impl_->stats.ssd_read_blocks += pages;
    return true;
}

bool MFlashKvStore::write_blob(const MFlashExtent& extent, const void* data, uint64_t exact_bytes,
                               std::string& err) {
    std::lock_guard<std::mutex> g(impl_->mtx);
    if (!is_open() || !extent.valid()) {
        err = "mflashkv: not open or invalid extent";
        return false;
    }
    const uint64_t pages = (exact_bytes + kMFlashPageBytes - 1) / kMFlashPageBytes;
    if (pages > extent.page_count) {
        err = "mflashkv: blob larger than extent";
        return false;
    }
    if (exact_bytes == 0)
        return true;
    if (!impl_->ensure_host_staging(err))
        return false;
    const uint8_t* src = static_cast<const uint8_t*>(data);
    uint64_t done = 0;
    while (done < exact_bytes) {
        const uint64_t chunk = exact_bytes - done < impl_->host_stage_bytes ? exact_bytes - done : impl_->host_stage_bytes;
        const uint64_t cp = (chunk + kMFlashPageBytes - 1) / kMFlashPageBytes;
        std::memcpy(impl_->host_staging, src + done, size_t(chunk));
        if (cp * kMFlashPageBytes > chunk)
            std::memset(static_cast<uint8_t*>(impl_->host_staging) + chunk, 0,
                        size_t(cp * kMFlashPageBytes - chunk));
        if (!impl_->pages_io(true, extent.first_page + done / kMFlashPageBytes, cp, impl_->host_staging, err))
            return false;
        done += chunk;
    }
    impl_->stats.ssd_write_blocks += pages;
    return true;
}

bool MFlashKvStore::sync(std::string& err) {
    std::lock_guard<std::mutex> g(impl_->mtx);
    if (!is_open()) {
        err = "mflashkv: not open";
        return false;
    }
    if (impl_->transport == MFlashTransport::FileDirect && fdatasync(impl_->fd) != 0) {
        err = std::string("mflashkv: fdatasync: ") + std::strerror(errno);
        return false;
    }
    return true;   // raw NVMe writes set FUA: durable on completion
}

bool MFlashKvStore::read_kv_blocks(int device, void* stream, const MFlashExtent& extent,
                                   const MFlashKvLayout& layout, const kernels::QsaAttnPools& dst_pools,
                                   const MFlashBlockTransfer* items, size_t count, std::string& err) {
    std::lock_guard<std::mutex> g(impl_->mtx);
    if (!is_open()) {
        err = "mflashkv: not open";
        return false;
    }
    if (!extent.valid() || layout.pages_per_block == 0) {
        err = "mflashkv: invalid extent/layout";
        return false;
    }
    if (count && !items) {
        err = "mflashkv: null items";
        return false;
    }
    if (uint64_t(layout.pages_per_block) * kMFlashPageBytes > impl_->dev_stage_cap) {
        err = "mflashkv: block larger than device staging buffer";
        return false;
    }
    const uint64_t max_blocks = extent.page_count / layout.pages_per_block;
    for (size_t i = 0; i < count; ++i) {
        if (items[i].logical_block < 0 || uint64_t(items[i].logical_block) >= max_blocks ||
            items[i].physical_slot < 0) {
            err = "mflashkv: block/slot outside extent";
            return false;
        }
    }
    const uint64_t base_media = impl_->media_page(extent.first_page);
    const auto t0 = std::chrono::steady_clock::now();
    bool ok = false;
    if (impl_->transport == MFlashTransport::FileDirect) {
        if (!impl_->ensure_bounce(err))
            return false;
        if (uint64_t(layout.pages_per_block) * kMFlashPageBytes > impl_->bounce_bytes) {
            err = "mflashkv: block larger than pinned bounce buffer";
            return false;
        }
        void* stage = impl_->dev_stage_for(device, err);
        if (!stage)
            return false;
        ok = mflashkv_gpu::read_file(device, stream, dst_pools, layout, items, count, stage, impl_->dev_stage_cap,
                                     impl_->bounce, impl_->bounce_bytes, impl_->fd, base_media, err);
    } else {
        if (device != impl_->opts.device) {
            err = "mflashkv: raw link is bound to opts.device; cross-device raw transfer is unsupported";
            return false;
        }
        void* stage = impl_->dev_stage_for(impl_->opts.device, err);
        if (!stage)
            return false;
        ok = true;
        for (size_t i = 0; i < count && ok; ++i) {
            const uint64_t logical = extent.first_page + uint64_t(items[i].logical_block) * layout.pages_per_block;
            ok = impl_->raw_transfer(false, logical, layout.pages_per_block, stage, err) &&
                 mflashkv_gpu::unpack(impl_->opts.device, stream, dst_pools, layout, items + i, 1, stage, err);
        }
    }
    if (ok) {
        impl_->stats.ssd_read_blocks += uint64_t(count) * layout.pages_per_block;
        impl_->stats.ssd_read_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return ok;
}

bool MFlashKvStore::write_kv_blocks(int device, void* stream, const MFlashExtent& extent,
                                    const MFlashKvLayout& layout, const kernels::QsaAttnPools& src_pools,
                                    const MFlashBlockTransfer* items, size_t count, std::string& err) {
    std::lock_guard<std::mutex> g(impl_->mtx);
    if (!is_open()) {
        err = "mflashkv: not open";
        return false;
    }
    if (!extent.valid() || layout.pages_per_block == 0) {
        err = "mflashkv: invalid extent/layout";
        return false;
    }
    if (count && !items) {
        err = "mflashkv: null items";
        return false;
    }
    if (uint64_t(layout.pages_per_block) * kMFlashPageBytes > impl_->dev_stage_cap) {
        err = "mflashkv: block larger than device staging buffer";
        return false;
    }
    const uint64_t max_blocks = extent.page_count / layout.pages_per_block;
    for (size_t i = 0; i < count; ++i) {
        if (items[i].logical_block < 0 || uint64_t(items[i].logical_block) >= max_blocks ||
            items[i].physical_slot < 0) {
            err = "mflashkv: block/slot outside extent";
            return false;
        }
    }
    const uint64_t base_media = impl_->media_page(extent.first_page);
    const auto t0 = std::chrono::steady_clock::now();
    bool ok = false;
    if (impl_->transport == MFlashTransport::FileDirect) {
        if (!impl_->ensure_bounce(err))
            return false;
        if (uint64_t(layout.pages_per_block) * kMFlashPageBytes > impl_->bounce_bytes) {
            err = "mflashkv: block larger than pinned bounce buffer";
            return false;
        }
        void* stage = impl_->dev_stage_for(device, err);
        if (!stage)
            return false;
        ok = mflashkv_gpu::write_file(device, stream, src_pools, layout, items, count, stage, impl_->dev_stage_cap,
                                      impl_->bounce, impl_->bounce_bytes, impl_->fd, base_media, err);
    } else {
        if (device != impl_->opts.device) {
            err = "mflashkv: raw link is bound to opts.device; cross-device raw transfer is unsupported";
            return false;
        }
        void* stage = impl_->dev_stage_for(impl_->opts.device, err);
        if (!stage)
            return false;
        ok = true;
        for (size_t i = 0; i < count && ok; ++i) {
            const uint64_t logical = extent.first_page + uint64_t(items[i].logical_block) * layout.pages_per_block;
            ok = mflashkv_gpu::pack(impl_->opts.device, stream, src_pools, layout, items + i, 1, stage, err) &&
                 impl_->raw_transfer(true, logical, layout.pages_per_block, stage, err);
        }
    }
    if (ok) {
        impl_->stats.ssd_write_blocks += uint64_t(count) * layout.pages_per_block;
        impl_->stats.ssd_write_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return ok;
}

bool MFlashKvStore::read_kv_part_bytes(const MFlashExtent& extent, const MFlashKvLayout& layout, int part_idx,
                                       uint64_t byte_offset, uint64_t byte_len, void* host_dst, std::string& err) {
    std::lock_guard<std::mutex> g(impl_->mtx);
    if (!is_open()) {
        err = "mflashkv: not open";
        return false;
    }
    if (!extent.valid() || layout.pages_per_block == 0) {
        err = "mflashkv: invalid extent/layout";
        return false;
    }
    if (part_idx < 0 || part_idx >= layout.n_parts || layout.part_len[part_idx] == 0) {
        err = "mflashkv: invalid part index";
        return false;
    }
    const uint64_t n_blocks = extent.page_count / layout.pages_per_block;
    const uint64_t part_total = n_blocks * layout.part_len[part_idx];
    if (byte_offset > part_total || byte_len > part_total - byte_offset) {
        err = "mflashkv: part byte range outside extent";
        return false;
    }
    if (byte_len == 0)
        return true;
    uint8_t* dst = static_cast<uint8_t*>(host_dst);
    uint64_t done = 0;
    while (done < byte_len) {
        const uint64_t cur = byte_offset + done;
        const uint64_t b = cur / layout.part_len[part_idx];
        const uint64_t intra = cur % layout.part_len[part_idx];
        const uint64_t take =
            layout.part_len[part_idx] - intra < byte_len - done ? layout.part_len[part_idx] - intra : byte_len - done;
        // LOGICAL byte offset: bytes_io -> pages_io applies media_page() exactly once.
        const uint64_t logical_byte =
            (extent.first_page + b * layout.pages_per_block) * kMFlashPageBytes + layout.part_off[part_idx] + intra;
        if (!impl_->bytes_io(false, logical_byte, take, dst + done, err))
            return false;
        done += take;
    }
    return true;
}

bool MFlashKvStore::write_kv_part_bytes(const MFlashExtent& extent, const MFlashKvLayout& layout, int part_idx,
                                        uint64_t byte_offset, uint64_t byte_len, const void* host_src,
                                        std::string& err) {
    std::lock_guard<std::mutex> g(impl_->mtx);
    if (!is_open()) {
        err = "mflashkv: not open";
        return false;
    }
    if (!extent.valid() || layout.pages_per_block == 0) {
        err = "mflashkv: invalid extent/layout";
        return false;
    }
    if (part_idx < 0 || part_idx >= layout.n_parts || layout.part_len[part_idx] == 0) {
        err = "mflashkv: invalid part index";
        return false;
    }
    const uint64_t n_blocks = extent.page_count / layout.pages_per_block;
    const uint64_t part_total = n_blocks * layout.part_len[part_idx];
    if (byte_offset > part_total || byte_len > part_total - byte_offset) {
        err = "mflashkv: part byte range outside extent";
        return false;
    }
    if (byte_len == 0)
        return true;
    const uint8_t* src = static_cast<const uint8_t*>(host_src);
    uint64_t done = 0;
    while (done < byte_len) {
        const uint64_t cur = byte_offset + done;
        const uint64_t b = cur / layout.part_len[part_idx];
        const uint64_t intra = cur % layout.part_len[part_idx];
        const uint64_t take =
            layout.part_len[part_idx] - intra < byte_len - done ? layout.part_len[part_idx] - intra : byte_len - done;
        // LOGICAL byte offset: bytes_io -> pages_io applies media_page() exactly once.
        const uint64_t logical_byte =
            (extent.first_page + b * layout.pages_per_block) * kMFlashPageBytes + layout.part_off[part_idx] + intra;
        if (!impl_->bytes_io(true, logical_byte, take, const_cast<uint8_t*>(src) + done, err))
            return false;
        done += take;
    }
    return true;
}

void MFlashKvStore::note_ram_saved(uint64_t bytes) {
    std::lock_guard<std::mutex> g(impl_->mtx);
    impl_->stats.ssd_bytes_saved_ram += bytes;
}

MFlashStats MFlashKvStore::stats() const {
    std::lock_guard<std::mutex> g(impl_->mtx);
    return impl_->stats;
}

}  // namespace strata::core
