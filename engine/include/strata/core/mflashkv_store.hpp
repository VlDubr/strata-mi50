#pragma once
// include/strata/core/mflashkv_store.hpp - Opt-in NVMe / O_DIRECT 4 KiB block store backed by MiniMax MFlashKV.
//
// Two transports behind one 4 KiB-page extent store:
//   - `file:<path>`: POSIX O_DIRECT 4 KiB-aligned backing file with flock + owned header + free-space floor (safe on single-SSD hosts).
//   - `mflashkv:<dev>[:<index>[:<qid>]]`: hardware MFlashKV local NVMe IoLink (GPU-initiated 4 KiB DMA, dedicated offline NVMe).
//
// Default OFF when STRATA_ENABLE_MFLASHKV is not configured or no --kv-ssd spec is provided.

#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::core {

inline constexpr uint32_t kMFlashPageBytes = 4096;

enum class MFlashTransport {
    None = 0,
    FileDirect = 1,
    RawLocal = 2,
};

enum class MFlashStoreRole : uint32_t {
    QsaScratch = 1,
    Ds4Persistent = 2,
};

struct MFlashSpec {
    MFlashTransport transport = MFlashTransport::None;
    std::string path;          ///< Full file path for `file:`, or device path (e.g. `/dev/mflashkv_target`) for `mflashkv:`.
    uint32_t target_index = 0; ///< Controller index for `mflashkv:`.
    uint32_t qid = 1;          ///< NVMe I/O queue pair id (>= 1) for `mflashkv:`.

    /// Parse `file:<path>` or `mflashkv:<dev>[:<index>[:<qid>]]` (single numeric suffix = qid; two = index:qid).
    static bool parse(const std::string& spec, MFlashSpec& out, std::string& err);
};

struct MFlashExtent {
    uint64_t first_page = 0;
    uint64_t page_count = 0;

    bool valid() const { return page_count > 0; }
};

/// Canonical packed on-SSD layout of one logical QSA page (`page_size` cells across all KV heads).
/// Snapshot part order:
///   - FP16  (kKvF16):    [0]=K, [1]=V
///   - INT8  (kKvInt8):   [0]=K_q, [1]=V_q, [2]=K_scale, [3]=V_scale
///   - Q4    (kKvQ4):     [0]=K_q4, [1]=V_q4
///   - K8V4  (kKvHybrid): [0]=K_q, [1]=V_q4, [2]=K_scale
/// Zero storage padding inside `total_bytes`; padded with zeroes to `pages_per_block * 4096` on media.
struct MFlashKvLayout {
    int fmt = strata::kernels::kKvF16;
    int n_parts = 0;
    uint32_t part_off[4] = {};
    uint32_t part_len[4] = {};
    uint32_t total_bytes = 0;
    uint32_t pages_per_block = 0;

    static bool compute(const strata::kernels::QsaShapes& s, int fmt, MFlashKvLayout& out, std::string& err);
};

struct MFlashBlockTransfer {
    int64_t logical_block = 0;
    int64_t physical_slot = 0;
};

struct MFlashStats {
    uint64_t ssd_read_blocks = 0;     ///< Completed physical 4 KiB pages read.
    uint64_t ssd_write_blocks = 0;    ///< Completed physical 4 KiB pages written.
    uint64_t ssd_bytes_saved_ram = 0; ///< Legacy per-layer full-context pinned host RAM omitted.
    uint64_t staging_bytes = 0;       ///< Bounded host/device staging footprint allocated by this store.
    double ssd_read_ms = 0.0;
    double ssd_write_ms = 0.0;
};

struct MFlashOpenOptions {
    MFlashStoreRole role = MFlashStoreRole::QsaScratch;
    uint64_t capacity_bytes = 0;                     ///< Logical store budget (0 = existing/raw full range or default minimum).
    uint64_t free_floor_bytes = uint64_t(8) << 30;   ///< Refuses `file:` growth/creation if available FS space falls below floor.
    int device = 0;                                  ///< Primary GPU ordinal owning raw DMA / staging registration.
    uint64_t raw_first_block = 0;                    ///< Starting 4 KiB block on raw MFlashKV endpoint.
    uint64_t raw_block_count = 0;                    ///< 4 KiB block count on raw MFlashKV endpoint (0 = rest of namespace).
    uint64_t staging_bytes = 0;  ///< 0 = default 16 MiB; aligned up to 4 KiB pages, clamped to [4 KiB, 512 MiB]
    bool create_if_missing = true;
};

class MFlashKvStore {
public:
    MFlashKvStore();
    ~MFlashKvStore();
    MFlashKvStore(const MFlashKvStore&) = delete;
    MFlashKvStore& operator=(const MFlashKvStore&) = delete;

    bool open(const MFlashSpec& spec, const MFlashOpenOptions& opts, std::string& err);
    void close();

    bool is_open() const;
    bool is_gpu_native() const;
    bool is_direct_io() const;   ///< true when FileDirect opened with O_DIRECT; false for buffered fallback or RawLocal
    MFlashTransport transport() const;
    const std::array<uint8_t, 16>& uuid() const;
    uint64_t total_pages() const;
    uint64_t used_pages() const;
    uint64_t free_pages() const;

    bool allocate(uint64_t page_count, MFlashExtent& out, std::string& err);
    bool reserve_exact(const MFlashExtent& extent, std::string& err);
    /// Permanently remove any still-free pages of `extent` from the free list (idempotent on already-reserved pages).
    /// Used at startup when preserving an unreadable/unverifiable metadata record so its pages can never be reallocated.
    bool pin_extent(const MFlashExtent& extent, std::string& err);
    /// Dry-run allocator check: returns true iff a contiguous run of `page_count` pages would exist
    /// in the free list after releasing `candidates` (without mutating the store).
    bool can_allocate_with(uint64_t page_count, const std::vector<MFlashExtent>& candidates) const;
    void release(const MFlashExtent& extent);

    /// Synchronous 4 KiB-page transfers using caller-supplied 4096-byte aligned host buffers.
    bool read_pages(const MFlashExtent& extent, uint64_t page_offset, uint64_t page_count,
                    void* aligned_host_dst, std::string& err);
    bool write_pages(const MFlashExtent& extent, uint64_t page_offset, uint64_t page_count,
                     const void* aligned_host_src, std::string& err);

    /// Arbitrary-length host blob helpers using internal bounded 4096-byte aligned staging (`write_blob` zeroes padding).
    bool read_blob(const MFlashExtent& extent, uint64_t exact_bytes, std::vector<uint8_t>& out, std::string& err);
    bool write_blob(const MFlashExtent& extent, const void* data, uint64_t exact_bytes, std::string& err);

    /// Durability boundary (`fdatasync` on `file:`, no-op on raw NVMe where writes set FUA).
    bool sync(std::string& err);

    /// Transfer logical QSA blocks `[item.logical_block]` within `extent` <-> GPU `pools` slots `[item.physical_slot]`.
    /// Synchronizes only as needed with `stream` and reports errors explicitly without advancing partial visibility.
    bool read_kv_blocks(int device, void* stream, const MFlashExtent& extent, const MFlashKvLayout& layout,
                        const strata::kernels::QsaAttnPools& dst_pools, const MFlashBlockTransfer* items,
                        size_t count, std::string& err);
    bool write_kv_blocks(int device, void* stream, const MFlashExtent& extent, const MFlashKvLayout& layout,
                         const strata::kernels::QsaAttnPools& src_pools, const MFlashBlockTransfer* items,
                         size_t count, std::string& err);

    /// Host-side linear part I/O for conversation snapshots and SessionKvSource (arbitrary offset/length within part `part_idx`).
    bool read_kv_part_bytes(const MFlashExtent& extent, const MFlashKvLayout& layout, int part_idx,
                            uint64_t byte_offset, uint64_t byte_len, void* host_dst, std::string& err);
    bool write_kv_part_bytes(const MFlashExtent& extent, const MFlashKvLayout& layout, int part_idx,
                             uint64_t byte_offset, uint64_t byte_len, const void* host_src, std::string& err);

    void note_ram_saved(uint64_t bytes);
    MFlashStats stats() const;

    static uint64_t fnv1a64(const void* data, size_t len);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::core
