// src/core/mflashkv_store_test.cpp - standalone unit test for strata::core::MFlashKvStore.
//
// Usage: mflashkv_store_test [--file <path>]
//   --file  backing file for the file: transport (default: a temp file, removed on exit).
// Non-GPU checks always run and must pass. GPU round-trips run when a device is present; with zero GPUs the
// test exits 77 (skip) after the non-GPU checks pass. A failing GPU check exits 1.
#include "strata/core/mflashkv_store.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

using namespace strata::core;
using strata::kernels::QsaShapes;
using strata::kernels::QsaAttnPools;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

QsaShapes shapes() {
    QsaShapes s{};
    s.n_head = 24;
    s.n_head_kv = 2;
    s.head_dim = 256;
    s.n_rot = 64;
    s.idx_n_head = 4;
    s.idx_dim = 128;
    s.idx_block = 4;
    s.idx_top_k = 2048;
    s.page_size = 4;
    return s;
}

void* aligned_buf(size_t bytes) {
    void* p = nullptr;
    if (posix_memalign(&p, 4096, bytes) != 0)
        return nullptr;
    std::memset(p, 0, bytes);
    return p;
}

// Reserve a unique name and leave it ABSENT. open() creates the store itself with O_CREAT|O_EXCL and fails
// closed on any pre-existing short file, so a leftover 0-byte mkstemp file would be rejected as foreign.
std::string temp_path(const char* tag) {
    char tmpl[256];
    std::snprintf(tmpl, sizeof(tmpl), "/tmp/mflashkv_%s_XXXXXX", tag);
    int fd = mkstemp(tmpl);
    if (fd < 0)
        return {};
    ::close(fd);
    ::unlink(tmpl);
    return std::string(tmpl);
}

// ---- non-GPU checks ----------------------------------------------------------------------------------------
void test_parse() {
    MFlashSpec s;
    std::string err;
    check(MFlashSpec::parse("file:/tmp/x.bin", s, err) && s.transport == MFlashTransport::FileDirect &&
              s.path == "/tmp/x.bin",
          "parse file:");
    check(MFlashSpec::parse("mflashkv:/dev/mflashkv_target", s, err) && s.transport == MFlashTransport::RawLocal &&
              s.path == "/dev/mflashkv_target" && s.qid == 1 && s.target_index == 0,
          "parse mflashkv: default qid");
    check(MFlashSpec::parse("mflashkv:/dev/x:5", s, err) && s.qid == 5 && s.target_index == 0,
          "parse mflashkv: single suffix = qid");
    check(MFlashSpec::parse("mflashkv:/dev/x:2:7", s, err) && s.target_index == 2 && s.qid == 7,
          "parse mflashkv: two suffixes = index:qid");
    check(!MFlashSpec::parse("bogus:/tmp/x", s, err), "parse rejects unknown scheme");
    check(!MFlashSpec::parse("file:", s, err), "parse rejects empty file path");
    check(!MFlashSpec::parse("mflashkv:/dev/x:0", s, err), "parse rejects qid 0");
    check(!MFlashSpec::parse("mflashkv:/dev/x:abc", s, err), "parse rejects non-numeric qid");
    check(!MFlashSpec::parse("mflashkv:/dev/x:1:2:3", s, err), "parse rejects too many suffixes");
}

void test_compute() {
    const QsaShapes s = shapes();
    const uint64_t rows = uint64_t(s.n_head_kv) * s.page_size;
    const uint64_t q4 = strata::kernels::kv_q4_bytes_per_head(int(s.head_dim));
    struct Case {
        int fmt, n;
        uint64_t len[4];
    };
    const Case cases[] = {
        {strata::kernels::kKvF16, 2, {rows * s.head_dim * 2, rows * s.head_dim * 2, 0, 0}},
        {strata::kernels::kKvInt8, 4, {rows * s.head_dim, rows * s.head_dim, rows * (s.head_dim / 64) * 2,
                                       rows * (s.head_dim / 64) * 2}},
        {strata::kernels::kKvQ4, 2, {rows * q4, rows * q4, 0, 0}},
        {strata::kernels::kKvHybrid, 3, {rows * s.head_dim, rows * q4, rows * (s.head_dim / 64) * 2, 0}},
    };
    for (const auto& c : cases) {
        MFlashKvLayout l;
        std::string err;
        check(MFlashKvLayout::compute(s, c.fmt, l, err), "compute succeeds");
        check(l.n_parts == c.n, "compute n_parts");
        uint32_t off = 0;
        uint64_t total = 0;
        for (int p = 0; p < c.n; ++p) {
            check(l.part_len[p] == c.len[p], "compute part_len");
            check(l.part_off[p] == off, "compute part_off");
            off += uint32_t(c.len[p]);
            total += c.len[p];
        }
        check(l.total_bytes == total, "compute total_bytes");
        check(l.pages_per_block == (total + 4095) / 4096, "compute pages_per_block");
    }
    MFlashKvLayout l;
    std::string err;
    check(!MFlashKvLayout::compute(s, 99, l, err), "compute rejects unknown fmt");
}

void test_fnv1a64() {
    // Standard FNV-1a-64 known answers: the offset basis and the canonical "foobar" vector.
    check(MFlashKvStore::fnv1a64("", 0) == 0xcbf29ce484222325ULL, "fnv1a64 empty = offset basis");
    check(MFlashKvStore::fnv1a64("foobar", 6) == 0x85944171f73967e8ULL, "fnv1a64 'foobar' known answer");
}

void test_foreign_file() {
    // A pre-existing file shorter than one page is foreign: open() must fail closed and leave every byte on
    // disk untouched, whether or not it was allowed to create. 15 and 17 bytes both exercise the short path.
    const char* const payloads[] = {"not a kv store\n", "not a kv store!!\n"};
    for (const char* text : payloads) {
        const size_t len = std::strlen(text);
        const std::string path = temp_path("foreign");
        check(!path.empty(), "foreign temp path");
        if (path.empty())
            continue;
        int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        check(fd >= 0, "foreign file created");
        if (fd < 0)
            continue;
        check(::write(fd, text, len) == ssize_t(len), "foreign bytes written");
        ::close(fd);

        MFlashSpec spec;
        std::string err;
        check(MFlashSpec::parse("file:" + path, spec, err), "foreign spec parse");
        MFlashOpenOptions opts;
        opts.role = MFlashStoreRole::QsaScratch;
        opts.capacity_bytes = uint64_t(8) * 4096;
        opts.free_floor_bytes = 0;
        MFlashKvStore store;
        check(!store.open(spec, opts, err), "short foreign file rejected (create_if_missing)");
        check(!store.is_open(), "rejected store stays closed");
        opts.create_if_missing = false;
        MFlashKvStore nocreate;
        check(!nocreate.open(spec, opts, err), "short foreign file rejected (no create)");

        fd = ::open(path.c_str(), O_RDONLY);
        check(fd >= 0, "foreign file still present after rejected open");
        if (fd >= 0) {
            char back[64] = {};
            const ssize_t n = ::read(fd, back, sizeof(back));
            ::close(fd);
            check(n == ssize_t(len) && std::memcmp(back, text, len) == 0, "foreign bytes left intact");
        }
        ::unlink(path.c_str());
    }
}

void test_staging_option() {
    std::string err;
    MFlashSpec spec;
    MFlashOpenOptions opts;
    opts.role = MFlashStoreRole::QsaScratch;
    opts.capacity_bytes = uint64_t(1024) * 4096;   // 4 MiB of data pages
    opts.free_floor_bytes = 0;
    opts.staging_bytes = uint64_t(2) << 20;        // 2 MiB, below the 16 MiB default

    MFlashKvStore fresh;
    check(!fresh.is_direct_io(), "is_direct_io false before open");

    const std::string path = temp_path("staging");
    check(!path.empty(), "staging temp path");
    if (path.empty())
        return;
    check(MFlashSpec::parse("file:" + path, spec, err), "staging spec parse");
    MFlashKvStore store;
    check(store.open(spec, opts, err), "staging open");
    // O_DIRECT may legitimately fall back to buffered (e.g. tmpfs); either way the flag must be callable and
    // consistent, and host-only blob I/O must stay inside the requested budget.
    const bool direct = store.is_direct_io();
    std::printf("staging check: is_direct_io=%d\n", int(direct));

    MFlashExtent ext;
    check(store.allocate(1024, ext, err), "staging allocate");
    std::vector<uint8_t> blob(size_t(3) << 20);   // 3 MiB > 2 MiB staging: forces multi-chunk I/O
    for (size_t i = 0; i < blob.size(); ++i)
        blob[i] = uint8_t((i * 13 + 7) & 0xff);
    check(store.write_blob(ext, blob.data(), blob.size(), err), "staging write_blob");
    std::vector<uint8_t> back;
    check(store.read_blob(ext, blob.size(), back, err), "staging read_blob");
    check(back == blob, "staging blob round-trip across chunks");
    const uint64_t footprint = store.stats().staging_bytes;
    check(footprint > 0 && footprint <= (uint64_t(2) << 20), "staging footprint honours opts.staging_bytes");
    store.close();
    check(!store.is_direct_io(), "is_direct_io false after close");
    ::unlink(path.c_str());

    // A sub-page request rounds up to the 4 KiB floor rather than allocating a useless sliver.
    const std::string tiny = temp_path("staging_tiny");
    check(!tiny.empty(), "tiny staging temp path");
    if (tiny.empty())
        return;
    opts.staging_bytes = 1;
    opts.capacity_bytes = uint64_t(8) * 4096;
    MFlashSpec tspec;
    check(MFlashSpec::parse("file:" + tiny, tspec, err), "tiny staging spec parse");
    MFlashKvStore tstore;
    check(tstore.open(tspec, opts, err), "tiny staging open");
    MFlashExtent text;
    check(tstore.allocate(8, text, err), "tiny staging allocate");
    std::vector<uint8_t> small(10000, 0x5a);
    check(tstore.write_blob(text, small.data(), small.size(), err), "tiny staging write_blob");
    std::vector<uint8_t> sback;
    check(tstore.read_blob(text, small.size(), sback, err), "tiny staging read_blob");
    check(sback == small, "tiny staging round-trip");
    check(tstore.stats().staging_bytes == 4096, "staging_bytes rounded up to the 4 KiB floor");
    tstore.close();
    ::unlink(tiny.c_str());
}

void test_file_backend(const std::string& path) {
    std::string err;
    MFlashOpenOptions opts;
    opts.role = MFlashStoreRole::QsaScratch;
    opts.capacity_bytes = uint64_t(64) * 4096;   // 64 data pages
    opts.free_floor_bytes = 0;

    MFlashKvStore store;
    MFlashSpec spec;
    check(MFlashSpec::parse("file:" + path, spec, err), "file spec parse");
    check(store.open(spec, opts, err), "file open fresh");
    check(store.is_open() && store.transport() == MFlashTransport::FileDirect && !store.is_gpu_native(),
          "file transport flags");
    check(store.total_pages() == 64, "file total_pages");
    check(store.free_pages() == 64 && store.used_pages() == 0, "file initial free/used");
    const auto uuid0 = store.uuid();

    // extent allocator
    MFlashExtent a, b, c;
    check(store.allocate(8, a, err) && a.first_page == 0 && a.page_count == 8, "allocate a");
    check(store.allocate(8, b, err) && b.first_page == 8, "allocate b");
    check(store.used_pages() == 16 && store.free_pages() == 48, "used after alloc");
    check(!store.reserve_exact(MFlashExtent{4, 8}, err), "reserve_exact overlaps used (a)");
    check(store.reserve_exact(MFlashExtent{16, 8}, err), "reserve_exact free range");
    check(store.used_pages() == 24, "used after reserve");
    store.release(a);
    check(store.free_pages() == 48, "free after release a");
    check(store.allocate(8, c, err) && c.first_page == 0, "allocate reuses released a");
    store.release(c);
    store.release(b);
    store.release(MFlashExtent{16, 8});
    check(store.free_pages() == 64 && store.used_pages() == 0, "all released merges to full");

    // page I/O + checksum
    MFlashExtent ext;
    check(store.allocate(16, ext, err), "allocate io extent");
    void* wbuf = aligned_buf(16 * 4096);
    void* rbuf = aligned_buf(16 * 4096);
    check(wbuf && rbuf, "aligned buffers");
    for (size_t i = 0; i < 16 * 4096; ++i)
        static_cast<uint8_t*>(wbuf)[i] = uint8_t((i * 31 + 7) & 0xff);
    check(store.write_pages(ext, 0, 16, wbuf, err), "write_pages");
    check(store.read_pages(ext, 0, 16, rbuf, err), "read_pages");
    check(std::memcmp(wbuf, rbuf, 16 * 4096) == 0, "page round-trip bit-exact");
    check(store.sync(err), "sync");

    // blob I/O (arbitrary length, zero padding) on a SEPARATE extent so it cannot clobber the page-I/O extent
    MFlashExtent blob_ext;
    check(store.allocate(3, blob_ext, err), "allocate blob extent");
    std::vector<uint8_t> blob(10000);
    for (size_t i = 0; i < blob.size(); ++i)
        blob[i] = uint8_t((i * 17 + 3) & 0xff);
    check(store.write_blob(blob_ext, blob.data(), blob.size(), err), "write_blob");
    std::vector<uint8_t> back;
    check(store.read_blob(blob_ext, blob.size(), back, err), "read_blob");
    check(back == blob, "blob round-trip");
    check(store.sync(err), "sync blob");
    const uint64_t sum = MFlashKvStore::fnv1a64(blob.data(), blob.size());
    store.close();

    // reopen: UUID + header + data persist
    MFlashKvStore re;
    check(re.open(spec, opts, err), "file reopen");
    check(re.uuid() == uuid0, "uuid persists across reopen");
    check(re.total_pages() == 64, "page_count persists");
    std::vector<uint8_t> back2;
    check(re.read_blob(blob_ext, blob.size(), back2, err), "read_blob after reopen");
    check(back2 == blob && MFlashKvStore::fnv1a64(back2.data(), back2.size()) == sum,
          "blob checksum persists across reopen");
    check(re.read_pages(ext, 0, 16, rbuf, err) && std::memcmp(wbuf, rbuf, 16 * 4096) == 0,
          "pages persist across reopen");

    // concurrent open: flock rejects a second live open
    MFlashKvStore second;
    check(!second.open(spec, opts, err), "concurrent open rejected by flock");
    re.close();
    check(second.open(spec, opts, err), "open succeeds after first closes");
    second.close();

    std::free(wbuf);
    std::free(rbuf);
}

void test_role_and_floor(const std::string& path) {
    std::string err;
    MFlashOpenOptions opts;
    opts.role = MFlashStoreRole::QsaScratch;
    opts.capacity_bytes = uint64_t(8) * 4096;
    opts.free_floor_bytes = 0;
    MFlashSpec spec;
    MFlashSpec::parse("file:" + path, spec, err);
    {
        MFlashKvStore s;
        check(s.open(spec, opts, err), "role file create");
    }
    MFlashOpenOptions wrong = opts;
    wrong.role = MFlashStoreRole::Ds4Persistent;
    MFlashKvStore s2;
    check(!s2.open(spec, wrong, err), "role mismatch rejected");

    // Reopening an existing valid store with a larger capacity must NOT grow it or rewrite page 0.
    {
        MFlashOpenOptions bigger = opts;
        bigger.capacity_bytes = uint64_t(64) * 4096;
        MFlashKvStore s_exist;
        check(s_exist.open(spec, bigger, err), "reopen existing store with larger capacity");
        check(s_exist.total_pages() == 8, "existing store does not auto-grow");
        struct stat st{};
        const int rfd = ::open(path.c_str(), O_RDONLY);
        check(rfd >= 0 && ::fstat(rfd, &st) == 0 && uint64_t(st.st_size) == uint64_t(9) * 4096,
              "existing file size preserved on reopen");
        if (rfd >= 0) ::close(rfd);
    }

    // free-space floor: a fresh file that must grow, with an unreachable floor
    const std::string floor_path = temp_path("floor");
    check(!floor_path.empty(), "floor temp path");
    MFlashOpenOptions fo;
    fo.role = MFlashStoreRole::QsaScratch;
    fo.capacity_bytes = uint64_t(4096) * 4096;   // 16 MiB growth
    fo.free_floor_bytes = (uint64_t(1) << 62);   // unreachable
    MFlashSpec fs;
    MFlashSpec::parse("file:" + floor_path, fs, err);
    MFlashKvStore s3;
    check(!s3.open(fs, fo, err), "free-space floor enforced");
    // A failed create must clean up after itself: no zero-length stub left for a later open to reject.
    check(::access(floor_path.c_str(), F_OK) != 0, "failed create removed its own new file");
    ::unlink(floor_path.c_str());
}

// ---- GPU checks --------------------------------------------------------------------------------------------
struct GpuPools {
    std::vector<void*> parts;   // device arrays, one per part
    QsaAttnPools pools{};
    std::vector<std::vector<uint8_t>> host;   // original pattern per part (for comparison)
};

uint8_t pattern(int slot, int part, size_t off) {
    return uint8_t((slot * 131 + part * 17 + off * 7 + 11) & 0xff);
}

bool gpu_roundtrip(int fmt, const std::string& path) {
    std::string err;
    const QsaShapes s = shapes();
    MFlashKvLayout layout;
    if (!MFlashKvLayout::compute(s, fmt, layout, err)) {
        std::fprintf(stderr, "GPU compute fmt %d: %s\n", fmt, err.c_str());
        return false;
    }
    const int n_slots = 4;
    const size_t n_blocks = 4;
    GpuPools src, dst;
    src.parts.resize(layout.n_parts, nullptr);
    dst.parts.resize(layout.n_parts, nullptr);
    src.host.resize(layout.n_parts);
    auto set_ptrs = [&](GpuPools& g) {
        auto ptr = [&](int p) { return reinterpret_cast<const uint8_t*>(g.parts[p]); };
        switch (fmt) {
        case strata::kernels::kKvF16:
            g.pools.k_pool = reinterpret_cast<const uint16_t*>(g.parts[0]);
            g.pools.v_pool = reinterpret_cast<const uint16_t*>(g.parts[1]);
            break;
        case strata::kernels::kKvInt8:
            g.pools.k_q = reinterpret_cast<const int8_t*>(g.parts[0]);
            g.pools.v_q = reinterpret_cast<const int8_t*>(g.parts[1]);
            g.pools.k_scale = reinterpret_cast<const uint16_t*>(g.parts[2]);
            g.pools.v_scale = reinterpret_cast<const uint16_t*>(g.parts[3]);
            break;
        case strata::kernels::kKvQ4:
            g.pools.k_q4 = ptr(0);
            g.pools.v_q4 = ptr(1);
            break;
        case strata::kernels::kKvHybrid:
            g.pools.k_q = reinterpret_cast<const int8_t*>(g.parts[0]);
            g.pools.v_q4 = ptr(1);
            g.pools.k_scale = reinterpret_cast<const uint16_t*>(g.parts[2]);
            break;
        }
    };
    bool ok = true;
    for (int p = 0; p < layout.n_parts; ++p) {
        const size_t bytes = size_t(n_slots) * layout.part_len[p];
        if (cudaMalloc(&src.parts[p], bytes) != cudaSuccess || cudaMalloc(&dst.parts[p], bytes) != cudaSuccess) {
            ok = false;
            break;
        }
        src.host[p].resize(bytes);
        for (int sl = 0; sl < n_slots; ++sl)
            for (size_t o = 0; o < layout.part_len[p]; ++o)
                src.host[p][size_t(sl) * layout.part_len[p] + o] = pattern(sl, p, o);
        if (cudaMemcpy(src.parts[p], src.host[p].data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemset(dst.parts[p], 0, bytes) != cudaSuccess) {
            ok = false;
            break;
        }
    }
    if (!ok) {
        std::fprintf(stderr, "GPU fmt %d: pool alloc/upload failed\n", fmt);
    }
    set_ptrs(src);
    set_ptrs(dst);

    MFlashBlockTransfer items[4];
    const int perm[4] = {2, 0, 3, 1};   // logical block i -> physical slot perm[i]
    for (int i = 0; i < 4; ++i) {
        items[i].logical_block = i;
        items[i].physical_slot = perm[i];
    }

    MFlashKvStore store;
    MFlashSpec spec;
    MFlashSpec::parse("file:" + path, spec, err);
    MFlashOpenOptions opts;
    opts.capacity_bytes = uint64_t(n_blocks * layout.pages_per_block + 4) * 4096;
    opts.free_floor_bytes = 0;
    if (!store.open(spec, opts, err)) {
        std::fprintf(stderr, "GPU fmt %d: open failed: %s\n", fmt, err.c_str());
        ok = false;
    }
    MFlashExtent ext;
    if (ok && !store.allocate(n_blocks * layout.pages_per_block, ext, err)) {
        std::fprintf(stderr, "GPU fmt %d: allocate failed: %s\n", fmt, err.c_str());
        ok = false;
    }
    if (ok && !store.write_kv_blocks(0, nullptr, ext, layout, src.pools, items, n_blocks, err)) {
        std::fprintf(stderr, "GPU fmt %d: write_kv_blocks failed: %s\n", fmt, err.c_str());
        ok = false;
    }
    if (ok && !store.read_kv_blocks(0, nullptr, ext, layout, dst.pools, items, n_blocks, err)) {
        std::fprintf(stderr, "GPU fmt %d: read_kv_blocks failed: %s\n", fmt, err.c_str());
        ok = false;
    }
    if (ok && store.stats().staging_bytes > (uint64_t(16) << 20)) {
        std::fprintf(stderr, "GPU fmt %d: staging_bytes (%llu) exceeded 16 MiB default cap\n", fmt,
                     (unsigned long long) store.stats().staging_bytes);
        ok = false;
    }
    if (ok) {
        for (int p = 0; p < layout.n_parts && ok; ++p) {
            const size_t bytes = size_t(n_slots) * layout.part_len[p];
            std::vector<uint8_t> got(bytes);
            if (cudaMemcpy(got.data(), dst.parts[p], bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                ok = false;
                break;
            }
            if (got != src.host[p]) {
                std::fprintf(stderr, "GPU fmt %d part %d: round-trip NOT bit-exact\n", fmt, p);
                ok = false;
            }
        }
    }

    // Cross-check the GPU-written media through the HOST part-byte reader: part 0 of logical block b must equal
    // the source pattern of physical slot perm[b]. This catches any offset disagreement between the GPU block
    // path and the host part path (e.g. a double media-page translation).
    if (ok && layout.n_parts > 0) {
        const uint64_t part_total = n_blocks * layout.part_len[0];
        std::vector<uint8_t> expect(static_cast<size_t>(part_total)), got(static_cast<size_t>(part_total));
        for (uint64_t x = 0; x < part_total; ++x) {
            const uint64_t b = x / layout.part_len[0], intra = x % layout.part_len[0];
            expect[size_t(x)] = pattern(perm[b], 0, size_t(intra));
        }
        if (!store.read_kv_part_bytes(ext, layout, 0, 0, part_total, got.data(), err)) {
            std::fprintf(stderr, "GPU fmt %d: read_kv_part_bytes(GPU media) failed: %s\n", fmt, err.c_str());
            ok = false;
        } else if (got != expect) {
            std::fprintf(stderr, "GPU fmt %d: host part-read of GPU media mismatched (offset bug)\n", fmt);
            ok = false;
        }
    }

    // cross-block part byte I/O (host side): write a ramp into part 0 spanning blocks, read it back
    if (ok && layout.n_parts > 0) {
        const uint64_t part_total = n_blocks * layout.part_len[0];
        const uint64_t off = layout.part_len[0] / 2;   // start mid-block-0
        const uint64_t len = part_total - off - 3;      // span into the last block
        std::vector<uint8_t> ramp(static_cast<size_t>(len));
        for (size_t i = 0; i < ramp.size(); ++i)
            ramp[i] = uint8_t((i * 13 + 5) & 0xff);
        if (!store.write_kv_part_bytes(ext, layout, 0, off, len, ramp.data(), err)) {
            std::fprintf(stderr, "GPU fmt %d: write_kv_part_bytes failed: %s\n", fmt, err.c_str());
            ok = false;
        }
        std::vector<uint8_t> got(static_cast<size_t>(len));
        if (ok && !store.read_kv_part_bytes(ext, layout, 0, off, len, got.data(), err)) {
            std::fprintf(stderr, "GPU fmt %d: read_kv_part_bytes failed: %s\n", fmt, err.c_str());
            ok = false;
        }
        if (ok && got != ramp) {
            std::fprintf(stderr, "GPU fmt %d: cross-block part bytes NOT exact\n", fmt);
            ok = false;
        }
    }
    store.close();
    for (int p = 0; p < layout.n_parts; ++p) {
        if (src.parts[p])
            cudaFree(src.parts[p]);
        if (dst.parts[p])
            cudaFree(dst.parts[p]);
    }
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    std::string file;
    bool owns_file = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--file") == 0 && i + 1 < argc) {
            file = argv[++i];
        }
    }
    if (file.empty()) {
        file = temp_path("main");
        owns_file = true;
        if (file.empty()) {
            std::fprintf(stderr, "cannot create temp file\n");
            return 1;
        }
    }

    test_parse();
    test_compute();
    test_fnv1a64();
    test_foreign_file();
    test_file_backend(file);
    test_staging_option();
    const std::string role_path = temp_path("role");
    if (!role_path.empty()) {
        test_role_and_floor(role_path);
        ::unlink(role_path.c_str());
    }

    if (g_failures) {
        std::fprintf(stderr, "%d non-GPU check(s) failed\n", g_failures);
        if (owns_file)
            ::unlink(file.c_str());
        return 1;
    }
    std::printf("non-GPU checks passed\n");

    int n_gpu = 0;
    if (cudaGetDeviceCount(&n_gpu) != cudaSuccess || n_gpu == 0) {
        std::printf("no GPU present: skipping GPU round-trips (exit 77)\n");
        if (owns_file)
            ::unlink(file.c_str());
        return 77;
    }
    if (cudaSetDevice(0) != cudaSuccess) {
        std::fprintf(stderr, "cudaSetDevice(0) failed\n");
        if (owns_file)
            ::unlink(file.c_str());
        return 1;
    }

    bool gpu_ok = true;
    const int fmts[] = {strata::kernels::kKvF16, strata::kernels::kKvInt8, strata::kernels::kKvQ4,
                        strata::kernels::kKvHybrid};
    for (int fmt : fmts) {
        const std::string gp = temp_path("gpu");
        if (gp.empty()) {
            gpu_ok = false;
            break;
        }
        if (!gpu_roundtrip(fmt, gp))
            gpu_ok = false;
        ::unlink(gp.c_str());
    }
    if (owns_file)
        ::unlink(file.c_str());
    if (!gpu_ok) {
        std::fprintf(stderr, "GPU round-trip checks FAILED\n");
        return 1;
    }
    std::printf("all checks passed (4 KV formats, GPU round-trip bit-exact)\n");
    return 0;
}
