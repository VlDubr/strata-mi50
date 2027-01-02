// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.1.17).
// Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE); changes are in the git history of this file.
// src/ds4/ds4_engram_io.hpp - DeepSeek's Engram (n-gram memory) rows read off the decode's critical path.
//
// A token's Engram rows depend only on the token ids, so they are asked for as soon as the window's tokens are known
// and collected only right before the layer that adds them (layer 1's hide behind the embedding and layer 0, layer
// 14's behind layers 0-13).  The reads run on the reader's own threads, each with its own handles to the model's files
// (on Windows the ReadFile calls on one synchronous handle run one at a time), FIFO: the first Engram layer's rows
// first.  A bounded row cache (clock eviction) keeps rows already fetched: a row that recurs (the same n-gram again,
// in the prompt or later) is a copy, not a read.  The rows are the file's bytes either way, so the output is the same.
#pragma once

#include "ds4_os.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::ds4 {

inline int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

/// DS4_MI50_EG17 compact row cache: compiled in only for the experimental gfx906 HIP build and enabled by exactly "1".
inline bool eg17_requested() {
#if defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906)
    const char* v = std::getenv("DS4_MI50_EG17");
    return v != nullptr && std::strcmp(v, "1") == 0;
#else
    return false;
#endif
}

/// Compact cache selection: every Engram layer is IQ4_NL (format 2) with whole 32-value blocks, and every device is gfx906.
inline bool eg_select_compact(bool requested, bool all_gfx906, const std::vector<uint8_t>& fmt, int hd) {
    if (!requested || !all_gfx906 || fmt.empty() || hd <= 0 || hd % 32 != 0) return false;
    for (uint8_t f : fmt)
        if (f != 2) return false;
    return true;
}

/// An IQ4_NL row payload: 18 bytes a 32 values, block scales inside; 144 bytes for hd 256.
inline size_t eg_compact_row_bytes(int hd) {
    return hd > 0 && hd % 32 == 0 ? (size_t) (hd / 32) * 18 : 0;
}

/// Rows already fetched: key -> payload, at most `cap` rows, clock eviction.  Not thread-safe (the caller locks).
/// The legacy layout (`bytes` = hd + hd / 32: codes then scales) is unchanged.  The compact layout stores only the
/// format's `bytes` (IQ4_NL: 144 for hd 256, no separate scales): slots grow in blocks only as they fill, and keys
/// live in a bounded chained hash index whose bucket chunks also allocate on demand.  No index rehash, no eager
/// gigabyte allocation, full 64-bit keys (key 0 is valid), O(1) eviction unlink.
class EgRowCache {
public:
    void init(size_t cap, size_t bytes, bool compact = false) {
        reset();
        if (compact) {
            compact_ = true;
            ccap_ = std::min<size_t>(cap, kMaxCompactSlots);
            cbytes_ = bytes;
            if (ccap_ > 0 && cbytes_ > 0) {
                nbuckets_ = 1;
                while (nbuckets_ < ccap_) nbuckets_ <<= 1;
                bmask_ = nbuckets_ - 1;
                bucket_chunks_.resize((nbuckets_ + kBucketChunkSize - 1) / kBucketChunkSize);
            }
            return;
        }
        cap_ = cap;
        bytes_ = bytes;
        map_.reserve(std::min<size_t>(cap, 1u << 20));
    }
    size_t capacity() const { return compact_ ? ccap_ : cap_; }
    size_t size() const { return compact_ ? csize_ : keys_.size(); }
    bool compact() const { return compact_; }
    /// Bytes stored a row (legacy: codes plus scales; compact: the payload only).
    size_t bytes() const { return compact_ ? cbytes_ : bytes_; }
    /// The row's payload, or nullptr (a hit marks it recently used).
    const uint8_t* find(uint64_t key) {
        if (compact_) return compact_find(key);
        const auto it = map_.find(key);
        if (it == map_.end()) return nullptr;
        ref_[it->second] = 1;
        return at(it->second);
    }
    /// Room for key's payload (the caller fills it): a new slot while below capacity, else the clock's victim.
    uint8_t* put(uint64_t key) {
        if (compact_) return compact_put(key);
        if (cap_ == 0 || bytes_ == 0) return nullptr;
        const auto it = map_.find(key);
        if (it != map_.end()) return at(it->second);
        uint32_t s;
        if (keys_.size() < cap_) {
            s = (uint32_t) keys_.size();
            if (s % kBlock == 0) blocks_.emplace_back(new uint8_t[(size_t) kBlock * bytes_]);
            keys_.push_back(key);
            ref_.push_back(0);
        } else {
            while (ref_[hand_]) {   // (a second chance for rows used since the hand last passed)
                ref_[hand_] = 0;
                hand_ = (hand_ + 1) % (uint32_t) cap_;
            }
            s = hand_;
            hand_ = (hand_ + 1) % (uint32_t) cap_;
            map_.erase(keys_[s]);
            keys_[s] = key;
            ref_[s] = 0;
        }
        map_.emplace(key, s);
        return at(s);
    }
    // Two tables visit each token. Age by batches, not wall time. The hit
    // path still sets exactly one CLOCK bit. Completed intervals take that
    // bitmap out of circulation until CLOCK needs the union again.
    bool recent_start17() noexcept {
        if (!compact_ || !ccap_ || ccap_ > (4ull << 30) / 144 || !cbytes_) return false;
        if (!recent17_) recent17_.reset(new (std::nothrow) History17);
        return !!recent17_;
    }
    void recent_batch17(size_t rows) noexcept {
        if (!recent17_ || !rows) return;
        constexpr size_t period = 2 * 65536;
        if (recent17_->rows >= period) {
            recent17_->rows %= period;
            try {
                recent_rotate17();
            } catch (...) {
                // Allocation failed before any live reference bit changed.
                recent_restore17();
                recent17_.reset();
                return;
            }
        }
        recent17_->rows += std::min(rows, period);
    }
    // Called with readers stopped, never from find() or put(). Prefer recently
    // referenced entries when a bounded restart image cannot hold every row.
    // Order older entries first so that the normal clock evicts them first.
    std::vector<uint32_t> warm_slots17(size_t limit) {
        std::vector<uint32_t> slots;
        if (!compact_ || !csize_ || !limit) return slots;
        const size_t count = std::min(limit, csize_);
        slots.reserve(count);
        if (count < csize_ && recent17_ && !recent17_->past[0].empty()) {
            recent_select17(slots, count);
            return slots;
        }
        const size_t end = csize_ < ccap_ ? csize_ : chand_;
        for (int pass = 0; pass < 2 && slots.size() < count; ++pass) {
            for (size_t j = 0; j < csize_ && slots.size() < count; ++j) {
                const auto s = (uint32_t) ((end + csize_ - j - 1) % csize_);
                if (count == csize_ || cref_get(s) == (pass == 0)) slots.push_back(s);
            }
        }
        std::reverse(slots.begin(), slots.end());
        return slots;
    }
    bool warm_row17(uint32_t s, uint64_t& key, const uint8_t*& row) {
        if (!compact_ || s >= csize_) return false;
        key = cslot(s).key;
        row = cdata(s);
        return true;
    }
    static uint64_t hash_key(uint64_t key) {
        key += 0x9e3779b97f4a7c15ull;
        key = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9ull;
        key = (key ^ (key >> 27)) * 0x94d049bb133111ebull;
        return key ^ (key >> 31);
    }

private:
    friend struct EgBurst17;
#if defined(__linux__) && defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906)
    // Only the optional extension uses private mappings. Ordinary blocks
    // retain new[] ownership and move with staged warm-cache imports.
    struct Dispose {
        void (*release)(void*) = nullptr;
        template<class T> void operator()(T* p) const noexcept {
            if (release) release(p);
            else delete[] p;
        }
    };
    template<class T> using CompactBlock = std::unique_ptr<T[], Dispose>;
#else
    template<class T> using CompactBlock = std::unique_ptr<T[]>;
#endif
    static constexpr uint32_t kBlock = 4096;
    static constexpr size_t kMaxCompactSlots = (size_t) 0xfffffffeu;
    static constexpr uint32_t kNoSlot = 0xffffffffu;
    static constexpr uint32_t kBucketChunkBits = 12;
    static constexpr uint32_t kBucketChunkSize = 1u << kBucketChunkBits;
    struct CompactSlot {
        uint64_t key;
        uint32_t next, prev;
    };
    struct History17 {
        // Three preceding intervals plus a union of older references.
        // Allocate bit storage only for 4096-slot blocks containing hits.
        using Plane = std::vector<std::unique_ptr<uint64_t[]>>;
        Plane past[4];
        size_t rows = 0;
    };
    size_t recent_words17(size_t i) const {
        return (std::min<size_t>(kBlock, csize_ - i * kBlock) + 63) / 64;
    }
    void recent_rotate17() {
        auto& p = recent17_->past;
        const size_t blocks = (csize_ + kBlock - 1) / kBlock;
        History17::Plane next(blocks);
        for (size_t i = 0; i < blocks; ++i) {
            const size_t n = recent_words17(i);
            const auto* src = cref_blocks_[i].get();
            if (std::any_of(src, src + n, [](uint64_t v) { return v != 0; })) {
                next[i].reset(new uint64_t[kBlock / 64]());
                std::copy_n(src, n, next[i].get());
                // A burst trim can leave unused high bits in the last
                // physical word. Do not revive them after another grow.
                if (i + 1 == blocks && (csize_ & 63))
                    next[i][n - 1] &= (uint64_t{1} << (csize_ & 63)) - 1;
            }
        }
        p[3].resize(blocks);   // last potentially throwing operation
        for (size_t i = 0; i < p[2].size(); ++i) if (p[2][i]) {
            if (!p[3][i]) p[3][i] = std::move(p[2][i]);
            else for (size_t j = 0; j < kBlock / 64; ++j) p[3][i][j] |= p[2][i][j];
        }
        for (int age = 2; age > 0; --age) p[age] = std::move(p[age - 1]);
        p[0] = std::move(next);
        for (size_t i = 0; i < blocks; ++i)
            if (p[0][i]) std::fill_n(cref_blocks_[i].get(), recent_words17(i), uint64_t{0});
    }
    // Called before the first eviction or burst trim. No victim or slot
    // number can be recycled with references still in an older plane.
    void recent_restore17() noexcept {
        if (!recent17_ || recent17_->past[0].empty()) return;
        for (auto& plane : recent17_->past) {
            for (size_t i = 0; i < plane.size(); ++i) if (plane[i]) {
                const size_t n = recent_words17(i);
                for (size_t j = 0; j < n; ++j) cref_blocks_[i][j] |= plane[i][j];
            }
            plane.clear();
        }
    }
    void recent_select17(std::vector<uint32_t>& out, size_t count) {
        const auto& p = recent17_->past;
        // Current hits, previous three batches of 64K tokens, older hits,
        // then cold slots. Within a tier prefer higher physical slots.
        for (int age = 0; age < 6 && out.size() < count; ++age) {
            for (size_t w = (csize_ + 63) / 64; w-- && out.size() < count;) {
                const size_t i = w / (kBlock / 64), j = w % (kBlock / 64);
                uint64_t bits = cref_blocks_[i][j], newer = 0;
                for (int a = 0; a < age; ++a) {
                    newer |= bits;
                    bits = a == 4 ? ~uint64_t{0} :
                           (i < p[a].size() && p[a][i] ? p[a][i][j] : 0);
                }
                bits &= ~newer;
                if (!bits) continue;
                for (int bit = 63; bit >= 0 && out.size() < count; --bit) {
                    const size_t s = w * 64 + bit;
                    if ((bits & (uint64_t{1} << bit)) && s < csize_) out.push_back((uint32_t) s);
                }
            }
        }
        std::reverse(out.begin(), out.end());
    }
    void reset() {
        recent17_.reset();
        cap_ = bytes_ = 0;
        hand_ = 0;
        keys_.clear();
        ref_.clear();
        blocks_.clear();
        std::unordered_map<uint64_t, uint32_t>().swap(map_);
        compact_ = false;
        ccap_ = cbytes_ = csize_ = 0;
        chand_ = 0;
        nbuckets_ = 0;
        bmask_ = 0;
        bucket_chunks_.clear();
        cslot_blocks_.clear();
        cpay_blocks_.clear();
        cref_blocks_.clear();
    }
    uint8_t* at(uint32_t s) { return blocks_[s / kBlock].get() + (size_t) (s % kBlock) * bytes_; }
    CompactSlot& cslot(uint32_t s) { return cslot_blocks_[s / kBlock][s % kBlock]; }
    uint8_t* cdata(uint32_t s) { return cpay_blocks_[s / kBlock].get() + (size_t) (s % kBlock) * cbytes_; }
    uint64_t& cref_word(uint32_t s) { return cref_blocks_[s / kBlock][(s % kBlock) / 64]; }
    bool cref_get(uint32_t s) { return (cref_word(s) >> (s & 63)) & 1; }
    void cref_set(uint32_t s) { cref_word(s) |= 1ull << (s & 63); }
    void cref_clr(uint32_t s) { cref_word(s) &= ~(1ull << (s & 63)); }
    uint32_t bucket_head(uint32_t b) const {
        const size_t ci = (size_t) b >> kBucketChunkBits;
        if (!bucket_chunks_[ci]) return kNoSlot;
        return bucket_chunks_[ci][b & (kBucketChunkSize - 1)];
    }
    uint32_t& bucket_head_for_insert(uint32_t b) {
        const size_t ci = (size_t) b >> kBucketChunkBits;
        if (!bucket_chunks_[ci]) {
            const size_t base = ci << kBucketChunkBits;
            const size_t n = std::min<size_t>(kBucketChunkSize, nbuckets_ - base);
            std::unique_ptr<uint32_t[]> p(new uint32_t[n]);
            std::fill_n(p.get(), n, kNoSlot);
            bucket_chunks_[ci] = std::move(p);
        }
        return bucket_chunks_[ci][b & (kBucketChunkSize - 1)];
    }
    const uint8_t* compact_find(uint64_t key) {
        if (csize_ == 0 || cbytes_ == 0) return nullptr;
        const uint64_t h = hash_key(key);
        for (uint32_t s = bucket_head((uint32_t) (h & bmask_)); s != kNoSlot; s = cslot(s).next)
            if (cslot(s).key == key) {
                cref_set(s);
                return cdata(s);
            }
        return nullptr;
    }
    void compact_unlink(uint32_t s) noexcept {
        const CompactSlot& old = cslot(s);
        if (old.prev != kNoSlot) cslot(old.prev).next = old.next;
        else {
            // A linked entry always has an existing bucket chunk.
            const uint32_t b = (uint32_t) (hash_key(old.key) & bmask_);
            bucket_chunks_[b >> kBucketChunkBits][b & (kBucketChunkSize - 1)] = old.next;
        }
        if (old.next != kNoSlot) cslot(old.next).prev = old.prev;
    }
    uint8_t* compact_put(uint64_t key) {
        if (ccap_ == 0 || cbytes_ == 0) return nullptr;
        const uint64_t h = hash_key(key);
        const uint32_t b = (uint32_t) (h & bmask_);
        if (csize_ > 0)
            for (uint32_t s = bucket_head(b); s != kNoSlot; s = cslot(s).next)
                if (cslot(s).key == key) return cdata(s);
        uint32_t s;
        if (csize_ < ccap_) {
            s = (uint32_t) csize_;
            if ((size_t) s % kBlock == 0 && s / kBlock == cslot_blocks_.size()) {
                const size_t n = std::min<size_t>(kBlock, ccap_ - (size_t) s);
                cslot_blocks_.emplace_back(new CompactSlot[n]);
                cpay_blocks_.emplace_back(new uint8_t[n * cbytes_]);
                cref_blocks_.emplace_back(new uint64_t[(n + 63) / 64]());
            }
            ++csize_;
        } else {
            if (recent17_) recent_restore17();
            while (cref_get((uint32_t) chand_)) {
                cref_clr((uint32_t) chand_);
                chand_ = (uint32_t) ((uint32_t) chand_ + 1 == ccap_ ? 0 : chand_ + 1);
            }
            s = (uint32_t) chand_;
            chand_ = (uint32_t) ((uint32_t) chand_ + 1 == ccap_ ? 0 : chand_ + 1);
            compact_unlink(s);
        }
        CompactSlot& e = cslot(s);
        uint32_t& head = bucket_head_for_insert(b);
        const uint32_t next = head;
        e.key = key;
        e.prev = kNoSlot;
        e.next = next;
        cref_clr(s);
        head = s;
        if (next != kNoSlot) cslot(next).prev = s;
        return cdata(s);
    }
    size_t cap_ = 0, bytes_ = 0;
    uint32_t hand_ = 0;
    std::unordered_map<uint64_t, uint32_t> map_;
    std::vector<uint64_t> keys_;
    std::vector<uint8_t> ref_;
    std::vector<std::unique_ptr<uint8_t[]>> blocks_;
    bool compact_ = false;
    size_t ccap_ = 0, cbytes_ = 0, csize_ = 0;
    uint32_t chand_ = 0;
    size_t nbuckets_ = 0;
    uint64_t bmask_ = 0;
    std::vector<std::unique_ptr<uint32_t[]>> bucket_chunks_;
    std::vector<CompactBlock<CompactSlot>> cslot_blocks_;
    std::vector<CompactBlock<uint8_t>> cpay_blocks_;
    std::vector<std::unique_ptr<uint64_t[]>> cref_blocks_;
    std::unique_ptr<History17> recent17_;
};

/// One row to fetch: its bytes to dst, its scales to scales.  mx8: n bytes at off of a file, [scale, 32 codes] blocks
/// (a GGUF's MXFP8 row); else n row bytes at off and n2 scale bytes at off2 of file2 (two reads; n2 0: none - a GGUF's
/// Q6_K or IQ4_NL row, their scales inside their n bytes: 210 a 256 values, 18 a 32).
struct EgRead {
    int file = -1;
    uint64_t off = 0;
    uint32_t n = 0;
    uint8_t* dst = nullptr;
    uint8_t* scales = nullptr;
    bool mx8 = false;
    int file2 = -1;
    uint64_t off2 = 0;
    uint32_t n2 = 0;
    uint64_t key = 0;
};

/// A batch of rows (one Engram layer of a window): reads, the other places a row read once goes, and its state.
struct EgBatch {
    std::vector<EgRead> reads;
    std::vector<std::pair<int, std::pair<uint8_t*, uint8_t*>>> dups;   // read i -> another (codes, scales)
    std::vector<uint8_t> ok;                                            // per read: 1 read whole
    std::atomic<int> left{0};                                           // reads not yet done
    std::atomic<int> post{0};                                           // 0 pending, 1 finishing, 2 finished
    int64_t t0 = 0;                                                     // submitted (now_ns())
    std::atomic<int64_t> t1{0};                                         // the last read done
    bool live = false;                                                  // submitted and not yet finished
    void clear() {
        reads.clear();
        dups.clear();
        ok.clear();
        left.store(0);
        post.store(0);
        live = false;
    }
};

// Large reader pools hide storage latency. Waking a worker per row for
// tiny batches can take longer than the reads when pages are resident.
inline int eg_wake_limit17(int threads) {
#if defined(__linux__) && defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906)
    if (threads >= 32) {
        const char* v = std::getenv("DS4_MI50_EGWAKE17");
        if (v && (!std::strcmp(v, "4") || !std::strcmp(v, "8") ||
                  !std::strcmp(v, "12") || !std::strcmp(v, "16"))) return std::atoi(v);
    }
#else
    (void) threads;
#endif
    return 0;
}

inline int eg_read_step17(int n, int threads, int wake_limit) {
    if (wake_limit && n > 0 && n <= 256) return 1 + (n - 1) / wake_limit;
    return std::max(1, std::min(32, n / (threads * 4)));
}

/// The reader's threads: each read on whichever is free, in submission order, with that thread's own file handles.
class EgReader {
public:
    ~EgReader() { stop(); }
    /// direct[i]: file i read unbuffered (Windows, a file nothing maps: os::open_unbuffered), else buffered
    void start(const std::vector<std::string>& paths, int threads, std::vector<char> direct = {}) {
        paths_ = paths;
        direct_ = std::move(direct);
        wake_limit17_ = eg_wake_limit17(threads);
        for (int i = 0; i < threads; ++i) th_.emplace_back([this] { loop(); });
    }
    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        for (auto& t : th_) t.join();
        th_.clear();
        if (check_n_.load() > 0)
            std::fprintf(stderr, "ds4 Engram check (DS4_EG_CHECK): %lld rows read unbuffered, %lld differed from a buffered read\n",
                         (long long) check_n_.load(), (long long) check_bad_.load());
    }
    int threads() const { return (int) th_.size(); }
    void submit(EgBatch& b) {
        b.ok.assign(b.reads.size(), 0);
        b.post.store(0);
        b.t0 = now_ns();
        b.t1.store(b.t0);
        b.live = true;
        b.left.store((int) b.reads.size(), std::memory_order_release);
        const int n = (int) b.reads.size();
        if (n == 0) return;
        // The small-batch limit changes job size only. Every job is still
        // enqueued before notification, and wait counts completed rows.
        const int step = eg_read_step17(n, threads(), wake_limit17_);
        int jobs = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (int i = 0; i < n; i += step, ++jobs) q_.push_back({&b, i, std::min(n, i + step)});
        }
        if (jobs >= (int) th_.size()) cv_.notify_all();
        else
            for (int i = 0; i < jobs; ++i) cv_.notify_one();
    }
    /// Until every read of b is done.
    void wait(EgBatch& b) {
        if (b.left.load(std::memory_order_acquire) == 0) return;
        std::unique_lock<std::mutex> lk(done_mu_);
        done_cv_.wait(lk, [&] { return b.left.load(std::memory_order_acquire) == 0; });
    }

private:
    void loop() {
        std::vector<os::fd_t> fds(paths_.size(), os::kBadFd);   // this thread's own handles, opened on first use
        std::vector<os::fd_t> ufds(paths_.size(), os::kBadFd);  // (and its unbuffered ones)
        std::vector<uint8_t> buf, abuf(3 * os::kDirectAlign);
        uint8_t* al = abuf.data() + (os::kDirectAlign - (uintptr_t) abuf.data() % os::kDirectAlign) % os::kDirectAlign;
        for (;;) {
            Job job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return quit_ || !q_.empty(); });
                if (quit_ && q_.empty()) break;
                job = q_.front();
                q_.pop_front();
            }
            EgBatch& b = *job.b;
            for (int i = job.i0; i < job.i1; ++i) b.ok[(size_t) i] = read(fds, ufds, al, b.reads[(size_t) i], buf) ? 1 : 0;
            const int64_t t = now_ns();
            for (int64_t prev = b.t1.load(); t > prev && !b.t1.compare_exchange_weak(prev, t);) {
            }
            if (b.left.fetch_sub(job.i1 - job.i0, std::memory_order_acq_rel) == job.i1 - job.i0) {   // (b is the waiter's again)
                std::lock_guard<std::mutex> lk(done_mu_);
                done_cv_.notify_all();
            }
        }
        for (os::fd_t f : fds) os::close_fd(f);
        for (os::fd_t f : ufds) os::close_fd(f);
    }
    bool read(std::vector<os::fd_t>& fds, std::vector<os::fd_t>& ufds, uint8_t* al, const EgRead& r,
              std::vector<uint8_t>& buf) {
        if ((r.mx8 || r.n2 == 0) && r.file >= 0 && (size_t) r.file < direct_.size() && direct_[(size_t) r.file] &&
            os::direct_span(r.off, r.n) <= 2 * os::kDirectAlign) {
            os::fd_t& u = ufds[(size_t) r.file];
            if (u == os::kBadFd) u = os::open_unbuffered(paths_[(size_t) r.file]);
            if (u != os::kBadFd && os::pread_unbuffered(u, al, r.n, r.off)) {
                const uint8_t* src = al + r.off % os::kDirectAlign;
                static const bool check = std::getenv("DS4_EG_CHECK") != nullptr;   // (each row read buffered too)
                if (check) {
                    std::vector<uint8_t> ref(r.n);
                    os::fd_t& f2 = fds[(size_t) r.file];
                    if (f2 == os::kBadFd) f2 = os::open_ro(paths_[(size_t) r.file]);
                    const bool ok = f2 != os::kBadFd && os::pread_full(f2, ref.data(), r.n, r.off);
                    if (!ok || std::memcmp(ref.data(), src, r.n) != 0) ++check_bad_;
                    ++check_n_;
                }
                if (!r.mx8) {   // (a GGUF's Q6_K / IQ4_NL row: its bytes as they are, the scales inside)
                    std::memcpy(r.dst, src, r.n);
                    return true;
                }
                for (uint32_t k = 0; k < r.n / 33; ++k) {   // [scale, 32 codes] -> codes | scales
                    r.scales[k] = src[(size_t) k * 33];
                    std::memcpy(r.dst + (size_t) k * 32, src + (size_t) k * 33 + 1, 32);
                }
                return true;
            }   // (else buffered, below)
        }
        auto fd = [&](int file) {
            if (file < 0 || file >= (int) fds.size()) return os::kBadFd;
            if (fds[(size_t) file] == os::kBadFd) fds[(size_t) file] = os::open_ro(paths_[(size_t) file]);
            return fds[(size_t) file];
        };
        const os::fd_t f = fd(r.file);
        if (f == os::kBadFd) return false;
        if (!r.mx8) {
            if (!os::pread_full(f, r.dst, r.n, r.off)) return false;
            if (r.n2 == 0) return true;
            const os::fd_t f2 = fd(r.file2);
            return f2 != os::kBadFd && os::pread_full(f2, r.scales, r.n2, r.off2);
        }
        buf.resize(r.n);
        if (!os::pread_full(f, buf.data(), r.n, r.off)) return false;
        for (uint32_t k = 0; k < r.n / 33; ++k) {   // [scale, 32 codes] -> codes | scales
            r.scales[k] = buf[(size_t) k * 33];
            std::memcpy(r.dst + (size_t) k * 32, buf.data() + (size_t) k * 33 + 1, 32);
        }
        return true;
    }

    std::vector<std::string> paths_;
    std::vector<char> direct_;
    int wake_limit17_ = 0;

public:
    std::atomic<int64_t> check_n_{0}, check_bad_{0};   // (DS4_EG_CHECK: rows compared, rows that differed)
    std::vector<std::thread> th_;
    std::mutex mu_;
    std::condition_variable cv_;
    struct Job {
        EgBatch* b = nullptr;
        int i0 = 0, i1 = 0;   // reads [i0, i1)
    };
    std::deque<Job> q_;
    bool quit_ = false;
    std::mutex done_mu_;
    std::condition_variable done_cv_;
};

}  // namespace strata::ds4
