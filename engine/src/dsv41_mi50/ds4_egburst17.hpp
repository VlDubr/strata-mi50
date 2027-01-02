// Optional compact Engram growth after model placement. All cache mutations
// use the same lock as eg_issue and eg_finish. No model values are changed.
#pragma once

#include "ds4_engram_io.hpp"
#include <new>
#include <sys/mman.h>

namespace strata::ds4 {

struct EgBurst17 {
    static constexpr size_t base = (2ull << 30) / 144;
    static constexpr size_t limit = (4ull << 30) / 144;
    // Payload only. All modes keep the initial bucket mask and 2 GiB import.
    static constexpr size_t extended = (6400ull << 20) / 144;
    static_assert(extended > limit && extended <= EgRowCache::kMaxCompactSlots);
    static constexpr uint64_t grow_at = 16ull << 30;
    static constexpr uint64_t shrink_below = 14ull << 30;
    static constexpr size_t block = EgRowCache::kBlock;

    // Two 3072-token batches, two tables with 24 keys each. A partial
    // grant can round up by at most block-1 slots.
    static constexpr size_t reserve_rows = 2 * 3072 * 48;
    static bool needs(const EgRowCache& c, bool ahead) {
        return c.csize_ <= c.ccap_ && (ahead ? c.ccap_ - c.csize_ < reserve_rows : c.csize_ == c.ccap_);
    }

    static bool number(const std::string& text, uint64_t& value) {
        if (text.size() < 2 || text.back() != '\n') return false;
        value = 0;
        for (size_t i = 0; i + 1 < text.size(); ++i) {
            unsigned d = unsigned(text[i] - '0');
            if (d > 9 || value > (UINT64_MAX - d) / 10) return false;
            value = value * 10 + d;
        }
        return true;
    }

    // ram_avail(true) permits some reclaimable cache. Also enforce visible
    // v2 limits without any reclaim credit, including memory.high.
    // In a private cgroup namespace "/" may be a limited container. If the
    // counters are not exposed (e.g. the host root), keep the fixed cache.
    template<class Read>
    static uint64_t room(uint64_t available, Read read) noexcept try {
        if (!available || available == UINT64_MAX) return 0;
        const auto initial = read("/proc/self/cgroup");
        if (initial.compare(0, 4, "0::/") || initial.find('\n') != initial.size() - 1) return 0;
        std::string path = initial.substr(3, initial.size() - 4);
        if (path.find("//") != std::string::npos || (path + "/").find("/../") != std::string::npos ||
            (path + "/").find("/./") != std::string::npos) return 0;
        for (;;) {
            const auto dir = std::string("/sys/fs/cgroup") + (path == "/" ? "" : path) + "/memory.";
            uint64_t current, swapped;
            if (!number(read(dir + "current"), current) || !current || current == UINT64_MAX ||
                !number(read(dir + "swap.current"), swapped) || swapped) return 0;
            for (const char* key : {"max", "high"}) {
                const auto bound = read(dir + key);
                if (bound == "max\n") continue;
                uint64_t n;
                if (!number(bound, n) || current >= n) return 0;
                available = std::min(available, n - current);
            }
            if (path == "/") break;
            path.resize(std::max<size_t>(1, path.rfind('/')));
        }
        return read("/proc/self/cgroup") == initial ? available : 0;
    } catch (...) { return 0; }

    // Burst payloads and links get private mappings so retirement returns
    // their pages to Linux even when the ordinary heap keeps freed arenas.
    template<class T, size_t N>
    static EgRowCache::CompactBlock<T> page() {
        struct Page { T rows[N]; };
        void* p = ::mmap(nullptr, sizeof(Page), PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) throw std::bad_alloc();
        Page* data = ::new (p) Page;
        return EgRowCache::CompactBlock<T>(data->rows, {[](void* address) { ::munmap(address, sizeof(Page)); }});
    }

    // Called with the cache lock. Allocate everything before publishing a
    // grant. Never reinterpret the short final block as a full one.
    static bool grow(EgRowCache& c, bool ahead = false, size_t ceiling = limit) noexcept try {
        if (ceiling != limit && !(ahead && ceiling == extended)) return false;
        if (!c.compact_ || c.cbytes_ != 144 || c.ccap_ < base ||
            !needs(c, ahead) || c.ccap_ >= ceiling) return false;
        // Base storage is lazy. Materialize missing blocks one per turn
        // before granting any extension. Once above base, every block
        // through ccap_ exists, including unused blocks retired by trim.
        const size_t count = c.cslot_blocks_.size();
        if (count != c.cpay_blocks_.size() || count != c.cref_blocks_.size() ||
            count < (c.csize_ + block - 1) / block || count > (c.ccap_ + block - 1) / block ||
            (c.ccap_ > base && count * block != c.ccap_)) return false;
        const size_t max_blocks = (ceiling + block - 1) / block;
        c.cslot_blocks_.reserve(max_blocks);
        c.cpay_blocks_.reserve(max_blocks);
        c.cref_blocks_.reserve(max_blocks);
        auto slots = page<EgRowCache::CompactSlot, block>();
        auto pay = page<uint8_t, block * 144>();
        std::unique_ptr<uint64_t[]> refs(new uint64_t[block / 64]());
        const size_t tail = c.ccap_ % block;
        if (tail && count * block > c.ccap_) {
            // Only initialized rows of the existing short base block.
            const size_t start = c.ccap_ - tail;
            const size_t used = c.csize_ > start ? c.csize_ - start : 0;
            std::copy_n(c.cslot_blocks_.back().get(), used, slots.get());
            std::memcpy(pay.get(), c.cpay_blocks_.back().get(), used * 144);
            std::copy_n(c.cref_blocks_.back().get(), (used + 63) / 64, refs.get());
            c.cslot_blocks_.back() = std::move(slots);
            c.cpay_blocks_.back() = std::move(pay);
            c.cref_blocks_.back() = std::move(refs);
        } else {
            c.cslot_blocks_.push_back(std::move(slots));
            c.cpay_blocks_.push_back(std::move(pay));
            c.cref_blocks_.push_back(std::move(refs));
        }
        c.ccap_ = std::min(ceiling, std::max(c.ccap_, c.cslot_blocks_.size() * block));
        return true;
    } catch (...) { return false; }

    // Retire one tail block. The old bucket mask stays valid for every key.
    static size_t trim(EgRowCache& c, size_t ceiling = limit) noexcept {
        if (ceiling != limit && ceiling != extended) return 0;
        if (!c.compact_ || c.cbytes_ != 144 || c.ccap_ <= base || c.ccap_ > ceiling) return 0;
        const size_t next = std::max(base, ((c.ccap_ - 1) / block) * block);
        c.recent_restore17();   // before dropping or reusing the tail block
        const size_t before = c.csize_;
        while (c.csize_ > next) c.compact_unlink((uint32_t) --c.csize_);
        if (next % block == 0) {
            c.cslot_blocks_.pop_back();
            c.cpay_blocks_.pop_back();
            c.cref_blocks_.pop_back();
        }
        c.ccap_ = next;
        if (c.chand_ >= next) c.chand_ = 0;
        return before - c.csize_;
    }

    template<class Probe>
    static std::unique_ptr<EgBurst17> start(EgRowCache& cache, std::mutex& mu,
                                            bool model_ok, Probe probe) noexcept try {
        const char* flag = std::getenv("DS4_MI50_EGBURST17");
        const bool wide = flag && !std::strcmp(flag, "3");
        const bool ahead = wide || (flag && !std::strcmp(flag, "2"));
        const size_t ceiling = wide ? extended : limit;
        if ((!ahead && (!flag || std::strcmp(flag, "1"))) || sizeof(void*) != 8 || !model_ok || !cache.compact() ||
            cache.bytes() != 144 || cache.capacity() != base) return {};
        auto owner = std::make_unique<EgBurst17>();
        owner->worker = std::thread([self = owner.get(), &cache, &mu, probe, ahead, ceiling] {
            self->run(cache, mu, probe, ahead, ceiling);
        });
        return owner;
    } catch (...) { return {}; }

    ~EgBurst17() {
        if (!worker.joinable()) return;
        {
            std::lock_guard<std::mutex> lock(stop_mu);
            stopping = true;
        }
        wake.notify_one();
        worker.join();
        std::fprintf(stderr, "ds4 egburst17 grants=%zu peak_cap=%zu trims=%zu evicted=%zu failed=%d\n",
                     grants, peak, trims, evicted, int(failed));
    }

private:
    std::mutex stop_mu;
    std::condition_variable wake;
    std::thread worker;
    bool stopping = false, failed = false;
    size_t grants = 0, trims = 0, evicted = 0, peak = base;

    bool wait(unsigned ms) {
        std::unique_lock<std::mutex> lock(stop_mu);
        return wake.wait_for(lock, std::chrono::milliseconds(ms), [this] { return stopping; });
    }

    template<class Probe>
    void run(EgRowCache& c, std::mutex& mu, Probe probe, bool ahead, size_t ceiling) noexcept try {
        using Clock = std::chrono::steady_clock;
        auto next = Clock::time_point::min();
        unsigned delay = 500;
        uint64_t available = 0;
        while (!wait(delay)) {
            {
                std::lock_guard<std::mutex> lock(mu);
                if (c.ccap_ == base && (failed || !needs(c, ahead))) {
                    if (failed) break;
                    delay = 500;
                    next = Clock::time_point::min();
                    continue;
                }
            }
            // Never scan procfs in a model worker or under eg_cache_mu.
            if (Clock::now() >= next) {
                try { available = failed ? 0 : probe(); }
                catch (...) { available = 0; }
                if (available == UINT64_MAX) available = 0;
                next = Clock::now() + std::chrono::milliseconds(500);
            }
            delay = 500;
            std::lock_guard<std::mutex> lock(mu);
            if (available < shrink_below && c.ccap_ > base) {
                evicted += trim(c, ceiling);
                ++trims;
                // Release the cache lock between blocks. Under acute pressure
                // skip the usual inter-block sleep, still checking for Stop.
                delay = available < (8ull << 30) ? 0 : 1;
            } else if (available >= grow_at && c.ccap_ < ceiling) {
                delay = 100;
                if (!needs(c, ahead)) continue;
                // Discard a sample that expired while waiting for the cache.
                if (Clock::now() >= next) continue;
                const size_t before = c.ccap_;
                if (grow(c, ahead, ceiling)) {
                    // One block per lock. Sample expiry and Stop are checked
                    // between steps, including initial base materialization.
                    if (ahead) delay = 1;
                    if (before != c.ccap_) ++grants;
                    peak = std::max(peak, c.ccap_);
                } else {
                    failed = true;
                    available = 0;
                }
            }
        }
    } catch (...) { failed = true; }
};

}  // namespace strata::ds4
