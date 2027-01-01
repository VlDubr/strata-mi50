// Opt-in LRU byte-bounded RAM cache for clean snapshots previously read and
// validated from storage (SSD store or plain .bin folder). Default OFF (0).
#pragma once

#include "ds4_slotmeta.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <list>
#include <memory>
#include <new>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <sys/stat.h>
#endif

namespace strata::ds4::slot_ram17 {

inline constexpr size_t kDefaultMaxEntries = 256;

// Limit clean snapshot RAM independently of dirty slots. 0 or unset disables
// the cache. Reject partial numbers and overflow rather than wrapping the cap.
inline uint64_t read_budget(const char* value) {
    if (!value || *value < '0' || *value > '9') return 0;
    char* end = nullptr;
    const auto mib = std::strtoull(value, &end, 10);
    return *end == 0 && mib <= (UINT64_MAX >> 20) ? (uint64_t) mib << 20 : 0;
}

inline uint64_t token_hash(const std::vector<int32_t>& tokens) {
    uint64_t h = 14695981039346656037ull;
    for (int32_t tok : tokens) {
        uint32_t v = (uint32_t) tok;
        for (int i = 0; i < 4; ++i) {
            h ^= (v & 0xffu);
            h *= 1099511628211ull;
            v >>= 8;
        }
    }
    return h;
}

struct FileSig {
    bool valid = false;
    uint64_t dev = 0;
    uint64_t ino = 0;
    uint64_t size = 0;
    int64_t mtime_sec = 0;
    int64_t mtime_nsec = 0;
    int64_t ctime_sec = 0;
    int64_t ctime_nsec = 0;

    bool operator==(const FileSig& o) const {
        return valid && o.valid &&
               dev == o.dev && ino == o.ino && size == o.size &&
               mtime_sec == o.mtime_sec && mtime_nsec == o.mtime_nsec &&
               ctime_sec == o.ctime_sec && ctime_nsec == o.ctime_nsec;
    }
    bool operator!=(const FileSig& o) const { return !(*this == o); }
};

inline FileSig stat_file(const std::string& path) {
    FileSig out;
    if (path.empty()) return out;
#if !defined(_WIN32)
    struct stat st;
    if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) return out;
    out.valid = true;
    out.dev = (uint64_t) st.st_dev;
    out.ino = (uint64_t) st.st_ino;
    out.size = (uint64_t) st.st_size;
#if defined(__APPLE__)
    out.mtime_sec = (int64_t) st.st_mtimespec.tv_sec;
    out.mtime_nsec = (int64_t) st.st_mtimespec.tv_nsec;
    out.ctime_sec = (int64_t) st.st_ctimespec.tv_sec;
    out.ctime_nsec = (int64_t) st.st_ctimespec.tv_nsec;
#else
    out.mtime_sec = (int64_t) st.st_mtim.tv_sec;
    out.mtime_nsec = (int64_t) st.st_mtim.tv_nsec;
    out.ctime_sec = (int64_t) st.st_ctim.tv_sec;
    out.ctime_nsec = (int64_t) st.st_ctim.tv_nsec;
#endif
#else
    std::error_code ec;
    const std::filesystem::path p(path);
    if (!std::filesystem::is_regular_file(p, ec) || ec) return out;
    const auto sz = std::filesystem::file_size(p, ec);
    if (ec || sz == 0) return out;
    const auto mt = std::filesystem::last_write_time(p, ec);
    if (ec) return out;
    out.valid = true;
    out.size = (uint64_t) sz;
    out.mtime_sec = (int64_t) mt.time_since_epoch().count();
#endif
    return out;
}

inline bool ssd_equal(const slotmeta::Ssd& a, const slotmeta::Ssd& b) {
    return a.first_page == b.first_page &&
           a.page_count == b.page_count &&
           a.blob_bytes == b.blob_bytes &&
           a.checksum == b.checksum &&
           a.transport == b.transport &&
           std::strncmp(a.uuid, b.uuid, slotmeta::kUuidLen) == 0;
}

inline bool extents_overlap(uint64_t a_first, uint64_t a_count, uint64_t b_first, uint64_t b_count) {
    if (a_count == 0 || b_count == 0) return false;
    const uint64_t a_last = a_first <= UINT64_MAX - (a_count - 1) ? a_first + (a_count - 1) : UINT64_MAX;
    const uint64_t b_last = b_first <= UINT64_MAX - (b_count - 1) ? b_first + (b_count - 1) : UINT64_MAX;
    return a_first <= b_last && b_first <= a_last;
}

struct Key {
    std::string path;
    bool is_ssd = false;
    slotmeta::Ssd ssd{};
    FileSig file_sig{};
    size_t whole_len = 0;
    uint64_t tokens_hash = 0;
};

inline bool key_matches(const Key& a, const Key& b) {
    if (a.path != b.path || a.is_ssd != b.is_ssd ||
        a.whole_len != b.whole_len || a.tokens_hash != b.tokens_hash)
        return false;
    if (a.is_ssd) return ssd_equal(a.ssd, b.ssd);
    return a.file_sig == b.file_sig;
}

struct Stats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t inserts = 0;
    uint64_t evictions = 0;
    uint64_t invalidations = 0;
    uint64_t bypassed = 0;
};

// Single-owner (engine thread) LRU cache. While save16's Spill worker owns the
// slot list, the worker may call invalidate_* via slot_drop; the engine thread
// always calls spill.drain() before touching the cache again.
class Cache {
    struct Entry {
        Key key;
        uint64_t bytes = 0;
        std::shared_ptr<const std::vector<uint8_t>> data;
    };

    uint64_t max_bytes_ = 0;
    size_t max_entries_ = 0;
    uint64_t used_bytes_ = 0;
    std::list<Entry> lru_;
    std::unordered_map<std::string, std::list<Entry>::iterator> index_;
    Stats stats_;

    void erase_it(std::unordered_map<std::string, std::list<Entry>::iterator>::iterator it) {
        used_bytes_ -= it->second->bytes;
        lru_.erase(it->second);
        index_.erase(it);
    }

    void evict_lru() {
        if (lru_.empty()) return;
        const auto back = std::prev(lru_.end());
        used_bytes_ -= back->bytes;
        index_.erase(back->key.path);
        lru_.erase(back);
        ++stats_.evictions;
    }

public:
    explicit Cache(uint64_t max_bytes = 0, size_t max_entries = kDefaultMaxEntries)
        : max_bytes_(max_bytes), max_entries_(max_bytes ? max_entries : 0) {}

    bool enabled() const { return max_bytes_ > 0 && max_entries_ > 0; }
    uint64_t budget_bytes() const { return max_bytes_; }
    uint64_t used_bytes() const { return used_bytes_; }
    size_t max_entries() const { return max_entries_; }
    size_t size() const { return lru_.size(); }
    const Stats& stats() const { return stats_; }

    void clear() {
        index_.clear();
        lru_.clear();
        used_bytes_ = 0;
    }

    void invalidate_path(const std::string& path) {
        if (path.empty() || index_.empty()) return;
        const auto it = index_.find(path);
        if (it == index_.end()) return;
        erase_it(it);
        ++stats_.invalidations;
    }

    void invalidate_ssd(const std::string& path, uint64_t first_page, uint64_t page_count) {
        invalidate_path(path);
        if (lru_.empty() || page_count == 0) return;
        for (auto it = lru_.begin(); it != lru_.end(); ) {
            if (it->key.is_ssd &&
                extents_overlap(it->key.ssd.first_page, it->key.ssd.page_count, first_page, page_count)) {
                used_bytes_ -= it->bytes;
                index_.erase(it->key.path);
                it = lru_.erase(it);
                ++stats_.invalidations;
            } else {
                ++it;
            }
        }
    }

    std::shared_ptr<const std::vector<uint8_t>> find(const Key& key) {
        if (!enabled() || key.path.empty()) return nullptr;
        const auto it = index_.find(key.path);
        if (it == index_.end()) {
            ++stats_.misses;
            return nullptr;
        }
        const Entry& e = *it->second;
        const bool valid_key = key.is_ssd ? (key.ssd.used() && key.ssd.page_count > 0 &&
                                             e.data && e.data->size() == key.ssd.blob_bytes)
                                          : (key.file_sig.valid && e.data && e.data->size() == key.file_sig.size);
        if (!valid_key || e.bytes != e.data->capacity() || !key_matches(e.key, key)) {
            erase_it(it);
            ++stats_.invalidations;
            ++stats_.misses;
            return nullptr;
        }
        lru_.splice(lru_.begin(), lru_, it->second);
        ++stats_.hits;
        return it->second->data;
    }

    bool put(const Key& key, std::shared_ptr<const std::vector<uint8_t>> data) {
        if (!enabled() || key.path.empty() || !data || data->empty()) return false;
        // The store may return a padded allocation trimmed to its logical
        // length. Charge the allocation, but check the logical payload size.
        const uint64_t bytes = (uint64_t) data->capacity();
        const bool valid_meta = key.is_ssd
            ? (key.ssd.used() && key.ssd.page_count > 0 && key.ssd.blob_bytes == data->size())
            : (key.file_sig.valid && key.file_sig.size == data->size());
        if (!valid_meta) {
            if (key.is_ssd)
                invalidate_ssd(key.path, key.ssd.first_page, key.ssd.page_count);
            else
                invalidate_path(key.path);
            return false;
        }
        // Replacing an entry always clears the prior copy, even if the new one
        // exceeds the budget and bypasses the cache.
        if (key.is_ssd)
            invalidate_ssd(key.path, key.ssd.first_page, key.ssd.page_count);
        else
            invalidate_path(key.path);
        if (bytes > max_bytes_) {
            ++stats_.bypassed;
            return false;
        }
        while (lru_.size() >= max_entries_ || bytes > max_bytes_ - used_bytes_)
            evict_lru();
        try {
            lru_.push_front(Entry{key, bytes, std::move(data)});
        } catch (const std::bad_alloc&) {
            return false;
        }
        const auto lit = lru_.begin();
        try {
            index_.emplace(lit->key.path, lit);
        } catch (const std::bad_alloc&) {
            lru_.pop_front();
            return false;
        }
        used_bytes_ += bytes;
        ++stats_.inserts;
        return true;
    }
};

}  // namespace strata::ds4::slot_ram17
