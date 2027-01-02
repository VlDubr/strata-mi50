// A bounded selection for the optional SSD startup read cache. The normal
// metadata, store, model, extent, overlap and payload checks remain authoritative.
#pragma once

#include "ds4_slot_ram17.hpp"

#include <algorithm>
#include <map>
#include <set>

namespace strata::ds4::slot_ram17 {

inline Key ssd_key(const std::string& path, const slotmeta::Ssd& sd, const std::vector<int32_t>& tokens) {
    return {path, true, sd, {}, tokens.size(), token_hash(tokens)};
}

// A replay can produce the same serialized checkpoint again after restoring
// a shorter prefix. A token match alone does not prove that the bytes match.
// The store is exclusively owned by this process and slot_drop invalidates
// the cache before an extent may be reused. Recheck the durable record too.
template <typename Slot, typename ReadMeta>
inline bool redundant(Cache& cache, const Slot& old, const std::vector<int32_t>& tokens,
                      const std::vector<int64_t>& checks, const std::vector<uint8_t>& payload,
                      const ReadMeta& read_meta) {
    if (old.data || !old.ssd.used() || old.path.size() < 4 || old.bytes != payload.size() ||
        old.tokens != tokens || old.cks != checks || payload.empty()) return false;
    const auto hit = cache.find(ssd_key(old.path, old.ssd, tokens));
    if (!hit || *hit != payload) return false;
    slotmeta::Ssd durable{};
    std::vector<int32_t> t;
    std::vector<int64_t> c;
    uint64_t n = 0;
    return read_meta(old.path.substr(0, old.path.size() - 4) + ".meta", t, n, c, &durable) &&
           n == payload.size() && t == tokens && c == checks && ssd_equal(durable, old.ssd);
}

class WarmPlan {
    // Limit a single speculative allocation even with an unusually large
    // configured cache. A larger snapshot can still enter on normal restore.
    static constexpr uint64_t kMaxSingle = uint64_t(512) << 20;
    std::map<std::string, slotmeta::Ssd> chosen_;
    uint64_t remaining_ = 0;
    std::map<std::string, slotmeta::Ssd> cold_;
public:
    using Buffer = std::shared_ptr<std::vector<uint8_t>>;

    // Only stat directory entries and peek at the fixed-size SSD trailers of
    // the most recent ones. Never reorder the store's original validation scan
    // or issue an additional payload read. A missed candidate simply stays cold.
    void select(const std::filesystem::path& dir, const Cache& cache, const std::string& uuid,
                uint8_t transport, const char* enable) {
        namespace fs = std::filesystem;
        chosen_.clear();
        remaining_ = 0;
        cold_.clear();
        if (!cache.enabled() || !enable || std::strcmp(enable, "1")) return;
        try {
            std::set<std::pair<fs::file_time_type, std::string>> latest;
            std::error_code ec;
            for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
                const auto& path = it->path();
                const auto name = path.filename().string();
                if (name.size() <= 10 || name.rfind("slot-", 0) || path.extension() != ".meta") continue;
                std::error_code se;
                if (!it->is_regular_file(se) || se) continue;
                const auto stamp = it->last_write_time(se);
                if (se) continue;
                latest.emplace(stamp, path.string());
                if (latest.size() > cache.max_entries()) latest.erase(latest.begin());
            }
            uint64_t budget = cache.budget_bytes();
            for (auto it = latest.rbegin(); it != latest.rend() && budget; ++it) {
                slotmeta::Ssd s{};
                if (!slotmeta::peek_ssd_meta(it->second, s) || s.transport != transport ||
                    uuid != s.uuid || !s.blob_bytes || s.blob_bytes > std::min(budget, kMaxSingle)) continue;
                chosen_.emplace(it->second, s);
                budget -= s.blob_bytes;
            }
            remaining_ = cache.budget_bytes();
        } catch (const std::bad_alloc&) {
            chosen_.clear();
        }
    }

    // A speculative trailer pass must not let an unchecked record hide an
    // overlapping good one. Require room for a copy of the largest snapshot.
    // The full scan still owns identity, age, pinning and all cleanup.
    bool plan_cold(const std::filesystem::path& dir, const std::string& uuid,
                   uint8_t transport, uint64_t pages) {
        namespace fs = std::filesystem;
        cold_.clear();
        if (chosen_.empty() || !pages) return false;
        try {
            std::map<std::string, slotmeta::Ssd> candidates;
            std::vector<std::pair<uint64_t, uint64_t>> ranges;
            std::error_code ec;
            uint64_t largest = 0;
            for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
                const auto& path = it->path();
                const auto name = path.filename().string();
                if (name.size() <= 10 || name.rfind("slot-", 0) || path.extension() != ".meta") continue;
                slotmeta::Ssd sd{};
                if (!fs::is_regular_file(it->symlink_status(ec)) || ec ||
                    !slotmeta::peek_ssd_meta(path.string(), sd)) return false;
                if (sd.transport != transport || uuid != sd.uuid) continue;
                if (sd.first_page >= pages || sd.page_count > pages - sd.first_page) return false;
                ranges.emplace_back(sd.first_page, sd.first_page + sd.page_count);
                largest = std::max(largest, sd.page_count);
                if (!chosen_.count(path.string())) candidates.emplace(path.string(), sd);
            }
            if (ec || candidates.empty()) return false;
            std::sort(ranges.begin(), ranges.end());
            uint64_t next = 0, gap = 0;
            for (const auto& range : ranges) {
                if (range.first < next) return false;
                gap = std::max(gap, range.first - next);
                next = range.second;
            }
            if (std::max(gap, pages - next) < std::max(largest, pages / 16)) return false;
            cold_.swap(candidates);
            return true;
        } catch (const std::bad_alloc&) {
            return false;
        }
    }

    bool deferred(const std::string& path, const slotmeta::Ssd& sd) const {
        const auto it = cold_.find(path);
        return it != cold_.end() && ssd_equal(it->second, sd);
    }

    // Only called after a fully decoded record has passed the live store's
    // bounds checks. Reserve once so appending each verified page cannot grow
    // the vector. Consume each grant at most once even on a failed checksum.
    Buffer start(const std::string& meta, const slotmeta::Ssd& s) {
        if (!remaining_) return {};
        const auto it = chosen_.find(meta);
        if (it == chosen_.end() || !ssd_equal(it->second, s) || s.blob_bytes > remaining_) return {};
        chosen_.erase(it);
        try {
            auto out = std::make_shared<std::vector<uint8_t>>();
            out->reserve((size_t) s.blob_bytes);
            if (out->capacity() > remaining_) return {};
            remaining_ -= out->capacity();
            return out;
        } catch (const std::bad_alloc&) {
            return {};
        }
    }
};

}  // namespace strata::ds4::slot_ram17
