// A single background eviction for a prompt that can restore in place.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <future>
#include <new>
#include <system_error>

namespace strata::ds4::save16 {

// Limit the payload that must be written at QUIT, independently of the
// number of short chats that may stay resident. 0 or unset keeps count-only
// eviction. Reject partial numbers and overflow rather than wrapping the cap.
inline uint64_t dirty_budget(const char* value) {
    if (!value || *value < '0' || *value > '9') return 0;
    char* end = nullptr;
    const auto mib = std::strtoull(value, &end, 10);
    return *end == 0 && mib <= (UINT64_MAX >> 20) ? (uint64_t) mib << 20 : 0;
}

struct Pressure {
    size_t victim = SIZE_MAX;
    bool last = false;
};

// Called only by the owner of the list. A spill consumes its victim even
// on error and may reorder the list. Rescan before choosing another one.
template<class Slots>
Pressure pressure(const Slots& slots, int count, uint64_t budget) {
    int ram = 0;
    uint64_t bytes = 0;
    size_t lru = SIZE_MAX;
    for (size_t i = 0; i < slots.size(); ++i) {
        const auto& s = slots[i];
        if (!s.data) continue;
        // A single oversized snapshot should bypass RAM without first
        // flushing the whole working set.
        if (budget && s.bytes > budget) return {i, false};
        bytes += s.bytes;
        ++ram;
        if (lru == SIZE_MAX || s.used < slots[lru].used) lru = i;
    }
    if (lru == SIZE_MAX || (ram <= count && (!budget || bytes <= budget))) return {};
    return {lru, ram - 1 <= count && (!budget || bytes - slots[lru].bytes <= budget)};
}

inline bool replay(bool enabled, bool text, size_t size, size_t common, int64_t restorable) {
    return enabled && text && size > 1 && common == size &&
           restorable >= 0 && static_cast<size_t>(restorable) == size - 1;
}

// Only the engine thread uses this handle. While a write is outstanding,
// the worker has exclusive use of the slots and their backing store.
// Declare this after everything the writer captures. A launch::async
// future also joins on destruction if the engine unwinds unexpectedly.
class Spill {
    long long owner_ = -1;
    std::future<bool> task_;
public:
    template<class Write>
    bool start(long long owner, size_t victim, const Write& write) {
        if (owner < 0 || task_.valid()) return false;
        try {
            task_ = std::async(std::launch::async, write, victim);
        } catch (const std::system_error&) {
            return false;   // worker could not start, use the synchronous path
        } catch (const std::bad_alloc&) {
            return false;
        }
        owner_ = owner;
        return true;
    }

    void drain() {
        // The writer consumes the victim on success or failure. Never retry
        // its old index. Unexpected worker exceptions propagate here.
        if (task_.valid()) (void) task_.get();
    }

    void finish(long long owner) {
        if (owner == owner_) drain();
    }
};

}  // namespace strata::ds4::save16
