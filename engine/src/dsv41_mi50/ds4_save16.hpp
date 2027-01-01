// A single background eviction for a prompt that can restore in place.
#pragma once

#include <cstddef>
#include <cstdint>
#include <future>
#include <new>
#include <system_error>

namespace strata::ds4::save16 {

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
