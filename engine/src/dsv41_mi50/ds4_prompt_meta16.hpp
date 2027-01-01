// MI50 prompt flow. Compact the complete layer once, then let each
// original compute batch address its slice of the same device buffer.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::ds4::prompt {

// Keep an exact copy of the last virtual-slot permutation sent to this
// layer's device. The first chunk of every run always uploads its map.
inline bool same_slots(const std::vector<int>& prior, const int* slots, int count) {
    return prior.size() == (size_t) count && std::equal(prior.begin(), prior.end(), slots);
}

struct LayerMeta {
    size_t words = 0, pointer_offset = 0;

    // Items in stream order have increasing virtual slots. Skipped slots
    // have no picks. Validate that invariant before sharing the boundary
    // between adjacent batches. Non-contiguous layouts use the old path.
    template<class ItemAt>
    bool pack(int* dst, size_t capacity, const std::vector<int>& bounds, size_t begin,
              size_t count, const uint8_t* ring, size_t length, size_t stride, ItemAt item) {
        static_assert(sizeof(const uint8_t*) == 2 * sizeof(int));
        words = pointer_offset = 0;
        if (!count || count >= bounds.size() || !length || !stride) return false;
        const size_t off = (count + 2) & ~size_t(1);
        if (off + 2 * count > capacity || (uintptr_t) dst % alignof(const uint8_t*)) return false;
        auto addresses = reinterpret_cast<const uint8_t**>(dst + off);
        dst[off - 1] = 0;
        bool indirect = false;
        int last = -1;
        for (size_t j = 0; j < count; ++j) {
            const auto& it = item(begin + j);
            if (it.v <= last || (size_t) it.v >= bounds.size() - 1 ||
                (j && bounds[last + 1] != bounds[it.v])) return false;
            dst[j] = bounds[it.v];
            last = it.v;
            const uint8_t* p = it.reuse_from ? it.reuse_from : it.reuse_to;
            indirect |= p != nullptr;
            addresses[j] = p ? p : ring + (begin + j) % length * stride;
        }
        dst[count] = bounds[last + 1];
        if (indirect) pointer_offset = off;
        words = indirect ? off + 2 * count : count + 1;
        return true;
    }
};

struct Light16View {
    const int* rows = nullptr;
    int count = 0, q0 = 0;
};

// The compact Q8 grid has one entry for every live light row. List resident
// slots first, then the packed stream slots (including any speculative holes).
// Prefixes stay on the host. Both projections use the same device entries.
struct Light16Map {
    std::vector<int> prefix;
    const int* rows = nullptr;
    int resident = 0;

    void append(LayerMeta& meta, int* dst, const int* dev, size_t capacity,
                const std::vector<int>& b, int nv, size_t ns) {
        rows = nullptr;
        if (nv < 0 || (size_t) nv + ns > 2048 || (size_t) nv >= b.size() ||
            meta.words > capacity || ns >= meta.words) return;
        const int n = nv + (int) ns;
        prefix.resize(n + 1);
        size_t end = meta.words;
        prefix[0] = 0;
        for (int e = 0; e < n; ++e) {
            const int* p = e < nv ? b.data() + e : dst + (e - nv);
            const int lo = p[0], hi = p[1];
            if (lo < 0 || hi < lo || hi > 65536) return;
            if (hi - lo <= 16) {
                if ((size_t) (hi - lo) > capacity - end) return;
                for (int i = 0; i < hi - lo; ++i)
                    dst[end++] = ((16 * e + i) << 16) | (lo + i);
            }
            prefix[e + 1] = (int) (end - meta.words);
        }
        rows = dev + meta.words;
        resident = nv;
        meta.words = end;
    }

    Light16View slice(int first, int end) const {
        if (!rows || first < 0 || first >= end || (size_t) end >= prefix.size()) return {};
        return {rows + prefix[first], prefix[end] - prefix[first], first * 16};
    }
};

}  // namespace strata::ds4::prompt
