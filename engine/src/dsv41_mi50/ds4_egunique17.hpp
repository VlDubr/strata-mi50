// Host plan for the 24-column IQ4_NL Engram projection only. The caller
// checks the format and supplies a writable, idle host slab of rows * stride.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::ds4 {

// Return the projection size including 256-row padding, or zero without
// touching host if the plan cannot save a tile or a probe chain is too long.
inline int eg_unique17(uint8_t* host, int rows, size_t stride) {
    if (!host || rows < 512 || rows > 4096 || rows % 256 || stride != 6336) return 0;
    constexpr int cols = 24, pitch = 256, used = 8 * 18;
    constexpr unsigned bits = 13, buckets = 1u << bits;
    uint16_t slots[buckets]{};  // unique index + 1, zero for empty
    uint16_t inverse[4096], representative[4096];
    int count = 0;
    for (int t = 0; t < rows; ++t) {
        const uint8_t* row = host + (size_t) t * stride;
        // Sample the first block of every column. Even identical samples
        // require comparing all 24 IQ4_NL payloads before sharing a result.
        uint64_t hash = 0;
        for (int c = 0; c < cols; ++c) {
            uint64_t part;
            std::memcpy(&part, row + c * pitch, sizeof(part));
            hash = (hash ^ part) * 0x9e3779b97f4a7c15ull;
        }
        unsigned j = (unsigned) (hash >> (64 - bits));
        for (int probe = 0; ; ++probe, j = (j + 1) & (buckets - 1)) {
            if (probe == 32) return 0;
            if (!slots[j]) {
                if (count == rows - 256) return 0;
                representative[count] = (uint16_t) t;
                inverse[t] = (uint16_t) count;
                ++count;
                slots[j] = (uint16_t) count;
                break;
            }
            const uint16_t id = slots[j] - 1;
            const uint8_t* other = host + (size_t) representative[id] * stride;
            int c = 0;
            while (c < cols && !std::memcmp(row + c * pitch, other + c * pitch, used)) ++c;
            if (c == cols) {
                inverse[t] = id;
                break;
            }
        }
    }
    // The last four scale bytes are unused by IQ4_NL. Padding gathers row
    // zero. Never read or hash stale metadata left by a previous plan.
    for (int t = 0; t < rows; ++t) {
        const uint16_t pair[2] = {inverse[t], t < count ? representative[t] : uint16_t{0}};
        std::memcpy(host + (size_t) t * stride + 6332, pair, sizeof(pair));
    }
    return (count + 255) & ~255;
}

}  // namespace strata::ds4
