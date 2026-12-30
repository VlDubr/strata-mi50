// g++ -std=c++17 -Iengine/src/dsv41_mi50 engine/tests/dsv41/ds4_placement_test.cpp -o /tmp/ds4_placecheck
#include "ds4_placement.hpp"

#include <cmath>
#include <cstdio>
#include <limits>

namespace p = strata::ds4::placement;

// Independent reference: try every possible per-layer count, including all floors.
static double brute(const std::vector<p::Row>& rows, size_t i, size_t remaining, std::vector<size_t>& slots) {
    if (i == rows.size()) return p::estimate(rows, slots).ns;
    const auto& r = rows[i];
    double best = std::numeric_limits<double>::infinity();
    for (size_t n = r.floor; n <= r.hits.size(); ++n) {
        const size_t cost = (n - r.floor) * r.bytes;
        if (cost > remaining) break;
        slots[i] = n;
        best = std::min(best, brute(rows, i + 1, remaining - cost, slots));
    }
    return best;
}

int main() {
    std::vector<p::Row> rows = {
        {0, 1, 7, 5, 299.0, {60, 25, 10, 5}},
        {1, 2, 8, 5, 372.0, {130, 100, 80, 60}},
        {2, 1, 9, 5, 365.0, {70, 50, 50, 0}},
        {3, 0, 7, 4, 299.0, {UINT32_MAX, UINT32_MAX, 42, 0}},
    };
    for (size_t count = 1; count <= rows.size(); ++count) {
        const std::vector<p::Row> subset(rows.begin(), rows.begin() + count);
        std::vector<size_t> ref(count);
        for (size_t remaining = 0; remaining <= 128; ++remaining) {
            const auto slots = p::plan(subset, remaining);
            if (slots.size() != count) return 1;
            size_t spent = 0;
            for (size_t i = 0; i < count; ++i) {
                if (slots[i] < subset[i].floor || slots[i] > subset[i].hits.size()) return 2;
                spent += (slots[i] - subset[i].floor) * subset[i].bytes;
            }
            if (spent > remaining) return 3;
            const double best = brute(subset, 0, remaining, ref);
            if (std::abs(p::estimate(subset, slots).ns - best) > 1e-8) return 4;
            if (p::plan(subset, remaining) != slots) return 5;
        }
    }
    // Unknown fourth size and a partially populated profile both fall back.
    rows.back().bytes = 10;
    if (!p::plan(rows, 20).empty()) return 6;
    rows.back().bytes = 7;
    rows.back().hits.assign(4, 0);
    if (!p::plan(rows, 20).empty()) return 7;
    std::puts("ds4 placement: 516 exhaustive comparisons passed");
    return 0;
}
