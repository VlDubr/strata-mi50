// Static MI50 expert placement. Only the number of resident experts per layer changes.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace strata::ds4::placement {

// Four canonical decimal MiB ceilings in placement group order, never PCI order.
// All zero means invalid. Reject the entire list before using its first entry.
inline std::array<uint64_t, 4> place_caps17(const char* p) noexcept {
    std::array<uint64_t, 4> caps{};
    for (size_t i = 0; i < caps.size(); ++i) {
        if (!p || *p < '1' || *p > '9') return {};
        unsigned n = 0;
        do {
            n = n * 10 + unsigned(*p++ - '0');
            if (n > 65536) return {};
        } while (*p >= '0' && *p <= '9');
        if (*p++ != (i + 1 == caps.size() ? '\0' : ',')) return {};
        caps[i] = uint64_t(n) << 20;
    }
    return caps;
}

struct Row {
    size_t layer, floor, bytes;
    int picks;
    double ns;
    std::vector<uint32_t> hits;  // hottest first, in the loader's stable order
};

struct Estimate {
    double picks = 0, ns = 0, peak_ns = 0;
};

inline Estimate estimate(const std::vector<Row>& rows, const std::vector<size_t>& slots) {
    Estimate result;
    for (size_t i = 0; i < rows.size(); ++i) {
        const Row& r = rows[i];
        const double total = std::accumulate(r.hits.begin(), r.hits.end(), 0.0);
        const double cold = std::accumulate(r.hits.begin() + slots[i], r.hits.end(), 0.0);
        const double picks = total > 0 ? r.picks * cold / total : 0;
        result.picks += picks;
        result.ns += picks * r.ns;
        result.peak_ns = std::max(result.peak_ns, picks * r.ns);
    }
    return result;
}

// For each possible slot size, the best n slots are a prefix sorted by CPU work saved.
// Enumerate prefix lengths for the two smallest lists. The largest list always takes
// as many slots as fit. This optimizes the linear estimate exactly, including the
// last few MiB that a greedy hits/byte ordering can strand. Floors are already paid.
inline std::vector<size_t> plan(const std::vector<Row>& rows, size_t remaining) {
    struct Offer {
        double value;
        size_t row, rank;
    };
    struct Bucket {
        size_t bytes = 1;
        std::vector<Offer> offers;
        std::vector<double> prefix{0};
    };
    std::array<Bucket, 3> buckets;
    size_t types = 0;
    std::vector<size_t> slots;
    for (size_t i = 0; i < rows.size(); ++i) {
        const Row& r = rows[i];
        const double total = std::accumulate(r.hits.begin(), r.hits.end(), 0.0);
        if (total == 0 || !r.bytes || r.ns <= 0 || r.picks <= 0 || r.floor > r.hits.size()) return {};
        slots.push_back(r.floor);
        size_t t = 0;
        while (t < types && buckets[t].bytes != r.bytes) ++t;
        if (t == types) {
            if (t == buckets.size()) return {};
            buckets[types++].bytes = r.bytes;
        }
        for (size_t rank = r.floor; rank < r.hits.size(); ++rank) {
            const double prob = r.hits[rank] / total;
            buckets[t].offers.push_back({r.ns * r.picks * prob, i, rank});
        }
    }
    std::sort(buckets.begin(), buckets.end(), [](const Bucket& a, const Bucket& b) {
        return a.offers.size() < b.offers.size();
    });
    for (Bucket& b : buckets) {
        std::sort(b.offers.begin(), b.offers.end(), [](const Offer& a, const Offer& b) {
            if (a.value != b.value) return a.value > b.value;
            if (a.rank != b.rank) return a.rank < b.rank;
            return a.row < b.row;
        });
        for (const Offer& o : b.offers) b.prefix.push_back(b.prefix.back() + o.value);
    }
    const Bucket& a = buckets[0];
    const Bucket& b = buckets[1];
    const Bucket& c = buckets[2];
    double best = -1;
    size_t spare = remaining;
    std::array<size_t, 3> take{};
    const size_t na = std::min(a.offers.size(), remaining / a.bytes);
    for (size_t i = 0; i <= na; ++i) {
        const size_t left = remaining - i * a.bytes;
        const size_t nb = std::min(b.offers.size(), left / b.bytes);
        for (size_t j = 0; j <= nb; ++j) {
            const size_t room = left - j * b.bytes;
            const size_t k = std::min(c.offers.size(), room / c.bytes);
            const double value = a.prefix[i] + b.prefix[j] + c.prefix[k];
            const size_t slack = room - k * c.bytes;
            if (value > best || (value == best && slack < spare)) {
                best = value;
                spare = slack;
                take = {i, j, k};
            }
        }
    }
    for (size_t t = 0; t < buckets.size(); ++t)
        for (size_t i = 0; i < take[t]; ++i) ++slots[buckets[t].offers[i].row];
    return slots;
}

}  // namespace strata::ds4::placement
