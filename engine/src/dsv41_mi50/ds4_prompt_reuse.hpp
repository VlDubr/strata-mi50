// Per-layer, per-prompt reuse of streamed experts. The caller owns all copies
// and commits each mapping after arranging its device-side dependencies.
#pragma once

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

namespace strata::ds4::prompt {

struct Reuse {
    void reset(int n_exp, int slots) {
        experts_.assign((size_t) std::max(0, n_exp), Expert{});
        owners_.assign((size_t) std::max(0, slots), -1);
    }

    int owner(int j) const {
        return (size_t) j < owners_.size() ? owners_[(size_t) j] : -1;
    }

    int slot(int expert) const {
        return (size_t) expert < experts_.size() ? experts_[(size_t) expert].slot : -1;
    }

    void release(int j) {
        const int e = owner(j);
        if (e < 0) return;
        experts_[(size_t) e].slot = -1;
        owners_[(size_t) j] = -1;
    }

    void admit(int expert, int j) {
        if ((size_t) expert >= experts_.size() || (size_t) j >= owners_.size()) return;
        if (owner(j) >= 0 || slot(expert) >= 0) return;
        owners_[(size_t) j] = expert;
        experts_[(size_t) expert].slot = j;
    }

    // Call once per chunk, including when there are no spare slots. A repeat
    // across chunks predicts another transfer better than many rows in one
    // chunk. Give recent appearances half weight for each intervening chunk.
    std::vector<std::pair<int, int>> choose(const std::vector<int>& counts, const std::vector<int>& spare,
                                            int remaining, const std::vector<int>* idle17 = nullptr) {
        // Candidates are prefiltered against the complete current route.
        // Capture their heat before this chunk updates the observation history.
        std::vector<std::pair<int, int>> victims;
        if (idle17 && remaining >= 2 && owners_.size() >= 24 && owners_.size() <= 80) {
            for (int j : *idle17) {
                const int e = owner(j);
                if (e >= 0 && (size_t) e < counts.size() && counts[(size_t) e] == 0)
                    victims.emplace_back(experts_[(size_t) e].heat, j);
            }
            std::sort(victims.begin(), victims.end());
        }
        std::vector<std::pair<int, int>> offers, result;
        const bool can_fill = remaining >= 2 && (!spare.empty() || !victims.empty()) && !owners_.empty();
        for (size_t e = 0; e < experts_.size(); ++e) {
            Expert& x = experts_[e];
            const int rows = e < counts.size() ? counts[e] : 0;
            if (can_fill && x.slot < 0 && rows > 0 && (rows >= 2 || x.seen)) {
                const int score = 2 * x.heat + std::min(rows, 8);
                offers.emplace_back(-score, (int) e);
            }
            x.heat = x.heat / 2 + (rows > 0 ? 8 : 0);
            x.seen = x.seen || rows > 0;
        }
        if (offers.empty()) return result;
        std::sort(offers.begin(), offers.end());  // descending score, then expert ID
        std::vector<bool> used(owners_.size());
        result.reserve(std::min(offers.size(), spare.size()));
        for (int j : spare) {
            if ((size_t) j >= owners_.size() || owner(j) >= 0 || used[(size_t) j]) continue;
            used[(size_t) j] = true;
            result.emplace_back(offers[result.size()].second, j);
            if (result.size() == offers.size()) break;
        }
        // Empty slots always win. Keep ownership intact until the caller
        // attaches the replacement to its one actual, unissued DMA item.
        for (const auto& candidate : victims) {
            if (result.size() == offers.size()) break;
            const int j = candidate.second;
            if (used[(size_t) j]) continue;
            used[(size_t) j] = true;
            result.emplace_back(offers[result.size()].second, j);
        }
        return result;
    }

private:
    struct Expert {
        int slot = -1;
        int heat = 0;
        bool seen = false;
    };
    std::vector<Expert> experts_;
    std::vector<int> owners_;
};

}  // namespace strata::ds4::prompt
