// g++ -std=c++17 -Iengine/src/dsv41_mi50 engine/tests/dsv41/ds4_prompt_reuse_test.cpp -o /tmp/ds4_prompt_reuse_test
#include "ds4_prompt_reuse.hpp"

#include <climits>
#include <cstdio>

using strata::ds4::prompt::Reuse;
using Offers = std::vector<std::pair<int, int>>;

#define CHECK(...) do { if (!(__VA_ARGS__)) { \
    std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #__VA_ARGS__); return 1; \
} } while (0)

int main() {
    Reuse r;
    r.reset(6, 3);
    CHECK(r.owner(0) == -1 && r.slot(0) == -1);
    CHECK(r.choose({1, 0, 3, 5, 3, 0}, {-1, 1, 1, 0, 4, 2}, 4) == Offers{{3, 1}, {2, 0}, {4, 2}});
    CHECK(r.owner(1) == -1 && r.slot(3) == -1);  // proposals are not commits
    r.admit(3, 1);
    r.admit(3, 0);
    r.admit(4, 1);
    r.admit(-1, 0);
    r.admit(4, 3);
    CHECK(r.owner(1) == 3 && r.slot(3) == 1 && r.slot(4) == -1 && r.owner(0) == -1);
    CHECK(r.choose({1, INT_MAX, 0, 99, 0, 1}, {1, 2, 0}, 3) == Offers{{0, 2}, {1, 0}});
    r.release(1);
    r.release(1);
    r.release(-1);
    CHECK(r.owner(1) == -1 && r.slot(3) == -1);
    CHECK(r.choose({1, 0, 1, 1, 0, 0}, {2, 1, 0}, 2) == Offers{{0, 2}, {3, 1}, {2, 0}});
    CHECK(r.choose({3, 4, 5}, {1, 2, 0}, 1).empty());
    CHECK(r.choose({3, 4, 5}, {1, 2, 0}, 0).empty());
    r.reset(6, 2);
    CHECK(r.choose({1}, {0}, 5).empty());
    CHECK(r.choose({0, 1}, {}, 4).empty());  // still remember the observation
    CHECK(r.choose({1, 1}, {0, 1}, 3) == Offers{{1, 0}, {0, 1}});
    r.reset(6, 0);
    CHECK(r.choose({20}, {0}, 5).empty());

    // Two prompt lengths, 384 experts, the last 120 eligible to stream. Simulate
    // a newly needed resident expert reclaiming a scratch slot every chunk.
    for (int chunks : {5, 11}) for (int capacity : {16, 32}) {
        r.reset(384, capacity);
        std::vector<int> spare;
        for (int j = capacity - 1; j >= 0; --j) spare.push_back(j);
        int hits = 0;
        for (int k = 0; k < chunks; ++k) {
            std::vector<int> counts(384);
            for (int e = 264; e < 384; ++e)
                counts[e] = e < 280 ? 4 : (e + k) % 4;
            r.release(k % capacity);
            for (int e = 264; e < 384; ++e) hits += counts[e] > 0 && r.slot(e) >= 0;
            const int remaining = chunks - k - 1;
            const auto offers = r.choose(counts, spare, remaining);
            if (k == 0) CHECK((int) offers.size() == capacity);
            if (remaining < 2) CHECK(offers.empty());
            for (const auto& offer : offers) {
                const int e = offer.first, j = offer.second;
                CHECK(e >= 264 && e < 384 && counts[e] > 0 && j >= 0 && j < capacity);
                CHECK(r.owner(j) == -1 && r.slot(e) == -1);
                r.admit(e, j);
            }
            for (int j = 0; j < capacity; ++j) CHECK(r.owner(j) < 0 || r.slot(r.owner(j)) == j);
            for (int e = 0; e < 384; ++e) CHECK(r.slot(e) < 0 || r.owner(r.slot(e)) == e);
        }
        CHECK(hits > 0);
        for (int j = 0; j < capacity; ++j) r.release(j);
        for (int e = 0; e < 384; ++e) CHECK(r.slot(e) == -1);
    }
    std::puts("ds4 prompt reuse: passed");
    return 0;
}
