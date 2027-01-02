// Replay generated 1214 token IDs against the actual compact CLOCK index.
// No table data is read. A one-byte placeholder stands in for each 144-byte
// IQ4_NL row. Counts are conditional on serial 3072-token batches, with each
// layer completing its cache inserts before the other layer starts.
// g++ -std=c++17 -O3 -Iengine/src/dsv41_mi50 -Iengine/include tools/mi50_engram_trace17.cpp -o /tmp/trace17
#include "ds4_engram_io.hpp"
#include "ds4_egwarm17.hpp"

#include <array>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace {
using strata::ds4::EgRowCache;
using Key = uint64_t;
constexpr size_t chunk = 3072, tables = 2, order = 4, columns = 24, heads = 8;
constexpr uint32_t max_length = 262144;

void need(bool good) {
    if (!good) throw std::runtime_error("invalid trace input");
}

template<class T>
void read_exact(FILE* f, T* p, size_t count) {
    need(std::fread(p, sizeof(T), count, f) == count);
}

struct Index {
    std::vector<int32_t> remap;
    std::array<int64_t, tables * order> mul;
    std::array<int64_t, tables * columns> mod, offset;
    int32_t pad;

    explicit Index(FILE* f) {
        char magic[4];
        int32_t h[6];
        read_exact(f, magic, 4);
        read_exact(f, h, 6);
        need(!std::memcmp(magic, "DSE1", 4) && h[0] > 0 && h[0] <= (1 << 20) &&
             h[1] == 2 && h[2] == 4 && h[3] == 8 && h[4] == 256 && h[5] >= 0);
        pad = h[5];
        remap.resize(static_cast<size_t>(h[0]));
        read_exact(f, remap.data(), remap.size());
        read_exact(f, mul.data(), mul.size());
        read_exact(f, mod.data(), mod.size());
        read_exact(f, offset.data(), offset.size());
        need(std::fgetc(f) == EOF && !std::ferror(f));
        const auto bounds = std::minmax_element(remap.begin(), remap.end());
        need(*bounds.first >= 0);
        const auto max_id = std::max({pad, *bounds.second, 1});
        for (auto k : mul) need(k > 0 && k <= std::numeric_limits<int64_t>::max() / max_id);
        for (size_t j = 0; j < mod.size(); ++j)
            need(mod[j] > 0 && mod[j] <= INT32_MAX && offset[j] >= 0 && offset[j] <= INT32_MAX - mod[j]);
    }

    // Same compressed history, integer products and per-head moduli as
    // ds4_model.cu::eg_issue for text. A new request has no token history.
    template<class Row>
    void visit(const std::vector<int32_t>& history, size_t layer, size_t pos, Row row) const {
        int64_t rolling = history[pos] * mul[layer * order];
        for (size_t n = 1; n < order; ++n) {
            const int64_t tk = pos < n ? pad : history[pos - n];
            rolling ^= tk * mul[layer * order + n];
            for (size_t h = 0; h < heads; ++h) {
                const size_t j = layer * columns + (n - 1) * heads + h;
                const auto id = rolling % mod[j] + offset[j];
                row(static_cast<Key>(id) * 8 + layer);
            }
        }
    }
};

struct Trace {
    EgRowCache cache;
    size_t mib;
    bool recent;
    std::vector<Key> queue;
    std::unordered_set<Key> pending;

    Trace(size_t mb, bool recent17) : mib(mb), recent(recent17) {
        need(mib >= 1 && mib <= 4096);
        cache.init((mib << 20) / 144, 1, true);
        if (recent) need(cache.recent_start17());
        queue.reserve(chunk * columns);
        pending.reserve(chunk * columns);
    }

    void reset(bool keep) {
        EgRowCache next;
        next.init(cache.capacity(), 1, true);
        if (keep) {
            const auto slots = cache.warm_slots17(ds4_egwarm17::kMaxRows);
            for (uint32_t slot : slots) {
                Key key = 0;
                const uint8_t* src = nullptr;
                need(cache.warm_row17(slot, key, src));
                *next.put(key) = *src;
            }
        }
        if (recent) need(next.recent_start17());
        cache = std::move(next);
    }

    void run(const Index& index, const std::vector<int32_t>& ids, size_t request) {
        size_t hits = 0, duplicates = 0, reads = 0;
        const size_t before = cache.size();
        for (size_t p = 0; p < ids.size(); p += chunk) {
            for (size_t layer = 0; layer < tables; ++layer) {
                cache.recent_batch17(std::min(ids.size() - p, chunk));
                pending.clear();
                queue.clear();
                for (size_t i = p; i < std::min(ids.size(), p + chunk); ++i) {
                    index.visit(ids, layer, i, [&](Key k) {
                        if (cache.find(k)) ++hits;
                        else if (!pending.insert(k).second) ++duplicates;
                        else queue.push_back(k);
                    });
                }
                reads += queue.size();
                for (Key key : queue) *cache.put(key) = 1;
            }
        }
        need(hits + duplicates + reads == ids.size() * columns * tables);
        need(cache.size() <= cache.capacity() && cache.size() <= before + reads);
        std::printf("{\"mib\":%zu,\"index\":%zu,\"tokens\":%zu,\"initial\":%zu,\"hits\":%zu,"
                    "\"duplicates\":%zu,\"misses\":%zu,\"final\":%zu,\"evictions\":%zu}\n",
                    mib, request, ids.size(), before, hits, duplicates, reads, cache.size(),
                    before + reads - cache.size());
        std::fflush(stdout);
    }
};
}  // namespace

int main(int argc, char** argv) try {
    const uint16_t endian = 1;
    // Optional --recent17 after engram.bin, before all capacity arguments.
    const bool recent = argc > 2 && !std::strcmp(argv[2], "--recent17");
    const int first = recent ? 3 : 2;
    need(argc > first && argc <= first + 4 && *reinterpret_cast<const uint8_t*>(&endian) == 1);
    FILE* f = std::fopen(argv[1], "rb");
    need(f != nullptr);
    Index index(f);
    std::fclose(f);
    std::vector<Trace> traces;
    traces.reserve(static_cast<size_t>(argc - 2));
    unsigned long total = 0;
    for (int i = first; i < argc; ++i) {
        char* end = nullptr;
        const unsigned long mib = std::strtoul(argv[i], &end, 10);
        need(*argv[i] && !*end && mib > 0 && mib <= 4096 && total + mib <= 8192);
        total += mib;
        traces.emplace_back(mib, recent);
    }
    // Little-endian frames. Each nonempty frame contains a length and
    // uint32 token IDs. Reserved lengths model a cold or warm process reset.
    for (size_t j = 0; j <= 64; ++j) {
        uint32_t n = 0;
        read_exact(stdin, &n, 1);
        if (!n) {
            need(j > 0 && std::fgetc(stdin) == EOF && !std::ferror(stdin));
            return 0;
        }
        if (n == UINT32_MAX || n == UINT32_MAX - 1) {
            for (Trace& trace : traces) trace.reset(n == UINT32_MAX);
            continue;
        }
        need(n <= max_length);
        std::vector<int32_t> ids(n);
        read_exact(stdin, ids.data(), ids.size());
        for (auto& id : ids) {
            need(id >= 0);
            id = static_cast<size_t>(id) < index.remap.size() ? index.remap[id] : 0;
        }
        for (Trace& trace : traces) trace.run(index, ids, j);
    }
    return 2;
} catch (const std::exception&) {
    std::fprintf(stderr, "trace17: invalid index, frame or capacity, or insufficient memory\n");
    return 1;
}
