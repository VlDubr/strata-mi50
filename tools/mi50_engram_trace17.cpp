// Replay generated 1214 token IDs against the actual compact CLOCK index.
// No table data is read. By default one byte stands in for each 144-byte
// IQ4_NL row. Counts are conditional on serial 3072-token batches, with each
// layer completing its cache inserts before the other layer starts.
// g++ -std=c++17 -O3 -Iengine/src/dsv41_mi50 -Iengine/include tools/mi50_engram_trace17.cpp -o /tmp/trace17
#include "ds4_engram_io.hpp"
#include "ds4_egwarm17.hpp"
#if defined(__linux__) && defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906)
#include "ds4_egburst17.hpp"
#define TRACE17_BURST
#endif

#include <algorithm>
#include <array>
#include <limits>
#include <memory>
#include <stdexcept>
#include <unordered_set>

namespace {
using strata::ds4::EgRowCache;
using Key = uint64_t;
constexpr size_t chunk = 3072, tables = 2, order = 4, columns = 24, heads = 8;
constexpr uint32_t max_length = 262144;
constexpr uint64_t max_footprint_bits = 1ull << 30;  // 128 MiB cap (~92 MiB for 2 x ~384M tables)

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
    size_t ceiling = 0, grants = 0;
    std::vector<Key> queue;
    std::unordered_set<Key> pending;

    Trace(size_t mb, bool recent17, bool burst) : mib(mb), recent(recent17) {
#ifdef TRACE17_BURST
        if (burst) {
            using strata::ds4::EgBurst17;
            need(mib == 4096 || mib == 6400);
            ceiling = mib == 4096 ? EgBurst17::limit : EgBurst17::extended;
        }
#else
        need(!burst);
#endif
        need(ceiling || (mib >= 1 && mib <= 4096));
        reset(false);
        queue.reserve(chunk * columns);
        pending.reserve(chunk * columns);
    }

    void reset(bool keep) {
        // Preserve only the selected keys. Release the old payload before
        // allocating restored rows. The synthetic byte is always one.
        std::vector<Key> keys;
        if (keep) {
            const auto slots = cache.warm_slots17(ds4_egwarm17::kMaxRows);
            keys.reserve(slots.size());
            for (uint32_t slot : slots) {
                Key key = 0;
                const uint8_t* src = nullptr;
                need(cache.warm_row17(slot, key, src) && *src == 1);
                keys.push_back(key);
            }
        }
        cache = EgRowCache{};
        grants = 0;
#ifdef TRACE17_BURST
        if (ceiling) cache.init(strata::ds4::EgBurst17::base, 144, true);
        else
#endif
            cache.init((mib << 20) / 144, 1, true);
        need(keys.size() <= cache.capacity());
        for (Key key : keys) *cache.put(key) = 1;
        if (recent) need(cache.recent_start17());
    }

#ifdef TRACE17_BURST
    // Optimistic, synchronous replay. No polling delay, pressure or trims.
    // A successful step can fill a missing base block without granting rows.
    void catch_up() {
        using B = strata::ds4::EgBurst17;
        size_t steps = 0;
        while (cache.capacity() < ceiling && B::needs(cache, true)) {
            const size_t before = cache.capacity();
            need(++steps <= B::reserve_rows / B::block + 3 && B::grow(cache, true, ceiling));
            need(cache.capacity() >= before && cache.capacity() <= ceiling);
            grants += cache.capacity() > before;
        }
    }
#endif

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
                for (Key key : queue) {
                    *cache.put(key) = 1;  // fault in the first byte of each physical row
#ifdef TRACE17_BURST
                    if (ceiling) catch_up();
#endif
                }
            }
        }
        need(hits + duplicates + reads == ids.size() * columns * tables);
        need(cache.size() <= cache.capacity() && cache.size() <= before + reads);
        std::printf("{\"mib\":%zu,\"index\":%zu,\"tokens\":%zu,\"initial\":%zu,\"hits\":%zu,"
                    "\"duplicates\":%zu,\"misses\":%zu,\"final\":%zu,\"evictions\":%zu",
                    mib, request, ids.size(), before, hits, duplicates, reads, cache.size(),
                    before + reads - cache.size());
        if (ceiling)
            std::printf(",\"capacity\":%zu,\"grants\":%zu", cache.capacity(), grants);
        std::puts("}");
        std::fflush(stdout);
    }
};

struct Footprint {
    struct Span {
        uint64_t begin, end, base;
    };
    std::array<std::vector<Span>, tables> spans;
    std::array<std::vector<uint64_t>, tables> bits;
    uint64_t total_bits = 0;
    size_t unique_rows = 0;

    explicit Footprint(const Index& index) {
        std::array<uint64_t, tables> layer_bits{};
        for (size_t layer = 0; layer < tables; ++layer) {
            std::array<Span, columns> raw{};
            for (size_t c = 0; c < columns; ++c) {
                const size_t j = layer * columns + c;
                const uint64_t begin = static_cast<uint64_t>(index.offset[j]);
                const uint64_t end = begin + static_cast<uint64_t>(index.mod[j]);
                raw[c] = {begin, end, 0};
            }
            std::sort(raw.begin(), raw.end(), [](const Span& a, const Span& b) {
                return a.begin < b.begin || (a.begin == b.begin && a.end < b.end);
            });
            auto& out = spans[layer];
            out.reserve(columns);
            for (const Span& s : raw) {
                if (out.empty() || s.begin > out.back().end) out.push_back(s);
                else if (s.end > out.back().end) out.back().end = s.end;
            }
            uint64_t base = 0;
            for (Span& s : out) {
                s.base = base;
                const uint64_t len = s.end - s.begin;
                need(len > 0 && len <= max_footprint_bits - total_bits - base);
                base += len;
            }
            need(base > 0);
            layer_bits[layer] = base;
            total_bits += base;
        }
        for (size_t layer = 0; layer < tables; ++layer)
            bits[layer].assign(static_cast<size_t>((layer_bits[layer] + 63) / 64), 0);
    }

    void reset() noexcept {
        for (auto& plane : bits) std::fill(plane.begin(), plane.end(), uint64_t{0});
        unique_rows = 0;
    }

    bool mark(Key k) {
        const size_t layer = static_cast<size_t>(k & 7);
        need(layer < tables);
        const uint64_t id = k >> 3;
        const auto& sp = spans[layer];
        uint64_t bit = 0;
        if (sp.size() == 1) {
            need(id >= sp[0].begin && id < sp[0].end);
            bit = id - sp[0].begin;
        } else {
            const auto it = std::upper_bound(
                sp.begin(), sp.end(), id,
                [](uint64_t v, const Span& s) { return v < s.end; });
            need(it != sp.end() && id >= it->begin);
            bit = it->base + (id - it->begin);
        }
        uint64_t& word = bits[layer][static_cast<size_t>(bit >> 6)];
        const uint64_t mask = uint64_t{1} << (bit & 63);
        if (word & mask) return false;
        word |= mask;
        ++unique_rows;
        return true;
    }

    void run(const Index& index, const std::vector<int32_t>& ids, size_t request) {
        size_t lookups = 0, added = 0;
        const size_t before = unique_rows;
        for (size_t layer = 0; layer < tables; ++layer) {
            for (size_t i = 0; i < ids.size(); ++i) {
                index.visit(ids, layer, i, [&](Key k) {
                    ++lookups;
                    if (mark(k)) ++added;
                });
            }
        }
        need(lookups == ids.size() * columns * tables);
        need(unique_rows == before + added && unique_rows <= total_bits);
        std::printf("{\"index\":%zu,\"tokens\":%zu,\"lookups\":%zu,\"new_rows\":%zu,\"unique_rows\":%zu}\n",
                    request, ids.size(), lookups, added, unique_rows);
        std::fflush(stdout);
    }
};
}  // namespace

int main(int argc, char** argv) try {
    const uint16_t endian = 1;
    const bool footprint = argc > 2 && !std::strcmp(argv[2], "--footprint17");
    bool recent = false, burst = false;
    int first = 2;
    while (!footprint && first < argc) {
        if (!recent && !std::strcmp(argv[first], "--recent17")) recent = true;
#ifdef TRACE17_BURST
        else if (!burst && !std::strcmp(argv[first], "--burst17")) burst = true;
#endif
        else break;
        ++first;
    }
    if (burst) need(argc == first + 1 &&
                    (!std::strcmp(argv[first], "4096") || !std::strcmp(argv[first], "6400")));
    need(*reinterpret_cast<const uint8_t*>(&endian) == 1);
    need(footprint ? argc == 3 : (argc > first && argc <= first + 4));
    FILE* f = std::fopen(argv[1], "rb");
    need(f != nullptr);
    Index index(f);
    std::fclose(f);
    std::unique_ptr<Footprint> measure;
    std::vector<Trace> traces;
    if (footprint) {
        measure = std::make_unique<Footprint>(index);
    } else {
        traces.reserve(static_cast<size_t>(argc - first));
        unsigned long total = 0;
        for (int i = first; i < argc; ++i) {
            char* end = nullptr;
            const unsigned long mib = std::strtoul(argv[i], &end, 10);
            need(*argv[i] && !*end && mib > 0 && (burst || mib <= 4096) && total + mib <= 8192);
            total += mib;
            traces.emplace_back(mib, recent, burst);
        }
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
            if (measure) measure->reset();
            else for (Trace& trace : traces) trace.reset(n == UINT32_MAX);
            continue;
        }
        need(n <= max_length);
        std::vector<int32_t> ids(n);
        read_exact(stdin, ids.data(), ids.size());
        for (auto& id : ids) {
            need(id >= 0);
            id = static_cast<size_t>(id) < index.remap.size() ? index.remap[id] : 0;
        }
        if (measure) measure->run(index, ids, j);
        else for (Trace& trace : traces) trace.run(index, ids, j);
    }
    return 2;
} catch (const std::exception&) {
    std::fprintf(stderr, "trace17: invalid index, frame or capacity, or insufficient memory\n");
    return 1;
}
