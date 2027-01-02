// Optional hand-off of compact GGUF rows across clean process restarts.
// This image lives on a private non-swappable tmpfs. The GGUF remains
// authoritative. No row keys, prompts or filenames enter the counters.
#pragma once

#include "ds4_engram_io.hpp"
#include "ds4_egwarm17.hpp"

namespace strata::ds4 {

struct EgWarmStart17 {
    ds4_egwarm17::Source source{};
    bool armed = false;
    static constexpr const char* dir = "/run/strata-egwarm";

    // Worker handles must read the same backing inode as the snapshot
    // identity, even if a model file is atomically replaced during loading.
    template<class Pack, class Layers>
    void prepare(const Pack& pk, const Layers& layers, std::vector<std::string>& paths, EgRowCache& cache,
                 uint64_t available) noexcept try {
        armed = false;
        if (!pk.gguf || pk.eg_layers != 2 || layers.size() != 2 || !cache.compact() || cache.bytes() != 144 ||
            !cache.capacity() || cache.capacity() > (2ull << 30) / 144 || cache.size() ||
            available < (2ull << 30) || available == ~uint64_t{0}) return;
        int file = -1;
        for (int i = 0; i < 2; ++i) {
            const auto* t = pk.get("layers." + std::to_string(layers[i]) + ".engram.embed.weight");
            if (!t || t->dtype != "IQ4_NL" || t->file < 0 || (size_t) t->file >= pk.fds.size() ||
                (size_t) t->file >= paths.size() || (i && t->file != file) ||
                t->shape.size() != 2 || t->shape[1] != 256 || t->shape[0] <= 0 ||
                t->bytes % 144 || t->bytes / 144 != (uint64_t) t->shape[0]) return;
            file = t->file;
            source.offset[i] = t->off;
            source.bytes[i] = t->bytes;
        }
        source.fd = pk.fds[(size_t) file];
        if (!ds4_egwarm17::capture(source)) return;
        const std::string alias = "/proc/self/fd/" + std::to_string(source.fd);
        struct stat fdinfo{}, aliasinfo{};
        if (::fstat(source.fd, &fdinfo) || ::stat(alias.c_str(), &aliasinfo) ||
            aliasinfo.st_dev != fdinfo.st_dev || aliasinfo.st_ino != fdinfo.st_ino || ::access(alias.c_str(), R_OK)) return;
        paths[(size_t) file] = alias;
        armed = true;

        // Populate an isolated index. Reject duplicate keys and discard the
        // entire staging cache if validation or an allocation fails midway.
        const int64_t start = now_ns();
        EgRowCache fresh;
        fresh.init(cache.capacity(), cache.bytes(), true);
        const bool ok = ds4_egwarm17::load(dir, source, cache.capacity(), [&](uint64_t key, const uint8_t* row) {
            const size_t before = fresh.size();
            uint8_t* dst = fresh.put(key);
            if (!dst || fresh.size() != before + 1) return false;
            std::memcpy(dst, row, 144);
            return true;
        });
        if (ok) {
            cache = std::move(fresh);
            ds4_egwarm17::clear(dir);  // the same rows now live in the lookup table
        }
        std::fprintf(stderr, "ds4 egwarm17 load=%d rows=%zu ms=%.2f\n", (int) ok, cache.size(), (now_ns() - start) / 1e6);
    } catch (...) {
        std::fprintf(stderr, "ds4 egwarm17 load_fallback=1\n");
    }

    // The engine has drained all readers and has stopped accepting work.
    void store(EgRowCache& cache, uint64_t available) noexcept try {
        if (!armed || !cache.compact() || cache.bytes() != 144 || !cache.size() ||
            available < (2ull << 30) || available == ~uint64_t{0}) return;
        const int64_t start = now_ns();
        const auto slots = cache.warm_slots17(ds4_egwarm17::kMaxRows);
        const bool ok = ds4_egwarm17::save(dir, source, slots.size(),
            [&](uint64_t i, uint64_t& k, const uint8_t*& v) {
                return i < slots.size() && cache.warm_row17(slots[(size_t) i], k, v);
            });
        std::fprintf(stderr, "ds4 egwarm17 save=%d rows=%zu cached=%zu ms=%.2f\n", (int) ok, slots.size(),
                     cache.size(), (now_ns() - start) / 1e6);
    } catch (...) {
        std::fprintf(stderr, "ds4 egwarm17 save_fallback=1\n");
    }
};

}  // namespace strata::ds4
