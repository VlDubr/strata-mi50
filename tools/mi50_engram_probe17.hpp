// Shared Linux IO probe options, deterministic page sets and process accounting.
#pragma once
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#define _FILE_OFFSET_BITS 64
#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <inttypes.h>
#include <random>
#include <string_view>
#include <sys/resource.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {
using U = std::uint64_t;
using Clock = std::chrono::steady_clock;
constexpr U begin17 = 192, width = 144, sector = 512, page = 4096;
constexpr U bytes = 110595290592ULL;
static_assert(begin17 + 768022850ULL * width == bytes);
static_assert(sizeof(off_t) >= 8);
using Row = std::array<unsigned char, width>;
using Plan = std::array<std::vector<U>, 5>;

[[noreturn]] void fail(const char* stage, int code = 0) {
    std::fprintf(stderr, "probe_failed stage=%s errno=%d\n", stage, code);
    std::fflush(stderr);
    std::_Exit(2);
}

struct Options {
    U count = 50000, checks = 256, threads = 16, seed = 1701, pass = 0;
    bool sample = false;
};

Options options(int argc, char** argv) {
    if (argc < 2) fail("arguments");
    Options o;
    unsigned seen = 0;
    for (int i = 2; i < argc; ++i) {
        const std::string_view key(argv[i]);
        constexpr std::array<std::string_view,6> names{"--seed","--threads","--pass","--count","--sample","--checks"};
        const auto pos = std::find(names.begin(), names.end(), key);
        if (pos == names.end() || (seen & (1u << (pos - names.begin())))) fail("duplicate_or_unknown");
        seen |= 1u << (pos - names.begin());
        if (key == "--sample") {
            o.sample = true;
            continue;
        }
        if (++i >= argc) fail("missing_value");
        const std::string_view s(argv[i]);
        U n = 0;
        const auto result = std::from_chars(s.data(), s.data() + s.size(), n);
        if (result.ec != std::errc{} || result.ptr != s.data() + s.size()) fail("number");
        if (key == "--count") o.count = n;
        else if (key == "--checks") o.checks = n;
        else if (key == "--threads") o.threads = n;
        else if (key == "--seed") o.seed = n;
        else if (key == "--pass" && n >= 1 && n <= 4) o.pass = n;
        else fail("arguments");
    }
    if (!o.threads || o.threads > 128 || o.count < o.threads || o.count > 1000000 ||
        o.checks < 32 || o.checks > 65536) fail("limits");
    return o;
}

struct stat info(int fd) {
    struct stat s{};
    if (fstat(fd, &s)) fail("stat", errno);
    if (!S_ISREG(s.st_mode)) fail("type");
    return s;
}

void same(const struct stat& a, const struct stat& b) {
    if (a.st_dev != b.st_dev || a.st_ino != b.st_ino || a.st_size != b.st_size ||
        a.st_mtim.tv_sec != b.st_mtim.tv_sec || a.st_mtim.tv_nsec != b.st_mtim.tv_nsec ||
        a.st_ctim.tv_sec != b.st_ctim.tv_sec || a.st_ctim.tv_nsec != b.st_ctim.tv_nsec)
        fail("file_changed");
}

void exact(int fd, void* dst, size_t n, U offset) {
    ssize_t got;
    do got = pread(fd, dst, n, static_cast<off_t>(offset)); while (got < 0 && errno == EINTR);
    if (got < 0) fail("pread", errno);
    if (size_t(got) != n) fail("short_read");
}

constexpr U span(U offset) {
    return offset % sector + width > sector ? 2 * sector : sector;
}

// Generate the complete plan even for a single --pass. The two pages touched
// by a crossing row are both retired. 512-byte rounding adds no further pages.
Plan make_plan(const Options& o, U size) {
    const U available = size / page;
    if (4 * o.count + o.checks > available / 3) fail("sample_capacity");
    std::vector<bool> used(available + 1);
    used[0] = true; // Keep timed reads away from the header check.
    std::mt19937_64 rng(o.seed);
    Plan plan;
    U rows = (size - begin17) / width;
    for (size_t pass = 0; pass < plan.size(); ++pass) {
        const U n = pass ? o.count : o.checks;
        auto& work = plan[pass];
        work.reserve(n);
        // Every complete group covers all 32 possible 16-byte residues.
        // Shuffle their order so workers see changing extraction offsets.
        std::array<unsigned, 32> residues{};
        for (U j = 0; j < n; ++j) {
            if (j % 32 == 0) {
                for (unsigned i = 0; i < 32; ++i) residues[i] = i;
                for (unsigned i = 31; i; --i) std::swap(residues[i], residues[rng() % (i+1)]);
            }
            const U residue = residues[j % 32];
            for (unsigned tries = 0;; ++tries) {
                if (tries == 4096) fail("plan_exhausted");
                const U row = residue + 32 * (rng() % ((rows - 1 - residue) / 32 + 1));
                const U off = begin17 + width * row;
                if (off - off % sector + span(off) > size) continue;
                const U first = off / page, last = (off + width - 1) / page;
                if (used[first] || used[last]) continue;
                used[first] = used[last] = true;
                work.push_back(off);
                break;
            }
        }
    }
    return plan;
}

struct IO {
    U rchar = 0, syscr = 0, disk = 0, writes = 0, own = 0;
};

IO counters(int fd) {
    char text[1024];
    const auto n = pread(fd, text, sizeof(text), 0);
    if (n <= 0 || size_t(n) == sizeof(text)) fail("proc_io", n < 0 ? errno : 0);
    std::string_view data(text, size_t(n));
    auto get = [&](std::string_view field) -> U {
        size_t pos = data.find(field);
        if (pos == data.npos) fail("proc_field");
        const char* e = text + n;
        U value = 0;
        const auto r = std::from_chars(text + pos + field.size(), e, value);
        if (r.ec != std::errc{} || r.ptr == e || *r.ptr != '\n') fail("proc_value");
        return value;
    };
    return {get("rchar: "), get("syscr: "), get("read_bytes: "), get("write_bytes: "), U(n)};
}

struct rusage usage() {
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru)) fail("usage", errno);
    return ru;
}

double ms(timeval tv) {
    return tv.tv_sec * 1000.0 + tv.tv_usec * 0.001;
}
} // namespace
