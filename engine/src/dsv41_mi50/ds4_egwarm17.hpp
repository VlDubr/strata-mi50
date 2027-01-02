#pragma once
// Linux only. One optional restart snapshot per private, noswap tmpfs directory.
// Capture the open GGUF at model load. The caller serializes access to its cache,
// rejects duplicate keys in put(), and publishes the staged cache only on true.
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <linux/magic.h>
#include <sys/file.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>

struct evp_md_ctx_st;
struct evp_md_st;
struct engine_st;

namespace ds4_egwarm17 {
struct Source {
    int fd = -1;
    uint64_t offset[2]{}, bytes[2]{};
    uint64_t identity[11]{};
};

namespace detail {
constexpr uint64_t kRow = 144;
struct Header {
    uint64_t magic, version, stride, count, identity[11];
};
struct Record {
    uint64_t key;
    uint8_t row[kRow];
};
static_assert(sizeof(Header) == 120 && sizeof(Record) == 152, "native snapshot layout");
constexpr char kName[] = "rows.bin";

inline bool identify(const Source& s, uint64_t* id) {
    struct stat st{};
    if (fstat(s.fd, &st) || !S_ISREG(st.st_mode) || st.st_size <= 0) return false;
    const auto size = uint64_t(st.st_size);
    for (int i = 0; i < 2; ++i)
        if (!s.bytes[i] || s.bytes[i] % kRow || s.offset[i] > size || s.bytes[i] > size - s.offset[i]) return false;
    if (s.offset[0] < s.offset[1] + s.bytes[1] && s.offset[1] < s.offset[0] + s.bytes[0]) return false;
    const uint64_t current[] = {st.st_dev, st.st_ino, size, uint64_t(st.st_ctim.tv_sec), uint64_t(st.st_ctim.tv_nsec),
                                uint64_t(st.st_mtim.tv_sec), uint64_t(st.st_mtim.tv_nsec),
                                s.offset[0], s.bytes[0], s.offset[1], s.bytes[1]};
    std::memcpy(id, current, sizeof(current));
    return true;
}
inline bool unchanged(const Source& s) {
    uint64_t id[11];
    return identify(s, id) && !std::memcmp(id, s.identity, sizeof(id));
}
inline bool valid(const Source& s, uint64_t key) {
    const unsigned layer = key & 7;
    return layer < 2 && key / 8 < s.bytes[layer] / kRow;
}

struct Fd {
    int fd;
    explicit Fd(int f) : fd(f) {}
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
    ~Fd() { if (fd >= 0) ::close(fd); }
    bool finish() {
        int f = fd;
        fd = -1;
        return ::close(f) == 0;
    }
};

// Match the opened directory's mount ID, not a path prefix (bind mounts,
// nested mounts and mountinfo path escaping). Require the superblock option.
inline bool has_noswap(const char* line, unsigned long id) {
    unsigned long found = 0;
    const char* p = std::strstr(line, " - tmpfs ");
    if (!p || std::sscanf(line, "%lu ", &found) != 1 || found != id) return false;
    p = std::strchr(p + 9, ' ');
    if (!p) return false;
    for (++p; *p; ) {
        const auto n = std::strcspn(p, ",\n ");
        if (n == 6 && !std::memcmp(p, "noswap", 6)) return true;
        if (p[n] != ',') break;
        p += n + 1;
    }
    return false;
}
inline bool noswap(int fd) {
    char name[64], line[4096];
    std::snprintf(name, sizeof(name), "/proc/self/fdinfo/%d", fd);
    FILE* f = std::fopen(name, "re");
    if (!f) return false;
    unsigned long id = 0;
    while (std::fgets(line, sizeof(line), f))
        if (std::sscanf(line, "mnt_id: %lu", &id) == 1) break;
    std::fclose(f);
    if (!id || !(f = std::fopen("/proc/self/mountinfo", "re"))) return false;
    bool ok = false;
    while (std::fgets(line, sizeof(line), f)) {
        if (!std::strchr(line, '\n')) {
            int c;
            do { c = std::fgetc(f); } while (c != EOF && c != '\n');
        } else if (has_noswap(line, id)) {
            ok = true;
            break;
        }
    }
    std::fclose(f);
    return ok;
}
inline int directory(const char* path) {
    if (!path || *path != '/' || !path[1]) return -1;
    constexpr int flags = O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC;
    Fd dir(::open("/", flags | O_PATH));
    while (*path) {
        ++path;
        const auto n = std::strcspn(path, "/");
        char part[256];
        if (!n || n >= sizeof(part)) return -1;
        std::memcpy(part, path, n);
        part[n] = 0;
        if (!std::strcmp(part, ".") || !std::strcmp(part, "..")) return -1;
        path += n;
        const int next = openat(dir.fd, part, flags | (*path ? O_PATH : O_RDONLY));
        if (next < 0) return -1;
        dir.finish();
        dir.fd = next;
    }
    struct stat st{};
    struct statfs fs{};
    if (fstat(dir.fd, &st) || st.st_uid != geteuid() || (st.st_mode & 07777) != 0700 ||
        fstatfs(dir.fd, &fs) || fs.f_type != TMPFS_MAGIC || !noswap(dir.fd) ||
        flock(dir.fd, LOCK_EX | LOCK_NB)) return -1;
    int fd = dir.fd;
    dir.fd = -1;
    return fd;
}
inline bool private_file(const struct stat& st) {
    return S_ISREG(st.st_mode) && st.st_uid == geteuid() && st.st_nlink == 1 && (st.st_mode & 07777) == 0600;
}
inline bool safe_target(int dir, const char* name = kName) {
    struct stat st{};
    if (fstatat(dir, name, &st, AT_SYMLINK_NOFOLLOW)) return errno == ENOENT;
    return private_file(st);
}
inline bool transfer(int fd, void* buf, size_t n, bool writing) {
    auto* p = static_cast<uint8_t*>(buf);
    while (n) {
        const auto k = writing ? ::write(fd, p, n) : ::read(fd, p, n);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return false;
        p += k;
        n -= size_t(k);
    }
    return true;
}

// Resolve the optional digest provider at runtime. No link-time dependency on
// libcrypto or libdl, including on systems where dlopen still lives in libdl.
struct Digest {
    uint8_t bytes[32];
};
#if defined(__GLIBC__) && defined(__GLIBC_MINOR__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 34))
struct Hash {
    void* lib = dlopen("libcrypto.so.3", RTLD_LOCAL | RTLD_NOW);
    template<class T> T sym(const char* name) {
        return lib ? reinterpret_cast<T>(dlsym(lib, name)) : nullptr;
    }
    using New = evp_md_ctx_st* (*)();
    using Algorithm = const evp_md_st* (*)();
    using Free = void (*)(evp_md_ctx_st*);
    using Init = int (*)(evp_md_ctx_st*, const evp_md_st*, engine_st*);
    using Update = int (*)(evp_md_ctx_st*, const void*, size_t);
    using Final = int (*)(evp_md_ctx_st*, unsigned char*, unsigned*);
    Free release = sym<Free>("EVP_MD_CTX_free");
    Update update = sym<Update>("EVP_DigestUpdate");
    Final final = sym<Final>("EVP_DigestFinal_ex");
    evp_md_ctx_st* ctx = nullptr;
    Hash() {
        auto create = sym<New>("EVP_MD_CTX_new");
        auto algo = sym<Algorithm>("EVP_sha256");
        auto init = sym<Init>("EVP_DigestInit_ex");
        if (!release || !update || !final || !create || !algo || !init) return;
        ctx = create();
        if (ctx && init(ctx, algo(), nullptr) != 1) {
            release(ctx);
            ctx = nullptr;
        }
    }
    Hash(const Hash&) = delete;
    Hash& operator=(const Hash&) = delete;
    ~Hash() {
        if (ctx) release(ctx);
        if (lib) dlclose(lib);
    }
    bool add(const void* buf, size_t n) { return ctx && update(ctx, buf, n) == 1; }
    bool finish(Digest& d) {
        unsigned n = 0;
        return ctx && final(ctx, d.bytes, &n) == 1 && n == sizeof(d.bytes);
    }
};
#else
struct Hash {
    bool add(const void*, size_t) { return false; }
    bool finish(Digest&) { return false; }
};
#endif
constexpr uint64_t kMagic = 0x3137574547345344ULL;
constexpr uint64_t kLimit = 512ULL << 20;
constexpr size_t kBatch = 256;
inline uint64_t length(uint64_t n) { return sizeof(Header) + n * sizeof(Record) + sizeof(Digest); }
} // namespace detail

constexpr uint64_t kMaxRows = (detail::kLimit - sizeof(detail::Header) - sizeof(detail::Digest)) / sizeof(detail::Record);

inline bool capture(Source& s) {
    std::memset(s.identity, 0, sizeof(s.identity));
    return detail::identify(s, s.identity);
}
namespace detail {
inline bool count_ok(const Source& s, uint64_t count) {
    return count && count <= kMaxRows && count <= (s.bytes[0] + s.bytes[1]) / kRow;
}

// Bounded read passes instead of mmap: truncation and ENOSPC must be
// ordinary misses, never SIGBUS. Verify the bytes consumed on each pass.
template<class Put>
bool scan(int fd, const Source& s, uint64_t max_rows, Put put, const Digest* expected = nullptr) {
    struct stat st{};
    Header h{};
    if (fstat(fd, &st) || !private_file(st) || lseek(fd, 0, SEEK_SET) != 0 ||
        !transfer(fd, &h, sizeof(h), false) || h.magic != kMagic || h.version != 1 || h.stride != kRow ||
        h.count > max_rows || !count_ok(s, h.count) || uint64_t(st.st_size) != length(h.count) ||
        std::memcmp(s.identity, h.identity, sizeof(h.identity))) return false;
    Hash hash;
    if (!hash.add(&h, sizeof(h))) return false;
    Record records[kBatch];
    for (uint64_t left = h.count; left; ) {
        const auto n = left < kBatch ? left : kBatch;
        const size_t bytes = n * sizeof(Record);
        if (!transfer(fd, records, bytes, false) || !hash.add(records, bytes)) return false;
        for (size_t j = 0; j < n; ++j)
            if (!valid(s, records[j].key) || !put(records[j].key, records[j].row)) return false;
        left -= n;
    }
    Digest got{}, saved{};
    return transfer(fd, &saved, sizeof(saved), false) && hash.finish(got) &&
           !std::memcmp(&saved, &got, sizeof(got)) && (!expected || !std::memcmp(expected, &got, sizeof(got))) &&
           !fstat(fd, &st) && private_file(st) && uint64_t(st.st_size) == length(h.count) && unchanged(s);
}
inline bool discard(uint64_t, const uint8_t*) { return true; }
constexpr char kTemp[] = ".rows.tmp";
struct Temp {
    int dir;
    bool pending = true;
    ~Temp() { if (pending) unlinkat(dir, kTemp, 0); }
};
} // namespace detail

// Only an isolated, discardable staging cache may receive records before
// the final digest check. Other callers still get the prevalidated two-pass read.
enum class LoadMode { Inspect, ConsumeStaged };

template<class Put>
bool load(const char* dir, const Source& s, uint64_t max_rows, Put put,
          LoadMode mode = LoadMode::Inspect) noexcept try {
    using namespace detail;
    Fd root(directory(dir));
    if (root.fd < 0 || !unchanged(s) || !safe_target(root.fd)) return false;
    Fd file(openat(root.fd, kName, O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW));
    struct stat a{}, b{};
    if (file.fd < 0 || fstat(root.fd, &a) || fstat(file.fd, &b) || a.st_dev != b.st_dev) return false;
    if (mode == LoadMode::Inspect) return scan(file.fd, s, max_rows, discard) && scan(file.fd, s, max_rows, put);
    if (!scan(file.fd, s, max_rows, put)) return false;

    // Never reacquire the directory lock for cleanup. A concurrent save could
    // have published a newer snapshot by then. Remove only the inode we read.
    struct stat named{};
    if (fstatat(root.fd, kName, &named, AT_SYMLINK_NOFOLLOW) || !private_file(named) ||
        named.st_dev != b.st_dev || named.st_ino != b.st_ino || unlinkat(root.fd, kName, 0))
        std::fprintf(stderr, "ds4 egwarm17 snapshot_retained=1\n");
    // A previous interrupted save may still be occupying half the tmpfs.
    if (safe_target(root.fd, kTemp) && unlinkat(root.fd, kTemp, 0) && errno != ENOENT)
        std::fprintf(stderr, "ds4 egwarm17 temporary_retained=1\n");
    return true;
} catch (...) { return false; }

template<class Get>
bool save(const char* dir, const Source& s, uint64_t rows, Get get) noexcept try {
    using namespace detail;
    if (!unchanged(s) || !count_ok(s, rows)) return false;
    struct rlimit lim{};
    if (getrlimit(RLIMIT_FSIZE, &lim) || length(rows) > lim.rlim_cur) return false;
    Fd root(directory(dir));
    if (root.fd < 0 || !safe_target(root.fd) || !safe_target(root.fd, kTemp)) return false;
    // Under the exclusive directory lock any old private temporary is from an interrupted save.
    if (unlinkat(root.fd, kTemp, 0) && errno != ENOENT) return false;
    Fd file(openat(root.fd, kTemp, O_RDWR | O_CLOEXEC | O_CREAT | O_EXCL | O_NOFOLLOW, 0600));
    if (file.fd < 0) return false;
    Temp tmp{root.fd};
    Header h{kMagic, 1, kRow, rows, {}};
    std::memcpy(h.identity, s.identity, sizeof(h.identity));
    Hash hash;
    if (!hash.add(&h, sizeof(h)) || !transfer(file.fd, &h, sizeof(h), true)) return false;
    Record records[kBatch];
    for (uint64_t i = 0; i < rows; ) {
        const auto n = rows - i < kBatch ? rows - i : kBatch;
        for (size_t j = 0; j < n; ++j) {
            const uint8_t* src = nullptr;
            uint64_t key = 0;
            if (!get(i + j, key, src) || !src || !valid(s, key)) return false;
            records[j].key = key;
            std::memcpy(records[j].row, src, kRow);
        }
        const size_t bytes = n * sizeof(Record);
        if (!hash.add(records, bytes) || !transfer(file.fd, records, bytes, true)) return false;
        i += n;
    }
    Digest digest{};
    if (!hash.finish(digest) || !transfer(file.fd, &digest, sizeof(digest), true) || fsync(file.fd) ||
        !scan(file.fd, s, rows, discard, &digest)) return false;
    struct stat written{}, named{};
    if (fstat(file.fd, &written) || !file.finish() || fstatat(root.fd, kTemp, &named, AT_SYMLINK_NOFOLLOW) ||
        written.st_dev != named.st_dev || written.st_ino != named.st_ino || !private_file(named) ||
        !safe_target(root.fd) || !unchanged(s) || renameat(root.fd, kTemp, root.fd, kName)) return false;
    tmp.pending = false;
    return true;
} catch (...) { return false; }

inline bool clear(const char* dir) {
    using namespace detail;
    Fd root(directory(dir));
    if (root.fd < 0 || !safe_target(root.fd) || !safe_target(root.fd, kTemp)) return false;
    if (unlinkat(root.fd, kTemp, 0) && errno != ENOENT) return false;
    return !unlinkat(root.fd, kName, 0) || errno == ENOENT;
}
} // namespace ds4_egwarm17
