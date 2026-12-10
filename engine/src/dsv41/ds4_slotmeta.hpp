// The kept-conversation (slot) bookkeeping that needs no GPU: a slot's .meta file (identity, size, tokens, checkpoint
// positions) and the choice of which kept conversation a prompt continues, and from where.  The engine's serve loop
// (ds4_main.cpp) uses these; tests/dsv41/slot_test.cpp checks them alone.
//
// Slot .meta layout (little endian), "DS4META2":
//   u64 magic, u64 identity length, identity bytes, u64 .bin bytes, u64 token count, i32 tokens[],
//   u64 checkpoint count (0..19), i64 checkpoints[], u64 magic
// The magic at both ends and the .bin size make a half-written or foreign file refused, never read.
//
// "DS4META3" is the record of a conversation whose bytes live on the MFlashKV SSD store instead of a .bin file: the
// same fields with an extent record before the trailing magic:
//   ..., u64 first_page, u64 page_count, u64 blob bytes, u64 FNV-1a-64 checksum,
//   u8 transport (0: not an SSD slot, 1: FileDirect, 2: RawLocal), char uuid[37] (the store's UUID, NUL terminated),
//   u64 magic
// A DS4META3 .meta is read only by a caller that passes an Ssd (one that can reach the store), and every part of the
// record - transport, UUID, extent vs byte count, truncation, magic - is checked before a byte of the slot is trusted:
// a corrupt, truncated or mismatched record is refused, never restored.
#pragma once

#include "ds4_marks.hpp"   // kMarksMax

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <io.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace strata::ds4::slotmeta {

constexpr uint64_t kMagic = 0x324154454d345344ull;      // "DS4META2"
constexpr uint64_t kMagicSsd = 0x334154454d345344ull;   // "DS4META3"
constexpr uint64_t kSsdPageBytes = 4096;                // the store's page: an extent covers ceil(blob bytes / this)
constexpr int kUuidLen = 37;                            // a store UUID as text: 36 characters + NUL

// The conversation's bytes on the MFlashKV store, as its .meta record keeps them.  transport: 0 a plain .bin slot,
// 1 FileDirect, 2 RawLocal.
struct Ssd {
    uint64_t first_page = 0, page_count = 0, blob_bytes = 0, checksum = 0;
    uint8_t transport = 0;
    char uuid[kUuidLen] = {};
    bool used() const { return transport != 0; }
};

inline std::string uuid_text(const uint8_t* b) {
    char s[kUuidLen];
    std::snprintf(s, sizeof s, "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
                  b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
                  b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
    return std::string(s);
}

inline void set_uuid(Ssd& s, const std::string& u) {
    const size_t n = u.size() < (size_t) (kUuidLen - 1) ? u.size() : (size_t) (kUuidLen - 1);
    std::memcpy(s.uuid, u.data(), n);
    s.uuid[n] = '\0';
}

inline bool uuid_well_formed(const char* u) {
    if (std::strlen(u) != 36) return false;
    for (int i = 0; i < 36; ++i) {
        const bool dash = i == 8 || i == 13 || i == 18 || i == 23;
        const unsigned char c = (unsigned char) u[i];
        if (dash ? c != '-' : std::isxdigit(c) == 0) return false;
    }
    return true;
}

// A record that is not self-consistent is never written and never trusted (fail closed); false says why.  The extent's
// bounds against the store's page count are the store's call (reserve_exact): this catches records no store could hold.
inline bool validate(const Ssd& s, std::string& why) {
    if (s.transport != 1 && s.transport != 2) { why = "the record names no SSD transport"; return false; }
    if (!uuid_well_formed(s.uuid)) { why = "the record's store UUID is not a UUID"; return false; }
    if (s.page_count == 0 || s.blob_bytes == 0) { why = "the record's extent is empty"; return false; }
    if (s.first_page > ~uint64_t(0) - s.page_count) { why = "the record's extent does not fit the store's pages"; return false; }
    if (s.page_count != (s.blob_bytes + kSsdPageBytes - 1) / kSsdPageBytes) {
        why = "the record's extent does not cover its bytes exactly"; return false;
    }
    return true;
}

// Durability before the rename: a DS4META3 .meta is the only pointer to bytes on the SSD store (a .bin you can catch
// half-written does not exist for these), so it must survive a power loss that follows it.
inline bool sync_file(std::FILE* f) {
#if defined(_WIN32)
    return _commit(_fileno(f)) == 0;
#else
    return fsync(fileno(f)) == 0;
#endif
}

// A rename or an unlink is not durable until the parent directory itself is synced on POSIX: after a power loss
// the directory entry can come back (a "removed" .meta returns over an extent its caller already released and the next
// run reuses) or never arrive (a renamed .meta its writer believes on disk).  POSIX syncs the directory; on Windows
// rename durability uses `MoveFileExW(..., MOVEFILE_WRITE_THROUGH)` via `rename_durable()`.
inline bool sync_parent_dir(const std::string& path) {
#if defined(_WIN32)
    (void) path;
    return true;
#else
    std::filesystem::path dir = std::filesystem::path(path).parent_path();
    if (dir.empty()) dir = ".";   // (a bare file name: its parent is the working directory)
    const int dfd = ::open(dir.string().c_str(), O_RDONLY | O_DIRECTORY);
    if (dfd < 0) return false;
    const bool ok = fsync(dfd) == 0;
    ::close(dfd);
    return ok;
#endif
}

// Remove a record and make its absence durable: false on any unlink or parent-directory-sync failure (ENOENT is
// success - there is nothing left to remove).  A DS4META3 must be gone for good before the extent it names is
// released, or the store hands out pages from under a record that still lives on disk.
inline bool remove_durable(const std::string& path) {
    if (std::remove(path.c_str()) != 0 && errno != ENOENT) return false;
    return sync_parent_dir(path);
}

// Rename `from` -> `to` across the platform durability boundary (`MOVEFILE_WRITE_THROUGH` on Windows, rename +
// parent-directory fsync on POSIX).  Cleans up `from` on rename failure; on POSIX parent-dir-sync failure, attempts
// `remove_durable(to)` and sets `*may_exist = true` if rollback could not be made durable.
inline bool rename_durable(const std::string& from, const std::string& to, bool* may_exist = nullptr) {
    if (may_exist != nullptr) *may_exist = false;
#if defined(_WIN32)
    const std::wstring wfrom = std::filesystem::path(from).wstring();
    const std::wstring wto = std::filesystem::path(to).wstring();
    if (!MoveFileExW(wfrom.c_str(), wto.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        std::error_code rm;
        std::filesystem::remove(from, rm);
        return false;
    }
    return true;
#else
    std::error_code ec;
    std::filesystem::rename(from, to, ec);
    if (ec) {   // (a .tmp nobody owns: the next startup sweeps, but this write cleans up after itself)
        std::error_code rm;
        std::filesystem::remove(from, rm);
        return false;
    }
    if (!sync_parent_dir(to)) {
        const bool rolled_back = remove_durable(to);
        if (may_exist != nullptr) *may_exist = !rolled_back;
        return false;
    }
    return true;
#endif
}

// Written under a temporary name, synced to disk, and renamed over `path` through `rename_durable` (both DS4META2 and
// DS4META3).  With `ssd`, the record names the conversation's extent on the store; an inconsistent one is refused,
// never written.  If rollback after a failed POSIX parent-dir sync cannot be made durable, `*may_exist` is set true.
inline bool write(const std::string& path, const std::string& identity, const std::vector<int32_t>& toks,
                  uint64_t bytes, const std::vector<int64_t>& cks, const Ssd* ssd = nullptr,
                  bool* may_exist = nullptr) {
    if (may_exist != nullptr) *may_exist = false;
    const std::string tmp = path + ".tmp";
    const bool ssd_rec = ssd != nullptr && ssd->used();
    Ssd sd;
    if (ssd_rec) {
        std::string why;
        if (!validate(*ssd, why) || ssd->blob_bytes != bytes) return false;   // the record must describe exactly this slot
        sd = *ssd;
    }
    const uint64_t magic = ssd_rec ? kMagicSsd : kMagic;
    std::FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return false;
    const uint64_t il = identity.size(), nt = toks.size(), nc = cks.size();
    bool ok = std::fwrite(&magic, 8, 1, f) == 1 && std::fwrite(&il, 8, 1, f) == 1 &&
              (il == 0 || std::fwrite(identity.data(), 1, il, f) == il) &&
              std::fwrite(&bytes, 8, 1, f) == 1 && std::fwrite(&nt, 8, 1, f) == 1 &&
              (nt == 0 || std::fwrite(toks.data(), sizeof(int32_t), nt, f) == nt) &&
              std::fwrite(&nc, 8, 1, f) == 1 &&
              (nc == 0 || std::fwrite(cks.data(), sizeof(int64_t), nc, f) == nc);
    if (ok && ssd_rec) {
        uint8_t transport = sd.transport;
        ok = std::fwrite(&sd.first_page, 8, 1, f) == 1 && std::fwrite(&sd.page_count, 8, 1, f) == 1 &&
             std::fwrite(&sd.blob_bytes, 8, 1, f) == 1 && std::fwrite(&sd.checksum, 8, 1, f) == 1 &&
             std::fwrite(&transport, 1, 1, f) == 1 && std::fwrite(sd.uuid, 1, kUuidLen, f) == (size_t) kUuidLen;
    }
    if (ok) ok = std::fwrite(&magic, 8, 1, f) == 1;
    if (ok) ok = std::fflush(f) == 0;
    if (ok) ok = sync_file(f);
    if (std::fclose(f) != 0) ok = false;
    if (!ok) {
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        return false;
    }
    return rename_durable(tmp, path, may_exist);
}

inline int seek64(std::FILE* f, int64_t off, int whence) {
#if defined(_WIN32)
    return _fseeki64(f, off, whence);
#else
    return ::fseeko(f, (off_t) off, whence);
#endif
}

inline int64_t tell64(std::FILE* f) {
#if defined(_WIN32)
    return (int64_t) _ftelli64(f);
#else
    return (int64_t) ::ftello(f);
#endif
}

// false: foreign (another identity), damaged, cut short, or not plausible (no tokens, more than max_ctx, a checkpoint
// outside the tokens).  With `ssd` a DS4META3 record is accepted only once its extent, UUID and checksum describe this
// very slot, and the extent comes back; a DS4META3 that reaches a caller with no store is refused (fail closed), so an
// SSD-backed conversation is never restored without the store it lives on.  When `io_err` is given, genuine I/O or
// permission failures (distinct from ENOENT and malformed content) set `*io_err = true` so callers can keep the file.
inline bool read(const std::string& path, const std::string& identity, int64_t max_ctx, std::vector<int32_t>& toks,
                 uint64_t& bytes, std::vector<int64_t>& cks, Ssd* ssd = nullptr, bool* io_err = nullptr) {
    if (io_err) *io_err = false;
    errno = 0;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        if (io_err && errno != ENOENT) *io_err = true;
        return false;
    }
    struct FileGuard {
        std::FILE* fp;
        ~FileGuard() { if (fp) std::fclose(fp); }
    } g{f};
    auto rd = [&](void* dst, size_t n) -> bool {
        if (n == 0) return true;
        if (std::fread(dst, 1, n, f) != n) {
            if (io_err && std::ferror(f)) *io_err = true;
            return false;
        }
        return true;
    };
    uint64_t m0 = 0, il = 0, nt = 0, nc = 0, m1 = 0;
    if (!rd(&m0, 8) || (m0 != kMagic && m0 != kMagicSsd)) return false;
    const bool ssd_rec = m0 == kMagicSsd;
    if (!rd(&il, 8) || il != identity.size()) return false;
    std::string id(il, '\0');
    if (!rd(id.empty() ? nullptr : id.data(), (size_t) il) || id != identity) return false;
    if (!rd(&bytes, 8) || !rd(&nt, 8) || nt == 0 || max_ctx <= 0 || nt > (uint64_t) max_ctx) return false;
    toks.resize((size_t) nt);
    if (!rd(toks.data(), (size_t) nt * sizeof(int32_t)) || !rd(&nc, 8) || nc > 3 + (uint64_t) kMarksMax)
        return false;
    cks.resize((size_t) nc);
    if (!rd(cks.empty() ? nullptr : cks.data(), (size_t) nc * sizeof(int64_t))) return false;
    Ssd sd;
    if (ssd_rec) {
        if (!rd(&sd.first_page, 8) || !rd(&sd.page_count, 8) ||
            !rd(&sd.blob_bytes, 8) || !rd(&sd.checksum, 8) ||
            !rd(&sd.transport, 1) || !rd(sd.uuid, kUuidLen))
            return false;
        if (sd.uuid[kUuidLen - 1] != '\0') return false;   // the record ends its UUID with a NUL: anything else is damage
        std::string why;
        if (sd.blob_bytes != bytes || !validate(sd, why)) return false;   // the record must describe exactly this slot
        if (!ssd) return false;
    }
    if (!rd(&m1, 8) || m1 != m0) return false;
    for (int64_t c : cks)
        if (c <= 0 || (uint64_t) c > nt) return false;
    if (ssd) *ssd = sd;   // a DS4META2 record: transport 0, an ordinary file slot
    return true;
}

// The cheap probe a sweep with no store judges by: opens `path` and reads only the leading 8-byte magic, true iff it
// is a DS4META3 record.  Deliberately independent of the model identity, the context length and the build flags - a
// record of another model or a longer context is still a record, and a run that cannot reach the store must leave it
// where it is rather than sweep it as stale.  Sets `*io_err = true` on non-ENOENT open/read failure.
inline bool is_ssd_meta_file(const std::string& path, bool* io_err = nullptr) {
    if (io_err) *io_err = false;
    errno = 0;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        if (io_err && errno != ENOENT) *io_err = true;
        return false;
    }
    struct FileGuard {
        std::FILE* fp;
        ~FileGuard() { if (fp) std::fclose(fp); }
    } g{f};
    uint64_t m0 = 0;
    const size_t got = std::fread(&m0, 1, sizeof(m0), f);
    if (got != sizeof(m0) && std::ferror(f)) {
        if (io_err) *io_err = true;
        return false;
    }
    return got == sizeof(m0) && m0 == kMagicSsd;
}

// Reads and self-validates the DS4META3 Ssd tail record without tying it to any model identity or context length.
// Returns true iff `path` is a structurally sound DS4META3 file, filling `out`.  Sets `*io_err = true` on non-ENOENT
// open/seek/read failure so unreadable files are never mistaken for malformed metadata.
inline bool peek_ssd_meta(const std::string& path, Ssd& out, bool* io_err = nullptr) {
    out = Ssd{};
    if (io_err) *io_err = false;
    errno = 0;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        if (io_err && errno != ENOENT) *io_err = true;
        return false;
    }
    struct FileGuard {
        std::FILE* fp;
        ~FileGuard() { if (fp) std::fclose(fp); }
    } g{f};
    if (seek64(f, 0, SEEK_END) != 0) {
        if (io_err) *io_err = true;
        return false;
    }
    const int64_t sz = tell64(f);
    if (sz < 0) {
        if (io_err) *io_err = true;
        return false;
    }
    constexpr int64_t kTail = 8 + 8 + 8 + 8 + 1 + kUuidLen + 8;   // Ssd fields + trailing magic
    if (sz < 8 + kTail) return false;
    if (seek64(f, 0, SEEK_SET) != 0) {
        if (io_err) *io_err = true;
        return false;
    }
    auto rd = [&](void* dst, size_t n) -> bool {
        if (std::fread(dst, 1, n, f) != n) {
            if (io_err && std::ferror(f)) *io_err = true;
            return false;
        }
        return true;
    };
    uint64_t m0 = 0, m1 = 0;
    if (!rd(&m0, 8) || m0 != kMagicSsd) return false;
    if (seek64(f, sz - kTail, SEEK_SET) != 0) {
        if (io_err) *io_err = true;
        return false;
    }
    Ssd sd;
    if (!rd(&sd.first_page, 8) || !rd(&sd.page_count, 8) ||
        !rd(&sd.blob_bytes, 8) || !rd(&sd.checksum, 8) ||
        !rd(&sd.transport, 1) || !rd(sd.uuid, kUuidLen) ||
        !rd(&m1, 8))
        return false;
    if (m1 != kMagicSsd || sd.uuid[kUuidLen - 1] != '\0') return false;
    std::string why;
    if (!validate(sd, why)) return false;
    out = sd;
    return true;
}

// The kept conversation `prompt` continues the furthest, and where: *len is the number of the slot's tokens that are
// the prompt's (0: none).  A conversation the prompt continues whole comes back whole (len == its size); one the prompt
// leaves part way - a retried prompt, a history re-rendered without the earlier reasoning - comes back at its latest
// checkpoint the prompt still agrees with.  Only a match longer than `floor` (what the model itself can go back to)
// counts.  The last prompt token is never covered (a prompt always reads its last token).  Ties keep the earlier slot.
struct Cand {
    const std::vector<int32_t>* tokens;
    const std::vector<int64_t>* cks;
};
inline size_t pick(const std::vector<Cand>& slots, const std::vector<int>& prompt, size_t floor, size_t* len) {
    *len = 0;
    if (prompt.size() < 2) return SIZE_MAX;
    size_t best = SIZE_MAX;
    for (size_t i = 0; i < slots.size(); ++i) {
        const std::vector<int32_t>& t = *slots[i].tokens;
        const size_t lim = std::min(t.size(), prompt.size() - 1);
        size_t c = 0;
        while (c < lim && t[c] == prompt[c]) ++c;
        size_t u = c == t.size() ? c : 0;
        if (u == 0)
            for (int64_t k : *slots[i].cks)
                if ((size_t) k <= c && (size_t) k > u) u = (size_t) k;
        if (u > *len && u > floor) {
            best = i;
            *len = u;
        }
    }
    return best;
}

}  // namespace strata::ds4::slotmeta
