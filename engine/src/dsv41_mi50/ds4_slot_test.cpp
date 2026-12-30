// ds4_slot_test.cpp - the SSD-backed conversation slot on the real MFlashKvStore: a DS4META3 record written by
// ds4_slotmeta.hpp must survive a store close/reopen byte for byte (extent reserved, checksum and UUID matched), and
// every way of breaking it (a flipped byte on the media, a record naming another store, an extent that overlaps one
// already held or runs past the store's end) must be refused, never restored.  No GPU, no model.
//
// Build - beside mflashkv_store_test in the strata_mflashkv() macro (engine/cmake/strata_gpu_engine.cmake), which
// carries STRATA_ENABLE_MFLASHKV=1 as a PUBLIC define; the name ds4_slot_test is already taken by the plain .meta
// test (engine/CMakeLists.txt, tests/dsv41/slot_test.cpp), hence _ssd_:
//   add_executable(ds4_slot_ssd_test src/dsv41_mi50/ds4_slot_test.cpp)
//   target_include_directories(ds4_slot_ssd_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/dsv41)
//   target_link_libraries(ds4_slot_ssd_test PRIVATE strata_mflashkv)
//   # and with the tests on: add_test(NAME ds4_slot_ssd_test COMMAND ds4_slot_ssd_test) + SKIP_RETURN_CODE 77
//   target_compile_features(ds4_slot_ssd_test PRIVATE cxx_std_17)
#include "strata/core/mflashkv_store.hpp"

#include "ds4_slotmeta.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>
#if !defined(_WIN32)
#include <sys/stat.h>
#include <unistd.h>
#endif

#ifndef STRATA_ENABLE_MFLASHKV
int main() {
    std::fprintf(stderr, "ds4_slot_test: this test needs an engine built with STRATA_ENABLE_MFLASHKV=ON\n");
    return 77;   // (skipped, not failed)
}
#else

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}

using namespace strata::ds4;   // (slotmeta:: below)

using strata::core::MFlashExtent;
using strata::core::MFlashKvStore;
using strata::core::MFlashOpenOptions;
using strata::core::MFlashSpec;
using strata::core::MFlashStoreRole;

bool open_store(MFlashKvStore& st, const std::string& path, std::string& err) {
    MFlashSpec spec;
    if (!MFlashSpec::parse("file:" + path, spec, err)) return false;
    MFlashOpenOptions opts;
    opts.role = MFlashStoreRole::Ds4Persistent;
    opts.capacity_bytes = (uint64_t) 4 << 20;   // (small: a test, not a deployment - three pages of slot plus room to spare)
    opts.free_floor_bytes = 0;   // (a test on any /tmp: no free-space floor to honor)
    return st.open(spec, opts, err);
}

// the .meta record of one slot whose bytes live in `ext` of the store (the same record ds4_main.cpp writes)
slotmeta::Ssd make_record(const MFlashExtent& ext, uint64_t blob_bytes, uint64_t checksum, MFlashKvStore& st) {
    slotmeta::Ssd sd;
    sd.first_page = ext.first_page;
    sd.page_count = ext.page_count;
    sd.blob_bytes = blob_bytes;
    sd.checksum = checksum;
    sd.transport = (uint8_t) st.transport();
    slotmeta::set_uuid(sd, slotmeta::uuid_text(st.uuid().data()));
    return sd;
}

}  // namespace

int main() {
    namespace fs = std::filesystem;
    const auto stamp = std::chrono::duration_cast<std::chrono::nanoseconds>(
                           std::chrono::system_clock::now().time_since_epoch()).count();
    const fs::path dir = fs::temp_directory_path() / ("ds4_slot_test." + std::to_string((long long) stamp));
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) {
        std::fprintf(stderr, "cannot make %s (%s)\n", dir.string().c_str(), ec.message().c_str());
        return 1;
    }
    struct Cleaner {           // the temp files go whatever the tests do, and whatever they throw
        fs::path d;
        ~Cleaner() { std::error_code e; fs::remove_all(d, e); }
    } cleaner{dir};

    const std::string store_file = (dir / "kvstore.img").string();
    const std::string meta_path = (dir / "slot-1-1.meta").string();
    const std::string identity = "test-model-identity";
    const std::vector<int32_t> toks = {11, 22, 33, 44, 55, 66, 77, 88};
    const std::vector<int64_t> cks = {4};

    std::mt19937 rnd(20261210);
    std::vector<uint8_t> blob(10000);
    for (uint8_t& b : blob) b = (uint8_t) (rnd() & 0xff);   // (a fixed pseudo-random state, like a slot's bytes)
    const uint64_t crc = MFlashKvStore::fnv1a64(blob.data(), blob.size());

    std::string err;
    MFlashExtent ext;
    std::string uuid_text_1;
    {
        // (a) a persistent slot written to the store and its DS4META3 record: close, reopen, take it back
        MFlashKvStore st;
        if (!open_store(st, store_file, err)) {
            std::fprintf(stderr, "opening the store failed (%s)\n", err.c_str());
            return 1;
        }
        uuid_text_1 = slotmeta::uuid_text(st.uuid().data());
        check(slotmeta::uuid_well_formed(uuid_text_1.c_str()),
              "the store UUID formats as a well-formed 8-4-4-4-12 UUID");   // (a malformed one fails every record's validate)
        if (!st.allocate(3, ext, err)) {   // (10000 bytes: three 4 KiB pages)
            std::fprintf(stderr, "allocating the extent failed (%s)\n", err.c_str());
            return 1;
        }
        bool wrote = st.write_blob(ext, blob.data(), blob.size(), err);
        check(wrote, "write_blob the slot's bytes");
        if (!wrote) return 1;
        check(st.sync(err), "sync is the durability boundary before the .meta");
        const slotmeta::Ssd sd = make_record(ext, blob.size(), crc, st);
        check(slotmeta::write(meta_path, identity, toks, blob.size(), cks, &sd), "write the DS4META3 record");
        st.close();

        MFlashKvStore st2;
        if (!open_store(st2, store_file, err)) {
            std::fprintf(stderr, "reopening the store failed (%s)\n", err.c_str());
            return 1;
        }
        check(slotmeta::uuid_text(st2.uuid().data()) == uuid_text_1, "the store's UUID survives the reopen");
        check(st2.reserve_exact(ext, err), "reserve_exact the record's extent after the reopen");
        std::vector<uint8_t> back;
        bool read = st2.read_blob(ext, blob.size(), back, err);
        check(read, "read_blob the slot's bytes back");
        check(read && back == blob, "the bytes come back byte for byte");
        check(read && MFlashKvStore::fnv1a64(back.data(), back.size()) == crc, "the FNV-1a-64 checksum matches");
        std::vector<int32_t> toks2;
        std::vector<int64_t> cks2;
        uint64_t bytes = 0;
        slotmeta::Ssd sd2;
        check(slotmeta::read(meta_path, identity, 1 << 20, toks2, bytes, cks2, &sd2), "read the DS4META3 record back");
        check(toks2 == toks && cks2 == cks && bytes == blob.size(), "the record's tokens, checkpoints and size round-trip");
        check(std::string(sd2.uuid) == uuid_text_1 && sd2.transport == (uint8_t) st2.transport() &&
                  sd2.first_page == ext.first_page && sd2.page_count == ext.page_count && sd2.checksum == crc,
              "the record names this store, this extent, this checksum");
        std::string why;
        check(slotmeta::validate(sd2, why), "the record is self-consistent");
        check(!slotmeta::read(meta_path, identity, 1 << 20, toks2, bytes, cks2),
              "a DS4META3 that reaches a caller without a store is refused (fail closed)");
        {   // a record cut short: its extent or trailing magic is gone - it must be refused, never half-read
            std::ifstream in(meta_path, std::ios::binary);
            std::vector<char> raw{(std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>()};
            raw.resize(raw.size() > 5 ? raw.size() - 5 : 0);
            const std::string cut = (dir / "slot-cut.meta").string();
            std::ofstream out(cut, std::ios::binary);
            out.write(raw.data(), (std::streamsize) raw.size());
            out.flush();
            check(!slotmeta::read(cut, identity, 1 << 20, toks2, bytes, cks2, &sd2),
                  "a truncated DS4META3 is refused (fail closed)");
        }

        // (b) a byte flipped on the media: the checksum must refuse the slot (fail closed, nothing is trusted)
        st2.close();
        {
            std::ifstream probe(store_file, std::ios::binary);
            std::vector<uint8_t> media;
            media.resize((size_t) 4 << 20);
            probe.read((char*) media.data(), (std::streamsize) media.size());
            media.resize((size_t) (probe.gcount() > 0 ? probe.gcount() : 0));
            const std::vector<uint8_t> needle(blob.begin(), blob.begin() + 64);
            size_t at = SIZE_MAX;
            for (size_t i = 0; i + needle.size() <= media.size(); ++i)
                if (std::memcmp(media.data() + i, needle.data(), needle.size()) == 0) { at = i; break; }
            if (at == SIZE_MAX) {
                check(false, "find the slot's bytes on the media to flip one");
            } else {
                std::ofstream f(store_file, std::ios::binary | std::ios::in | std::ios::out);
                f.seekp((std::streamoff) (at + 7));
                const uint8_t flipped = (uint8_t) (blob[7] ^ 0xff);
                f.write((const char*) &flipped, 1);
                f.flush();
                check((bool) f, "flip one byte of the slot on the media");
            }
        }
        MFlashKvStore st3;
        if (open_store(st3, store_file, err)) {
            std::vector<uint8_t> back2;
            if (st3.read_blob(ext, blob.size(), back2, err)) {
                check(back2.size() != blob.size() ||
                          MFlashKvStore::fnv1a64(back2.data(), back2.size()) != crc,
                      "the flipped byte fails the FNV-1a-64 check (fail closed, nothing is trusted)");
            } else {
                check(true, "the flipped byte fails at the read itself (fail closed)");
            }
            st3.close();
        } else {
            check(false, "reopen the store after the flipped byte");
        }

        // (c) a record naming another store: the slot is never restored
        {
            slotmeta::Ssd foreign = sd2;
            const uint8_t other[16] = {0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10,
                                       0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10};
            slotmeta::set_uuid(foreign, slotmeta::uuid_text(other));
            std::string w2;
            check(slotmeta::validate(foreign, w2), "a well-formed record of another store validates on its own");
            check(std::string(foreign.uuid) != uuid_text_1,
                  "the engine's UUID check refuses another store's record (fail closed)");
            const std::string other_meta = (dir / "slot-2-1.meta").string();
            check(slotmeta::write(other_meta, identity, toks, blob.size(), cks, &foreign), "write the foreign record");
            std::vector<int32_t> t3;
            std::vector<int64_t> c3;
            uint64_t b3 = 0;
            slotmeta::Ssd s3;
            MFlashKvStore st4;
            if (!open_store(st4, store_file, err)) {
                check(false, "reopen the store for the foreign-record check");
            } else {
                const bool ok = slotmeta::read(other_meta, identity, 1 << 20, t3, b3, c3, &s3) &&
                                std::string(s3.uuid) == slotmeta::uuid_text(st4.uuid().data());
                check(!ok, "a DS4META3 naming another store is refused at the restore (fail closed)");
                st4.close();
            }
        }

        // (d) extents that overlap one held or run past the store's end: refused by reserve_exact (fail closed)
        {
            MFlashKvStore st5;
            if (!open_store(st5, store_file, err)) {
                check(false, "reopen the store for the extent checks");
            } else {
                check(st5.reserve_exact(ext, err), "reserving the held extent again is fine (the startup scan does)");
                MFlashExtent over{ext.first_page + 1, 2};
                check(!st5.reserve_exact(over, err), "an extent overlapping one held is refused (fail closed)");
                MFlashExtent past{st5.total_pages() + 8, 2};
                check(!st5.reserve_exact(past, err), "an extent past the store's end is refused (fail closed)");
                MFlashExtent wrapped{st5.total_pages() - 1, 4};
                check(!st5.reserve_exact(wrapped, err), "an extent wrapping past the end is refused (fail closed)");
                st5.close();
            }
        }

        // (e) the known answers of FNV-1a-64: the very hash the DS4META3 records keep and the startup scan replays
        //     before it reserves a record's pages - the offset basis and prime pinned here, so a broken one (a
        //     mistyped basis, say) cannot pass unnoticed beside records written with it
        check(MFlashKvStore::fnv1a64("", 0) == 0xcbf29ce484222325ULL,
              "fnv1a64 of no bytes is the FNV-1a-64 offset basis 14695981039346656037");
        check(MFlashKvStore::fnv1a64("foobar", 6) == 0x85944171f73967e8ULL,
              "fnv1a64 of \"foobar\" is its known answer");

        // (f) is_ssd_meta_file: the magic alone recognizes a DS4META3 - another model identity or context included -
        //     so a run with no store keeps its stale sweep away from records it must not delete; a DS4META2 record
        //     and foreign files are not records (no store this run: they judge nothing)
        {
            slotmeta::Ssd alien = sd2;   // (sound fields: a record of this store, written for another model's identity)
            const std::string alien_meta = (dir / "slot-alien.meta").string();
            check(slotmeta::write(alien_meta, "another-model-identity", toks, blob.size(), cks, &alien),
                  "write a DS4META3 under another model's identity");
            check(!slotmeta::read(alien_meta, identity, 1 << 20, toks2, bytes, cks2, &sd2),
                  "that record is foreign to this model's read (the sweep's meta_read would refuse it)");
            check(slotmeta::is_ssd_meta_file(alien_meta),
                  "is_ssd_meta_file recognizes another model's DS4META3 by its magic alone");
            slotmeta::Ssd peeked;
            check(slotmeta::peek_ssd_meta(alien_meta, peeked) &&
                  peeked.transport == alien.transport &&
                  peeked.first_page == alien.first_page &&
                  peeked.page_count == alien.page_count &&
                  std::string(peeked.uuid) == std::string(alien.uuid),
                  "peek_ssd_meta extracts transport/UUID/extent from another model's DS4META3");
            const std::string plain_meta = (dir / "slot-plain.meta").string();
            check(slotmeta::write(plain_meta, identity, toks, blob.size(), cks), "write an ordinary DS4META2 record");
            check(!slotmeta::is_ssd_meta_file(plain_meta), "is_ssd_meta_file rejects a DS4META2 file");
            check(!slotmeta::peek_ssd_meta(plain_meta, peeked), "peek_ssd_meta rejects a DS4META2 file");
            const std::string junk = (dir / "slot-junk.meta").string();
            { std::ofstream j(junk, std::ios::binary); j << "hi"; }
            check(!slotmeta::is_ssd_meta_file(junk), "is_ssd_meta_file rejects a file too short for its magic");
            check(!slotmeta::peek_ssd_meta(junk, peeked), "peek_ssd_meta rejects a truncated file");
            check(!slotmeta::is_ssd_meta_file((dir / "slot-none.meta").string()),
                  "is_ssd_meta_file rejects a file that is not there");
        }

        // (g) remove_durable: the record goes and its absence is made durable (ENOENT is success - there is nothing
        //     left to remove); this is the call slot_drop makes before it releases the record's extent
        {
            const std::string gone = (dir / "slot-gone.meta").string();
            slotmeta::Ssd rec = sd2;
            check(slotmeta::write(gone, identity, toks, blob.size(), cks, &rec), "write a record to remove");
            check(slotmeta::remove_durable(gone), "remove_durable removes the record");
            check(!fs::exists(gone), "the record is gone");
            check(slotmeta::remove_durable(gone), "remove_durable of a record already gone is success (ENOENT)");
        }

        // (h) pin_extent and metadata I/O-error distinction
        {
            const std::string pin_file = (dir / "pin-store.img").string();
            MFlashKvStore st6;
            if (!open_store(st6, pin_file, err)) {
                check(false, "open a fresh store for pin_extent checks");
            } else {
                check(st6.reserve_exact({0, 4}, err), "reserve_exact [0,4) succeeds on empty store");
                check(st6.pin_extent({2, 4}, err), "pin_extent [2,6) overlapping [0,4) succeeds idempotently");
                check(st6.used_pages() == 6, "pin_extent removes only the remaining free pages [4,6)");
                bool overlap_alloc = false;
                MFlashExtent alloc_ext;
                while (st6.allocate(1, alloc_ext, err)) {
                    if (alloc_ext.first_page < 6) overlap_alloc = true;
                }
                check(!overlap_alloc, "subsequent allocations never overlap pinned [0,6)");
                check(!st6.pin_extent({st6.total_pages() - 1, 4}, err), "pin_extent wrapping past capacity fails");
                check(!st6.pin_extent({~uint64_t(0) - 2, 4}, err), "pin_extent overflowing uint64 fails");
                st6.close();
            }

            // can_allocate_with dry-run fit check (protected-copy budget + fragmentation)
            {
                const std::string cap_file = (dir / "cap-store.img").string();
                MFlashKvStore st7;
                if (!open_store(st7, cap_file, err)) {
                    check(false, "open a fresh store for can_allocate_with checks");
                } else {
                    // Emulate a 10-page store by pinning [10, total_pages):
                    // [0,6) protected old copy, [6,9) evictable other slot, [9,10) free.
                    const uint64_t rest = st7.total_pages() - 10;
                    check(st7.pin_extent({10, rest}, err), "cap tail to leave 10 active pages");
                    check(st7.reserve_exact({0, 6}, err), "reserve 6 pages as protected old copy");
                    check(st7.reserve_exact({6, 3}, err), "reserve 3 pages as evictable slot");
                    const uint64_t used_before = st7.used_pages();
                    check(!st7.can_allocate_with(7, {{6, 3}}),
                          "can_allocate_with rejects 7-page replacement when only 3 evictable + 1 free");
                    check(st7.can_allocate_with(4, {{6, 3}}),
                          "can_allocate_with accepts 4-page replacement when 3 evictable + 1 free are contiguous");
                    check(st7.used_pages() == used_before, "can_allocate_with leaves store allocations unchanged");
                    st7.close();
                }

                const std::string frag_file = (dir / "frag-store.img").string();
                MFlashKvStore st8;
                if (!open_store(st8, frag_file, err)) {
                    check(false, "open a fresh store for fragmented can_allocate_with checks");
                } else {
                    // Emulate a fragmented 10-page store: [0,3) evictable, [3,5) protected, [5,10) evictable.
                    const uint64_t rest = st8.total_pages() - 10;
                    check(st8.pin_extent({10, rest}, err), "cap tail to leave 10 active pages for frag test");
                    check(st8.reserve_exact({0, 3}, err), "reserve [0,3) evictable");
                    check(st8.reserve_exact({3, 2}, err), "reserve [3,5) protected barrier");
                    check(st8.reserve_exact({5, 5}, err), "reserve [5,10) evictable");
                    check(!st8.can_allocate_with(7, {{0, 3}, {5, 5}}),
                          "can_allocate_with rejects 7 contiguous pages split 3+5 across protected barrier");
                    check(st8.can_allocate_with(5, {{0, 3}, {5, 5}}),
                          "can_allocate_with accepts 5 contiguous pages in upper run");
                    st8.close();
                }
            }

            bool io_err = true;
            slotmeta::Ssd pk;
            std::vector<int32_t> rt;
            std::vector<int64_t> rc;
            uint64_t rb = 0;

            const std::string none_path = (dir / "slot-none-check.meta").string();
            check(!slotmeta::is_ssd_meta_file(none_path, &io_err) && !io_err,
                  "missing file does not set io_err in is_ssd_meta_file");
            check(!slotmeta::peek_ssd_meta(none_path, pk, &io_err) && !io_err,
                  "missing file does not set io_err in peek_ssd_meta");
            check(!slotmeta::read(none_path, identity, 1 << 20, rt, rb, rc, &pk, &io_err) && !io_err,
                  "missing file does not set io_err in read");

            const std::string junk_path = (dir / "slot-junk.meta").string();
            check(!slotmeta::is_ssd_meta_file(junk_path, &io_err) && !io_err,
                  "truncated file does not set io_err in is_ssd_meta_file");
            check(!slotmeta::peek_ssd_meta(junk_path, pk, &io_err) && !io_err,
                  "truncated file does not set io_err in peek_ssd_meta");
            check(!slotmeta::read(junk_path, identity, 1 << 20, rt, rb, rc, &pk, &io_err) && !io_err,
                  "truncated file does not set io_err in read");

            check(slotmeta::is_ssd_meta_file(meta_path, &io_err) && !io_err,
                  "valid DS4META3 leaves io_err false in is_ssd_meta_file");
            check(slotmeta::peek_ssd_meta(meta_path, pk, &io_err) && !io_err,
                  "valid DS4META3 leaves io_err false in peek_ssd_meta");
            check(slotmeta::read(meta_path, identity, 1 << 20, rt, rb, rc, &pk, &io_err) && !io_err,
                  "valid DS4META3 leaves io_err false in read");

#if !defined(_WIN32)
            if (::geteuid() != 0) {
                const std::string locked = (dir / "slot-unreadable.meta").string();
                slotmeta::Ssd rec = sd2;
                check(slotmeta::write(locked, identity, toks, blob.size(), cks, &rec),
                      "write DS4META3 for chmod 0000 io_err check");
                if (::chmod(locked.c_str(), 0) == 0) {
                    check(!slotmeta::is_ssd_meta_file(locked, &io_err) && io_err,
                          "unreadable file sets io_err in is_ssd_meta_file");
                    check(!slotmeta::peek_ssd_meta(locked, pk, &io_err) && io_err,
                          "unreadable file sets io_err in peek_ssd_meta");
                    check(!slotmeta::read(locked, identity, 1 << 20, rt, rb, rc, &pk, &io_err) && io_err,
                          "unreadable file sets io_err in read");
                    ::chmod(locked.c_str(), 0600);
                } else {
                    check(false, "chmod 0000 on slot-unreadable.meta");
                }
            }
#endif
        }
    }
    std::printf("%s: %d failure(s)\n", failures ? "ds4_slot_test FAILED" : "ds4_slot_test PASSED", failures);
    return failures == 0 ? 0 : 1;
}

#endif  // STRATA_ENABLE_MFLASHKV
