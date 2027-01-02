#!/usr/bin/env python3
"""Replay deferred slot validation through the production scanner, restore, drop and SSD writer."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import test_mi50_slot_ram17 as ram


def harness():
    source = (ram.SRC / "ds4_main.cpp").read_text(encoding="utf-8")

    def part(a, b):
        start = source.index(a)
        return source[start:source.index(b, start)]

    shared = ram.TEST.split("static void write_file(")[0]
    shared = shared.replace("int transport() const { return 1; }", """
    int backend = 1;
    int transport() const { return backend; }
    uint64_t pages = 100000;
    bool full = false, write_fault = false;
    bool can_allocate_with(uint64_t n, const std::vector<MFlashExtent>& v) const {
        return !full || v.size() >= n;
    }
    bool allocate(uint64_t n, MFlashExtent& ext, std::string&) {
        if (full) return false;
        ext = {reserved.count(99) ? 100u : 99u, n};
        assert(reserved.insert(ext.first_page).second);
        return true;
    }
    bool write_blob(MFlashExtent ext, const uint8_t* buf, uint64_t n, std::string&) {
        if (write_fault) return false;
        blobs[ext.first_page].assign(buf, buf+n);
        return true;
    }
    bool sync(std::string&) { return true; }
    """).replace("return 100000;", "return pages;")
    shared = shared.replace("void release(const MFlashExtent&) {", """
    void release(const MFlashExtent& ext) {
        assert(reserved.erase(ext.first_page) == 1);
        full = false;""")
    shared = shared.replace("struct FakeModel {", "struct FakeModel { int max_context() const { return 4096; }")
    definitions = """
#define STRATA_ENABLE_MFLASHKV 1
#define STRATA_USE_HIP 1
#define STRATA_EXPERIMENTAL_GFX906 1
namespace strata::core { enum MFlashTransport { FileDirect=1, RawLocal=2 }; }
"""
    code = definitions + shared + DRIVER
    for mark, first, last in (
        ("PROOF", "enum class SsdVerify", "#endif"),
        ("SLOTS", "struct Slot {", "const std::string slot_identity ="),
        ("META", "const auto gb = [](uint64_t b)", "// false: an SSD slot"),
        ("SCAN", "if (slot_max > 0) {\n        std::error_code ec;\n        std::filesystem::create_directories(slot_dir, ec);",
         "// READY precedes the optional slot scan."),
        ("DROP", "const auto slot_drop = [&](size_t i) -> bool {", "const auto slot_count ="),
        ("TAKE", "const auto slot_take =", "// SHARED STARTS (#607):"),
        ("WRITE", "const auto slot_write_ssd =", "\n#endif"),
    ):
        code = code.replace("@"+mark+"@", part(first, last))
    stamp = 'std::to_string(stamp) + "-" + std::to_string(++slot_seq)'
    assert code.count(stamp) == 1
    code = code.replace(stamp, '((scenario=="collision" && attempt==0) || scenario=="exhaust" ? std::string("1") : ('+stamp+'))')
    code = code.replace("const auto slot_age_days = [](fs::file_time_type t) {", """
    int gate_calls = 0;
    const auto slot_age_days = [&](fs::file_time_type t) {
        if (scenario=="age-edge" && t==fs::last_write_time(slot_dir/"slot-1.meta"))
            return ++gate_calls==1 ? 7.0 : 7.001;""")
    assert "if (old.state != Slot::State::Normal) continue;" in part("if (slot_dedup &&", "slots.push_back({t,")
    return code


DRIVER = r"""
static void example(const fs::path& slot_dir, const std::string& scenario) {
    using namespace strata::ds4;
    fs::create_directories(slot_dir);
    FakeModel m;
    const std::string slot_identity = "model";
    int slot_max=8, slot_days=7;
    bool ssd_store_open=true, ssd_alloc_blocked=false;
    auto kv_store = std::make_unique<strata::core::MFlashKvStore>();
    auto& store=*kv_store;
    const std::string kv_store_uuid = "01234567-89ab-cdef-0123-456789abcdef";
    const auto note = [](const std::string&) {};
    const auto slot_trim = [](const std::string&) {};
    const auto reset_or_die = [&] { ++m.reset_calls; };
    const auto check_gpu_clean = [] {};
    slot_ram17::Cache slot_read_cache(scenario=="no-cache" ? 0 : 64);
    @SLOTS@
    @META@
    @DROP@
    @WRITE@
    save16::Spill spill;
    @TAKE@
    setenv("DS4_MI50_SLOT_COLD17",scenario=="off" ? "01" : "1",1);
    setenv("DS4_MI50_SLOT_WARM17",scenario=="no-warm" ? "0" : "1",1);
    setenv("DS4_MI50_SLOT_PIPE17","1",1);
    if (scenario=="tight") store.pages=3;
    if (scenario=="raw") store.backend=2;
    const auto now=fs::file_time_type::clock::now();
    auto file = [&](int id) { return slot_dir/("slot-"+std::to_string(id)+".meta"); };
    auto add = [&](int id, int page, int age, bool foreign=false) {
        auto& payload=store.blobs[page];
        payload.assign(64,(uint8_t)page);
        auto sd=make_ssd(page,payload);
        sd.transport=store.backend;
        if (foreign) sd.uuid[0]='a';
        std::vector<int32_t> tokens{id,2,3};
        std::vector<int64_t> marks;
        if (scenario.find("retry-")==0) {
            if (id==3) {
                tokens={1,2,7};
                marks={(scenario=="retry-chain" || scenario=="retry-restore") ? 1 : 2};
            }
            if (id==2 && scenario=="retry-chain") tokens={1,2};
            if (id==1 && scenario=="retry-restore") marks={2};
        }
        assert(meta_write(file(id).string(),tokens,64,marks,&sd));
        fs::last_write_time(file(id),now-std::chrono::seconds(age));
    };
    add(1,0,300);
    add(2,1,200);
    add(3,2,10);
    if (scenario=="overlap") add(4,1,120);
    if (scenario=="age") {
        add(4,3,8*86400);
        add(5,4,50,true);
    }
    if (scenario=="bad" || scenario=="failed-delete" || scenario=="pressure-bad" ||
        scenario=="pressure-delete" || scenario=="retry-bad" || scenario=="retry-delete") store.blobs[0][9]^=1;
    @SCAN@
    using State = Slot::State;
    assert(!ssd_alloc_blocked);
    if (scenario=="overlap") {
        assert(slots.size()==2 && store.page_calls==4 && store.reserved.size()==3);
        assert(fs::exists(file(2)) && fs::exists(file(4)));
        return;
    }
    assert(slots.size()==3 && store.reserved.size()==3);
    if (scenario=="tight" || scenario=="raw" || scenario=="no-cache" ||
        scenario=="off" || scenario=="no-warm") {
        assert(store.page_calls==3);
        for (const Slot& s : slots) assert(s.state==State::Normal);
        return;
    }
    if (scenario=="age") {
        assert(store.page_calls==2 && !fs::exists(file(4)) && fs::exists(file(5)));
    } else assert(store.page_calls==1);
    assert(slots[0].state==State::Deferred && slots[1].state==State::Deferred && slots[2].state==State::Normal);
    assert(slot_read_cache.size()==1 && !store.read_calls);
    assert(!slot_read_cache.find(slot_ram17::ssd_key(slots[0].path,slots[0].ssd,slots[0].tokens)));
    store.page_calls=0;
    store.checksum_calls=0;
    bool whole=false;
    if (scenario=="age-edge") {
        assert(gate_calls==1 && fs::exists(file(1)));
        return;
    }
    if (scenario=="retry-delete" || scenario=="pressure-delete") {
        fs::remove(file(1));
        fs::create_directory(file(1));
        std::ofstream(file(1)/"block") << "x";
    }
    if (scenario.find("retry-")==0) {
        store.fail_read=scenario=="retry-io" || scenario=="retry-chain" || scenario=="retry-floor";
        if (scenario=="retry-short") store.blobs[0].pop_back();
        m.fail_load=scenario=="retry-model" || scenario=="retry-gpu";
        m.fail_dev_err=scenario=="retry-gpu";
        m.fail_restore=scenario=="retry-restore";
        const bool floor=scenario=="retry-floor";
        auto n=slot_take({1,2,m.fail_restore ? 8 : 3,99},floor ? 2 : 0,whole);
        assert(!whole && !store.page_calls && store.read_calls==(scenario=="retry-chain" ? 2 : 1));
        assert(m.load_calls==(floor ? 0 : 1));
        if (m.fail_load || m.fail_restore || floor) {
            assert(!n && m.reset_calls==(m.fail_restore ? 1 : 0));
        } else {
            assert(n==(scenario=="retry-chain" ? 1u : 2u));
            assert(m.restore_calls==1 && m.pos()==(int64_t)n);
            assert(m.last_ptr && *m.last_ptr==2);
            assert(slot_take({1,2,3,99},0,whole)==n);
            assert(store.read_calls==(scenario=="retry-chain" ? 2 : 1));
        }
        return;
    }
    if (scenario=="good" || scenario=="age" || scenario=="io" || scenario=="short" || scenario=="gpu") {
        if (scenario=="io" || scenario=="short") {
            if (scenario=="io") store.fail_read=true;
            else store.blobs[0].pop_back();
            assert(!slot_take({1,2,3,99},0,whole));
            assert(!store.checksum_calls && !m.load_calls && slots[0].state==State::Pinned);
            assert(fs::exists(file(1)) && store.reserved.count(0));
            store.fail_read=false;
            store.blobs[0].resize(64);
            assert(!slot_take({1,2,3,99},0,whole) && store.read_calls==1);
            return;
        }
        if (scenario=="gpu") {
            m.fail_load=m.fail_dev_err=true;
            assert(!slot_take({1,2,3,99},0,whole));
            assert(slots[0].state==State::Normal && store.checksum_calls==1);
            assert(slot_read_cache.size()==1 && fs::exists(file(1)));
            return;
        }
        assert(slot_take({1,2,3,99},0,whole)==3 && whole);
        assert(slot_take({1,2,3,99},0,whole)==3 && whole);
        assert(store.read_calls==1 && store.checksum_calls==1 && !store.page_calls && m.load_calls==2);
        assert(slots[0].state==State::Normal);
        assert(slot_drop(0) && !store.page_calls && !store.reserved.count(0));
    } else if (scenario=="bad" || scenario=="failed-delete") {
        // Even a stale cache entry under the exact key cannot bypass deferred FNV.
        slot_read_cache.put(slot_ram17::ssd_key(slots[0].path,slots[0].ssd,slots[0].tokens),
                            std::make_shared<std::vector<uint8_t>>(64,0));
        if (scenario=="failed-delete") {
            fs::remove(file(1));
            fs::create_directory(file(1));
            std::ofstream(file(1)/"block") << "x";
        }
        assert(!slot_take({1,2,3,99},0,whole));
        assert(!m.load_calls && store.read_calls==1 && store.checksum_calls==1 && !store.page_calls);
        if (scenario=="failed-delete") {
            assert(slots[0].state==State::Pinned && store.reserved.count(0));
            assert(!slot_take({1,2,3,99},0,whole) && store.read_calls==1);
        } else assert(!fs::exists(file(1)) && !store.reserved.count(0));
    } else if (scenario=="drop") {
        store.fault=0;
        assert(!slot_drop(0) && fs::exists(file(1)) && store.reserved.count(0));
        assert(slots[0].state==State::Pinned && !store.release_calls);
        store.fault=UINT64_MAX;
        assert(!slot_drop(0) && fs::exists(file(1)) && !store.release_calls && store.page_calls==1);
    } else {
        const bool pressure=scenario.find("pressure")==0;
        const bool unrelated=pressure || scenario=="collision" || scenario=="exhaust";
        const bool fault=scenario=="pressure-io" || scenario=="replace-io";
        store.full=pressure;
        if (fault) store.fault=0;
        store.write_fault=scenario=="replace-write";
        slots[2].used=0;  // the newest verified warm record is now first in LRU order
        auto data=std::make_shared<std::vector<uint8_t>>(64,9);
        slots.push_back({{unrelated ? 55 : 1,2,3,99},"",64,++slot_clock,data,{},{}});
        assert(spill.start(9,slots.size()-1,slot_write_ssd));
        spill.finish(9);
        for (const auto& s : slots) assert(!s.data);
        if (fault || scenario=="pressure-delete") {
            assert(store.reserved.count(0) && fs::exists(file(1)) && slots[0].state==State::Pinned);
            assert(store.reserved.count(99) && !slot_drop(0));
            assert(store.reserved.count(2)==(pressure ? 0u : 1u));
            const auto checked=store.page_calls;
            slots.push_back({{1,2,3,100},"",64,++slot_clock,data,{},{}});
            assert(spill.start(10,slots.size()-1,slot_write_ssd));
            spill.finish(10);
            assert(store.reserved.count(100) && store.reserved.count(0));
            assert(fs::exists(file(1)) && store.page_calls==checked);
        } else if (scenario=="collision") {
            assert(store.reserved.count(99) && fs::exists(file(1)));
            assert(slots.size()==4 && slots[0].state==State::Deferred);
        } else if (store.write_fault || scenario=="exhaust") {
            assert(store.reserved.size()==3 && slots.size()==3);
            assert(fs::exists(file(1)) && fs::exists(file(3)) && !store.reserved.count(99));
            assert(store.release_calls==1);
        } else {
            assert(store.reserved.count(99) && slots.size()==3);
            if (scenario=="pressure-good") {
                assert(!fs::exists(file(3)) && fs::exists(file(1)) && store.page_calls==2);
            } else {
                assert(!fs::exists(file(1)) && fs::exists(file(3)));
                assert(store.page_calls==(pressure ? 2 : 1));
            }
        }
    }
}

int main() {
    for (auto s : {"off","no-cache","no-warm","raw","tight","overlap","age","good","io","short",
                   "gpu","bad","failed-delete","drop","replace","replace-io","replace-write",
                   "pressure-good","pressure-io","pressure-bad","collision","exhaust","age-edge",
                   "retry-bad","retry-io","retry-short","retry-delete","retry-chain","retry-restore",
                   "retry-floor","retry-gpu","retry-model","pressure-delete"}) example(s,s);
}
"""


@unittest.skipUnless(sys.platform.startswith("linux") and shutil.which(ram.CXX), "requires Linux and C++17")
class SlotCold17(unittest.TestCase):
    def test_scanner_and_spill(self):
        flags = ["-std=c++17", "-O1", "-Werror", "-Wall", "-Wextra", "-pthread"]
        if os.environ.get("UBSAN") == "1":
            flags += ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
        with tempfile.TemporaryDirectory(prefix="slotcold17-") as work:
            exe = Path(work) / "cold"
            subprocess.run([ram.CXX, *flags, "-I", str(ram.SRC), "-x", "c++", "-", "-o", str(exe)],
                           input=harness(), text=True, check=True)
            out = subprocess.run([str(exe)], text=True, cwd=work, capture_output=True, timeout=30)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn("slotcold17 active=1 checked=1 checked_bytes=64 deferred=2 deferred_bytes=128", out.stderr)
            self.assertIn("slotcold17 active=0 checked=3 checked_bytes=192 deferred=0", out.stderr)


if __name__ == "__main__":
    unittest.main()
