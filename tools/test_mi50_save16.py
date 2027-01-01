#!/usr/bin/env python3
"""Exercise the MI50 replay spill using production slot admission and a blocked file writer."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


CXX = os.environ.get('CXX', 'c++')
SRC = Path(__file__).resolve().parents[1] / 'engine/src/dsv41_mi50'


def harness():
    source = (SRC / 'ds4_main.cpp').read_text(encoding='utf-8')

    def between(first, after):
        start = source.index(first)
        return source[start:source.index(after, start)]

    return (TEST.replace('@SLOTS@', between('struct Slot {', 'const std::string slot_identity ='))
            .replace('@PUT@', between('strata::ds4::save16::Spill spill;', 'const auto slot_take ='))
            .replace('@TAKE@', between('const auto slot_take =', 'const size_t best = order[picked]')))


TEST = r'''
#include "ds4_save16.hpp"
#include "ds4_slotmeta.hpp"
#include "ds4_slot_warm17.hpp"
#include <cassert>
#include <memory>
#include <stdexcept>
#include <thread>

struct Model {
    std::vector<int32_t> ids{9, 8, 7, 6};
    const auto& tokens() const { return ids; }
    std::vector<int64_t> check_positions() const { return {2}; }
    uint64_t slot_save(std::vector<uint8_t>& out, std::string&) { out.push_back(1); return 1; }
};

void exercise(bool save16, long long owner) {
    Model m;
    @SLOTS@
    (void) slot_seq;
    namespace fs = std::filesystem;
    strata::ds4::slot_ram17::Cache slot_read_cache(128);
    auto meta_of = [](const std::string& p) { return p.substr(0, p.size() - 4) + ".meta"; };
    auto meta_read = [](const auto& p, auto& t, auto& n, auto& c, auto* sd) {
        return strata::ds4::slotmeta::read(p, "test-model", 32, t, n, c, sd);
    };
    const int slot_max = 2;
    const size_t slot_min = 2;
    std::filesystem::path slot_dir;
    std::string message;
    auto note = [&](const std::string& msg) { message = msg; };
    auto gb = [](uint64_t) { return std::string("test"); };
    auto slot_count = [&](int& ram, int& disk) {
        for (auto& s : slots) ++(s.data ? ram : disk);
    };
    auto slot_drop = [&](size_t i) { slots.erase(slots.begin() + i); };
    for (int id : {1, 2})
        slots.push_back({{id}, "", 1, ++slot_clock, std::make_shared<std::vector<uint8_t>>(1), {}, {}});
    std::swap(slots[0], slots[1]);
    std::promise<void> started, release;
    auto gate = release.get_future();
    const auto engine = std::this_thread::get_id();
    const bool background = save16 && owner >= 0;
    int writes = 0;
    auto slot_write_file = [&](size_t i) {
        assert((engine != std::this_thread::get_id()) == background);
        assert(i == 1 && slots[i].tokens[0] == 1 && slots.size() == 3);
        if (background) {
            started.set_value();
            gate.wait();
        }
        ++writes;
        slots[i].data.reset();
        return true;
    };
    @PUT@
    @TAKE@
        return len;
    };
    slot_put("", owner);
    bool whole = true;
    if (background) {
        started.get_future().wait();
        assert(message.find("SSD spill pending") != std::string::npos);
        // No slot list access or join while this request can restore in place.
        assert(slot_take({9, 8, 7}, 2, whole) == 0 && !whole);
        assert(!spill.start(8, 1, slot_write_file));
        spill.finish(owner + 1);
        release.set_value();
    }
    assert(slot_take({9, 8, 7}, 1, whole) == 2);
    assert(writes == 1 && !slots[1].data);
    // An identical snapshot supersedes the last RAM copy without another spill.
    slot_put("", owner);
    spill.finish(owner);
    assert(slots.size() == 3 && writes == 1);
    // Both operations must surface a previous worker error before
    // scanning or modifying the list, even if the task is already done.
    auto error = [](size_t) -> bool { throw std::runtime_error("spill"); };
    assert(spill.start(9, 1, error));
    try { slot_take({9, 8, 7}, 1, whole); assert(false); } catch (const std::runtime_error&) {}
    assert(spill.start(9, 1, error));
    try { slot_put(""); assert(false); } catch (const std::runtime_error&) {}
    // A replay of an identical verified SSD snapshot must not re-enter
    // the dirty queue. Removing its record must restore the ordinary path.
    slots.clear();
    strata::ds4::slotmeta::Ssd sd{};
    sd.first_page = 1;
    sd.page_count = sd.blob_bytes = sd.transport = 1;
    strata::ds4::slotmeta::set_uuid(sd, "01234567-89ab-cdef-0123-456789abcdef");
    const std::string file = "slot-checked.bin";
    assert(strata::ds4::slotmeta::write(meta_of(file), "test-model", m.ids, 1, {2}, &sd));
    slots.push_back({m.ids, file, 1, ++slot_clock, nullptr, {2}, sd});
    assert(slot_read_cache.put(strata::ds4::slot_ram17::ssd_key(file, sd, m.ids),
                               std::make_shared<std::vector<uint8_t>>(1, 1)));
    slot_put("", owner);
    assert(slots.size() == 1 && !slots[0].data && dedup_count == 1 && dedup_bytes == 1);
    fs::remove(meta_of(file));
    slot_put("", owner);
    assert(slots.size() == 2 && slots[1].data && dedup_count == 1);
}

int main() {
    using namespace strata::ds4::save16;
    assert(!dirty_budget(nullptr) && !dirty_budget("") && !dirty_budget("0") && !dirty_budget("-1"));
    assert(!dirty_budget("32MB") && !dirty_budget("17592186044416") && !dirty_budget("18446744073709551616"));
    assert(dirty_budget("3072") == (uint64_t{3} << 30));
    struct Row { bool data; uint64_t bytes, used; };
    std::vector<Row> rows{{false, 128, 0}, {true, 20, 2}, {true, 10, 1}, {true, 70, 3}};
    assert(pressure(rows, 3, 100).victim == SIZE_MAX);
    assert(pressure(rows, 3, 0).victim == SIZE_MAX);
    assert(pressure(rows, 2, 0).victim == 2 && pressure(rows, 2, 0).last);
    assert(pressure(rows, 128, 90).victim == 2 && pressure(rows, 128, 90).last);
    assert(pressure(rows, 128, 89).victim == 2 && !pressure(rows, 128, 89).last);
    assert(pressure(rows, 128, 64).victim == 3 && !pressure(rows, 128, 64).last);
    rows.erase(rows.begin() + 2);
    assert(pressure(rows, 128, 89).victim == 1 && pressure(rows, 128, 89).last);
    rows[1].data = false;
    assert(pressure(rows, 128, 89).victim == SIZE_MAX);
    assert(replay(true, true, 3401, 3401, 3400));
    assert(!replay(false, true, 3401, 3401, 3400));
    assert(!replay(true, false, 3401, 3401, 3400));
    assert(!replay(true, true, 3401, 3400, 3400));
    assert(!replay(true, true, 3401, 3401, 2889));
    assert(!replay(true, true, 3401, 3401, -1));
    assert(!replay(true, true, 0, 0, -1));
    exercise(false, 1);
    exercise(true, -1);
    exercise(true, 42);

    int calls = 0;
    Spill spill;
    struct LaunchFailure {
        LaunchFailure() = default;
        LaunchFailure(const LaunchFailure&) { throw std::bad_alloc(); }
        bool operator()(size_t) const { assert(false); return false; }
    };
    assert(!spill.start(1, 0, LaunchFailure{}));
    assert(spill.start(1, 4, [&](size_t i) { assert(i == 4); ++calls; return false; }));
    spill.finish(1);
    assert(calls == 1);
    assert(spill.start(2, 0, [&](size_t) -> bool { ++calls; throw std::runtime_error("worker"); }));
    try { spill.drain(); assert(false); } catch (const std::runtime_error&) {}
    spill.drain();
    assert(calls == 2);
    {
        Spill unwind;
        assert(unwind.start(1, 0, [&](size_t) { ++calls; return true; }));
    }
    assert(calls == 3);
}
'''


@unittest.skipUnless(shutil.which(CXX), 'requires a C++17 compiler')
class Save16Test(unittest.TestCase):
    def test_replay_and_eviction(self):
        flags = ['-std=c++17', '-O1', '-Wall', '-Wextra', '-Werror', '-pthread', '-I', str(SRC)]
        if os.environ.get('UBSAN') == '1':
            flags += ['-fsanitize=undefined', '-fno-sanitize-recover=all']
        with tempfile.TemporaryDirectory(prefix='strata-spill-') as tmp:
            binary = Path(tmp) / 'spill'
            subprocess.run([CXX, *flags, '-x', 'c++', '-', '-o', str(binary)],
                           input=harness(), text=True, check=True)
            subprocess.run([str(binary)], cwd=tmp, timeout=15, check=True,
                           env={**os.environ, "DS4_MI50_SLOT_DEDUP17": "1"})


if __name__ == '__main__':
    unittest.main()
