#!/usr/bin/env python3
"""Replay the MI50 compact Q8 address calculation on resident and streamed sets."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

if __package__:
    from . import mi50_light16 as probe
else:
    import mi50_light16 as probe


CXX = os.environ.get("CXX", "c++")


def harness():
    cu = (probe.ROOT / "ds4_iq.cu").read_text(encoding="utf-8")
    kernel = probe.part(cu, "void __launch_bounds__(kThreads) light_q8_kernel", "    const size_t at =")
    model = (probe.ROOT / "ds4_model.cu").read_text(encoding="utf-8")
    return (TEST.replace("@ADDRESS@", kernel[kernel.index("    int lr;"):])
            .replace("@VIEW@", probe.part(model, "prompt::Light16View light;", "gg::set_gate_up(sa,")))


TEST = r'''
#include "ds4_prompt_meta16.hpp"
#include <cassert>
#include <random>
#include <utility>
using namespace strata::ds4;
using std::size_t;
constexpr int kLightRows = 16;
using Rows = std::vector<std::pair<int,size_t>>;
template<bool Compact>
void address(Rows& out, const int* bounds, int row0, int q0, int y) {
    struct { unsigned y; } blockIdx{(unsigned) y};
    @ADDRESS@
    out.emplace_back(lr,qr);
}
struct Chunk {
    bool flow = true;
    prompt::Light16Map light_map;
    int *bounds = nullptr, *bc_pin = nullptr;
    uint64_t light_rows = 0, light_padded = 0;
};
static size_t tiles, dense, live;
void validate(Chunk& c, const int* d_bounds, const int* b, int i0, int j) {
    // The deployed fat path removes experts with 24 or more rows.
    struct { int n_exp, max_rows; } sa{j-i0, 0};
    for (int e = i0; e < j; ++e) {
        int n = b[e+1] - b[e];
        if (n < 24) sa.max_rows = std::max(sa.max_rows,n);
    }
    const auto rows = c.light_rows, padded = c.light_padded;
    @VIEW@
    assert(light.rows);
    Rows expected, old, selected;
    for (int e = i0; e < j; ++e) {
        int n = b[e+1] - b[e];
        if (n <= 16)
            for (int k = 0; k < n; ++k)
                expected.emplace_back(b[e]-b[i0]+k,16*(e-i0)+k);
    }
    for (int y = 0; y < (j-i0)*16; ++y)
        address<false>(old,d_bounds+i0,b[i0],0,y);
    for (int y = 0; y < light.count; ++y)
        address<true>(selected,light.rows,b[i0],light.q0,y);
    assert(old == expected && selected == expected);
    assert(c.light_rows - rows == expected.size());
    assert(c.light_padded - padded == (sa.max_rows ? size_t(j-i0)*16 : 0));
    ++tiles;
    dense += (j-i0)*16;
    live += light.count;
}
int main() {
    std::minstd_rand rng(1214);
    Chunk c;
    std::vector<int> packet(8192), dev(packet.size());
    c.bc_pin = packet.data();
    for (int width : {1,2,7,8,19,32,63,128}) {
        for (int rep = 0; rep < 40; ++rep) {
            std::vector<int> b{int(rng()%2048)};
            const int nv = rng()%384;
            struct Item { int v; const uint8_t *reuse_from, *reuse_to; };
            std::vector<Item> items;
            uint8_t ring[128]{};
            const int phase = rng()%width;
            for (int i = 0; i < 384; ++i) {
                constexpr int counts[] = {0,0,1,2,3,7,8,9,15,16,17,18,23,24,25,97,768};
                int n = counts[rng()%17];
                if (i == 383) n = 1;
                b.push_back(b.back()+n);
                if (i >= nv && (n || (rng()&1))) items.push_back({i, (rep&1)?ring:nullptr, nullptr});
            }
            c.bounds = b.data();
            auto at = [&](size_t i) -> const Item& { return items.at(i-phase); };
            prompt::LayerMeta meta;
            assert(meta.pack(packet.data(),packet.size(),b,phase,items.size(),ring,width,1,at));
            const size_t original = meta.words;
            std::vector<int> baseline(packet.begin(),packet.begin()+original);
            c.light_map.append(meta,packet.data(),dev.data(),packet.size(),b,nv,items.size());
            assert(c.light_map.rows && std::equal(baseline.begin(),baseline.end(),packet.begin()));
            std::copy_n(packet.begin(),meta.words,dev.begin());
            auto group = [&](const int* db, const int* bb, int first, int end) {
                while (first < end) {
                    int j = first+1;
                    while (j < end && bb[j+1]-bb[first] <= 768) ++j;
                    validate(c,db,bb,first,j);
                    first = j;
                }
            };
            const int split = rng()%(nv+1);
            group(c.bounds,b.data(),0,split);
            group(c.bounds,b.data(),split,nv);
            for (int i = 0; i < (int)items.size();) {
                int n = std::min({(int)items.size()-i,std::max(1,width/2),width-(i+phase)%width});
                group(dev.data()+i,packet.data()+i,0,n);
                i += n;
            }
            const auto used = meta.words;
            meta.words = original;
            c.light_map.append(meta,packet.data(),dev.data(),used-1,b,nv,items.size());
            assert(!c.light_map.rows && meta.words == original);
            assert(std::equal(baseline.begin(),baseline.end(),packet.begin()));
            c.light_map.append(meta,packet.data(),dev.data(),used,b,nv,items.size());
            assert(c.light_map.rows && meta.words == used);
        }
    }
    assert(tiles > 10000 && 2*live < dense);
    // Both halves of the packed address can reach their last legal value.
    prompt::LayerMeta meta;
    meta.words = 2;
    packet[0] = 65520; packet[1] = 65536;
    std::vector<int> b(2048,0);
    c.light_map.append(meta,packet.data(),dev.data(),packet.size(),b,2047,1);
    assert(c.light_map.rows && packet[17] == 0x7fffffff);
    meta.words = 2;
    packet[1] = 65537;
    c.light_map.append(meta,packet.data(),dev.data(),packet.size(),b,2047,1);
    assert(!c.light_map.rows);
    packet[1] = 65536;
    c.light_map.append(meta,packet.data(),dev.data(),packet.size(),b,2047,2);
    assert(!c.light_map.rows);
}
'''


class TestLight16(unittest.TestCase):
    @unittest.skipUnless(shutil.which(CXX), "requires a C++17 compiler")
    def test_exact_addresses(self):
        flags = ["-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror"]
        if os.environ.get("UBSAN") == "1":
            flags += ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
        with tempfile.TemporaryDirectory(prefix="strata-light16-") as tmp:
            path = Path(tmp) / "probe"
            subprocess.run([CXX, *flags, "-I", str(probe.ROOT), "-x", "c++", "-", "-o", str(path)],
                           input=harness(), text=True, check=True)
            subprocess.run([str(path)], timeout=30, check=True)

    def test_standalone_probe(self):
        src = probe.source()
        self.assertIn("void __launch_bounds__(kThreads) light_q8_kernel", src)
        for value in ("true", "false"):
            self.assertEqual(src.count(f"strata_ds4_launch(light_q8_kernel<{value}>"), 1)


if __name__ == "__main__":
    unittest.main()
