#!/usr/bin/env python3
"""Lossless IQ4_NL Engram planning and rollback tests.

CXX=g++ UBSAN=1 python3 tools/test_mi50_egunique17.py
CXX=clang++ UBSAN=1 python3 tools/test_mi50_egunique17.py
EGUNIQUE17_BENCH=1 python3 tools/test_mi50_egunique17.py
"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "engine/src/dsv41_mi50"
CXX = os.environ.get("CXX", "c++")


TEST = r"""
#include "ds4_egunique17.hpp"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <vector>

using strata::ds4::eg_unique17;
constexpr size_t stride = 6336, meta = stride - 4;
constexpr int width = 144, pitch = 256, cols = 24;
using Bytes = std::vector<uint8_t>;

uint16_t get(const uint8_t* src) {
    uint16_t x;
    std::memcpy(&x, src, sizeof(x));
    return x;
}

void guards() {
    uint8_t byte = 17;
    assert(!eg_unique17(nullptr, 768, stride));
    for (int rows : {INT_MIN,-1,0,1,256,511,513,767,4095,4097,4352,INT_MAX})
        assert(!eg_unique17(&byte, rows, stride));
    for (size_t s : {size_t(0), stride-1, stride+1, SIZE_MAX})
        assert(!eg_unique17(&byte, 768, s));
    assert(byte == 17);
}

void verify(Bytes& data, size_t offset, const std::vector<int>& ids, bool fallback = false) {
    const int rows = (int) ids.size();
    uint8_t* host = data.data() + offset;
    const auto before = data;
    const int padded = eg_unique17(host, rows, stride);
    if (fallback) {
        assert(!padded && data == before);
        return;
    }
    std::vector<int> expected(rows, -1), first;
    for (int t = 0; t < rows; ++t) {
        int& id = expected.at(ids[t]);
        if (id < 0) {
            id = (int) first.size();
            first.push_back(t);
        }
        assert(get(host + t*stride + meta) == id);
    }
    assert(padded == ((int(first.size()) + 255) & ~255) && padded < rows);
    for (int t = 0; t < rows; ++t) {
        auto* p = host + t*stride;
        assert(get(p+meta+2) == (t < (int)first.size() ? first[t] : 0));
        const int from = get(host + get(p+meta)*stride + meta+2);
        for (int c = 0; c < cols; ++c)
            assert(!std::memcmp(p+c*pitch, host+from*stride+c*pitch, width));
    }
    for (int t = 0; t < rows; ++t) {
        auto* p = host + t*stride;
        // Remove the only allowed modifications before comparing all guards,
        // ignored column bytes, scale bytes and payload against the original.
        std::memcpy(p+meta, before.data()+offset+t*stride+meta, 4);
    }
    assert(data == before);
    assert(eg_unique17(host, rows, stride) == padded);
    const auto planned = data;
    assert(eg_unique17(host, rows, stride) == padded && data == planned);
}

void bench(uint8_t* host, int rows, int unique) {
    using Clock = std::chrono::steady_clock;
    double us[31];
    for (double& elapsed : us) {
        auto start = Clock::now();
        const int n = eg_unique17(host, rows, stride);
        elapsed = std::chrono::duration<double, std::micro>(Clock::now()-start).count();
        assert(n == (unique > rows-256 ? 0 : (unique+255)&~255));
    }
    std::sort(us,us+31);
    std::printf("egunique17 rows=%d unique=%d median_us=%.2f\n",rows,unique,us[15]);
}

void pattern(int rows, int unique, size_t offset, bool measure) {
    Bytes buf(offset + rows*stride + 19, 0x5a);
    auto* host = buf.data()+offset;
    std::vector<int> ids(rows);
    // Insert duplicates before some representatives, including late arrivals.
    for (int t = 0; t < rows; ++t) {
        const int id = ids[t] = t < rows-unique ? unique-1 : t-(rows-unique);
        auto* p = host + t*stride;
        std::memset(p, t%251, stride);
        for (int c = 0; c < cols; ++c) {
            uint32_t state = 0x85ebca6bu * (1 + 24*id + c);
            for (int j = 0; j < width; j+=4) {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                std::memcpy(p+c*pitch+j, &state, 4);
            }
        }
    }
    verify(buf,offset,ids,unique>rows-256);
    if (measure) bench(host,rows,unique);
}

void every_byte() {
    // Each distinct row differs from row zero in a single byte. Reuse the
    // same metadata across plans, moving the difference through all blocks.
    constexpr int rows=512;
    Bytes buf(rows*stride);
    std::vector<int> ids(rows);
    for (int j=0;j<width;++j) {
        for (int c=0;c<cols;++c) {
            const size_t start=(c+1)*stride+c*pitch;
            if (j) buf[start+j-1]=0;
            buf[start+j]=1;
            ids[c+1]=c+1;
        }
        verify(buf,0,ids);
    }
}

void collisions() {
    constexpr int rows=512;
    Bytes buf(1 + rows*stride + 9, 0);
    uint8_t* host=buf.data()+1;
    std::vector<int> ids(rows);
    // Force equal samples. A mismatch at the very last useful byte of
    // any column must be recognized, even after an earlier plan was stored.
    verify(buf,1,ids);
    for (int c=0;c<cols;++c) {
        host[(rows-1-c)*stride+c*pitch+width-1]=1;
        ids[rows-1-c]=c+1;
    }
    verify(buf,1,ids);
    for (int t=1;t<=7;++t) {
        host[t*stride+63]=uint8_t(t);
        ids[t]=cols+t;
    }
    verify(buf,1,ids); // 32 distinct rows in one chain
    host[8*stride+64]=1;
    ids[8]=32;
    verify(buf,1,ids,true); // cap, including preservation of stale metadata
}

int main() {
    guards();
    collisions();
    every_byte();
    const bool measure = std::getenv("EGUNIQUE17_BENCH") != nullptr;
    for (int rows : {512,768,3072,4096}) {
        pattern(rows,1,0,measure);
        pattern(rows,rows/2,1,measure);
        pattern(rows,rows-256,0,measure && rows!=512);
        pattern(rows,rows-255,3,false);
        pattern(rows,rows,0,measure);
    }
    for (int n : {255,257,511}) pattern(768,n,7,false);
}
"""


@unittest.skipUnless(shutil.which(CXX), "requires a C++17 compiler")
class EgUnique17Test(unittest.TestCase):
    def test_lossless(self):
        flags = ["-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror", "-I", str(SRC)]
        if os.environ.get("UBSAN") == "1":
            flags += ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
        with tempfile.TemporaryDirectory(prefix="strata-egunique17-") as tmp:
            binary = Path(tmp) / "probe"
            subprocess.run([CXX, *flags, "-x", "c++", "-", "-o", str(binary)],
                           input=TEST, text=True, check=True)
            subprocess.run([str(binary)], cwd=tmp, timeout=120, check=True)


if __name__ == "__main__":
    unittest.main()
