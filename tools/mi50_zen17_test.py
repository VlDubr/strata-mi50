#!/usr/bin/env python3
"""Compile and verify the actual engine/src/dsv41_mi50/ds4_iq_cpu.cpp DS4_Q3K_ZEN17 path.

Tests:
  - Baseline portable compile (no global -mavx2), -Wall -Wextra, optional ASAN/UBSAN
  - Default-off, mode=1 (nt>=3), mode=2 (nt>=2), mode=3 (nt>=1), DS4_GG_IQ256=0 override
  - Non-matching shape / type / r1-r0 < 4 fallback
  - 0-ULP bit-exactness vs exact scalar Q3_K reference (nt=1,2,3,4,5,6,8,9, -128 edge, scale bounds, guards)
  - Self-check disable path when baseline oracle disagrees
  - Multi-threaded pool invocation (first-use std::call_once race check)

Usage:
  python3 tools/mi50_zen17_test.py [--cc g++] [--ubsan]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

HARNESS = r'''
#include "ds4_gguf_cpu.hpp"
#include "ds4_pool.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static std::atomic<long> g_gg_calls{0};
static bool g_corrupt_oracle = false;

static uint16_t u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }

static float fp16_to_f32_ref(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1fu;
    const uint32_t m = h & 0x3ffu;
    uint32_t b;
    if (e == 0) {
        const float f = (float) m * 5.9604644775390625e-8f;
        std::memcpy(&b, &f, 4);
        b |= s;
    } else if (e == 31) {
        b = s | 0x7f800000u | (m << 13);
    } else {
        b = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

static float ref_q3_k(const uint8_t* row, int nb, const uint8_t* act) {
    float acc[8] = {};
    for (int i = 0; i < nb; ++i) {
        const uint8_t* w = row + (size_t) i * 110;
        const uint8_t* y = act + (size_t) i * 292;
        float dy;
        std::memcpy(&dy, y, 4);
        const float dw = fp16_to_f32_ref(u16(w + 108));
        int dot[8] = {};
        for (int j = 0; j < 256; ++j) {
            const int s = j / 16;
            const int scale = ((w[96 + s % 8] >> (4 * (s / 8))) & 15) +
                              (((w[104 + s % 4] >> (2 * (s / 4))) & 3) << 4) - 32;
            const int code = ((w[32 + 32 * (j / 128) + j % 32] >> (2 * ((j / 32) % 4))) & 3)
                             - ((w[j % 32] >> (j / 32)) & 1 ? 0 : 4);
            dot[(j / 4) % 8] += scale * code * (int) (int8_t) y[4 + j];
        }
        const float d = dw * dy;
        for (int k = 0; k < 8; ++k) acc[k] = std::fma(d, (float) dot[k], acc[k]);
    }
    acc[0] += acc[4]; acc[1] += acc[5]; acc[2] += acc[6]; acc[3] += acc[7];
    acc[0] += acc[2]; acc[1] += acc[3];
    acc[0] += acc[1];
    return acc[0];
}

namespace strata::ds4::gguf {
bool tq_cpu_type(int) { return false; }
int tq_cpu_act() { return -1; }
bool tq_cpu_fmt(int, int, int, int, IqCpu&, std::string&) { return false; }
void tq_cpu_quant(const float*, int, void*) {}
void tq_cpu_gate_up(const IqCpu&, const uint8_t*, const uint8_t*, const void* const*, int, float* const*, int, int, float) {}
void tq_cpu_down(const IqCpu&, const uint8_t*, const void* const*, int, float* const*, int, int) {}

bool gg_cpu_type(int type) { return type == 11 || type == 16 || type == 17 || type == 22; }
bool gg_cpu_fmt(int tg, int td, int n_embd, int n_ff, IqCpu& f, std::string&) {
    f.tg = tg; f.td = td; f.n_embd = n_embd; f.n_ff = n_ff;
    f.gu_act = 15; f.d_act = 15;
    f.gu_row = (size_t) (n_embd / 256) * 66;
    f.d_row = (size_t) (n_ff / 256) * 110;
    f.act_bytes = (size_t) (n_embd / 256) * 292;
    f.h_bytes = (size_t) (n_ff / 256) * 292;
    return true;
}
void gg_cpu_quant(int, const float*, int, void*) {}
void gg_cpu_gate_up(const IqCpu&, const uint8_t*, const uint8_t*, const void* const*, int, float* const*, int, int, float) {}
void gg_cpu_down(const IqCpu& f, const uint8_t* down, const void* const* hq, int nt, float* const* out, int r0, int r1) {
    g_gg_calls.fetch_add(1, std::memory_order_relaxed);
    const int nb = f.n_ff / 256;
    for (int t = 0; t < nt; ++t) {
        for (int r = r0; r < r1; ++r) {
            float v = ref_q3_k(down + (size_t) r * f.d_row, nb, (const uint8_t*) hq[t]);
            if (g_corrupt_oracle && t == 0 && r == r0) v += 1.0f;
            out[t][r] = v;
        }
    }
}
}  // namespace strata::ds4::gguf

int main(int argc, char** argv) {
    const int expect_mode = argc > 1 ? std::atoi(argv[1]) : 0;
    const bool corrupt = argc > 2 && std::atoi(argv[2]) != 0;
    g_corrupt_oracle = corrupt;

    namespace gg = strata::ds4::gguf;
    gg::IqCpu f;
    std::string err;
    if (!gg::iq_cpu_fmt(16, 11, 5120, 2304, f, err)) {
        std::fprintf(stderr, "fmt failed: %s\n", err.c_str());
        return 2;
    }

    constexpr int kRows = 67, kGuard = 4, kBlocks = 9;
    std::mt19937 gen(20270102);
    std::vector<uint8_t> w((size_t) kRows * f.d_row);
    for (auto& b : w) b = (uint8_t) gen();
    for (int j = 0; j < kRows * kBlocks; ++j) {
        uint8_t* b = w.data() + (size_t) j * 110;
        if (j < 2) std::memset(b, j & 1 ? 0xff : 0x00, 96);
        if (j < 4) std::memset(b + 96, j & 2 ? 0xff : 0x00, 12);
        const uint16_t dw = (uint16_t) ((gen() & 0x83ffu) | ((7u + gen() % 9u) << 10));
        std::memcpy(b + 108, &dw, 2);
    }

    auto run_case = [&](const gg::IqCpu& fmt, int nt, int r0, int r1, bool expect_gg) {
        std::vector<std::vector<uint8_t>> acts((size_t) nt, std::vector<uint8_t>(fmt.h_bytes));
        std::vector<const void*> ap((size_t) nt);
        std::vector<std::vector<float>> ref((size_t) nt, std::vector<float>(kRows + 2 * kGuard, -777.f));
        std::vector<std::vector<float>> got = ref;
        std::vector<float*> rp((size_t) nt), gp((size_t) nt);
        for (int t = 0; t < nt; ++t) {
            for (size_t i = 0; i < fmt.h_bytes; ++i) acts[(size_t) t][i] = (uint8_t) gen();
            for (int i = 0; i < fmt.n_ff / 256; ++i) {
                uint8_t* blk = acts[(size_t) t].data() + (size_t) i * 292;
                const float d = (i == 0 && t == 0) ? 0.0f : ((int)(gen() % 2001) - 1000) * 0.00017f;
                std::memcpy(blk, &d, 4);
                if (i == 2) std::memset(blk + 4, t & 1 ? 127 : 128, 256);
                blk[4 + (i * 37 + t * 19) % 256] = 128;
            }
            ap[(size_t) t] = acts[(size_t) t].data();
            rp[(size_t) t] = ref[(size_t) t].data() + kGuard;
            gp[(size_t) t] = got[(size_t) t].data() + kGuard;
            for (int r = r0; r < r1; ++r) {
                float v = ref_q3_k(w.data() + (size_t) r * fmt.d_row, fmt.n_ff / 256, (const uint8_t*) ap[(size_t) t]);
                if (g_corrupt_oracle && t == 0 && r == r0) v += 1.0f;
                ref[(size_t) t][kGuard + r] = v;
            }
        }
        // Trigger first-use self_check on a throwaway check if needed, then count calls cleanly
        const long before = g_gg_calls.load();
        gg::iq_cpu_down(fmt, w.data(), ap.data(), nt, gp.data(), r0, r1);
        const long delta = g_gg_calls.load() - before;
        for (int t = 0; t < nt; ++t) {
            if (std::memcmp(ref[(size_t) t].data(), got[(size_t) t].data(), ref[(size_t) t].size() * sizeof(float)) != 0) {
                std::fprintf(stderr, "MISMATCH mode=%d corrupt=%d nt=%d r=[%d,%d) t=%d\n",
                             expect_mode, (int) corrupt, nt, r0, r1, t);
                return false;
            }
        }
        if (expect_gg && delta == 0) {
            std::fprintf(stderr, "EXPECTED gg_cpu_down fallback mode=%d corrupt=%d nt=%d r=[%d,%d)\n",
                         expect_mode, (int) corrupt, nt, r0, r1);
            return false;
        }
        if (!expect_gg && delta != 0) {
            std::fprintf(stderr, "EXPECTED zen17 dispatch mode=%d nt=%d r=[%d,%d), saw %ld gg calls\n",
                         expect_mode, nt, r0, r1, delta);
            return false;
        }
        return true;
    };

    // Prime self-check once with concurrent workers so std::call_once is exercised under threads
    if (expect_mode > 0) {
        std::vector<uint8_t> act0((size_t) 4 * f.h_bytes, 1);
        for (int t = 0; t < 4; ++t)
            for (int i = 0; i < kBlocks; ++i) {
                const float d = 0.01f;
                std::memcpy(act0.data() + ((size_t) t * kBlocks + i) * 292, &d, 4);
            }
        const void* ap[4] = {act0.data(), act0.data() + f.h_bytes, act0.data() + 2 * f.h_bytes, act0.data() + 3 * f.h_bytes};
        std::vector<float> ob(4 * 64);
        strata::ds4::Pool pool(3, {}, 200);
        pool.run(8, [&](int j) {
            float* op[4] = {ob.data() + 0, ob.data() + 64, ob.data() + 128, ob.data() + 192};
            (void) j;
            gg::iq_cpu_down(f, w.data(), ap, 4, op, 0, 16);
        });
    }

    const int need = expect_mode == 1 ? 3 : expect_mode == 2 ? 2 : expect_mode == 3 ? 1 : 9999;
    for (int nt : {1, 2, 3, 4, 5, 6, 8, 9}) {
        const bool expect_gg = corrupt || (nt < need);
        if (!run_case(f, nt, 0, 64, expect_gg)) return 1;
        if (!run_case(f, nt, 3, 19, expect_gg)) return 1;
    }
    // Small tile (< 4 rows) must always fall back
    if (!run_case(f, 4, 5, 8, true)) return 1;
    // Non-matching type / act / width / stride must always fall back
    gg::IqCpu bad = f;
    bad.td = 16;
    if (!run_case(bad, 4, 0, 16, true)) return 1;
    bad = f; bad.d_act = 8;
    if (!run_case(bad, 4, 0, 16, true)) return 1;
    bad = f; bad.n_ff = 2048; bad.d_row = 8 * 110; bad.h_bytes = 8 * 292;
    if (!run_case(bad, 4, 0, 16, true)) return 1;
    bad = f; bad.d_row = f.d_row + 16;
    // Skip ref check on mismatched stride: just verify dispatch falls back
    {
        std::vector<uint8_t> a0(4 * f.h_bytes, 0), wbad(16 * bad.d_row, 0);
        const void* ap[4] = {a0.data(), a0.data() + f.h_bytes, a0.data() + 2 * f.h_bytes, a0.data() + 3 * f.h_bytes};
        std::vector<float> ob(4 * 16);
        float* op[4] = {ob.data(), ob.data() + 16, ob.data() + 32, ob.data() + 48};
        const long before = g_gg_calls.load();
        gg::iq_cpu_down(bad, wbad.data(), ap, 4, op, 0, 16);
        if (g_gg_calls.load() == before) {
            std::fprintf(stderr, "EXPECTED fallback for non-standard d_row\n");
            return 1;
        }
    }
    std::printf("PASS mode=%d corrupt=%d\n", expect_mode, (int) corrupt);
    return 0;
}
'''


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cc", default=os.environ.get("CXX", "g++"))
    ap.add_argument("--ubsan", action="store_true")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="mi50_zen17_test_") as td:
        src = Path(td) / "harness.cpp"
        exe = Path(td) / "test"
        src.write_text(HARNESS, encoding="utf-8")
        cmd = [
            args.cc, "-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror",
            f"-I{ROOT / 'engine' / 'src' / 'dsv41_mi50'}",
            "-pthread",
        ]
        if args.ubsan:
            cmd += ["-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer"]
        cmd += [str(src), str(ROOT / "engine" / "src" / "dsv41_mi50" / "ds4_iq_cpu.cpp"), "-o", str(exe)]
        subprocess.run(cmd, check=True)

        cases = [
            ({}, 0, 0),
            ({"DS4_Q3K_ZEN17": "0"}, 0, 0),
            ({"DS4_Q3K_ZEN17": "1", "DS4_ZEN17_VERBOSE": "1"}, 1, 0),
            ({"DS4_Q3K_ZEN17": "2"}, 2, 0),
            ({"DS4_Q3K_ZEN17": "3"}, 3, 0),
            ({"DS4_Q3K_ZEN17": "1", "DS4_GG_IQ256": "0"}, 0, 0),
            ({"DS4_Q3K_ZEN17": "1", "DS4_ZEN17_VERBOSE": "1"}, 1, 1),
        ]
        for extra_env, mode, corrupt in cases:
            env = dict(os.environ)
            env.pop("DS4_Q3K_ZEN17", None)
            env.pop("DS4_GG_IQ256", None)
            env.pop("DS4_ZEN17_VERBOSE", None)
            env.update(extra_env)
            subprocess.run([str(exe), str(mode), str(corrupt)], env=env, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
