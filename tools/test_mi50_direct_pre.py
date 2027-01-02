#!/usr/bin/env python3
"""Exercise MI50 device gates and the decode layer's pre hand-off on a CPU."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


CXX = os.environ.get('CXX', 'c++')
SRC = Path(__file__).resolve().parents[1] / 'engine/src/dsv41_mi50'


def harness():
    model = (SRC / 'ds4_model.cu').read_text(encoding='utf-8')
    header = (SRC / 'ds4_kernels.cuh').read_text(encoding='utf-8')
    first = header.index('struct Xfer {')
    flags = model.index('bool direct_pre =')
    publish = model.index('route_publish(d.glog,')
    publish_mode = model[publish:model.index(');', publish)].rsplit(',', 1)[1].strip()
    load = model.index('#if defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906)',
                       model.index('devs.resize(ids.size())'))
    xfer = model.index('Xfer hand_xfer(')
    guard = model.index('const bool hc_pair =')
    attn = model.index('if (hc_pair)', guard)
    ffn = model.index('bool gate_ready17 =', attn)
    post = model.index('hc_post(d.moe_out, d.h,', ffn)
    sync = model.index('hc_post(d.moe_out, d.h,', post + 1)
    return (TEST.replace('@FLAGS@', model[flags:model.index('cudaStream_t st =', flags)])
            .replace('@PUBLISH_MODE@', publish_mode)
            .replace('@LOAD@', model[load:model.index('CK(cudaStreamCreateWithFlags', load)])
            .replace('@XFER@', header[first:header.index('\n};', first)] + '\n};')
            .replace('@HAND@', model[xfer:model.index('\n    }', xfer)] + '\n    }')
            .replace('@GUARD@', model[guard:model.index(';', guard) + 1])
            .replace('@ATTN@', model[attn:model.index('else', attn)])
            .replace('@FFN@', model[ffn:model.index('dump_sub(d, "f_post"', ffn)])
            .replace('@ASYNC@', model[post:model.index('prof_mark(d, 5)', post)])
            .replace('@SYNC@', model[sync:model.index('if (phases && T == 1)', sync)]))


TEST = r'''
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#define CK(e) do { e; } while (0)
constexpr int H = 4, D = 16, cap = 16, cudaMemcpyDeviceToDevice = 2, cudaSuccess = 0;
struct Dev {
    @FLAGS@
    int id, glog = 0, mix = 0, hccnt = 0, f_post = 0, f_comb = 0, x = 0, moe_out = 0;
    int a_post = 0, a_comb = 0;
    float p[cap*8], ap[cap*8], fp[cap*8], topk[cap*4]{}, cand[cap*4]{};
    float *pre = p, *a_pre = ap, *f_pre = fp;
    float a[cap*H*D]{}, b[cap*H*D]{}, *h = a, *h2 = b;
};
struct cudaDeviceProp { const char* gcnArchName; int warpSize; };
@XFER@
struct Trial {
    struct { bool gguf; } pk;
    struct { bool glm5; int hc = H, dim = D, eps = 0, sinkhorn = 0, hc_eps = 0; } g;
    bool dump_s;
    bool packed_replies = false;
    bool trim_chunk_cand = false;
    int topk_stride() const { return 4; }
    int cand_stride() const { return 4; }
    @HAND@

    int cudaGetDeviceProperties(cudaDeviceProp* prop, int id) {
        const char* names[] = {"gfx906", "gfx906:sramecc+:xnack-", "gfx9060", "gfx1100", "gfx906"};
        prop->gcnArchName = names[id];
        prop->warpSize = id == 1 ? 32 : 64;
        return id == 4 ? -1 : cudaSuccess;
    }

    void load(Dev& d, int mask, int i) {
        const bool had_replies = packed_replies;
        // A later matching device must never re-enable a mixed-device hand-off.
        auto mi50_index14_enabled = [&] { return d.id < 2 || d.id == 4; };
        @LOAD@
        const bool ok = d.id < 2 && pk.gguf && !g.glm5;
#if defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906)
        assert(trim_chunk_cand == ok);
#else
        assert(!trim_chunk_cand);
#endif
        assert(d.direct_pre == (ok && !dump_s && (mask & 1)));
        assert(d.direct_multi == (ok && (mask & 2)));
        assert(d.fuse_publish == (!ok ? 0 : (mask & 128) ? (d.id == 1 ? 0 : 3) : (mask & 64) ? 2 : (mask & 4) ? 1 : 0));
        assert(d.hc_decode == (ok && !dump_s && (mask & 8)));
        assert(d.hc_post_decode == (ok && !dump_s && (mask & 16)));
        assert(packed_replies == (had_replies || (d.hc_post_decode && (mask & 32))));
        std::fill_n(d.pre, cap*8, -10.0f);
        std::fill_n(d.f_pre, cap*8, -20.0f);
        std::fill_n(d.a_pre, cap*8, -30.0f);
    }

    void run(int mask, int T, bool async) {
        Dev cards[5];
        for (int i = 0; i < 5; ++i) {
            cards[i].id = i;
            load(cards[i], mask, i);
        }
        std::vector<uint8_t> stage(T * (H * D + 16) * sizeof(float));
        auto transfer = [](const Xfer& x) {
            for (int i = 0; i < x.n; ++i) std::memcpy(x.dst[i], x.src[i], x.bytes[i]);
        };
        for (int layer = 0; layer < 9; ++layer) {
            // Cross from a direct writer to a staged one and back.
            Dev& d = cards[layer < 3 ? 0 : layer < 6 ? 2 : 1];
            const int publish_mode = @PUBLISH_MODE@;
            assert(publish_mode == (d.fuse_publish == 1 && T > 1 ? 0 : d.fuse_publish));
            if (layer && layer % 3 == 0) transfer(hand_xfer(stage.data(), d, T, false));
            const int s = d.id, mi = 0, p0 = 7;
            constexpr auto dump_l = nullptr;
            struct {
                int il;
                bool mtp;
                int attn_norm = 1, ffn_norm = 2, hcf_fn = 3, hcf_scale = 4, hcf_base = 5;
                int n_exp = 384, gate_w = 0;
                int hca_fn = 6, hca_scale = 7, hca_base = 8;
            } l{layer, layer % 3 == 1};
            auto pair_ok = [&](int D, int H) { @GUARD@ return hc_pair; };
            const bool hc_pair = pair_ok(5120, 4);
            assert(hc_pair == (d.hc_decode && !g.glm5 && !l.mtp && T <= 2));
            assert(!pair_ok(5120, 2) && !pair_ok(4096, 4));
            int fused = 0;
            const bool direct = d.direct_pre && !l.mtp && !g.glm5;
            int copies = 0;
            auto check = [&](const float* values, int n) {
                for (int t = 0; t < T; ++t)
                    for (int i = 0; i < H; ++i)
                        assert(values[t*8+i] == (n < 0 ? -10 : n * 1000 + t*8+i));
            };
            auto hc_pre_norm = [&](float*, const float* pre, int norm, int, int, int, int, int, int) {
                if (norm == 1) check(pre, layer - 1);
                else if (g.glm5) check(pre, layer);
                else assert(pre == d.a_pre && *pre == -30);
            };
            auto hc_mix_split = [&](float*, int, int, int, int, int, int, int, int, int, int, int, int,
                                    float* dst, int, int, int stream) {
                assert(stream == s && dst == (direct ? d.pre : d.f_pre));
                for (int t = 0; t < T; ++t)
                    for (int i = 0; i < H; ++i) dst[t*8+i] = float(layer * 1000 + t*8+i);
            };
            auto hc_decode = [&](float* src, int fn, int tokens, int, int, int, int, int, int, int,
                                 float* dst, int, int, const float* prev, int norm, int, int stream) {
                assert(tokens == T && stream == s && prev != dst && src == d.h);
                assert((++fused == 1) == (fn == l.hca_fn));
                if (fn == l.hca_fn) assert(dst == d.a_pre && prev == d.pre && norm == 1);
                else {
                    assert(dst == (direct ? d.pre : d.f_pre) && prev == d.a_pre && norm == 2);
                    hc_mix_split(src, fn, 0, 0, T, 0, 0, 0, 0, 0, 0, 0, 0, dst, 0, 0, stream);
                }
                hc_pre_norm(src, prev, norm, D, H, T, 0, 0, stream);
            };
            auto dump_sub = [&](Dev&, const char* name, int, int, int, const float* data, size_t bytes) {
                if (!std::strcmp(name, "f_pre")) {
                    check(data, layer);
                    assert(bytes == T * 8 * sizeof(float));
                    if (dump_s) assert(data == d.f_pre && data[7] == -20);
                }
            };
            auto hc_post = [](auto...) {};
            auto dump_layer = [](auto...) {};
            auto cudaMemcpyAsync = [&](float* dst, float* src, size_t bytes, int kind, int stream) {
                assert(stream == s && kind == cudaMemcpyDeviceToDevice);
                assert(dst == d.pre && src == d.f_pre && bytes == T * 8 * sizeof(float));
                std::memcpy(dst, src, bytes);
                ++copies;
            };
            if (!g.glm5) { @ATTN@ else hc_pre_norm(d.h, d.pre, l.attn_norm, D, H, T, 0, 0, s); }
            const int nm = 1;
            const struct { bool async; } wp{async};
            struct { int8_t* q; float* d; int16_t* sums; } pending_q{};
            auto try_rt17 = [](auto...) { return false; };
            @FFN@
            assert(fused == (hc_pair ? 2 : 0));
            if (async) { @ASYNC@ }
            else { @SYNC@ }
            assert(copies == (!direct && !g.glm5));
            check(d.pre, g.glm5 ? -1 : layer);
            if (T < cap) assert(d.pre[T*8] == -10 && d.f_pre[T*8] == -20);
            if (layer % 3 == 2) transfer(hand_xfer(stage.data(), d, T, true));
        }
    }
};

int main(int argc, char** argv) {
    assert(argc == 2);
    for (bool gguf : {false, true})
        for (bool glm5 : {false, true})
            for (bool dump : {false, true})
                for (bool async : {false, true})
                    for (int T : {1, 2, 3, 8, 16})
                        Trial{{gguf}, {glm5}, dump}.run(std::atoi(argv[1]), T, async);
}
'''


@unittest.skipUnless(shutil.which(CXX), 'requires a C++17 compiler')
class DirectPreTest(unittest.TestCase):
    def test_device_flags_and_pre_handoff(self):
        flags = ['-std=c++17', '-O1']
        if os.environ.get('UBSAN') == '1':
            flags += ['-fsanitize=undefined', '-fno-sanitize-recover=all']
        names = ['DS4_MI50_' + key for key in
                 ('DIRECT_PRE', 'DIRECT_MULTI', 'FUSE_PUBLISH', 'HC_DECODE', 'HC_POST', 'HC_WAIT')]
        hip, target = '-DSTRATA_USE_HIP', '-DSTRATA_EXPERIMENTAL_GFX906'
        with tempfile.TemporaryDirectory(prefix='strata-pre-') as tmp:
            binary = Path(tmp) / 'pre'
            for defines in ([hip], [target], [hip, target]):
                subprocess.run([CXX, *flags, *defines, '-x', 'c++', '-', '-o', str(binary)],
                               input=harness(), text=True, check=True)
                for mask in [*range(1 << len(names)), 64, 127, 128, 191]:
                    with self.subTest(defines=defines, mask=mask):
                        env = os.environ.copy()
                        for bit, key in enumerate(names):
                            if key == 'DS4_MI50_FUSE_PUBLISH' and mask & 128:
                                env[key] = '3'
                            elif key == 'DS4_MI50_FUSE_PUBLISH' and mask & 64:
                                env[key] = '2'
                            elif not mask:
                                env.pop(key, None)
                            else:
                                env[key] = '1' if mask & (1 << bit) else ('0', '11', 'on')[bit % 3]
                        expected = mask if len(defines) == 2 else 0
                        subprocess.run([str(binary), str(expected)], cwd=tmp, env=env, timeout=10, check=True)


if __name__ == '__main__':
    unittest.main()
