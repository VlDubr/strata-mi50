// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.1.17).
// Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE); changes are in the git history of this file.
// src/ds4/ds4_kernels.cuh - DeepSeek-V4.1's own device kernels for a window of T tokens (1 <= T <= kWin) at positions
// p0 .. p0 + T - 1 (the EXL3 matrices go through strata::dsv41k::exl3).  The math is DeepSeek's inference/model.py
// (MIT); tools/ds4/ref.py is the oracle the engine is checked against.  Every pointer is device memory, every activation
// F32, rows of a window back to back; the KV caches keep the reference's FP8 / FP4 roundings packed as DeepSeek stores
// them (codes and scales, kv_row_bytes), the window attention's working rows BF16 (those values are exact in BF16).
// What differs from query to query (its window, how much of the compressed KV it sees, how many rows it selects) is
// known on the host and passed by value.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace strata::ds4 {

constexpr int kWin = 16;      // tokens a window takes at most (the EXL3 GEMV's activations per job)
constexpr int kPicks = 8;     // routed experts a token can take at most

/// The caches' rows: DeepSeek's own roundings kept as codes and scales - lossless, the values are on those grids already
/// (the numbers are Finish::quant's; a finish with that quant and a pdst writes the format), a row of d values in
/// kv_row_bytes(fmt, d) bytes, padded to 16 (the hand-offs copy 16-byte units):
///   kKvFp8   the window ring: d E4M3 codes, then d / 32 power-of-two scales (UE8M0: the F32 exponent byte)
///   kKvFp4   the compressed KV: d / 2 bytes of E2M1 codes (value 2i in the low nibble), then d / 16 E4M3 scales
///   kKvFp4p  the index keys: d / 2 bytes of E2M1 codes, then d / 32 UE8M0 scales
/// kKvBf16: plain BF16 rows (a DSpark block's own rows, and the reference the tests check the packed rows against).
constexpr int kKvBf16 = 0, kKvFp8 = 1, kKvFp4 = 2, kKvFp4p = 3;
__host__ __device__ constexpr size_t kv_row_bytes(int fmt, int d) {
    return fmt == kKvBf16  ? (size_t) d * 2
           : fmt == kKvFp8 ? ((size_t) d + (size_t) d / 32 + 15) / 16 * 16
           : fmt == kKvFp4 ? ((size_t) d / 2 + (size_t) d / 16 + 15) / 16 * 16
                           : ((size_t) d / 2 + (size_t) d / 32 + 15) / 16 * 16;
}

/// h[t][s][e] = BF16 rows[t][e] for each of the hc streams.
void embed(const uint16_t* rows_bf16, int T, float* h, int dim, int hc, cudaStream_t s);

/// The per-vector finish: n_vec vectors of len values at x + v * stride, each in order
///   norm  (w != null): x = x * rsqrt(mean(x^2) + eps) * w
///   rope  (rd > 0): the last rd values as adjacent complex pairs rotated by pos_v * freqs[i] (inverse: the conjugate),
///         pos_v = pos + (v / vpp) * pos_step
///   quant 0 none, 1 FP8 E4M3 with a power-of-two scale per 32, 2 FP4 E2M1 with an E4M3 scale per 16, 3 FP4 with a
///         power-of-two scale per 32 (the reference kernels' act_quant / fp4_act_quant, inplace)
/// and written back to x, or as BF16 to dst + v * dst_stride when dst is given, or packed (quant > 0: the cache format of
/// that number, kv_row_bytes) to pdst + v * pdst_stride bytes when pdst is given (x then left as it was).
struct Finish {
    const float* w = nullptr;
    float eps = 1e-20f;
    int rd = 0, pos = 0, inverse = 0, vpp = 1, pos_step = 1;
    const float* freqs = nullptr;   // rd / 2 values
    int quant = 0;
    uint16_t* dst = nullptr;
    long long dst_stride = 0;
    uint8_t* pdst = nullptr;
    long long pdst_stride = 0;
    // per-vector overrides (a batch of conversations): use_pos_row takes vector v's rope position from pos_row[v / vpp]
    // instead of pos + (v / vpp) * pos_step; use_pdst_row packs vector v to pdst_row[v] instead of pdst + v * pdst_stride.
    int use_pos_row = 0;
    int pos_row[kWin] = {};
    int use_pdst_row = 0;
    uint8_t* pdst_row[kWin] = {};
};
void finish(float* x, int n_vec, int len, long long stride, const Finish& f, cudaStream_t s);
#if defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906)
bool qslice17(int id, float* x, int na, const Finish& f, cudaStream_t s);
bool prompt17m(int id, const float* x, uint16_t* out, int na, const Finish& f, cudaStream_t s);
#endif

/// Hyper-Connections, row t of each [T][..] array: mixes[t][m] = (h_flat . fn[m]) * rsqrt(mean(h_flat^2) + eps), then
/// pre / post / comb as hc_split_sinkhorn (comb[t][j * hc + k], j the source stream, k the destination).  Strides: mixes
/// 32, pre / post 8, comb 64 floats a row.
void hc_mix(const float* h, const float* fn, int hcdim, int n_mix, int T, float eps, float* mixes, cudaStream_t s);
/// hc_mix then hc_split in one launch (cnt: T zeroed unsigned counters, left zero; n_mix <= 32, T <= kWin): the last block of a token
/// runs the split - the same arithmetic as the two launches
void hc_mix_split(const float* h, const float* fn, int hcdim, int n_mix, int T, float eps, float* mixes, unsigned* cnt,
                  const float* scale, const float* base, int hc, int iters, float hc_eps, float* pre, float* post,
                  float* comb, cudaStream_t s);
#if defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906)
/// 1214 decode only. prev is the preceding sublayer's pre and must not alias pre.
void hc_decode(const float* h, const float* fn, int T, float eps, float* mixes, unsigned* cnt,
               const float* scale, const float* base, int iters, float hc_eps, float* pre, float* post,
               float* comb, const float* prev, const float* norm, float* x, cudaStream_t s);
/// FFN hc_decode and 384x5120 FP32 router (stride 1024). False enqueues nothing.
bool try_rt17(const float* h, const float* fn, int T, float eps, float* mixes, unsigned* cnt,
              const float* scale, const float* base, int iters, float hc_eps, float* pre, float* post,
              float* comb, const float* prev, const float* norm, float* x,
              const float* W, int n, float* y, cudaStream_t s,
              int8_t* q = nullptr, float* scales = nullptr, int16_t* sums = nullptr);
#endif
void hc_split(const float* mixes, const float* scale, const float* base, int hc, int iters, float hc_eps, int T,
              float* pre, float* post, float* comb, cudaStream_t s);
/// the same two in one dispatch (the Metal kernel ds4_hc_mix_split); the CUDA path calls hc_mix then hc_split.
void hc_mix_split(const float* h, const float* fn, int hcdim, int n_mix, int T, float eps, float* mixes,
                  const float* scale, const float* base, int hc, int iters, float hc_eps, float* pre,
                  float* post, float* comb, cudaStream_t s);
/// x[t][e] = sum_s mix[t][s] h[t][s][e], then x = rmsnorm(x) * w (w null: no norm).
void hc_pre_norm(const float* h, const float* mix, const float* w, int dim, int hc, int T, float eps, float* x,
                 cudaStream_t s);
/// out[t][k][e] = post[t][k] y[t][e] + sum_j comb[t][j][k] res[t][j][e]  (out must not alias res).
void hc_post(const float* y, const float* res, const float* post, const float* comb, int dim, int hc, int T,
             float* out, cudaStream_t s);
/// hc_post with out = res (h), the same arithmetic: a chunk keeps one copy of its streams.
void hc_post_inplace(const float* y, float* h, const float* post, const float* comb, int dim, int hc, int T,
                     cudaStream_t s);
/// A chunk's hc_mix: the dots of each row with the n_mix weights already in mixes (a GEMM's, rows 32 apart), times
/// rsqrt(mean(h_row^2) + eps) - hc_mix's value up to the dots' summation order.
void hc_mix_scale(const float* h, int hcdim, int n_mix, int T, float eps, float* mixes, cudaStream_t s);

/// y[t][r] = alpha * sum_k W[r][k] x[t][k], W F16 bits [n][k] (the indexer's weights_proj).
void gemv_f16(const uint16_t* W, const float* x, int n, int k, int T, float alpha, float* y, cudaStream_t s);
/// The same for T activations x[t] = x + t ldx into y + t ldy, each weight read once for all of them; each output is
/// gemv_f16's bit for bit.
void gemv_f16_rows(const uint16_t* W, const float* x, size_t ldx, int n, int k, int T, float alpha, float* y, size_t ldy,
                   cudaStream_t s);
/// y[t ldy + r] = sum_k W[r][k] x[t][k] in F32 (W [n][k], k % 128 == 0): the router's logits, as DeepSeek's
/// inference computes them (linear(x.float(), weight.float())) - a warp a row, the same summing order for any T, so
/// the token, window and chunk paths get the same bits.
void gemv_f32(const float* W, const float* x, int n, int k, int T, float* y, int ldy, cudaStream_t s);

/// The router, row t: scores = sqrt(softplus(logits[t])) (n experts, rows 1024 apart), the top `k` of scores + bias;
/// weights from the unbiased scores, normalized to sum 1 (+1e-20) and times route_scale -> idx[t][i], w[t][i] (rows
/// kPicks apart).  Rows of image tokens (bit t of vl) take bias_vl instead (training's noaux_tc_for_vl).
constexpr int kVlRows = 8192;
struct VlBits {
    uint32_t w[kVlRows / 32];
};
void route(const float* logits, const float* bias, int n, int k, int T, float route_scale, int* idx, float* w,
           cudaStream_t s, const float* bias_vl = nullptr, const VlBits* vl = nullptr,
           const float* bias_bos = nullptr, const VlBits* bos = nullptr);

/// h = silu(min(g, lim)) * clamp(u, -lim, lim)  (lim <= 0: no clamp); n values.
void swiglu(const float* g, const float* u, int n, float lim, float* h, cudaStream_t s);

/// The ratio-r compressor over a window: token t (position p0 + t) takes slot (p0 + t) % r of the state; each token that
/// completes a group writes the group's pooled latent (softmax over the slots, per value, then rmsnorm(w)) to the next
/// row of latent.
void compress_win(const float* kv, const float* score, float* kv_state, float* score_state, int ratio, int p0, int T,
                  int d, const float* w, float eps, float* latent, cudaStream_t s);

/// The same compressor over T independent conversations at once (a batched decode step): token t is conversation t's
/// single new token at position cm.pos[t], taking slot cm.pos[t] % ratio of its own kv_state[t] / score_state[t]; a
/// token that completes a group writes the pooled latent to latent row cm.out_row[t] (out_row[t] < 0: no row written).
/// Each block is compress_win's arithmetic at T = 1, bit for bit.
struct CompressMulti {
    float* kv_state[kWin] = {};
    float* score_state[kWin] = {};
    int pos[kWin] = {};
    int out_row[kWin] = {};   // >= 0: row in latent[] if (pos[t] + 1) % ratio == 0, else -1
};
void compress_win_multi(const float* kv, const float* score, const CompressMulti& cm, int ratio, int T, int d,
                        const float* w, float eps, float* latent, cudaStream_t s);

#if defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906)
bool mi50_index14_enabled();
#endif

/// Per-query sizes, by value - or (gen > 0, a chunk of any length) made on the device from the query's position: query
/// t at position p0 + t has nn = (p0 + t + 1) / R compressed positions and cb = min(ccap, ceil(nn / blk)) candidate
/// blocks;  gen 1: n = nn, k = min(kcap, nn)  (the indexer's scores and their top-k)
///          gen 2: n = nn, k = cb             (index_score over the candidates)
///          gen 3: n = cb * blk, k = min(kcap, nn)   (the top-k of the candidates' scores)
///          gen 4: n = ceil(nn / blk), k = kcap      (the candidate blocks' top-k)
struct Rows {
    int n[kWin];
    int k[kWin];
    int gen = 0, R = 1, kcap = 0, ccap = 0, blk = 1;
    long long p0 = 0;
    // use_cand_mask: only the rows whose bit is set in cand_mask take the candidates (the rest score / pick positions
    // directly) - a mixed batch where some conversations have no candidate list.
    int use_cand_mask = 0;
    uint32_t cand_mask = 0;
};

/// The indexer's scores, row t: out[t][i] = sum_h relu(q[t][h] . k[p]) w[t][h] for i < n (the widest query's), p = i, or
/// with candidates p = cand[t][i / blk] * blk + i % blk for i < lim.k[t] * blk; positions >= lim.n[t] (or past the
/// query's candidates) -> -inf.  q rows heads * hd apart, w rows 64, cand rows cand_stride, out rows out_stride; the keys
/// k rows of format kfmt (the cache's kKvFp4p, or kKvBf16).
void index_score(const float* q, const float* w, const void* k, int heads, int hd, int T, int n, const int* cand,
                 int cand_stride, int blk, const Rows& lim, float* out, long long out_stride, cudaStream_t s,
                 int kfmt = kKvFp4p);

/// Per-conversation key caches for the batched indexer / attention: conversation t's rows at ptr[t] (null: that
/// conversation's scores are all -inf, its attention selects nothing).
struct KvPtrs {
    const uint8_t* ptr[kWin] = {};
};
/// index_score over T conversations at once: query t scores its own cache k.ptr[t] (rows of format kfmt), the same
/// arithmetic row for row; positions >= lim.n[t] (or past the candidates, or a null cache) -> -inf.
void index_score_multi(const float* q, const float* w, const KvPtrs& k, int heads, int hd, int T, int n,
                       const int* cand, int cand_stride, int blk, const Rows& lim, float* out, long long out_stride,
                       cudaStream_t s, int kfmt = kKvFp4p);
/// The top r.k[t] of vals[t][0, r.n[t]) (row t at vals + t * stride): their positions (unordered; with candidates
/// cand[t][i / blk] * blk + i % blk) into out[t][0, k).  r.k[t] >= r.n[t] takes them all.
void topk(const float* vals, long long stride, int T, const Rows& r, const int* cand, int cand_stride, int blk,
          int* out, int out_stride, cudaStream_t s);
/// Decode selection, with a temporary buffer of words floats available until the stream completes both stages.
void decode_topk(const float* vals, long long stride, int T, const Rows& r, const int* cand, int cand_stride, int blk,
                 int* out, int out_stride, float* tmp, size_t words, cudaStream_t s);
/// Level one of the candidate pre-filter, row t: block b's score = the max over its blk positions of the r.n[t] the
/// query sees; the block of its newest position is pinned; the top r.k[t] blocks -> out[t] (bm: scratch rows bm_stride).
void cand_blocks(const float* score, long long stride, int T, const Rows& r, int blk, float* bm, long long bm_stride,
                 int* out, int out_stride, cudaStream_t s);

/// Sparse attention, query t: heads x d values of q[t] against win rows win0[t] .. win0[t] + nwin[t] - 1 of the window
/// buffer (d BF16 each) and the nsel[t] compressed rows ckv[sel[t][i]] (format ckv_fmt: the cache's kKvFp4, or kKvBf16);
/// K = V, a learned sink logit per head.  The packed rows, the same bits either way: up to kAttnScratchT queries (with
/// a scratch, heads_per_block 0; or -1, any T) decoded once a query into scr's BF16 rows for the BF16 rows' kernel;
/// else a kernel that decodes each staged row once for heads_per_block heads of a query (1, 2, 4, 8; 0: as many as
/// keep two blocks a multiprocessor).
struct AttnScratch {
    uint16_t* rows = nullptr;   // [max_t * cap][512] BF16
    int max_t = 0, cap = 0;     // queries, rows a query (at least the sel_stride)
};
constexpr int kAttnScratchT = kWin;   // (the staged kernel wins from 8 queries: V100, Sun)
struct AttnRows {
    int win0[kWin], nwin[kWin], nsel[kWin];
    // gen: query t is a chunk's row t0 + t at position p0 + t0 + t (the window buffer: the ring's win rows before p0,
    // then the chunk's), selecting min(kcap, (its position + 1) / R) compressed rows when R > 0
    int gen = 0, t0 = 0, win = 0, R = 0, kcap = 0;
    long long p0 = 0;
};
void sparse_attn(const float* q, const uint16_t* win, const void* ckv, const int* sel, int sel_stride,
                 const AttnRows& a, const float* sink, int heads, int d, int T, float scale, float* out, cudaStream_t s,
                 int ckv_fmt = kKvFp4, int heads_per_block = 0, const AttnScratch* scr = nullptr);
/// sparse_attn over T conversations at once (a.gen must be 0: per-query win0 / nwin / nsel): query t's window rows at
/// win + t * win_stride + win0[t] (d BF16 each), its compressed rows the kKvFp4 cache ckv.ptr[t].  The selected rows are
/// decoded once a query into scr (required: scr and scr->rows non-null, T <= scr->max_t, sel_stride <= scr->cap), then
/// the BF16 rows' kernel.  The prefetch depth is DS4_ATTN_PRE (unset: 8 on CUDA, 0 on HIP).
void sparse_attn_multi(const float* q, const uint16_t* win, int win_stride, const KvPtrs& ckv, const int* sel,
                       int sel_stride, const AttnRows& a, const float* sink, int heads, int d, int T, float scale,
                       float* out, cudaStream_t s, const AttnScratch* scr);
#if defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906)
// Only an all-keys index source can replace its identity picks with this
// launch. Call after the compressor has published the new packed KV rows.
bool mi50_short_identity17(const Rows& lim, const AttnRows& ar, int win_stride,
                           int heads, int hd, int T, int top_stride, int cand_stride, int blk, int blocks,
                           const AttnScratch& scr);
void mi50_short_att17(const float* q, const uint16_t* win, int win_stride, const KvPtrs& kv,
                      int* ids, int* cand, const AttnRows& ar, const float* sink, int T, float scale,
                      float* out, cudaStream_t s, const AttnScratch& scr);
#endif
/// The window buffer: ext[r] = ring[(p0 - n + r) % n] for the n rows before p0 (zeros before position 0); afterwards
/// ring[(p0 + t) % n] = ext[n + t] for t < T.  The ring's rows kKvFp8 (each group of 32 at the smallest power-of-two
/// scale its BF16 values fit under: exact for values on the FP8 grid, the window's), the window buffer's BF16 (p0 = n:
/// the ring's rows as they lie).
void ring_to_ext(const uint8_t* ring, uint16_t* ext, int64_t p0, int n, int d, cudaStream_t s);
void ext_to_ring(const uint16_t* ext, uint8_t* ring, int64_t p0, int n, int T, int d, cudaStream_t s,
                 uint8_t* backup = nullptr);
/// The same hand-offs for T conversations at once, each its own ring and position: conversation t's window buffer is
/// ext[t * (n + 1) .. t * (n + 1) + n] (the n rows before pos[t], zeros before position 0), its new token's row
/// ext[t * (n + 1) + n]; afterwards ring[t][pos[t] % n] takes that row.  ring_to_ext's / ext_to_ring's arithmetic each.
struct RingMulti {
    uint8_t* ring[kWin] = {};
    int64_t pos[kWin] = {};
};
void ring_to_ext_multi(const RingMulti& rm, uint16_t* ext, int n, int T, int d, cudaStream_t s);
void ext_to_ring_multi(const uint16_t* ext, const RingMulti& rm, int n, int T, int d, cudaStream_t s);
#if defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906)
bool swig17_enabled(int id);
bool swig17(int id, const float* g, const float* u, int t, float lim, float* h,
            int8_t* q, float* d, int16_t* sums, cudaStream_t s);
bool qopt17_enabled(int id);
bool qopt17(int id, float* x, int t, const Finish& f, int8_t* q, float* d, int16_t* sums, cudaStream_t s);
bool woa17_enabled(int id, int t);
bool woa17(float* x, int t, const Finish& f, int8_t* q, float* d, int16_t* sums, cudaStream_t s);
/// 64 heads x 512, 128 FP8 ring rows. Either T contiguous positions in rm.ring[0]
/// or one per independent ring (multi). False leaves all inputs untouched.
bool qkring17(float* q, const float* kvr, const float* norm, const float* freq, uint16_t* ext,
              const RingMulti& rm, bool multi, uint8_t* backup, int T, int rd, float eps, cudaStream_t s);
#endif
/// A speculative window's rollback: ring[(p0 + t) % n] = backup[t] for keep <= t < T (the rows ext_to_ring replaced).
void ring_restore(uint8_t* ring, const uint8_t* backup, int64_t p0, int n, int keep, int T, int d, cudaStream_t s);
/// The same for up to kMaxRingBatch layers' rings at once (one launch).
constexpr int kMaxRingBatch = 64;
struct RingBatch {
    uint8_t* ring[kMaxRingBatch] = {};
    const uint8_t* bak[kMaxRingBatch] = {};
    int n = 0;
};
void ring_restore_batch(const RingBatch& b, int64_t p0, int n, int keep, int T, int d, cudaStream_t s);

/// Engram.  rows: n rows of hd values -> out F32 [n * hd].  fmt, the pack's row layout: 0 FP8 E4M3 values with E8M0
/// scales (scales: n x (hd / 32)); 1 ggml Q6_K superblocks (hd / 256 of 210 bytes at the start of each row's hd bytes;
/// no scales), decoded as ggml's dequantize_row_q6_K; 2 ggml IQ4_NL blocks (hd / 32 of 18 bytes, an fp16 d and 16
/// nibble bytes at the start of each row's hd bytes; no scales), decoded as ggml's dequantize_row_iq4_nl.
void engram_dequant(const uint8_t* rows, const uint8_t* scales, int n, int hd, float* out, cudaStream_t s, int fmt = 0);
/// The same over the host's per-token layout (a chunk): token t's cols rows, then their scales, `per` bytes a token;
/// T tokens -> out F32 [T * cols][hd].
void engram_dequant_tok(const uint8_t* src, size_t per, int cols, int T, int hd, float* out, cudaStream_t s,
                        int fmt = 0);
/// h[t][k] += gate[t][k] * value[t] with the gate from the normalized dot of h[t][k] * w[k] * key[t][k]
/// (kv[t] = [key hc x dim | value dim]).
void engram_gate(float* h, const float* kv, const float* w, int hc, int dim, int T, float eps, cudaStream_t s);
#if defined(STRATA_USE_HIP) && defined(STRATA_EXPERIMENTAL_GFX906)
// IQ4_NL Engram only, 24 columns of 256 with the two row maps in unused scale bytes.
void eg_input17(const uint8_t* src, int first, int count, uint16_t* out, cudaStream_t s);
void eg_gate17(float* h, const float* kv, const float* w, int T, float eps, const uint8_t* src,
               int first, int count, cudaStream_t s);
#endif

/// out[r] = x[src[r]] for r < n (rows of cols floats).
struct Gather {
    int src[kWin * kPicks];
};
void gather_rows(const float* x, const Gather& g, int n, int cols, float* out, cudaStream_t s);
/// The MoE's sum, token t: out[t] = sum_j w[t][j] ed[row[t][j]] (its VRAM experts, in pick order) + cpu[t] (when its
/// cpu flag is set) + sh[t].
struct Combine {
    int n[kWin];
    int row[kWin][kPicks];
    float w[kWin][kPicks];
    int cpu[kWin];
};
void combine(const float* ed, const float* cpu, const float* sh, const Combine& c, int T, int dim, float* out,
             cudaStream_t s);

/// The mailboxes of a small window (decode, a draft's verification, the drafter's block): host-mapped memory, a ring of
/// kRing.  The device publishes a layer's routing and its FFN inputs for the window's T tokens (seq written last, after
/// a system fence); the host answers with the CPU lane's weighted part of each token that took a CPU-lane expert.
constexpr int kRing = 256;
constexpr int kMaxDim = 8192;
constexpr int kAhead1 = 16, kAhead = kAhead1 + kPicks;   // a token's guesses for the next layer, then the one after
struct Req {
    unsigned seq;
    int T;
    int na[2];   // lookahead: ahead[t][0 .. na[0]) the next layer's likely picks, ahead[t][kAhead1 ..) +na[1] the one after's
    int ids[kWin][kPicks];
    float w[kWin][kPicks];
    int ahead[kWin][kAhead];
    float x[kWin][kMaxDim];
};
struct Resp {
    unsigned seq;
    int pad[3];
    int cpu[kWin];   // 1: part[t] is the CPU lane's weighted sum for token t
    float part[kWin][kMaxDim];
};
/// route() for the T tokens of a window, plus: plan_ptr[t][i] = vram[idx[t][i]] (0: not on the device), each token's x
/// (dim floats) and picks into the request slot, then T and seq (req null: no request, the plan alone).
void route_publish(const float* logits, const float* bias, int n, int k, int T, float route_scale,
                   const unsigned long long* vram, const float* x, int dim, int* idx, float* w,
                   unsigned long long* plan_ptr, Req* req, unsigned seq, cudaStream_t s, const float* bias_vl = nullptr,
                   unsigned vl = 0, int na0 = 0, int na1 = 0, int sigmoid = 0,
                   const float* bias_bos = nullptr, unsigned bos = 0, int fuse_publish = 0);
/// gemv_f32 for the router's gate: a block a row (k a multiple of 1024, at most 4096; else gemv_f32).
void gate_f32(const float* W, const float* x, int n, int k, int T, float* y, int ldy, cudaStream_t s);
/// Lookahead: the m picks a later layer will likely make (its gate's logits on this layer's FFN input, the routing's
/// score + bias, the m best of n) into req->ahead[t][off ..) for the T tokens - before route_publish, which publishes them.
void route_ahead(const float* logits, const float* bias, int n, int m, int T, Req* req, int off, cudaStream_t s);
/// The RAM store's picks for the device (a decode token's k plan pointers): those the VRAM table left at 0 whose expert zc_tab has (the
/// slot's device address) are copied into stage slot i (stride apart, `bytes` each) and the plan then points there.
void zc_stage(unsigned long long* plan, const int* idx, const unsigned long long* zc_tab, int k, uint8_t* stage, size_t stride, size_t bytes,
              cudaStream_t s);
/// Waits (one thread, on the device) until *seq_ptr == seq.
void wait_seq(const unsigned* seq_ptr, unsigned seq, cudaStream_t s);
/// True once if the router (route / route_publish) had no pick to make on this device since the last call - every score it was
/// given NaN (a non-finite gate input) - and clears it; it took a stand-in expert so nothing read out of bounds, but the layer's
/// output is garbage.  Waits for the stream: call it where the host has the stream's results anyway, not per kernel.
bool router_nonfinite_take(cudaStream_t s);
/// A chunk's routed experts as sorted rows: the picks (t, i < k) of T tokens (idx rows kPicks apart) by the virtual
/// slot vs[expert] (n_vs of them: the VRAM slots, then the experts streamed in), each slot's rows in token order:
/// bounds[n_vs + 1], row_tok[r], pos[t][i] (the pick's sorted row, rows kPicks apart).
void moe_sort(const int* idx, int T, int k, const int* vs, int n_vs, int* bounds, int* row_tok, int* pos,
              cudaStream_t s);
/// acc[t] += w[t][i] * y[pos[t][i] - r0] for each pick of t (in pick order) whose sorted row is in [r0, r1).
void moe_combine(float* acc, const float* y, const int* pos, const float* w, int T, int k, int r0, int r1, int dim,
                 cudaStream_t s);
/// Same pick order and arithmetic for a small subset of rows. row_tok and pos are the full outputs of moe_sort,
/// while y starts at sorted row r0. Tokens outside the subset keep their accumulator bits untouched.
void moe_combine_sparse(float* acc, const float* y, const int* pos, const int* row_tok, const float* w, int T, int k,
                        int r0, int r1, int dim, cudaStream_t s);
/// rows[t][0] = 1, the rest 0 (the first layer's pre-mix: stream 0).
void init_pre(float* pre, int T, cudaStream_t s);

/// out[t][e] = mean over the hc streams of h[t][s][e] (the DSpark drafter's taps), rows out_stride floats apart.
void hc_mean(const float* h, int T, int hc, int dim, float* out, long long out_stride, cudaStream_t s);
/// out[t][i] = i for i < n, rows `stride` apart (the drafter's block rows as every query's selection).
void iota_rows(int* out, int T, int n, int stride, cudaStream_t s);
/// The DSpark markov head: logits[v] += E[*tok] . H[v] for v < V (E BF16 [V][R], H F16 [V][R]).
void markov_add(float* logits, const uint16_t* E, const uint16_t* H, const int* tok, int V, int R, cudaStream_t s);
/// The same bias with the head quantised to Q8_0 blocks of 32 (34 B a block: F16 d and 32 int8, R a multiple of 32).
void markov_add_q8(float* logits, const uint16_t* E, const uint8_t* Hq, const int* tok, int V, int R, cudaStream_t s);
/// The markov bias over a head group: a member's rows [v0, v0 + vn) of it added to its share of a logits row (erow:
/// the previous token's E row, BF16, on the device) - markov_add's sums; the share's argmax (the greedy sampler's rule)
/// into a host-mapped slot {value, index, seq}; every member's slot of the step -> the global argmax into *tok and its
/// E row (E host-mapped) into erow.
void markov_share(float* logits, const uint16_t* H, const uint16_t* erow, int vn, int R, cudaStream_t s);
void argmax_share(const float* row, int vn, int v0, unsigned* slot, unsigned seq, cudaStream_t s);
void markov_pick(const unsigned* slots, int nm, unsigned seq, int* tok, const uint16_t* E, uint16_t* erow, int R,
                 cudaStream_t s);
/// The DSpark confidence: out[t] = sigmoid(w . [x[t] | E[tok[t]]]) (x rows dim floats, w F32 [dim + R]).
void confidence(const float* x, const uint16_t* E, const int* tok, const float* w, int T, int dim, int R, float* out,
                cudaStream_t s);

/// The pipeline's hand-offs and tensor parallelism, through host-mapped memory (these cards copy peer to peer only
/// through the driver's staging).  xfer_put copies up to 4 segments (16-byte multiples, 16-byte aligned) device ->
/// host-mapped, then (flag given) sets *flag = seq after a system fence (cnt: a device counter of the stream, 0
/// between uses); xfer_get waits on the device until *flag >= seq, then copies host-mapped -> device.
struct Xfer {
    const void* src[4] = {nullptr, nullptr, nullptr, nullptr};
    void* dst[4] = {nullptr, nullptr, nullptr, nullptr};
    size_t bytes[4] = {0, 0, 0, 0};
    int n = 0;
};
void xfer_put(const Xfer& x, unsigned* flag, unsigned seq, unsigned* cnt, cudaStream_t s);
// Windows (WDDM, CUDA and HIP alike) holds launches back until the host waits or queries the stream: the work queued on
// `s` submitted now (cudaStreamQuery, which does not wait).  Elsewhere nothing.  DS4_WIN_SUBMIT=0: off (A/B tests)
void win_submit(cudaStream_t s);
void xfer_get(const Xfer& x, const unsigned* flag, unsigned seq, cudaStream_t s);
/// Waits (one thread) until flags[i * stride] >= seq for i < n (a pipelined chunk's readers have taken a buffer);
/// set_flag: *flag = v after a system fence (a reader's acknowledgement).
void wait_flags(const unsigned* flags, int n, int stride, unsigned seq, cudaStream_t s);
void set_flag(unsigned* flag, unsigned v, cudaStream_t s);
/// tab_set: n (address, value) pairs, *pairs[2i] = pairs[2i + 1], in one launch (the expert cache's table entries).
void tab_set(const unsigned long long* pairs, int n, cudaStream_t s);
/// A tensor-parallel group's all-reduce: host-mapped rows data[member][slot] (stride floats), flags[member][slot]
/// (32 apart).  x (n floats, n % 4 == 0: this member's partial) -> the sum of the nm members' partials in member order,
/// the same bits on every member; seq counts the group's all-reduces (the same on each member), slot = seq % slots.
struct ArGroup {
    float* data = nullptr;
    unsigned* flags = nullptr;
    size_t stride = 0;
    int nm = 1, slots = 4;
    // three members or more: a reduce-scatter + all-gather (each member sums its chunk of every block's range, in
    // member order, then reads the others' sums) - [slots][stride] sums, [2][nm][slots][kArBlocks][8] flags
    float* sums = nullptr;
    unsigned* bflags = nullptr;
};
constexpr int kArBlocks = 64;
void allreduce(float* x, int n, const ArGroup& a, int mi, unsigned seq, unsigned* cnt, cudaStream_t s);

}  // namespace strata::ds4
