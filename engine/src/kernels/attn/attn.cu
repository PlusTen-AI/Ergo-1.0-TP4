// attn.cu — Ergo attention (attn.h): the step's rotary table, prep (q / k norms, RoPE, KV write), core (decode-kind
// chunks + fold, prefill-kind one pass), prefill ring store. Math and rounding points: attn.h. The core and the fold are
// the GQA block library's (common kernels/gqa/core.cuh, shared with Inkling-2-Small; P2900 / P2902 are its pv bits) with
// Ergo's policy (ErgoGqa: no relative bias, gate, sink or INT4 rows); P2911 (on Inkling's P2905 groups):
// p2911_attn_pf_pvqk.cuh. server.prefill_attn_fp8: attn_pf_fp8.cuh.
#include "kernels/attn/attn.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstring>
#include <type_traits>

#include "core/log.h"
#include "kernels/gemm/gemm_prim.cuh"
#include "kernels/gqa/core.cuh"
#include "kernels/misc/p380_pdl.cuh"
#include "model/patches.h"

namespace PLUS_NS {

int g_attn_dec_nw = 0;  // test override of P2910's warps (0: the rule; tests/bind/attn.cpp only)
bool g_attn_pf_fp8 = false;  // server.prefill_attn_fp8 (attn.h)

namespace {

using gk::bf16_hi;
using gk::bf16_lo;
using gk::bf16r;
using gk::pack_bf16x2;
using gqa::ex2a;  // the GQA library's helpers (kernels/gqa/dev.cuh) for the prep, P2911 and attn_pf_fp8.cuh
using gqa::fp8x4;
using gqa::fp8x4_bf16;
using gqa::kC1;
using gqa::ld4;
using gqa::ldsm_x4_t;
using gqa::seq_of;

constexpr int kG = kAttnGqa, kKvH = kAttnKvHeads, kHd = kAttnHd;
static_assert(kG == 8 && kKvH == 2 && kHd == 128 && kAttnQHeads == 16, "attn kernels are written for these shapes");
static_assert(kAttnRowFull == 512 && kAttnRowSlid == 1024 && kAttnTile == 64, "row / tile shapes");

__device__ __forceinline__ uint8_t* kv_row(const AttnKv& kv, bool local, int slot, int pos) {
  if (local) return kv.ring + slot * kv.ring_stride + (long long)(pos % kAttnRing) * kAttnRowSlid;
  return const_cast<uint8_t*>(kv.pages.at(slot, pos));
}

// ---- the step's rotary table: one thread a (row, frequency) ----------------------------------------------------------
template <bool PDL>
__global__ void __launch_bounds__(256) rope_k(AttnRows R, const float* inv_freq, float2* cs) {
  if constexpr (PDL) p380::enter();
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= R.M * kAttnFreqs) return;
  const int r = i / kAttnFreqs, f = i % kAttnFreqs, pos = R.pos[r];
  double sn = 0.0, cn = 1.0;
  if (pos >= 0) sincos(double(pos) * double(inv_freq[f]), &sn, &cn);
  cs[i] = make_float2(__double2float_rn(cn), __double2float_rn(sn));
}

// ---- prep: one CTA a row, 8 warps — warp w: q heads 2w, 2w + 1; warps 0, 1 also k head w; warps 2, 3 v head w − 2 ----
// a lane holds dims 4·lane … 4·lane + 3 of a head (RoPE pairs 2·lane, 2·lane + 1); the norm and RoPE in fp32, one
// bf16 rounding at the end (vLLM's fused q/k norm + RoPE)
__device__ __forceinline__ void norm_rope(float x[4], const float* wn, const float2* csr, int lane) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) ss = fmaf(x[i], x[i], ss);
  ss = gk::warp_sum(ss);
  const float r = __frsqrt_rn(__fadd_rn(__fmul_rn(ss, 1.f / kHd), kAttnEps));
  const float4 w4 = *reinterpret_cast<const float4*>(wn + 4 * lane);
  x[0] = __fmul_rn(__fmul_rn(x[0], r), w4.x);
  x[1] = __fmul_rn(__fmul_rn(x[1], r), w4.y);
  x[2] = __fmul_rn(__fmul_rn(x[2], r), w4.z);
  x[3] = __fmul_rn(__fmul_rn(x[3], r), w4.w);
  if (csr) {
    const float4 c = *reinterpret_cast<const float4*>(csr + 2 * lane);  // (cos, sin) of pairs 2·lane, 2·lane + 1
    const float a0 = x[0], b0 = x[1], a1 = x[2], b1 = x[3];
    x[0] = __fsub_rn(__fmul_rn(a0, c.x), __fmul_rn(b0, c.y));
    x[1] = __fadd_rn(__fmul_rn(b0, c.x), __fmul_rn(a0, c.y));
    x[2] = __fsub_rn(__fmul_rn(a1, c.z), __fmul_rn(b1, c.w));
    x[3] = __fadd_rn(__fmul_rn(b1, c.z), __fmul_rn(a1, c.w));
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) x[i] = bf16r(x[i]);
}

template <bool PDL>
__global__ void __launch_bounds__(256) prep_k(AttnRows R, AttnIn in, AttnW w, AttnKv kv, const float2* cs, bf16* qo,
                                              long ldqo, uint8_t* kvw, int dest) {
  if constexpr (PDL) p380::enter();
  const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int pos = R.pos[r];
  if (pos < 0) return;
  const float2* csr = w.full ? nullptr : cs + (long)r * kAttnFreqs;
  // dest: 0 = the cache (ring or pages), 1 = kvw (prefill-kind sliding); full rows e4m3, sliding rows bf16
  uint8_t* row = dest ? kvw + (long)r * kAttnRowSlid : kv_row(kv, !w.full, R.slot[r], pos);
  if (warp < 2) {  // k head `warp`
    float x[4];
    ld4(in.k + r * in.ldk + warp * kHd + 4 * lane, x);
    norm_rope(x, w.k_norm, csr, lane);
    if (w.full) {
      *reinterpret_cast<uint32_t*>(row + warp * kHd + 4 * lane) = fp8x4(x[0], x[1], x[2], x[3]);
    } else {
      *reinterpret_cast<uint2*>(row + 2 * (warp * kHd + 4 * lane)) = make_uint2(pack_bf16x2(x[0], x[1]), pack_bf16x2(x[2], x[3]));
    }
  } else if (warp < 4) {  // v head `warp − 2`
    const bf16* src = in.v + r * in.ldv + (warp - 2) * kHd + 4 * lane;
    if (w.full) {
      float x[4];
      ld4(src, x);
      *reinterpret_cast<uint32_t*>(row + kAttnKvCols + (warp - 2) * kHd + 4 * lane) = fp8x4(x[0], x[1], x[2], x[3]);
    } else {
      *reinterpret_cast<uint2*>(row + 2 * (kAttnKvCols + (warp - 2) * kHd + 4 * lane)) = *reinterpret_cast<const uint2*>(src);
    }
  }
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int c = (2 * warp + hh) * kHd + 4 * lane;
    float x[4];
    ld4(in.q + r * in.ldq + c, x);
    norm_rope(x, w.q_norm, csr, lane);
    *reinterpret_cast<uint2*>(qo + r * ldqo + c) = make_uint2(pack_bf16x2(x[0], x[1]), pack_bf16x2(x[2], x[3]));
  }
}

// ---- prefill ring store: one warp a row ------------------------------------------------------------------------------
__global__ void __launch_bounds__(256) ring_store_k(AttnRows R, AttnKv kv, const uint8_t* kvw) {
  const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (r >= R.M) return;
  const int pos = R.pos[r];
  if (pos < 0) return;
  const int b = seq_of(R, r), pend = R.pos[R.seq[b + 1] - 1];
  if (pos <= pend - kAttnWindow) return;
  uint8_t* dst = kv_row(kv, true, R.slot[r], pos);
  const uint8_t* src = kvw + (long)r * kAttnRowSlid;
  *reinterpret_cast<uint4*>(dst + 16 * lane) = *reinterpret_cast<const uint4*>(src + 16 * lane);
  *reinterpret_cast<uint4*>(dst + 512 + 16 * lane) = *reinterpret_cast<const uint4*>(src + 512 + 16 * lane);
}

// ---- core: the GQA library's skeleton (kernels/gqa/core.cuh) with Ergo's policy -------------------------------------
struct CoreArgs {
  AttnRows R;
  const bf16* q;
  long ldq, ldy;
  AttnKv kv;
  const uint8_t* kvw;
  int local;
  float *po, *pml;  // decode-kind partials: o [kAttnMaxCh][M][16][128], (m, l) [kAttnMaxCh][M][16][2]
  bf16* y;
  int pv;  // patch bits: 1 P2900 attn_dec_pre, 8 P2902 attn_kv_addr, 16 P2912 attn_pf_lean (P2911's kernel)
};

// the row formats a core reads (template KF, the library's codes): full e4m3 (kv_dtype fp8), sliding bf16
constexpr int kRowF8 = gqa::kFmtFp8, kRowBf = gqa::kFmtBf16;

// Ergo's policy: a sliding layer = the bf16 rows (a template fact), no bias / gate / sink: y = bf16(o ⊘ l); TN keys a tile
// 64 prefill-kind (1 CTA an SM), 32 decode-kind (2 CTAs an SM up to 5 warps, P2910's 8 warps 1); sliding layers: a stage
// holds the bf16 K [TN] ‖ V [TN] rows of the KV head (read in place), full layers the raw e4m3 K ‖ V, converted to those
// bf16 rows after the tile's barrier; stages 2 prefill-kind, 3 decode-kind
struct ErgoGqa {
  using Args = CoreArgs;
  static constexpr int kG = kAttnGqa, kKvH = kAttnKvHeads, kTile = kAttnTile, kMaxCh = kAttnMaxCh;
  static constexpr int kWindow = kAttnWindow, kRing = kAttnRing;
  static constexpr bool kLocalBf16 = true, kRel = false;
  static constexpr int kDRel = 0, kRelExtent = 0, kDecPf = 0;
  static constexpr int stages(int, bool PF) { return PF ? 2 : 3; }
  template <int KF>
  static __device__ __forceinline__ int row_bytes(const Args&) { return KF == kRowBf ? kAttnRowSlid : kAttnRowFull; }
  static __device__ __forceinline__ void pf_out(const Args& A, float O[16][4], float m, float l, int hr, int srow, int qh,
                                                int t4) {
    bf16* yp = A.y + srow * A.ldy + qh * kHd;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      const float y0 = __fdiv_rn(O[dt][2 * hr], l), y1 = __fdiv_rn(O[dt][2 * hr + 1], l);
      *reinterpret_cast<uint32_t*>(yp + 8 * dt + 2 * t4) = pack_bf16x2(y0, y1);
    }
  }
  struct FoldIn {};
  static __device__ __forceinline__ void fold_prefetch(const Args&, int, int, int) {}
  static __device__ __forceinline__ void fold_load(const Args&, int, int, int, FoldIn&) {}
  // y = bf16(o ⊘ L)
  static __device__ __forceinline__ void fold_out(const Args& A, int r, int qh, int lane, float o[4], float, float L,
                                                  const FoldIn&) {
    *reinterpret_cast<uint2*>(A.y + r * A.ldy + qh * kHd + lane * 4) =
        make_uint2(pack_bf16x2(__fdiv_rn(o[0], L), __fdiv_rn(o[1], L)), pack_bf16x2(__fdiv_rn(o[2], L), __fdiv_rn(o[3], L)));
  }
};

using gqa::num_sms;
template <int NW, int TN, int KF, bool PF, bool PDL>
void launch_core(const CoreArgs& a, int grid, cudaStream_t s) {
  gqa::launch_core<ErgoGqa, NW, TN, KF, PF, PDL>(a, grid, s);
}

#include "kernels/attn/p2911_attn_pf_pvqk.cuh"
#include "kernels/attn/attn_pf_fp8.cuh"

}  // namespace

void attn_inv_freq(float out[kAttnFreqs]) {
  // the reference's values as torch computes them: 1.0 / (1e6 ** (arange(0, 128, 2, float32) / 128)) on the CPU (torch
  // 2.13 nv26.07, aarch64: a vectorized fp32 pow, then an fp32 reciprocal) — bit patterns; a correctly rounded pow
  // differs in entry 37 (0x39b229fa), so the table is taken from torch (test_attn checks it again)
  static const uint32_t kBits[kAttnFreqs] = {
      0x3f800000, 0x3f4e4bad, 0x3f263de0, 0x3f05f6ef, 0x3ed7e89b, 0x3eadfcff, 0x3e8c3504, 0x3e61f835, 0x3e361887,
      0x3e12bd91, 0x3dec7fd6, 0x3dbe94c6, 0x3d99940d, 0x3d778513, 0x3d47763f, 0x3d20bc1d, 0x3d0186e3, 0x3cd0c1a8,
      0x3ca8398b, 0x3c879008, 0x3c5a7bf2, 0x3c301052, 0x3c0de12d, 0x3be4aa46, 0x3bb8449c, 0x3b947dae, 0x3b6f520e,
      0x3b40dac5, 0x3b1b690d, 0x3afa78f0, 0x3ac9d75c, 0x3aa2a6f7, 0x3a83126f, 0x3a533f28, 0x3a2a3b44, 0x3a092e02,
      0x39dd1725, 0x39b229fb, 0x398f9272, 0x39676492, 0x393a7753, 0x39164324, 0x38f22ce2, 0x38c327b5, 0x389d43a4,
      0x387d75d4, 0x384c3fbe, 0x382497ab, 0x3804a2b2, 0x37d5c441, 0x37ac431d, 0x378ad0ed, 0x375fba4f, 0x37344a0e,
      0x371148e3, 0x36ea2732, 0x36bcb0c1, 0x36980e02, 0x36751070, 0x36457bab, 0x361f23e4, 0x36003dec, 0x35ceaf79,
      0x35a68e4c};
  static_assert(kAttnTheta == 1e6 && kAttnHd == 128, "the table is θ 1e6, head dim 128");
  for (int i = 0; i < kAttnFreqs; ++i) std::memcpy(&out[i], &kBits[i], 4);
}

void attn_rope(const AttnRows& rows, const float* inv_freq, float2* cs, AttnKind kind, cudaStream_t s) {
  if (rows.M <= 0) return;
  const int grid = (rows.M * kAttnFreqs + 255) / 256;
  if (kind == kAttnDec && p380::on(rows.M)) p380::launch(rope_k<true>, dim3(grid), dim3(256), 0, s, rows, inv_freq, cs);
  else rope_k<false><<<grid, 256, 0, s>>>(rows, inv_freq, cs);
  CUDA_CHECK(cudaGetLastError());
}

void attn_prep(const AttnRows& rows, const AttnIn& in, const AttnW& w, const AttnKv& kv, const float2* cs, bf16* qo,
               long ldqo, uint8_t* kvw, AttnKind kind, cudaStream_t s) {
  if (rows.M <= 0) return;
  const int dest = kind == kAttnPrefill && !w.full ? 1 : 0;
  if (dest && !kvw) qlog::fail("attn", "prefill-kind sliding prep needs kvw");
  if (!w.full && !cs) qlog::fail("attn", "sliding prep needs the step's rotary table");
  if (kind == kAttnDec && p380::on(rows.M))
    p380::launch(prep_k<true>, dim3(rows.M), dim3(256), 0, s, rows, in, w, kv, cs, qo, ldqo, kvw, dest);
  else
    prep_k<false><<<rows.M, 256, 0, s>>>(rows, in, w, kv, cs, qo, ldqo, kvw, dest);
  CUDA_CHECK(cudaGetLastError());
}

int attn_dec_warps(int est) { return !patch::on(patch::attn_dec_tile) || est <= 8 ? 4 : est <= 10 ? 5 : 8; }

size_t attn_ws_bytes(int M) { return size_t(kAttnMaxCh) * M * kAttnQHeads * (kAttnHd + 2) * sizeof(float); }

void attn_core(const AttnRows& rows, const bf16* q, long ldq, const AttnW& w, const AttnKv& kv, const uint8_t* kvw,
               void* ws, bf16* y, long ldy, AttnKind kind, cudaStream_t s) {
  const int M = rows.M, B = rows.B;
  if (M <= 0) return;
  CoreArgs a;
  a.R = rows, a.q = q, a.ldq = ldq, a.ldy = ldy;
  a.kv = kv, a.kvw = kind == kAttnPrefill && !w.full ? kvw : nullptr, a.local = !w.full, a.y = y;
  a.po = static_cast<float*>(ws);
  a.pml = a.po ? a.po + size_t(kAttnMaxCh) * M * kAttnQHeads * kAttnHd : nullptr;
  a.pv = patch::on(patch::attn_kv_addr) ? 8 : 0;
  if (kind == kAttnPrefill) {
    if (!w.full && !kvw) qlog::fail("attn", "prefill-kind sliding core needs kvw");
    const int grid = ((kG * M + 127) / 128 + B) * kKvH;
    const bool pvqk = patch::on(patch::attn_pf_pvqk);  // P2911: two warp groups, one turn a tile (P·V(u − 1) + QK(u))
    a.pv |= patch::on(patch::attn_pf_lean) ? 16 : 0;    // P2912 (in P2911's kernel)
    if (w.full && g_attn_pf_fp8) {  // server.prefill_attn_fp8: e4m3 q / p' × the FP8 cache (attn_pf_fp8.cuh)
      pf8::launch(a, grid, s);
      return;
    }
    auto pf = [&](auto kf) {
      constexpr int KF = decltype(kf)::value;
      pvqk ? p2911::launch<KF>(a, grid, s) : launch_core<8, 64, KF, true, false>(a, grid, s);
    };
    w.full ? pf(std::integral_constant<int, kRowF8>{}) : pf(std::integral_constant<int, kRowBf>{});
    return;
  }
  if (!ws) qlog::fail("attn", "decode-kind core needs its workspace");
  const bool pdl = p380::on(M), pre = pdl && patch::on(patch::attn_dec_pre);
  // P2910 attn_dec_tile: the row tile from the step's rows a sequence (⌈M / B⌉, or rows.est when B is padded): ≤ 8 → 4
  // warps (64 rows), 9–10 → 5 warps (80 rows), more → 8 warps (128 rows, 1 CTA an SM) — a 9-row verify's keys read once,
  // not twice (row-local math)
  int nw = w.full ? attn_dec_warps(rows.est > 0 ? rows.est : (M + B - 1) / B) : 4;
  if (g_attn_dec_nw) nw = g_attn_dec_nw;  // test override (test_attn: the variants' ms at one shape)
  const int bound = ((kG * M + 63) / 64 + B) * kKvH * kAttnMaxCh;
  const int grid = std::min((nw > 5 ? 1 : 2) * num_sms(), bound);
  a.pv |= pre ? 1 : 0;
  auto dec = [&](auto kf) {
    constexpr int KF = decltype(kf)::value;
    auto go = [&](auto w) {
      constexpr int NW = decltype(w)::value;
      pdl ? launch_core<NW, 32, KF, false, true>(a, grid, s) : launch_core<NW, 32, KF, false, false>(a, grid, s);
    };
    nw == 8 ? go(std::integral_constant<int, 8>{}) : nw == 5 ? go(std::integral_constant<int, 5>{})
            : go(std::integral_constant<int, 4>{});
  };
  w.full ? dec(std::integral_constant<int, kRowF8>{}) : dec(std::integral_constant<int, kRowBf>{});
  if (pdl) p380::launch(gqa::fold_k<ErgoGqa, true>, dim3(M, kAttnQHeads / 8), dim3(256), 0, s, a);
  else gqa::fold_k<ErgoGqa, false><<<dim3(M, kAttnQHeads / 8), 256, 0, s>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

void attn_ring_store(const AttnRows& rows, const AttnKv& kv, const uint8_t* kvw, cudaStream_t s) {
  if (rows.M <= 0) return;
  ring_store_k<<<(rows.M + 7) / 8, 256, 0, s>>>(rows, kv, kvw);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace PLUS_NS
