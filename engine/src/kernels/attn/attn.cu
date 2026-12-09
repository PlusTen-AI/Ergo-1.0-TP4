// attn.cu — Ergo attention (attn.h): the step's rotary table, prep (q / k norms, RoPE, KV write), core (decode-kind
// chunks + fold, prefill-kind one pass), prefill ring store. Math and rounding points: attn.h. Built on Inkling-2-Small's
// attention (models/inkling-2-small/engine/src/kernels/attn: core_k / fold_k / P2900 / P2902 / P2905), without its
// relative bias, gate, sink, clips, τ and INT4 rows. server.prefill_attn_fp8: attn_pf_fp8.cuh.
#include "kernels/attn/attn.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstring>
#include <type_traits>

#include "core/log.h"
#include "kernels/gemm/gemm_prim.cuh"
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

constexpr int kG = kAttnGqa, kKvH = kAttnKvHeads, kHd = kAttnHd;
static_assert(kG == 8 && kKvH == 2 && kHd == 128 && kAttnQHeads == 16, "attn kernels are written for these shapes");
static_assert(kAttnRowFull == 512 && kAttnRowSlid == 1024 && kAttnTile == 64, "row / tile shapes");
constexpr float kC1 = float(0.08838834764831845 * 1.4426950408889634);  // fp32(128^-½ · log2 e)

__device__ __forceinline__ float ex2a(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ void ld4(const bf16* p, float v[4]) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  v[0] = bf16_lo(u.x), v[1] = bf16_hi(u.x), v[2] = bf16_lo(u.y), v[3] = bf16_hi(u.y);
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(s));
}
// four e4m3 (bytes 0…3) → bf16 pairs (exact)
__device__ __forceinline__ uint2 fp8x4_bf16(uint32_t w) {
  uint32_t h0, h1;
  asm("{.reg .b16 lo, hi;\n mov.b32 {lo, hi}, %2;\n cvt.rn.f16x2.e4m3x2 %0, lo;\n cvt.rn.f16x2.e4m3x2 %1, hi;}\n"
      : "=r"(h0), "=r"(h1)
      : "r"(w));
  const float2 a = __half22float2(*reinterpret_cast<__half2*>(&h0));
  const float2 b = __half22float2(*reinterpret_cast<__half2*>(&h1));
  return make_uint2(pack_bf16x2(a.x, a.y), pack_bf16x2(b.x, b.y));
}
// four fp32 (bf16 values) → e4m3 RNE saturating, byte i = value i
__device__ __forceinline__ uint32_t fp8x4(float a, float b, float c, float d) {
  const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}

__device__ __forceinline__ int seq_of(const AttnRows& R, int r) {
  int b = 0;
  while (b + 1 < R.B && R.seq[b + 1] <= r) ++b;
  return b;
}
// decode-kind chunking of one sequence (attn.h): 64-key units a chunk, the first chunk
__device__ __forceinline__ int dec_tpc(bool local, int pend) {
  return local ? 2 : max(4, (pend / kAttnTile + 1 + kAttnMaxCh - 1) / kAttnMaxCh);
}
__device__ __forceinline__ int dec_clo(bool local, int p0, int tpc) {
  return local ? (max(0, p0 - (kAttnWindow - 1)) / kAttnTile) / tpc : 0;
}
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

// ---- core ---------------------------------------------------------------------------------------------------------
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

// the row formats a core reads (template KF): full e4m3 (kv_dtype fp8), sliding bf16
constexpr int kRowF8 = 0, kRowBf = 2;

// TN keys a tile: 64 prefill-kind (1 CTA an SM), 32 decode-kind (2 CTAs an SM). Sliding layers (kRowBf): a stage holds
// the bf16 K [TN] ‖ V [TN] rows of the KV head (16 swizzled 16-B chunks a key), read in place; full layers: a stage
// holds the raw e4m3 K [TN][128] ‖ V [TN][128], converted to those bf16 rows after the tile's barrier.
template <int KF, bool PF, int TN>
struct CoreSmem {
  static constexpr bool SL = KF == kRowBf;
  static constexpr int kStages = PF ? 2 : 3;
  static constexpr int kStage = SL ? 2 * TN * 256 : 2 * TN * 128;
  static constexpr int kConv = SL ? 0 : 2 * TN * 256;
  static constexpr int bytes = kStages * kStage + kConv;
};

// CTAs an SM: prefill-kind 1; decode-kind 2 up to 5 warps (≤ 204 registers a thread), 1 for 8 warps (P2910)
constexpr int core_per_sm(int NW, bool PF) { return PF || NW > 5 ? 1 : 2; }

// NW warps × 16 rows; rows of a CTA = (token, head) pairs of one sequence and one KV head, token-major (8 a token).
template <int NW, int TN, int KF, bool PF, bool PDL>
__global__ void __launch_bounds__(NW * 32, core_per_sm(NW, PF)) core_k(CoreArgs A) {
  using SM = CoreSmem<KF, PF, TN>;
  constexpr bool SL = SM::SL;
  constexpr int NT = TN / 8, KT = TN / 16, TPU = kAttnTile / TN, RT = NW * 16, NST = SM::kStages;
  constexpr int RB = SL ? kAttnRowSlid : kAttnRowFull, HB = SL ? 256 : 128;  // bytes a row, a head's K (or V)
  constexpr bool local = SL;
  extern __shared__ __align__(128) uint8_t sm[];
  uint8_t* stg = sm;
  uint8_t* kvb = sm + NST * SM::kStage;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, t4 = lane & 3;
  bool waited = true;
  const int pv = A.pv;
  const bool PRE = PDL && (pv & 1);
  if (PRE) gk::pdl_launch(), waited = false;
  else if constexpr (PDL) p380::enter();
  const AttnRows& R = A.R;

  for (int it = blockIdx.x;; it += gridDim.x) {
    // ---- the item: sequence b, row tile rt, KV head g, chunk c ----
    int b, rem = it, r0 = 0, n = 0, p0 = 0, tpc = 1, clo = 0, nch = 1;
    bool found = false;
    for (b = 0; b < R.B; ++b) {
      r0 = R.seq[b], n = R.seq[b + 1] - r0;
      if (n <= 0) continue;
      p0 = R.pos[r0];
      if (p0 < 0) continue;
      int items = (kG * n + RT - 1) / RT * kKvH;
      if (!PF) {
        const int pend = p0 + n - 1;
        tpc = dec_tpc(local, pend), clo = dec_clo(local, p0, tpc);
        nch = (pend / kAttnTile) / tpc - clo + 1;
        items *= nch;
      }
      if (rem < items) {
        found = true;
        break;
      }
      rem -= items;
    }
    if (!found) break;
    const int slot = R.slot[r0];
    int c = 0, g, rt;
    if (PF) {  // the longest row tiles (most keys) first
      g = rem % kKvH, rt = (kG * n + RT - 1) / RT - 1 - rem / kKvH;
    } else {  // the two KV heads of a chunk on neighbouring CTAs (the same rows at about the same time)
      g = rem % kKvH, c = (rem / kKvH) % nch, rt = rem / kKvH / nch;
    }
    const int RT0 = rt * RT, RTe = min(RT0 + RT, kG * n);
    const int Pf = p0 + RT0 / kG, Pl = p0 + (RTe - 1) / kG;
    const int lo = local ? max(0, Pf - (kAttnWindow - 1)) : 0, hi = Pl;
    int ta = lo / TN, tb = hi / TN;
    if (!PF) {  // chunk ca: keys of 64-key units ca·tpc … (ca + 1)·tpc − 1
      const int ca = clo + c;
      ta = max(ta, ca * tpc * TPU), tb = min(tb, (ca + 1) * tpc * TPU - 1);
    }
    const int ntl = tb - ta + 1;

    // ---- this warp's rows: 2 tokens × 8 heads ----
    const int wr0 = RT0 + 16 * warp;
    const bool wact = wr0 < RTe;
    const int wrl = min(wr0 + 15, RTe - 1);
    const int twf = p0 + wr0 / kG, twl = p0 + wrl / kG;
    const int rowA = wr0 + g8, rowB = rowA + 8;
    const bool vA = wact && rowA < RTe, vB = wact && rowB < RTe;
    const int tA = vA ? p0 + rowA / kG : twf, tB = vB ? p0 + rowB / kG : twf;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f}, O[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) O[i][0] = O[i][1] = O[i][2] = O[i][3] = 0.f;

    // ---- tile loads (cp.async; keys outside [lo, hi] zero-filled) ----
    auto load = [&](int tile, int st) {
      constexpr int PPH = HB / 16, PPK = 2 * PPH;  // 16-byte pieces of a key's K (or V), of the key
      const int j0 = tile * TN;
      uint8_t* base = stg + st * SM::kStage;
      // P2902: the tile's keys lie on page j0 / page_rows and maybe the next one (when TN ≤ page_rows; ratio 1)
      const bool pa = (pv & 8) && !local && A.kv.pages.page_rows >= TN;
      const uint8_t *pg0 = nullptr, *pg1 = nullptr;
      int off0 = 0, prw = 0;
      if (pa) {
        const PageView& P = A.kv.pages;
        prw = P.page_rows;
        const int g0 = j0 / prw;
        off0 = j0 - g0 * prw;
        pg0 = P.table[slot * P.pages + g0];
        if (off0 + TN > prw && g0 + 1 < P.pages) pg1 = P.table[slot * P.pages + g0 + 1];
      }
      auto rowp = [&](int key) {  // key j0 + key's row (in [lo, hi])
        const int j = j0 + key;
        if (A.kvw && j >= p0) return A.kvw + (long)(r0 + j - p0) * RB;
        if (pa) {
          const int e = off0 + key;
          return e < prw ? pg0 + (long)e * RB : pg1 + (long)(e - prw) * RB;
        }
        if (!local) return A.kv.pages.at(slot, j);
        return static_cast<const uint8_t*>(A.kv.ring + slot * A.kv.ring_stride + (long long)(j % kAttnRing) * RB);
      };
      for (int p = tid; p < TN * PPK; p += NW * 32) {
        const int key = p / PPK, q = p % PPK, isv = q >= PPH, c16 = q % PPH;
        const int j = j0 + key;
        const bool ok = j >= lo && j <= hi;
        const uint8_t* src = ok ? rowp(key) + (isv ? 2 * HB : 0) + g * HB + c16 * 16 : reinterpret_cast<const uint8_t*>(A.q);
        uint8_t* dst = SL ? base + isv * (TN * 256) + key * 256 + ((c16 ^ (key & 7)) << 4)
                          : base + isv * (TN * 128) + key * 128 + c16 * 16;
        gk::cp16(dst, src, ok);
      }
    };
    int issued = 0;
    if (!waited) {  // P2900: whole tiles of rows older than the step's (earlier steps wrote them) before the wait
      for (; issued < NST - 1; ++issued) {
        if (issued >= ntl || (ta + issued) * TN + TN - 1 >= p0) break;
        load(ta + issued, issued);
        gk::cp_commit();
      }
      gk::pdl_wait();
      waited = true;
    }
    uint32_t qa[8][4];
    {
      const bf16* qA = A.q + (long)(r0 + rowA / kG) * A.ldq + (g * kG + rowA % kG) * kHd;
      const bf16* qB = A.q + (long)(r0 + rowB / kG) * A.ldq + (g * kG + rowB % kG) * kHd;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int d = ks * 16 + 2 * t4;
        qa[ks][0] = vA ? *reinterpret_cast<const uint32_t*>(qA + d) : 0u;
        qa[ks][1] = vB ? *reinterpret_cast<const uint32_t*>(qB + d) : 0u;
        qa[ks][2] = vA ? *reinterpret_cast<const uint32_t*>(qA + d + 8) : 0u;
        qa[ks][3] = vB ? *reinterpret_cast<const uint32_t*>(qB + d + 8) : 0u;
      }
    }
#pragma unroll
    for (int i = 0; i < NST - 1; ++i) {
      if (i < issued) continue;
      if (i < ntl) load(ta + i, i);
      gk::cp_commit();
    }
    for (int i = 0; i < ntl; ++i) {
      gk::cp_wait<NST - 2>();
      __syncthreads();
      const int st = i % NST;
      if constexpr (!SL) {  // e4m3 → bf16, swizzled rows of 16 chunks
        const uint8_t* src = stg + st * SM::kStage;
        for (int q = tid; q < 2 * TN * 8; q += NW * 32) {
          const int isv = q / (TN * 8), key = (q % (TN * 8)) >> 3, c16 = q & 7;
          const uint4 v = *reinterpret_cast<const uint4*>(src + isv * (TN * 128) + key * 128 + c16 * 16);
          const uint2 a = fp8x4_bf16(v.x), bq = fp8x4_bf16(v.y), cq = fp8x4_bf16(v.z), dq = fp8x4_bf16(v.w);
          uint8_t* row = kvb + isv * (TN * 256) + key * 256;
          *reinterpret_cast<uint4*>(row + (((2 * c16) ^ (key & 7)) << 4)) = make_uint4(a.x, a.y, bq.x, bq.y);
          *reinterpret_cast<uint4*>(row + (((2 * c16 + 1) ^ (key & 7)) << 4)) = make_uint4(cq.x, cq.y, dq.x, dq.y);
        }
      }
      {
        const int nx = i + NST - 1;
        if (nx < ntl) load(ta + nx, nx % NST);
        gk::cp_commit();
      }
      if constexpr (!SL) __syncthreads();  // the converted rows (SL: the stage itself, visible since the barrier above)
      const uint8_t* Kb = SL ? stg + st * SM::kStage : kvb;
      const uint8_t* Vb = Kb + TN * 256;
      const int j0 = (ta + i) * TN;
      // a tile where none of the warp's rows sees a key is an exact no-op: skipped
      if (!wact || j0 > twl || (local && j0 + TN - 1 < twf - (kAttnWindow - 1))) continue;

      // S = q · kᵀ (16 rows × TN keys), k-steps in order
      float S[NT][4];
#pragma unroll
      for (int j = 0; j < NT; ++j) S[j][0] = S[j][1] = S[j][2] = S[j][3] = 0.f;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
        for (int jp = 0; jp < KT; ++jp) {
          const int mi = lane >> 3, nt = 2 * jp + (mi >> 1), kc = 2 * ks + (mi & 1), key = nt * 8 + (lane & 7);
          uint32_t b0, b1, b2, b3;
          gk::ldsm_x4(b0, b1, b2, b3, Kb + key * 256 + ((kc ^ (key & 7)) << 4));
          gk::mma_bf16(S[2 * jp], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b0, b1);
          gk::mma_bf16(S[2 * jp + 1], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b2, b3);
        }
      }
      float mt[2] = {-INFINITY, -INFINITY};
      // every key of the tile visible to all 16 rows: the same values without the per-key mask
      const bool inner = wrl - wr0 == 15 && j0 + TN - 1 <= twf && (!local || j0 >= twl - (kAttnWindow - 1));
      if (inner) {
#pragma unroll
        for (int jn = 0; jn < NT; ++jn) {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            S[jn][e] = __fmul_rn(S[jn][e], kC1);
            mt[e >> 1] = fmaxf(mt[e >> 1], S[jn][e]);
          }
        }
      } else {
#pragma unroll
        for (int jn = 0; jn < NT; ++jn) {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int hr = e >> 1, j = j0 + 8 * jn + 2 * t4 + (e & 1), t = hr ? tB : tA;
            const bool vis = (hr ? vB : vA) && j <= t && (!local || j >= t - (kAttnWindow - 1));
            S[jn][e] = vis ? __fmul_rn(S[jn][e], kC1) : -INFINITY;
            mt[hr] = fmaxf(mt[hr], S[jn][e]);
          }
        }
      }
      float alpha[2];
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        mt[hr] = fmaxf(mt[hr], __shfl_xor_sync(0xffffffffu, mt[hr], 1));
        mt[hr] = fmaxf(mt[hr], __shfl_xor_sync(0xffffffffu, mt[hr], 2));
        const float mn = fmaxf(m[hr], mt[hr]), ms = mn == -INFINITY ? 0.f : mn;
        alpha[hr] = ex2a(m[hr] - ms);
        m[hr] = mn, mt[hr] = ms;
      }
      float rs[2] = {0.f, 0.f};
#pragma unroll
      for (int jn = 0; jn < NT; ++jn) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          S[jn][e] = ex2a(S[jn][e] - mt[e >> 1]);
          rs[e >> 1] += S[jn][e];
        }
      }
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        rs[hr] += __shfl_xor_sync(0xffffffffu, rs[hr], 1);
        rs[hr] += __shfl_xor_sync(0xffffffffu, rs[hr], 2);
        l[hr] = __fadd_rn(__fmul_rn(l[hr], alpha[hr]), rs[hr]);
      }
#pragma unroll
      for (int i2 = 0; i2 < 16; ++i2) {
        O[i2][0] *= alpha[0], O[i2][1] *= alpha[0], O[i2][2] *= alpha[1], O[i2][3] *= alpha[1];
      }
      // O += bf16(P) · V
#pragma unroll
      for (int kk = 0; kk < KT; ++kk) {
        const uint32_t a0 = pack_bf16x2(S[2 * kk][0], S[2 * kk][1]), a1 = pack_bf16x2(S[2 * kk][2], S[2 * kk][3]);
        const uint32_t a2 = pack_bf16x2(S[2 * kk + 1][0], S[2 * kk + 1][1]);
        const uint32_t a3 = pack_bf16x2(S[2 * kk + 1][2], S[2 * kk + 1][3]);
#pragma unroll
        for (int np = 0; np < 8; ++np) {
          const int mi = lane >> 3, key = 16 * kk + 8 * (mi & 1) + (lane & 7), dc = 2 * np + (mi >> 1);
          uint32_t b0, b1, b2, b3;
          ldsm_x4_t(b0, b1, b2, b3, Vb + key * 256 + ((dc ^ (key & 7)) << 4));
          gk::mma_bf16(O[2 * np], a0, a1, a2, a3, b0, b1);
          gk::mma_bf16(O[2 * np + 1], a0, a1, a2, a3, b2, b3);
        }
      }
    }
    gk::cp_wait<0>();
    __syncthreads();  // the next item's loads reuse the stages

    // ---- out: final y (prefill-kind) or this chunk's partials (decode-kind) ----
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const bool v = hr ? vB : vA;
      if (!v) continue;
      const int row = hr ? rowB : rowA, srow = r0 + row / kG, qh = g * kG + row % kG;
      if (PF) {
        bf16* yp = A.y + srow * A.ldy + qh * kHd;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
          const float y0 = __fdiv_rn(O[dt][2 * hr], l[hr]), y1 = __fdiv_rn(O[dt][2 * hr + 1], l[hr]);
          *reinterpret_cast<uint32_t*>(yp + 8 * dt + 2 * t4) = pack_bf16x2(y0, y1);
        }
      } else {
        const long idx = ((long)c * R.M + srow) * kAttnQHeads + qh;
        float* op = A.po + idx * kHd;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt)
          *reinterpret_cast<float2*>(op + 8 * dt + 2 * t4) = make_float2(O[dt][2 * hr], O[dt][2 * hr + 1]);
        if (t4 == 0) *reinterpret_cast<float2*>(A.pml + idx * 2) = make_float2(m[hr], l[hr]);
      }
    }
    if (PF) break;
  }
}

// decode-kind fold: one warp a (row, head), chunks in order (lane c holds chunks c and c + 32), then y = bf16(o ⊘ L)
template <bool PDL>
__global__ void __launch_bounds__(256) fold_k(CoreArgs A) {
  if constexpr (PDL) p380::enter();
  const AttnRows& R = A.R;
  const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, qh = blockIdx.y * 8 + warp;
  if (R.pos[r] < 0) return;
  const int b = seq_of(R, r), r0 = R.seq[b], p0 = R.pos[r0], pend = R.pos[R.seq[b + 1] - 1];
  if (p0 < 0) return;
  const bool local = A.local;
  const int tpc = dec_tpc(local, pend), clo = dec_clo(local, p0, tpc), nch = (pend / kAttnTile) / tpc - clo + 1;
  const long base = (long)r * kAttnQHeads + qh, cstr = (long)R.M * kAttnQHeads;
  float2 ml0 = make_float2(-INFINITY, 0.f), ml1 = make_float2(-INFINITY, 0.f);
  if (lane < nch) ml0 = *reinterpret_cast<const float2*>(A.pml + (lane * cstr + base) * 2);
  if (lane + 32 < nch) ml1 = *reinterpret_cast<const float2*>(A.pml + ((lane + 32) * cstr + base) * 2);
  float M2 = fmaxf(ml0.y > 0.f ? ml0.x : -INFINITY, ml1.y > 0.f ? ml1.x : -INFINITY);
  M2 = gk::warp_max(M2);
  const float wc0 = ml0.y > 0.f ? ex2a(ml0.x - M2) : 0.f, lw0 = __fmul_rn(ml0.y, wc0);
  const float wc1 = ml1.y > 0.f ? ex2a(ml1.x - M2) : 0.f, lw1 = __fmul_rn(ml1.y, wc1);
  float L = 0.f, o[4] = {0.f, 0.f, 0.f, 0.f};
  for (int c0 = 0; c0 < nch; c0 += 8) {  // 8 chunks' rows requested at once
    float4 ov[8];
#pragma unroll
    for (int k = 0; k < 8; ++k)
      ov[k] = c0 + k < nch ? *reinterpret_cast<const float4*>(A.po + ((c0 + k) * cstr + base) * kHd + lane * 4)
                           : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int cc = c0 + k;
      const float w = __shfl_sync(0xffffffffu, cc < 32 ? wc0 : wc1, cc & 31);
      const float lk = __shfl_sync(0xffffffffu, cc < 32 ? lw0 : lw1, cc & 31);
      if (cc >= nch || w == 0.f) continue;
      L = __fadd_rn(L, lk);
      o[0] = __fadd_rn(o[0], __fmul_rn(ov[k].x, w));
      o[1] = __fadd_rn(o[1], __fmul_rn(ov[k].y, w));
      o[2] = __fadd_rn(o[2], __fmul_rn(ov[k].z, w));
      o[3] = __fadd_rn(o[3], __fmul_rn(ov[k].w, w));
    }
  }
  *reinterpret_cast<uint2*>(A.y + r * A.ldy + qh * kHd + lane * 4) =
      make_uint2(pack_bf16x2(__fdiv_rn(o[0], L), __fdiv_rn(o[1], L)), pack_bf16x2(__fdiv_rn(o[2], L), __fdiv_rn(o[3], L)));
}

int num_sms() {
  static int n = 0;
  if (!n) {
    int d = 0;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d));
  }
  return n;
}

template <int NW, int TN, int KF, bool PF, bool PDL>
void launch_core(const CoreArgs& a, int grid, cudaStream_t s) {
  constexpr int smem = CoreSmem<KF, PF, TN>::bytes;
  auto k = core_k<NW, TN, KF, PF, PDL>;
  static bool set = false;
  if (!set) {
    CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    set = true;
  }
  if constexpr (PDL) p380::launch(k, dim3(grid), dim3(NW * 32), smem, s, a);
  else k<<<grid, NW * 32, smem, s>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

#include "kernels/attn/p2905_attn_pf_turns.cuh"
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
    const bool turns = patch::on(patch::attn_pf_turns);  // P2905: two warp groups taking turns
    const bool pvqk = patch::on(patch::attn_pf_pvqk);    // P2911: one turn a tile (P·V(u − 1) + QK(u))
    a.pv |= patch::on(patch::attn_pf_lean) ? 16 : 0;      // P2912 (in P2911's kernel)
    if (w.full && g_attn_pf_fp8) {  // server.prefill_attn_fp8: e4m3 q / p' × the FP8 cache (attn_pf_fp8.cuh)
      pf8::launch(a, grid, s);
      return;
    }
    auto pf = [&](auto kf) {
      constexpr int KF = decltype(kf)::value;
      pvqk ? p2911::launch<KF>(a, grid, s)
           : turns ? p2905::launch<KF>(a, grid, s) : launch_core<8, 64, KF, true, false>(a, grid, s);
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
  if (pdl) p380::launch(fold_k<true>, dim3(M, kAttnQHeads / 8), dim3(256), 0, s, a);
  else fold_k<false><<<dim3(M, kAttnQHeads / 8), 256, 0, s>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

void attn_ring_store(const AttnRows& rows, const AttnKv& kv, const uint8_t* kvw, cudaStream_t s) {
  if (rows.M <= 0) return;
  ring_store_k<<<(rows.M + 7) / 8, 256, 0, s>>>(rows, kv, kvw);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace PLUS_NS
