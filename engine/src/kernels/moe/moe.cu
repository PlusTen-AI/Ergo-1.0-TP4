// moe.cu — Ergo MoE on this rank, quarter split (contract: moe.h): router, top-8, the plan over all 256 experts, the
// routed up / down quarters, the partial sums of squares, the combine on this rank's 2048 columns.
//
// Kernel structure after Inkling-2-Small's EXL3 MoE (models/inkling-2-small kernels/moe: 16-row decode items with
// operands from L2, 64-row prefill items staged by cp.async, smem fixed-order epilogues, the counting-sort plan, the
// router with its weights in registers and the rows staged once a CTA — P2607 route_rows' form) on the common format
// library (kernels/expert/fmt_exl3.cuh: mul1 decode, Grp group loads, Hadamard rotation) and moe_common (route.cuh
// topk_strided, plan.cuh, sync.cuh PDL). Ergo's experts are non-gated (relu²) and each output is RMS-normed before its
// weight: every rank computes its quarter of every pair, the norm's Σ y² is completed by the model's fp32 all-reduce.
//
// Flow (P = 8·T pairs, pair p = 8·t + k; members = all pairs grouped by expert, m = a member index):
//   route    logit halves lp [T][2][256] (warp = one expert and half: dec one launch reading the router once for all T
//            rows, prefill a tiled kernel — the same per-(row, expert, half) chain), then top-8 + weights
//   plan     pairs by expert (id order), members in pair order; items (expert, first member, count ≤ R), R = 16 (dec) /
//            64 (prefill). Dec: one 1024-thread block with the top-8; prefill: a warp a row top-8, then moe_common's
//            two-launch plan — the same members (an integer function)
//   rot      xh row = fp16(H128(y[t] · suh_up[e]) · 2^-3.5)        (CTA = a row. dec: row p = pair p, in pair order: a
//            token's 8 pairs are neighbours, its y row comes from DRAM once; prefill: row m − m0 = member m of a range
//            of ≤ xh_rows members — xh holds one range, the range's up runs before the next range's rot)
//   up       CTA = (item, 256 of the 1024 quarter columns), warp w = tiles 2w, 2w + 1 (a Grp pair); 512 k tiles in one
//            chain. Epilogue: u = bf16(H128 · 2^-3.5 · svh), a = bf16(relu(u)²), the down's input rotation on this
//            rank's 1024 entries → xq[t][k] fp16 (by pair). Prefill: one launch a range (its members only)
//   (AG by the model: xq → xg)
//   down     CTA = (item, 256 of the 2048 quarter columns), 256 k tiles over the gathered input (128-column block b in
//            rank piece b / 8). Epilogue: y = bf16(H128 · 2^-3.5 · svh) → yq[p] (the xh memory: up has finished), the
//            block squares bsq[p][b]
//   ss       CTA = a row: ss[t][k] = tree of bsq[8t + k][0..15], ss[t][8] = Σ sd[t]²
//   (AR fp32 by the model)
//   combine  CTA = (row, 1024 columns): v_k = bf16(yq · r_k · enorm), R = bf16(fmaf chain), out = bf16(R + S)
// P2950 (prefill kind, default on): rot + up and down as k_pf2 (p2950_pf.cuh) — the same chains and epilogues, the
// rotation on the staged y rows, 8-row MMA groups.
// Mixed widths (moe.h): each kernel family is a __global__ preamble (the item, PDL) + a templated body on K2; the
// one-width kernel runs the body at the layer's K2, its _mix form switches per CTA on the item's expert (eu / ed) —
// with_k2 — and runs the same body at that expert's K2 (static shared memory declared once, in the preamble).
// Launches are programmatic dependents (PDL): each waits (griddepcontrol.wait) before it reads its predecessor's output;
// up / down read their item and request their first weight groups before the wait (the plan finished at least two
// launches back). Launch order and loads only: no value depends on them.
#include "kernels/moe/moe.h"

#include <algorithm>
#include <type_traits>
#include <utility>

#include "core/log.h"
#include "kernels/expert/fmt_exl3.cuh"
#include "kernels/moe_common/plan.cuh"
#include "kernels/moe_common/route.cuh"
#include "kernels/moe_common/sync.cuh"
#include "model/patches.h"

namespace PLUS_NS {

namespace {

using exl3::fwht128;
using exl3::kHad;
using exl3::load4;
using moe_common::pdl_trigger;
using moe_common::pdl_wait;
template <int K2>
using G = exl3::Grp<K2, exl3::kMul1>;

constexpr int H = kMoeH, E = kMoeE, TOPK = kMoeTopK, I = kMoeI, IQ = kMoeIQ, HQ = kMoeHQ;
constexpr int kHalf = H / 2;     // router halves
constexpr int kNBQ = HQ / 128;   // 16 output blocks (Σ y² partials) of a pair's quarter
constexpr int kRowsDec = 16, kRowsPf = 64;
constexpr int kPlanPC = 64;      // chunks of the two-launch plan
constexpr int kRI = kHalf / 256; // 16 router steps of 8 values a lane (one half)
static_assert(kMoeXq == 8192 && kMoeXg == 32768 && IQ == 1024, "xg indexing below: k >> 10, << 13");

int g_router_warps = 4;  // router CTA = 4 experts × a half (s2: = 8 at M 1, 2–3 % faster at M 8–36; same bits)

// the mixed kernels' width switch: f(std::integral_constant<int, K2>) at the CTA's expert's k2 (moe_load checked it is
// 4 … 8; CTA-uniform, no divergence)
template <class F>
__device__ __forceinline__ void with_k2(int k2, F&& f) {
  if (k2 == 4) f(std::integral_constant<int, 4>{});
  else if (k2 == 5) f(std::integral_constant<int, 5>{});
  else if (k2 == 6) f(std::integral_constant<int, 6>{});
  else if (k2 == 7) f(std::integral_constant<int, 7>{});
  else f(std::integral_constant<int, 8>{});
}

__device__ __forceinline__ uint32_t ld32(const half* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ uint2 pack_h4(const float (&v)[4]) {  // fp16(v · 2^-3.5), 4 values
  const half2 a = __floats2half2_rn(__fmul_rn(v[0], kHad), __fmul_rn(v[1], kHad));
  const half2 b = __floats2half2_rn(__fmul_rn(v[2], kHad), __fmul_rn(v[3], kHad));
  return make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
}
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) { exl3::mma(d, a, b); }
__device__ __forceinline__ float lane_tree(float v) {
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, m));
  return v;
}
__device__ __forceinline__ void cvt8(const uint4& u, float (&f)[8]) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[q]));
    f[2 * q] = v.x, f[2 * q + 1] = v.y;
  }
}
__device__ __forceinline__ void ldsm4(uint32_t (&a)[4], const half* p) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
               : "r"(s));
}
__device__ __forceinline__ void cp16(void* smem, const void* g, bool ok) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(g), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// rotated input block of one row: fp16(H128(y · suh) · 2^-3.5), the lane's 4 values
__device__ __forceinline__ uint2 rot4(const bf16* x, const half* suh, int lane) {
  float v[4], s[4];
  load4(x + 4 * lane, v);
  load4(suh + 4 * lane, s);
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(v[j], s[j]);
  fwht128(v, lane);
  return pack_h4(v);
}

// up epilogue of one row's 128 columns (lane: columns 4·lane + j): u = bf16(H128(acc) · 2^-3.5 · svh_up),
// a = bf16(relu(u)²), xq = fp16(H128(a · suh_down) · 2^-3.5)
__device__ __forceinline__ void up_finish(float (&v)[4], int lane, const half* svu, const half* sud, half* xq) {
  fwht128(v, lane);
  float su[4], sd[4], b[4];
  load4(svu + 4 * lane, su);
  load4(sud + 4 * lane, sd);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float u = bf16r(__fmul_rn(__fmul_rn(v[j], kHad), su[j]));
    const float r = u > 0.f ? u : 0.f;
    b[j] = __fmul_rn(bf16r(__fmul_rn(r, r)), sd[j]);
  }
  fwht128(b, lane);
  *reinterpret_cast<uint2*>(xq + 4 * lane) = pack_h4(b);
}
// down epilogue of one row's 128 columns: y = bf16(H128(acc) · 2^-3.5 · svh_down) → yq; *bs = Σ y² of the 128 (lane:
// y0² then fmaf y1, y2, y3; then the xor tree)
__device__ __forceinline__ void dn_finish(float (&v)[4], int lane, const half* svd, bf16* yq, float* bs) {
  fwht128(v, lane);
  float sv[4];
  load4(svd + 4 * lane, sv);
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = bf16r(__fmul_rn(__fmul_rn(v[j], kHad), sv[j]));
  const __nv_bfloat162 a0 = __floats2bfloat162_rn(v[0], v[1]), a1 = __floats2bfloat162_rn(v[2], v[3]);
  *reinterpret_cast<uint2*>(yq + 4 * lane) =
      make_uint2(*reinterpret_cast<const uint32_t*>(&a0), *reinterpret_cast<const uint32_t*>(&a1));
  float s = __fmul_rn(v[0], v[0]);
  s = __fmaf_rn(v[1], v[1], s);
  s = __fmaf_rn(v[2], v[2], s);
  s = __fmaf_rn(v[3], v[3], s);
  s = lane_tree(s);
  if (lane == 0) *bs = s;
}

// ---- router ---------------------------------------------------------------------------------------------------------
// dec: CTA = WPC experts × one half (blockIdx = 2 g + h, warp w = expert WPC g + w), the router half-row in registers
// (requested before the PDL wait); the rows' half staged once a CTA in passes of CH rows, two pass buffers (the next pass
// lands under this one); every pass runs its CH rows (a short last pass repeats its last row, not stored). WPC only
// groups the warps: each (row, expert, half) is the same chain.
template <int CH>
constexpr int router_smem() { return 2 * CH * kHalf * 2; }  // CH 2: 32 KB
template <int CH, int WPC>
__global__ void __launch_bounds__(WPC * 32, 16 / WPC) k_router_dec(const bf16* __restrict__ y,
                                                                   const bf16* __restrict__ wr, int T,
                                                                   float* __restrict__ lp) {
  constexpr int NT = WPC * 32;
  extern __shared__ __align__(16) uint16_t sx[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int h = blockIdx.x & 1, e = (blockIdx.x >> 1) * WPC + warp;
  const uint4* w = reinterpret_cast<const uint4*>(wr + size_t(e) * H + h * kHalf) + lane;
  uint4 wv[kRI];
#pragma unroll
  for (int i = 0; i < kRI; ++i) wv[i] = moe_common::ld_stream(w + 32 * i);
  pdl_wait();
  pdl_trigger();
  constexpr int kBuf = CH * kHalf, kSeg = kHalf / 8;  // halves a pass buffer, 16-B pieces a row half
  const int np = (T + CH - 1) / CH;
  auto load = [&](int p) {
    if (p < np) {
      const int t0 = p * CH, n = min(CH, T - t0) * kSeg;
      uint16_t* b = sx + (p & 1) * kBuf;
      for (int q = threadIdx.x; q < n; q += NT) {
        const int r = q / kSeg, c = q - r * kSeg;
        cp16(b + r * kHalf + c * 8, y + size_t(t0 + r) * H + h * kHalf + c * 8, true);
      }
    }
    cp_commit();  // possibly empty: one group a pass on every thread
  };
  load(0);
  load(1);
  for (int p = 0; p < np; ++p) {
    cp_wait<1>();
    __syncthreads();
    const int t0 = p * CH, nr = min(CH, T - t0);
    const uint16_t* xr[CH];
#pragma unroll
    for (int r = 0; r < CH; ++r) xr[r] = sx + (p & 1) * kBuf + min(r, nr - 1) * kHalf + 8 * lane;
    float acc[CH] = {};
#pragma unroll
    for (int i = 0; i < kRI; ++i) {
      float wf[8];
      cvt8(wv[i], wf);
#pragma unroll
      for (int r = 0; r < CH; ++r) {
        float xf[8];
        cvt8(*reinterpret_cast<const uint4*>(xr[r] + i * 256), xf);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[r] = fmaf(xf[j], wf[j], acc[r]);
      }
    }
    __syncthreads();  // buffer p & 1 read by every warp
    load(p + 2);
#pragma unroll
    for (int r = 0; r < CH; ++r)
      if (r < nr) {
        const float v = lane_tree(acc[r]);
        if (lane == 0) lp[(size_t(t0 + r) * 2 + h) * E + e] = v;
      }
  }
}

// prefill: CTA = 16 rows × 32 experts × one half (blockIdx.z), warp = 8 rows × 8 experts (lane = k slice), 256-wide k
// steps in smem — the same per-(row, expert, half) chain as k_router_dec
constexpr int kRS = 256;
__global__ void __launch_bounds__(256, 1) k_router_pf(const bf16* __restrict__ x, const bf16* __restrict__ wr, int T,
                                                      float* __restrict__ lp) {
  __shared__ __align__(16) uint16_t sx[2][16 * kRS], sw[2][32 * kRS];
  pdl_wait();
  pdl_trigger();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int t0 = blockIdx.y * 16, e0 = blockIdx.x * 32, h = blockIdx.z, k0 = h * kHalf;
  const int wt = (warp >> 2) * 8, we = (warp & 3) * 8;
  auto stage = [&](int i, int b) {  // x 16 × 512 B, w 32 × 512 B: 48 × 32 16-B pieces, 6 a thread
#pragma unroll
    for (int q = 0; q < 6; ++q) {
      const int s = q * 256 + threadIdx.x, row = s >> 5, seg = s & 31;
      if (row < 16)
        cp16(&sx[b][row * kRS + seg * 8], x + size_t(min(t0 + row, T - 1)) * H + k0 + i * 256 + seg * 8, true);
      else
        cp16(&sw[b][(row - 16) * kRS + seg * 8], wr + size_t(e0 + row - 16) * H + k0 + i * 256 + seg * 8, true);
    }
    cp_commit();
  };
  float acc[8][8] = {};
  stage(0, 0);
  for (int i = 0; i < kRI; ++i) {
    if (i + 1 < kRI) {
      stage(i + 1, (i + 1) & 1);
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();
    const int b = i & 1;
    float xf[8][8];
#pragma unroll
    for (int r = 0; r < 8; ++r) cvt8(*reinterpret_cast<const uint4*>(&sx[b][(wt + r) * kRS + 8 * lane]), xf[r]);
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      float wf[8];
      cvt8(*reinterpret_cast<const uint4*>(&sw[b][(we + q) * kRS + 8 * lane]), wf);
#pragma unroll
      for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[r][q] = fmaf(xf[r][j], wf[j], acc[r][q]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < 8; ++r)
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const float v = lane_tree(acc[r][q]);
      if (lane == 0 && t0 + wt + r < T) lp[(size_t(t0 + wt + r) * 2 + h) * E + e0 + we + q] = v;
    }
}

// one row's top-8 and weights (moe.h), the whole warp; lane k < 8: id, w of slot k
__device__ __forceinline__ void route_row(const float* __restrict__ lrow, const float* __restrict__ bias, int lane,
                                          int& id, float& wk) {
  float c[8], s[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int e = 32 * j + lane;
    const float l = __fadd_rn(lrow[e], lrow[E + e]);
    float sg = __fdiv_rn(1.0f, __fadd_rn(1.0f, __expf(-l)));
    if (isnan(sg) || isinf(sg)) sg = 0.f;
    s[j] = sg;
    c[j] = __fadd_rn(sg, bias[e]);
  }
  float sv, sum;
  moe_common::topk_strided<8, TOPK>(c, s, lane, id, sv, sum);
  wk = __fmul_rn(sv, __fdiv_rn(kMoeScale, sum > 0.f ? sum : 1.f));  // vLLM: scale /= denom; w = s · scale
}
__device__ __forceinline__ int valid_id(int id) { return id >= 0 && id < E ? id : -1; }

// ---- plan -----------------------------------------------------------------------------------------------------------
// dec (P = 8 T ≤ 1024): one block of 1024 threads, thread = pair. Top-8 of every row (warp a row; skipped with ids_in),
// then the pairs counted per (warp, expert) by match_any, the bases by column and block scans, placed in pair order.
template <int R>
__global__ void __launch_bounds__(1024) k_plan_dec(const float* __restrict__ lp, const float* __restrict__ bias,
                                                   const int* __restrict__ ids_in, int T, int* __restrict__ ids,
                                                   float* __restrict__ wts, int4* __restrict__ items,
                                                   int* __restrict__ info, int* __restrict__ members) {
  __shared__ int sid[1024];
  __shared__ int wc[32][E];  // 32 KB: per (warp, expert) count, then base
  __shared__ int eb[E];
  __shared__ int wsum[E / 32][3];
  pdl_wait();
  pdl_trigger();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, P = T * TOPK;
  if (ids_in) {
    sid[tid] = tid < P ? valid_id(ids_in[tid]) : -1;
  } else {
    for (int t = warp; t < T; t += 32) {
      int id;
      float wk;
      route_row(lp + size_t(t) * 2 * E, bias, lane, id, wk);
      if (lane < TOPK) {
        const int p = t * TOPK + lane;
        ids[p] = id, wts[p] = wk, sid[p] = id;
      }
    }
    if (tid >= P) sid[tid] = -1;
  }
  for (int i = tid; i < 32 * E; i += 1024) (&wc[0][0])[i] = 0;
  __syncthreads();
  const int e = sid[tid];
  const unsigned mask = __match_any_sync(0xffffffffu, e);
  const int rk = __popc(mask & ((1u << lane) - 1u));
  if (e >= 0 && rk == 0) wc[warp][e] = __popc(mask);
  __syncthreads();
  int c = 0, nt = 0, ic = 0, in = 0, iu = 0;
  if (tid < E) {  // expert tid: warp bases (column scan), then the block scan of (count, items, used) over experts
    for (int w = 0; w < 32; ++w) {
      const int x = wc[w][tid];
      wc[w][tid] = c;
      c += x;
    }
    nt = (c + R - 1) / R;
    ic = c, in = nt, iu = c > 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int x = __shfl_up_sync(0xffffffffu, ic, o), y = __shfl_up_sync(0xffffffffu, in, o),
                z = __shfl_up_sync(0xffffffffu, iu, o);
      if (lane >= o) ic += x, in += y, iu += z;
    }
    if (lane == 31) wsum[warp][0] = ic, wsum[warp][1] = in, wsum[warp][2] = iu;
  }
  __syncthreads();
  if (tid < E) {
    int bc = 0, bn = 0, bu = 0;
    for (int w = 0; w < warp; ++w) bc += wsum[w][0], bn += wsum[w][1], bu += wsum[w][2];
    const int off = bc + ic - c, it0 = bn + in - nt;
    eb[tid] = off;
    for (int j = 0; j < nt; ++j) items[it0 + j] = make_int4(tid, off + j * R, min(R, c - j * R), 0);
    if (tid == E - 1) info[0] = bn + in, info[1] = bu + iu, info[2] = bc + ic;
  }
  __syncthreads();
  if (e >= 0) members[eb[e] + wc[warp][e] + rk] = tid;
}

// prefill: a warp a row → ids, w
__global__ void __launch_bounds__(256) k_topk_pf(const float* __restrict__ lp, const float* __restrict__ bias, int T,
                                                 int* __restrict__ ids, float* __restrict__ wts) {
  pdl_wait();
  pdl_trigger();
  const int t = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (t >= T) return;
  int id;
  float wk;
  route_row(lp + size_t(t) * 2 * E, bias, lane, id, wk);
  if (lane < TOPK) ids[t * TOPK + lane] = id, wts[t * TOPK + lane] = wk;
}

template <int R>
struct PlanOut {  // moe_common plan_place's output: items of ≤ R members
  int4* items;
  int* info;
  int* members;
  __device__ __forceinline__ void expert(int e, int c, int oc, int nt, int on, int) const {
    for (int j = 0; j < nt; ++j) items[on + j] = make_int4(e, oc + j * R, min(R, c - j * R), 0);
  }
  __device__ __forceinline__ void total(int placed, int nt, int na) const {
    info[0] = nt, info[1] = na, info[2] = placed;
  }
  __device__ __forceinline__ void pair(int m, int p) const { members[m] = p; }
};

// ---- experts --------------------------------------------------------------------------------------------------------
struct ExpArgs {
  MoeW W;
  const int4* items;
  const int* info;
  const int* members;
  const int* ids;     // [P] expert ids
  half* xh;           // [xh_rows][8192] the up operand (k_rot writes it): by pair (dec) or by a range's member
  half* xq;           // up out: pair (t, k) at xq + t·ldq + k·1024
  long ldq;
  const half* xg;     // down operand, gathered [T][4][8][1024]
  bf16* yq;           // [P][2048] by pair (the xh memory)
  float* bsq;         // [P][16] by pair
  uint8_t* xq8;       // prefill_8bit up out (moe.h layouts; bytes): pair (t, k) at xq8 + t·ldq8 + k·PC, member m at + m·ldq8
  long ldq8;
  const uint8_t* xg8; // prefill_8bit down operand (plain [T][4][8][PC] / members [P][4][PC])
  float* raw;         // tests (moe_test_q8_form): y before the output transform, fp32 by pair; null: off
};

// xh row i = rotation of a pair's row with its expert's suh (CTA = a row, warp = 8 of the 64 blocks): MEM false: row i =
// pair i (the decode kind: all its pairs); MEM: row i = member m0 + i (the prefill kind with P2950 off: one member range)
template <bool MEM>
__global__ void __launch_bounds__(256) k_rot(const bf16* __restrict__ y, const ExpArgs a, int m0) {
  pdl_wait();
  pdl_trigger();
  const int i = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int p = MEM ? a.members[m0 + i] : i;
  const int t = p / TOPK, e = a.ids[p];
  const bf16* yr = y + size_t(t) * H;
  const half* su = a.W.suh_u + size_t(e) * H;
  half* o = a.xh + size_t(i) * H;
  for (int b = warp; b < H / 128; b += 8)
    *reinterpret_cast<uint2*>(o + b * 128 + 4 * lane) = rot4(yr + b * 128, su + b * 128, lane);
}

template <bool UP>
struct Mat {  // up: xh [p][8192] → 1024 columns; down: xg (pair rows, 4 pieces) [4096] → 2048 columns
  static constexpr int K = UP ? H : I, N = UP ? IQ : HQ, NP = N / 32;
  template <int K2>
  __device__ static __forceinline__ const uint32_t* w(const MoeW& W, int e) {
    return UP ? W.tu + size_t(e) * moe_tu_words(K2) : W.td + size_t(e) * moe_td_words(K2);
  }
  // mixed widths: expert e's (word offset, k2) and its packed quarter
  __device__ static __forceinline__ uint2 ent(const MoeW& W, int e) { return UP ? W.eu[e] : W.ed[e]; }
  __device__ static __forceinline__ const uint32_t* wmix(const MoeW& W, uint2 x) { return (UP ? W.tu : W.td) + x.x; }
  __device__ static __forceinline__ const half* act(const ExpArgs& a) { return UP ? a.xh : a.xg; }
  // operand row of pair p, and the place of input column k inside it
  __device__ static __forceinline__ size_t aoff(int p) {
    return UP ? size_t(p) * H : size_t(p >> 3) * kMoeXg + size_t(p & 7) * IQ;
  }
  __device__ static __forceinline__ int kof(int k) { return UP ? k : ((k >> 10) << 13) + (k & 1023); }
  // the epilogue of one row (pair p) and 128-column block at quarter column col
  __device__ static __forceinline__ void finish(const ExpArgs& a, float (&v)[4], int lane, int e, int p, int col) {
    if constexpr (UP)
      up_finish(v, lane, a.W.svh_u + size_t(e) * IQ + col, a.W.suh_d + size_t(e) * IQ + col,
                a.xq + size_t(p >> 3) * a.ldq + size_t(p & 7) * IQ + col);
    else
      dn_finish(v, lane, a.W.svh_d + size_t(e) * HQ + col, a.yq + size_t(p) * HQ + col,
                a.bsq + size_t(p) * kNBQ + col / 128);
  }
};
// P4500 (moe_up_part / moe_down_part): the same, by member m (the pair's place in the plan) where a layout is the
// member's — up operand xh by the launch's member range (row m − m0: k_rot<true>), up out xq + m·ldq (its 1024
// columns), down operand xg [P][4096] (member m's row: rank r's piece at 1024 r, so input column k is at k); yq and the
// block squares stay by pair
template <bool UP>
struct MatM : Mat<UP> {
  __device__ static __forceinline__ size_t aoff(int p, int m, int m0 = 0) {
    return UP ? size_t(m - m0) * H : size_t(m) * I;
  }
  __device__ static __forceinline__ int kof(int k) { return k; }
  __device__ static __forceinline__ void finish(const ExpArgs& a, float (&v)[4], int lane, int e, int p, int m,
                                                int col) {
    if constexpr (UP)
      up_finish(v, lane, a.W.svh_u + size_t(e) * IQ + col, a.W.suh_d + size_t(e) * IQ + col,
                a.xq + size_t(m) * a.ldq + col);
    else
      Mat<UP>::finish(a, v, lane, e, p, col);
  }
};
// moe_up's member ranges (the prefill kind, P2950 off; the up only): the operand by the range's member (xh row m − m0,
// k_rot<true>), the output by pair (Mat's)
template <bool UP>
struct MatR : Mat<UP> {
  __device__ static __forceinline__ size_t aoff(int, int m, int m0) { return size_t(m - m0) * H; }
};

// ---- decode kernels (16-row items, A fragments straight from L2) ---------------------------------------------------
template <int K2>
struct DecG {  // groups a lane loads ahead: 8 k tiles
  static constexpr int D = 8 / G<K2>::KT;
};

// CTA = (item, 256 columns), warp w = tiles 2w, 2w + 1 of the CTA's 16 (one Grp pair). The body after the preamble
// (wb: the item's expert's packed quarter at K2); its shared memory is the preamble's
struct DecSm {
  int rm[16], rp[16];
  size_t ra[16];
  float ey[16][260];
};
template <int K2, bool UP>
__device__ __forceinline__ void mm_dec(const ExpArgs& a, const int4 it, const uint32_t* wb, DecSm& sm) {
  using GG = G<K2>;
  using MT = Mat<UP>;
  constexpr int KT = GG::KT, D = DecG<K2>::D, NG = MT::K / 16 / KT;
  static_assert(NG % D == 0, "groups");
  int* rm = sm.rm;
  int* rp = sm.rp;
  size_t* ra = sm.ra;
  float(*ey)[260] = sm.ey;
  const int e = it.x, nb = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const uint32_t* wg = wb + size_t(nb * 8 + warp) * GG::kGW;
  constexpr size_t kStride = size_t(MT::NP) * GG::kGW;  // words a group row (kg)
  uint4 wn[D];
#pragma unroll
  for (int d = 0; d < D; ++d) wn[d] = GG::load(wg + size_t(d) * kStride, lane);
  if (threadIdx.x < 16) {
    const int m = (int)threadIdx.x < it.z ? it.y + (int)threadIdx.x : -1, p = m >= 0 ? a.members[m] : 0;
    rm[threadIdx.x] = m, rp[threadIdx.x] = p, ra[threadIdx.x] = m >= 0 ? MT::aoff(p) : 0;
  }
  pdl_wait();
  pdl_trigger();
  __syncthreads();
  const int r0 = rm[g], r1 = rm[g + 8];
  const half* x0 = MT::act(a) + ra[g] + 2 * t;
  const half* x1 = MT::act(a) + ra[g + 8] + 2 * t;
  uint32_t an[D][KT][4];
  auto loadx = [&](int kg0) {
#pragma unroll
    for (int d = 0; d < D; ++d)
#pragma unroll
      for (int kk = 0; kk < KT; ++kk) {
        const int k = MT::kof(((kg0 + d) * KT + kk) * 16);
        an[d][kk][0] = r0 >= 0 ? ld32(x0 + k) : 0u;
        an[d][kk][1] = r1 >= 0 ? ld32(x1 + k) : 0u;
        an[d][kk][2] = r0 >= 0 ? ld32(x0 + k + 8) : 0u;
        an[d][kk][3] = r1 >= 0 ? ld32(x1 + k + 8) : 0u;
      }
  };
  loadx(0);
  float acc[2][2][4] = {};  // [tile][n8 half][4]
  for (int kg0 = 0; kg0 < NG; kg0 += D) {
    uint4 wc[D];
    uint32_t ac[D][KT][4];
#pragma unroll
    for (int d = 0; d < D; ++d) {
      wc[d] = wn[d];
#pragma unroll
      for (int kk = 0; kk < KT; ++kk)
#pragma unroll
        for (int q = 0; q < 4; ++q) ac[d][kk][q] = an[d][kk][q];
    }
    if (kg0 + D < NG) {
#pragma unroll
      for (int d = 0; d < D; ++d) wn[d] = GG::load(wg + size_t(kg0 + D + d) * kStride, lane);
      loadx(kg0 + D);
    }
#pragma unroll
    for (int d = 0; d < D; ++d)
#pragma unroll
      for (int kk = 0; kk < KT; ++kk)
#pragma unroll
        for (int n = 0; n < 2; ++n) {
          uint32_t b0[2], b1[2];
          GG::dec(wc[d], kk, n, lane, b0, b1);
          mma(acc[n][0], ac[d][kk], b0);
          mma(acc[n][1], ac[d][kk], b1);
        }
  }
#pragma unroll
  for (int n = 0; n < 2; ++n)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int c = (2 * warp + n) * 16 + h * 8 + 2 * t;
      ey[g][c] = acc[n][h][0], ey[g][c + 1] = acc[n][h][1], ey[g + 8][c] = acc[n][h][2], ey[g + 8][c + 1] = acc[n][h][3];
    }
  __syncthreads();
  for (int r = warp; r < 16; r += 8) {
    if (rm[r] < 0) continue;
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      float v[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) v[j] = ey[r][b * 128 + 4 * lane + j];
      MT::finish(a, v, lane, e, rp[r], nb * 256 + b * 128);
    }
  }
}
template <int K2, bool UP>
__global__ void __launch_bounds__(256) k_mm_dec(const ExpArgs a) {
  __shared__ DecSm sm;
  // the item is the plan's (finished before the previous launch passed its wait): it and the weights before the wait
  if ((int)blockIdx.x >= a.info[0]) return;
  const int4 it = a.items[blockIdx.x];
  mm_dec<K2, UP>(a, it, Mat<UP>::template w<K2>(a.W, it.x), sm);
}
// mixed widths: the item's expert's (offset, k2) — weights, read before the wait as the one-width kernel's
template <bool UP>
__global__ void __launch_bounds__(256) k_mm_dec_mix(const ExpArgs a) {
  __shared__ DecSm sm;
  if ((int)blockIdx.x >= a.info[0]) return;
  const int4 it = a.items[blockIdx.x];
  const uint2 x = Mat<UP>::ent(a.W, it.x);
  const uint32_t* wb = Mat<UP>::wmix(a.W, x);
  with_k2(int(x.y), [&](auto k) { mm_dec<decltype(k)::value, UP>(a, it, wb, sm); });
}

// ---- prefill kernels (64-row items, A staged in shared memory by cp.async) -------------------------------------------
// CTA = (item, 256 columns), warp w = tiles 2w, 2w + 1; 128-wide k chunks double-buffered (a chunk never crosses a
// rank piece of xg)
constexpr int kAS = 136;
constexpr int kSmemPf = 2 * 64 * kAS * 2;  // A [2][64][136] fp16 = 34816 B ≥ epilogue [32][260] fp32 (33280 B)
// MODE 0: the whole plan (Mat; mr unused). 1 (P4500: moe_up_part / moe_down_part) and 2 (moe_up's ranges): only the
// plan's members [mr.x, mr.y) — an item outside returns, an item across a bound runs its rows inside (the others read as
// 0 and not stored: rows are independent, the same chain a row) — in the member layouts of MatM (1) or MatR (2)
// The body after the preamble (wb: the item's expert's packed quarter at K2; smem: the dynamic stage; sm: the static rows)
struct PfSm {
  int rm[64], rp[64];
  size_t ra[64];
};
template <int K2, bool UP, int MODE>
__device__ __forceinline__ void mm_pf(const ExpArgs& a, const int2 mr, const int4 it, const uint32_t* wb,
                                      unsigned char* smem, PfSm& sm) {
  using GG = G<K2>;
  using MT = std::conditional_t<MODE == 1, MatM<UP>, std::conditional_t<MODE == 2, MatR<UP>, Mat<UP>>>;
  constexpr bool PART = MODE != 0;
  constexpr int KT = GG::KT, GPC = 8 / KT, kC = MT::K / 128;
  half* As = reinterpret_cast<half*>(smem);
  float* ey = reinterpret_cast<float*>(smem);
  int* rm = sm.rm;
  int* rp = sm.rp;
  size_t* ra = sm.ra;
  const int e = it.x, nb = blockIdx.x;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, t = lane & 3, g = lane >> 2;
  const uint32_t* wg = wb + size_t(nb * 8 + warp) * GG::kGW;
  constexpr size_t kStride = size_t(MT::NP) * GG::kGW;
  uint4 wn[GPC];
#pragma unroll
  for (int q = 0; q < GPC; ++q) wn[q] = GG::load(wg + size_t(q) * kStride, lane);
  if (threadIdx.x < 64) {
    int m = (int)threadIdx.x < it.z ? it.y + (int)threadIdx.x : -1;
    if constexpr (PART)
      if (m < mr.x || m >= mr.y) m = -1;
    const int p = m >= 0 ? a.members[m] : 0;
    size_t o = 0;
    if constexpr (PART) o = m >= 0 ? MT::aoff(p, m, mr.x) : 0;
    else o = m >= 0 ? MT::aoff(p) : 0;
    rm[threadIdx.x] = m, rp[threadIdx.x] = p, ra[threadIdx.x] = o;
  }
  pdl_wait();
  pdl_trigger();
  __syncthreads();
  const int nm = (it.z + 15) >> 4;
  const half* A0 = MT::act(a);
  auto stage = [&](int c, int buf) {  // 64 rows × 256 B: 4 × 16 B a thread
    const int kc = MT::kof(c * 128);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int s = q * 256 + threadIdx.x, r = s >> 4, seg = s & 15;
      cp16(As + (buf * 64 + r) * kAS + seg * 8, A0 + ra[r] + kc + seg * 8, rm[r] >= 0);
    }
    cp_commit();
  };
  float acc[4][2][2][4] = {};  // [m16][tile][half][4]
  stage(0, 0);
  for (int c = 0; c < kC; ++c) {
    if (c + 1 < kC) {
      stage(c + 1, (c + 1) & 1);
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();
    uint4 wc[GPC];
#pragma unroll
    for (int q = 0; q < GPC; ++q) wc[q] = wn[q];
    if (c + 1 < kC)
#pragma unroll
      for (int q = 0; q < GPC; ++q) wn[q] = GG::load(wg + size_t((c + 1) * GPC + q) * kStride, lane);
    const half* A = As + (c & 1) * 64 * kAS;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      uint32_t b[2][2][2];
#pragma unroll
      for (int n = 0; n < 2; ++n) GG::dec(wc[i / KT], i % KT, n, lane, b[n][0], b[n][1]);
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        if (m >= nm) break;
        uint32_t af[4];
        ldsm4(af, A + (m * 16 + (lane & 15)) * kAS + i * 16 + (lane >> 4) * 8);
#pragma unroll
        for (int n = 0; n < 2; ++n) {
          mma(acc[m][n][0], af, b[n][0]);
          mma(acc[m][n][1], af, b[n][1]);
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    if (hf) __syncthreads();
#pragma unroll
    for (int mm = 0; mm < 2; ++mm)
#pragma unroll
      for (int n = 0; n < 2; ++n)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int c = (2 * warp + n) * 16 + h * 8 + 2 * t, r = mm * 16 + g, m = 2 * hf + mm;
          ey[r * 260 + c] = acc[m][n][h][0], ey[r * 260 + c + 1] = acc[m][n][h][1];
          ey[(r + 8) * 260 + c] = acc[m][n][h][2], ey[(r + 8) * 260 + c + 1] = acc[m][n][h][3];
        }
    __syncthreads();
    for (int q = 0; q < 4; ++q) {
      const int r = warp * 4 + q, row = hf * 32 + r;
      if (rm[row] < 0) continue;
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = ey[r * 260 + b * 128 + 4 * lane + j];
        if constexpr (MODE == 1) MT::finish(a, v, lane, e, rp[row], rm[row], nb * 256 + b * 128);
        else MT::finish(a, v, lane, e, rp[row], nb * 256 + b * 128);
      }
    }
  }
}
template <int K2, bool UP, int MODE>
__global__ void __launch_bounds__(256, 2) k_mm_pf(const ExpArgs a, const int2 mr) {
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ PfSm sm;
  if ((int)blockIdx.y >= a.info[0]) return;
  const int4 it = a.items[blockIdx.y];
  if constexpr (MODE != 0)
    if (it.y + it.z <= mr.x || it.y >= mr.y) return;
  mm_pf<K2, UP, MODE>(a, mr, it, Mat<UP>::template w<K2>(a.W, it.x), smem, sm);
}
template <bool UP, int MODE>
__global__ void __launch_bounds__(256, 2) k_mm_pf_mix(const ExpArgs a, const int2 mr) {
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ PfSm sm;
  if ((int)blockIdx.y >= a.info[0]) return;
  const int4 it = a.items[blockIdx.y];
  if constexpr (MODE != 0)
    if (it.y + it.z <= mr.x || it.y >= mr.y) return;
  const uint2 x = Mat<UP>::ent(a.W, it.x);
  const uint32_t* wb = Mat<UP>::wmix(a.W, x);
  with_k2(int(x.y), [&](auto k) { mm_pf<decltype(k)::value, UP, MODE>(a, mr, it, wb, smem, sm); });
}

// P2950 / P2951 prefill kernels k_pf2 (a fragment of this namespace: it uses the helpers and Mat / MatM above)
#include "kernels/moe/p2950_pf.cuh"
// prefill_8bit's kernels k_q8 (the same: a fragment of this namespace, after p2950_pf.cuh)
#include "kernels/moe/p2952_q8.cuh"
static_assert(int(exl3::kQ8Int) == kMoeQ8Int && int(exl3::kQ8Fp8) == kMoeQ8Fp8 && moe_q8_piece(kMoeQ8Int) == 1088 &&
              moe_q8_piece(kMoeQ8Fp8) == 1056, "moe.h prefill_8bit");

// ---- partial sums of squares: CTA = a row. ss[t][k] = tree of the pair's 16 block squares (lane b < 16 holds block b,
// xor tree 16 … 1); ss[t][8] = Σ sd[t]² (thread j: fmaf chain over sd[8 j + i], i = 0..7; xor tree; warps 0..7 in order)
__global__ void __launch_bounds__(256) k_ss(const float* __restrict__ bsq, const bf16* __restrict__ sd, long lsd,
                                            float* __restrict__ ss) {
  __shared__ float part[8];
  pdl_wait();
  pdl_trigger();
  const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float* o = ss + size_t(t) * kMoeSsRow;
  {
    const float v = lane < kNBQ ? bsq[(size_t(t) * TOPK + warp) * kNBQ + lane] : 0.f;
    const float s = lane_tree(v);
    if (lane == 0) o[warp] = s;
  }
  float sv[8];
  cvt8(*reinterpret_cast<const uint4*>(sd + size_t(t) * lsd + 8 * tid), sv);
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) s = __fmaf_rn(sv[i], sv[i], s);
  s = lane_tree(s);
  if (lane == 0) part[warp] = s;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot = __fadd_rn(tot, part[w]);
    o[8] = tot, o[9] = 0.f, o[10] = 0.f, o[11] = 0.f;
  }
}

// ---- combine on the quarter: out[t] = bf16(R + S), R = bf16(fmaf chain over k of bf16((yq_k · r_k) · enorm[e_k]) · w_k),
// S = bf16((sd · r_s) · snorm); CTA = (row, 1024 columns), thread = 4 columns
__global__ void __launch_bounds__(256) k_comb(const bf16* __restrict__ yq, const float* __restrict__ ss,
                                              const bf16* __restrict__ sd, long lsd, const int* __restrict__ ids,
                                              const float* __restrict__ wts, const float* __restrict__ enorm,
                                              const float* __restrict__ snorm, bf16* __restrict__ out, long ldo) {
  __shared__ float rk[TOPK + 1], wk[TOPK];
  __shared__ int ek[TOPK];
  pdl_wait();
  pdl_trigger();
  const int t = blockIdx.x, tid = threadIdx.x;
  if (tid <= TOPK) {
    rk[tid] = rsqrtf(__fadd_rn(__fmul_rn(ss[size_t(t) * kMoeSsRow + tid], 1.0f / H), kMoeEps));
    if (tid < TOPK) wk[tid] = wts[t * TOPK + tid], ek[tid] = ids[t * TOPK + tid];
  }
  __syncthreads();
  const int c = blockIdx.y * 1024 + 4 * tid;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    float y[4];
    load4(yq + (size_t(t) * TOPK + k) * HQ + c, y);
    const float4 sc = *reinterpret_cast<const float4*>(enorm + size_t(ek[k]) * HQ + c);
    const float s4[4] = {sc.x, sc.y, sc.z, sc.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float v = bf16r(__fmul_rn(__fmul_rn(y[j], rk[k]), s4[j]));
      acc[j] = __fmaf_rn(v, wk[k], acc[j]);
    }
  }
  float sv[4];
  load4(sd + size_t(t) * lsd + c, sv);
  const float4 n4 = *reinterpret_cast<const float4*>(snorm + c);
  const float nn[4] = {n4.x, n4.y, n4.z, n4.w};
  float o[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) o[j] = __fadd_rn(bf16r(acc[j]), bf16r(__fmul_rn(__fmul_rn(sv[j], rk[TOPK]), nn[j])));
  const __nv_bfloat162 a0 = __floats2bfloat162_rn(o[0], o[1]), a1 = __floats2bfloat162_rn(o[2], o[3]);
  *reinterpret_cast<uint2*>(out + size_t(t) * ldo + c) =
      make_uint2(*reinterpret_cast<const uint32_t*>(&a0), *reinterpret_cast<const uint32_t*>(&a1));
}

// ---- pack, W', plain read -------------------------------------------------------------------------------------------
// one matrix's stored tiles (uint32 view of the int16 trellis [Kt][Nt][kW]) → Grp groups [Kt/KT kg][Nt/2 np][kGW]
template <int K2>
__global__ void __launch_bounds__(256) k_pack(int Kt, int Nt, const uint32_t* __restrict__ src, uint32_t* __restrict__ dst) {
  using GG = G<K2>;
  constexpr int KT = GG::KT, kW = GG::TL::kW;
  const int NP = Nt / 2;
  const size_t n = size_t(Kt) * Nt * kW;
  for (size_t q = size_t(blockIdx.x) * 256 + threadIdx.x; q < n; q += size_t(gridDim.x) * 256) {
    const int i = int(q % kW), m = int((q / kW) % 2), kk = int((q / (2 * kW)) % KT);
    const size_t gi = q / (size_t(2) * kW * KT);
    const int kg = int(gi / NP), np = int(gi % NP);
    dst[gi * GG::kGW + GG::pos(kk, m, i)] = src[(size_t(kg * KT + kk) * Nt + 2 * np + m) * kW + i];
  }
}

// W' of one packed matrix: warp = one group, tile (kk, m) → k tile kg·KT + kk, column tile 2 np + m; out [16 Kt][16 Nt]
template <int K2>
__global__ void __launch_bounds__(256) k_wprime(const uint32_t* __restrict__ buf, int Kt, int Nt, half* __restrict__ out) {
  using GG = G<K2>;
  const int NP = Nt / 2, ngrp = (Kt / GG::KT) * NP;
  const int gi = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (gi >= ngrp) return;
  const uint4 v = GG::load(buf + size_t(gi) * GG::kGW, lane);
  const int kg = gi / NP, j = gi % NP, ld = 16 * Nt;
  const int r = 2 * (lane & 3), c = lane >> 2;
#pragma unroll
  for (int kk = 0; kk < GG::KT; ++kk)
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      uint32_t b0[2], b1[2];
      GG::dec(v, kk, m, lane, b0, b1);
      half* o = out + size_t(kg * GG::KT + kk) * 16 * ld + (2 * j + m) * 16;
      const uint32_t q4[4] = {b0[0], b0[1], b1[0], b1[1]};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const half2 h = *reinterpret_cast<const half2*>(&q4[q]);
        const int rr = r + (q & 1) * 8, cc = c + (q >> 1) * 8;
        o[size_t(rr) * ld + cc] = __low2half(h);
        o[size_t(rr + 1) * ld + cc] = __high2half(h);
      }
    }
}

// plain read of n experts' tu + td (16-byte streaming loads, 4 in flight a thread)
__global__ void __launch_bounds__(256) k_read(const uint32_t* __restrict__ tu, const uint32_t* __restrict__ td,
                                              size_t wu, size_t wd, const int* __restrict__ ex, int n,
                                              uint32_t* __restrict__ sink) {
  const size_t qu = wu / 4, qd = wd / 4, per = qu + qd, tot = per * n;
  const size_t stride = size_t(gridDim.x) * 256;
  uint32_t acc = 0;
  for (size_t q0 = size_t(blockIdx.x) * 256 + threadIdx.x; q0 < tot; q0 += 4 * stride) {
    uint4 v[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const size_t q = q0 + u * stride;
      v[u] = make_uint4(0, 0, 0, 0);
      if (q < tot) {
        const int j = int(q / per);
        const size_t o = q - size_t(j) * per;
        const uint4* p = o < qu ? reinterpret_cast<const uint4*>(tu + size_t(ex[j]) * wu) + o
                                : reinterpret_cast<const uint4*>(td + size_t(ex[j]) * wd) + (o - qu);
        v[u] = moe_common::ld_stream(p);
      }
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
  }
  if (acc == 0x9e3779b9u) sink[0] = acc;  // keeps the loads
}
// the same for a layer with a mixed side: blockIdx.y = expert j, its up and down quarters' words (sizes by its k2;
// eu / ed null: a one-width side, offset e · words)
__global__ void __launch_bounds__(256) k_read_mix(const uint32_t* __restrict__ tu, const uint32_t* __restrict__ td,
                                                  const uint2* __restrict__ eu, const uint2* __restrict__ ed, int k2u,
                                                  int k2d, const int* __restrict__ ex, uint32_t* __restrict__ sink) {
  const int e = ex[blockIdx.y];
  const uint2 u = eu ? eu[e] : make_uint2(uint32_t(size_t(e) * moe_q_words(k2u)), uint32_t(k2u));
  const uint2 d = ed ? ed[e] : make_uint2(uint32_t(size_t(e) * moe_q_words(k2d)), uint32_t(k2d));
  const size_t qu = moe_q_words(int(u.y)) / 4, per = qu + moe_q_words(int(d.y)) / 4;
  const uint4* pu = reinterpret_cast<const uint4*>(tu + u.x);
  const uint4* pd = reinterpret_cast<const uint4*>(td + d.x);
  uint32_t acc = 0;
  for (size_t q = size_t(blockIdx.x) * 256 + threadIdx.x; q < per; q += size_t(gridDim.x) * 256) {
    const uint4 v = moe_common::ld_stream(q < qu ? pu + q : pd + (q - qu));
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0x9e3779b9u) sink[0] = acc;
}

// ---- host helpers ----------------------------------------------------------------------------------------------------
template <class... P, class... A>
void launch(void (*k)(P...), dim3 g, dim3 b, size_t smem, cudaStream_t s, A&&... args) {
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{g, b, smem, s, at, 1};
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, std::forward<A>(args)...));
}

static_assert(moe_tu_words(6) == size_t(kMoeH / 16) * (kMoeIQ / 16) * G<6>::TL::kW &&
              moe_td_words(8) == size_t(kMoeI / 16) * (kMoeHQ / 16) * G<8>::TL::kW && G<4>::TL::kW == 16 &&
              moe_tu_words(5) == size_t(kMoeH / 16) * (kMoeIQ / 16) * G<5>::TL::kW &&
              moe_td_words(7) == size_t(kMoeI / 16) * (kMoeHQ / 16) * G<7>::TL::kW, "moe.h sizes");

void pack_dev_k(int k2, int Kt, int Nt, const int16_t* src, uint32_t* d, cudaStream_t s) {
  auto k = k2 == 4 ? k_pack<4> : k2 == 5 ? k_pack<5> : k2 == 6 ? k_pack<6> : k2 == 7 ? k_pack<7> : k_pack<8>;
  k<<<1024, 256, 0, s>>>(Kt, Nt, reinterpret_cast<const uint32_t*>(src), d);
  CUDA_CHECK(cudaGetLastError());
}

// P2950 k_pf2 by bitrate (up K 2 / 3 / 4, down K 3 / 4; kMoeMix: k_pf2_mix); its CTA shapes (warps: the up 16, the down
// 8 — measured) and the probe flags (test hooks)
int g_pf_nw_up = 16, g_pf_nw_dn = 8, g_pf_fl = 0;
template <bool UP, bool PART, int NW>
auto pf2_kernel(int k2) {
  if (k2 == kMoeMix) return k_pf2_mix<UP, PART, NW>;
  if constexpr (UP)
    return k2 == 4 ? k_pf2<4, true, PART, NW> : k2 == 6 ? k_pf2<6, true, PART, NW> : k_pf2<8, true, PART, NW>;
  else
    return k2 == 6 ? k_pf2<6, false, PART, NW> : k_pf2<8, false, PART, NW>;
}
template <bool UP, int NW>
void pf2_attr_nw() {
  for (int k2 : {4, 6, 8, kMoeMix}) {
    if (!UP && k2 == 4) continue;
    for (auto f : {pf2_kernel<UP, false, NW>(k2), pf2_kernel<UP, true, NW>(k2)})
      CUDA_CHECK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, Pf2Shape<NW>::kSmem));
  }
}
template <bool UP>
void pf2_attr() {
  pf2_attr_nw<UP, 8>(), pf2_attr_nw<UP, 16>();
}

// prefill_8bit: k_q8 by form, bitrate, CTA shape (warps of the up / the down: 8 or 16 — g_q8_nw_*), the raw probe
int g_q8_nw_up = 16, g_q8_nw_dn = 8;
float* g_q8_raw = nullptr;
template <class Q, bool UP, bool PART, int NW>
auto q8_kernel(int k2) {
  if (k2 == kMoeMix) return k_q8_mix<Q, UP, PART, NW>;
  if constexpr (UP)
    return k2 == 4 ? k_q8<Q, 4, true, PART, NW> : k2 == 6 ? k_q8<Q, 6, true, PART, NW> : k_q8<Q, 8, true, PART, NW>;
  else
    return k2 == 6 ? k_q8<Q, 6, false, PART, NW> : k_q8<Q, 8, false, PART, NW>;
}
template <class Q>
void q8_attr_q() {
  for (int k2 : {4, 6, 8, kMoeMix}) {
    for (auto f : {q8_kernel<Q, true, false, 8>(k2), q8_kernel<Q, true, true, 8>(k2)})
      CUDA_CHECK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, Q8Shape<true, 8>::kSmem));
    for (auto f : {q8_kernel<Q, true, false, 16>(k2), q8_kernel<Q, true, true, 16>(k2)})
      CUDA_CHECK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, Q8Shape<true, 16>::kSmem));
    if (k2 == 4) continue;
    for (auto f : {q8_kernel<Q, false, false, 8>(k2), q8_kernel<Q, false, true, 8>(k2)})
      CUDA_CHECK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, Q8Shape<false, 8>::kSmem));
    for (auto f : {q8_kernel<Q, false, false, 16>(k2), q8_kernel<Q, false, true, 16>(k2)})
      CUDA_CHECK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, Q8Shape<false, 16>::kSmem));
  }
}
// grid (column blocks, the plan's 64-row items); wm as launch_pf2
template <class Q, bool UP, bool PART>
void launch_q8_f(int k2, int items, cudaStream_t s, const ExpArgs& a, int2 mr, const bf16* y, int wm) {
  const int nq = UP ? IQ : HQ;
  if ((UP ? g_q8_nw_up : g_q8_nw_dn) == 16)
    launch(q8_kernel<Q, UP, PART, 16>(k2), dim3(nq / 512, items), dim3(512), size_t(Q8Shape<UP, 16>::kSmem), s, a, mr,
           y, wm);
  else
    launch(q8_kernel<Q, UP, PART, 8>(k2), dim3(nq / 256, items), dim3(256), size_t(Q8Shape<UP, 8>::kSmem), s, a, mr, y,
           wm);
}
template <bool UP, bool PART>
void launch_q8(int fm, int k2, int items, cudaStream_t s, const ExpArgs& a, int2 mr, const bf16* y, int wm) {
  if (fm == kMoeQ8Fp8) launch_q8_f<exl3::Q8F, UP, PART>(k2, items, s, a, mr, y, wm);
  else launch_q8_f<exl3::Q8I, UP, PART>(k2, items, s, a, mr, y, wm);
}
// grid (column blocks, the plan's 64-row items); wm: where k_pf2 waits on its predecessor (0 first, 1 before the
// operand, 2 at the end)
template <bool UP, bool PART>
void launch_pf2(int k2, int items, cudaStream_t s, const ExpArgs& a, int2 mr, const bf16* y, int wm) {
  const int nq = UP ? IQ : HQ;
  if ((UP ? g_pf_nw_up : g_pf_nw_dn) == 16)
    launch(pf2_kernel<UP, PART, 16>(k2), dim3(nq / 512, items), dim3(512), size_t(Pf2Shape<16>::kSmem), s, a, mr, y,
           wm, g_pf_fl);
  else
    launch(pf2_kernel<UP, PART, 8>(k2), dim3(nq / 256, items), dim3(256), size_t(Pf2Shape<8>::kSmem), s, a, mr, y,
           wm, g_pf_fl);
}

}  // namespace

void moe_pack_q(int k2u, int k2d, const int16_t* up, const int16_t* down, uint32_t* tu, uint32_t* td, cudaStream_t s) {
  if (!moe_k2_any(k2u) || !moe_k2_any(k2d)) qlog::fail("moe", "pack: expert bitrates K %d/2, %d/2 not supported", k2u, k2d);
  pack_dev_k(k2u, H / 16, IQ / 16, up, tu, s);
  pack_dev_k(k2d, I / 16, HQ / 16, down, td, s);
}

struct MoeScratch {
  int max_rows = 0;
  float* lp = nullptr;     // [T][2][256]
  int* ids = nullptr;      // [P] (moe_route's when the caller passes none)
  float* wts = nullptr;    // [P]
  int* members = nullptr;  // [P]
  int* hist = nullptr;     // [64][256]
  int4* items = nullptr;   // [P + 256]
  int* info = nullptr;     // [4]
  int xh_rows = 0;         // xh's rows (moe_xh_rows)
  half* xh = nullptr;      // [xh_rows][8192] (∪ yq bf16 [P][2048]: P ≤ 4 xh_rows)
  float* bsq = nullptr;    // [P][16]
  bf16* sd = nullptr;      // [T][2048]
  const bf16* y = nullptr; // P4500: moe_up_rot's y and ids, the up operand of the moe_up_part calls after it
  const int* yids = nullptr;
  int nup = 0, ndn = 0;    // P2950: moe_up_part / moe_down_part calls since moe_up_rot (host: where each waits)
};

namespace {
// xh's rows (8192 fp16 each): the up operand of one member range — the prefill kind with P2950 off runs its up in
// ranges of at most this many members (P / 4 = 2 max_rows: P4500's 4 ranges each fit) — and at least a decode-kind
// call's pairs (≤ 8 × 128: its up reads xh by pair in one launch). P / 4 rows also hold yq [P][2048] bf16, which the
// down writes once the up has finished.
int moe_xh_rows(int max_rows) { return std::max(2 * max_rows, TOPK * std::min(max_rows, kMoeDecMax)); }
}  // namespace

size_t moe_scratch_bytes(int max_rows) {
  const size_t T = size_t(max_rows), P = T * TOPK;
  return T * 2 * E * 4 + P * 4 * 3 + size_t(kPlanPC) * E * 4 + (P + E) * sizeof(int4) + 16 +
         size_t(moe_xh_rows(max_rows)) * H * 2 + P * kNBQ * 4 + T * HQ * 2;
}

MoeScratch* moe_scratch(int max_rows) {
  auto* s = new MoeScratch;
  s->max_rows = max_rows;
  s->xh_rows = moe_xh_rows(max_rows);
  const size_t T = size_t(max_rows), P = T * TOPK;
  static_assert(kMoeH == 4 * kMoeHQ, "yq [P][2048] bf16 in P / 4 rows of xh");
  CUDA_CHECK(cudaMalloc(&s->lp, T * 2 * E * 4));
  CUDA_CHECK(cudaMalloc(&s->ids, P * 4));
  CUDA_CHECK(cudaMalloc(&s->wts, P * 4));
  CUDA_CHECK(cudaMalloc(&s->members, P * 4));
  CUDA_CHECK(cudaMalloc(&s->hist, size_t(kPlanPC) * E * 4));
  CUDA_CHECK(cudaMalloc(&s->items, (P + E) * sizeof(int4)));
  CUDA_CHECK(cudaMalloc(&s->info, 16));
  CUDA_CHECK(cudaMalloc(&s->xh, size_t(s->xh_rows) * H * 2));
  CUDA_CHECK(cudaMalloc(&s->bsq, P * kNBQ * 4));
  CUDA_CHECK(cudaMalloc(&s->sd, T * HQ * 2));
  static bool attr = false;
  if (!attr) {
    for (auto f : {k_mm_pf<4, true, 1>, k_mm_pf<6, true, 1>, k_mm_pf<8, true, 1>, k_mm_pf<4, true, 2>,
                   k_mm_pf<6, true, 2>, k_mm_pf<8, true, 2>, k_mm_pf<6, false, 0>, k_mm_pf<8, false, 0>,
                   k_mm_pf<6, false, 1>, k_mm_pf<8, false, 1>, k_mm_pf_mix<true, 1>, k_mm_pf_mix<true, 2>,
                   k_mm_pf_mix<false, 0>, k_mm_pf_mix<false, 1>})
      CUDA_CHECK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemPf));
    pf2_attr<false>(), pf2_attr<true>();
    q8_attr_q<exl3::Q8I>(), q8_attr_q<exl3::Q8F>();
    attr = true;
  }
  return s;
}

void moe_scratch_free(MoeScratch* s) {
  if (!s) return;
  cudaFree(s->lp), cudaFree(s->ids), cudaFree(s->wts), cudaFree(s->members), cudaFree(s->hist), cudaFree(s->items);
  cudaFree(s->info), cudaFree(s->xh), cudaFree(s->bsq), cudaFree(s->sd);
  delete s;
}

bf16* moe_sd_buf(MoeScratch* s) { return s->sd; }
const float* moe_logits(const MoeScratch* sc) { return sc->lp; }
const int* moe_info(const MoeScratch* sc) { return sc->info; }
const int4* moe_items(const MoeScratch* sc) { return sc->items; }
const int* moe_members(const MoeScratch* sc) { return sc->members; }
const bf16* moe_yq(const MoeScratch* sc) { return reinterpret_cast<const bf16*>(sc->xh); }
void moe_scratch_poison(MoeScratch* sc, cudaStream_t s) {
  const size_t P = size_t(sc->max_rows) * TOPK;
  CUDA_CHECK(cudaMemsetAsync(sc->xh, 0xff, size_t(sc->xh_rows) * H * 2, s));
  CUDA_CHECK(cudaMemsetAsync(sc->bsq, 0xff, P * kNBQ * 4, s));
}
void moe_test_router_warps(int w) {
  if (w != 4 && w != 8) qlog::fail("moe", "router warps %d (4 or 8)", w);
  g_router_warps = w;
}
void moe_test_pf_form(int nw_up, int nw_dn, int fl) {
  if ((nw_up != 8 && nw_up != 16) || (nw_dn != 8 && nw_dn != 16) || (fl & ~6))
    qlog::fail("moe", "pf form: %d / %d warps, flags %d", nw_up, nw_dn, fl);
  g_pf_nw_up = nw_up, g_pf_nw_dn = nw_dn, g_pf_fl = fl;
}
void moe_test_q8_form(int nw_up, int nw_dn, float* raw) {
  if ((nw_up != 8 && nw_up != 16) || (nw_dn != 8 && nw_dn != 16)) qlog::fail("moe", "q8 form: %d / %d warps", nw_up, nw_dn);
  g_q8_nw_up = nw_up, g_q8_nw_dn = nw_dn, g_q8_raw = raw;
}
int moe_test_pf_occ(int nw) {
  int n = 0;
  if (nw == 16)
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k_pf2<6, true, false, 16>, 512, Pf2Shape<16>::kSmem));
  else
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k_pf2<6, true, false, 8>, 256, Pf2Shape<8>::kSmem));
  return n;
}

namespace {
// W' of one packed matrix [16 Kt][16 Nt] at k2 (groups of KT k tiles × 2 column tiles)
void wprime_k(int k2, const uint32_t* buf, int Kt, int Nt, half* out, cudaStream_t s) {
  const int ngrp = (Kt / (k2 == 4 ? 4 : 2)) * (Nt / 2);
  auto k = k2 == 4 ? k_wprime<4> : k2 == 5 ? k_wprime<5> : k2 == 6 ? k_wprime<6> : k2 == 7 ? k_wprime<7> : k_wprime<8>;
  k<<<cdiv(ngrp, 8), 256, 0, s>>>(buf, Kt, Nt, out);
}
}  // namespace

void moe_wprime(const uint32_t* tu, const uint32_t* td, int k2u, int k2d, half* wu, half* wd, cudaStream_t s) {
  if (!moe_k2_any(k2u) || !moe_k2_any(k2d)) qlog::fail("moe", "wprime: K %d/2, %d/2", k2u, k2d);
  wprime_k(k2u, tu, H / 16, IQ / 16, wu, s);
  wprime_k(k2d, td, I / 16, HQ / 16, wd, s);
  CUDA_CHECK(cudaGetLastError());
}

void moe_read_experts(const MoeW& W, const int* experts, int n, cudaStream_t s) {
  static uint32_t* sink = nullptr;
  if (!sink) CUDA_CHECK(cudaMalloc(&sink, 16));
  if (W.k2u == kMoeMix || W.k2d == kMoeMix)
    k_read_mix<<<dim3(8, n), 256, 0, s>>>(W.tu, W.td, W.k2u == kMoeMix ? W.eu : nullptr,
                                          W.k2d == kMoeMix ? W.ed : nullptr, W.k2u, W.k2d, experts, sink);
  else
    k_read<<<48 * 8, 256, 0, s>>>(W.tu, W.td, moe_tu_words(W.k2u), moe_td_words(W.k2d), experts, n, sink);
  CUDA_CHECK(cudaGetLastError());
}

namespace {
void check(const MoeW& W, const MoeScratch* sc, int T, bool dec) {
  if (T > sc->max_rows) qlog::fail("moe", "%d rows > scratch %d", T, sc->max_rows);
  if (dec && T > kMoeDecMax) qlog::fail("moe", "decode kind: %d rows > %d", T, kMoeDecMax);
  const bool ou = W.k2u == kMoeMix ? W.eu != nullptr : moe_k2u_one(W.k2u);
  const bool od = W.k2d == kMoeMix ? W.ed != nullptr : moe_k2d_one(W.k2d);
  if (!ou || !od)
    qlog::fail("moe", "expert bitrates K %d/2, %d/2 not supported (0 = mixed, with its width table)", W.k2u, W.k2d);
}
// top-8 (ids_in null) and the plan
void plan(const MoeW& W, MoeScratch* sc, const int* ids_in, int T, bool dec, int* ids, float* wts, cudaStream_t s) {
  const int P = T * TOPK;
  if (dec) {
    launch(k_plan_dec<kRowsDec>, dim3(1), dim3(1024), 0, s, (const float*)sc->lp, W.bias, ids_in, T, ids, wts,
           sc->items, sc->info, sc->members);
    return;
  }
  const int* src = ids_in;
  if (!ids_in) {
    launch(k_topk_pf, dim3(cdiv(T, 8)), dim3(256), 0, s, (const float*)sc->lp, W.bias, T, ids, wts);
    src = ids;
  }
  // moe_common's plan kernels have no PDL wait: plain launches (they start after the top-8, the next kernel after them)
  moe_common::plan_count<E, kPlanPC, true><<<kPlanPC, 256, 0, s>>>(src, P, sc->hist);
  moe_common::plan_place<E, kRowsPf, kPlanPC, true><<<kPlanPC, E, 0, s>>>(
      src, P, sc->hist, PlanOut<kRowsPf>{sc->items, sc->info, sc->members});
  CUDA_CHECK(cudaGetLastError());
}
int max_items(int T, bool dec) {  // ≥ Σ_e ⌈count_e / R⌉ (launch grids; CTAs past info[0] return)
  const int P = T * TOPK, R = dec ? kRowsDec : kRowsPf;
  return std::min(P, P / R + std::min(P, E));
}
ExpArgs args(const MoeW& W, MoeScratch* sc, const int* ids) {
  ExpArgs a{};
  a.W = W, a.items = sc->items, a.info = sc->info, a.members = sc->members, a.ids = ids, a.xh = sc->xh;
  a.yq = reinterpret_cast<bf16*>(sc->xh), a.bsq = sc->bsq;
  return a;
}
// the prefill kind's up with P2950 off over members [m0, m1), in ranges of ≤ xh_rows members (an integer partition of
// the plan's members: every pair's chain is the same in any range): the range's rows rotated into xh (k_rot<true>), then
// its up (MODE 1: out by member, P4500; 2: by pair, moe_up). Each launch waits on the previous one before it writes,
// so a range's rotation starts after the previous range's up has read xh. a: xq / ldq and ids set.
template <int MODE>
void up_ranges(const MoeW& W, MoeScratch* sc, const bf16* y, int T, int m0, int m1, const ExpArgs& a, cudaStream_t s) {
  const int n = cdiv(m1 - m0, sc->xh_rows), items = max_items(T, false);
  auto k = W.k2u == kMoeMix ? k_mm_pf_mix<true, MODE>
           : W.k2u == 4     ? k_mm_pf<4, true, MODE>
           : W.k2u == 6     ? k_mm_pf<6, true, MODE>
                            : k_mm_pf<8, true, MODE>;
  for (int j = 0; j < n; j++) {
    const int s0 = m0 + int(long(m1 - m0) * j / n), s1 = m0 + int(long(m1 - m0) * (j + 1) / n);
    launch(k_rot<true>, dim3(s1 - s0), dim3(256), 0, s, y, a, s0);
    // column block fastest: an item's CTAs run together, so its A rows are read from DRAM once (then L2)
    launch(k, dim3(IQ / 256, items), dim3(256), size_t(kSmemPf), s, a, make_int2(s0, s1));
  }
}
}  // namespace

void moe_route(const MoeW& W, MoeScratch* sc, const bf16* y, int T, bool dec, int* ids, float* wts, cudaStream_t s) {
  if (T <= 0) return;
  check(W, sc, T, dec);
  if (!ids) ids = sc->ids;
  if (!wts) wts = sc->wts;
  if (dec) {
    const int wpc = g_router_warps, ctas = 2 * E / wpc;
    if (T == 1)
      launch(wpc == 8 ? k_router_dec<1, 8> : k_router_dec<1, 4>, dim3(ctas), dim3(wpc * 32), size_t(router_smem<1>()),
             s, y, W.router, T, sc->lp);
    else
      launch(wpc == 8 ? k_router_dec<2, 8> : k_router_dec<2, 4>, dim3(ctas), dim3(wpc * 32), size_t(router_smem<2>()),
             s, y, W.router, T, sc->lp);
  } else {
    launch(k_router_pf, dim3(E / 32, cdiv(T, 16), 2), dim3(256), 0, s, y, W.router, T, sc->lp);
  }
  plan(W, sc, nullptr, T, dec, ids, wts, s);
}

void moe_plan_ids(const MoeW& W, MoeScratch* sc, const int* ids, int T, bool dec, cudaStream_t s) {
  if (T <= 0) return;
  check(W, sc, T, dec);
  plan(W, sc, ids, T, dec, nullptr, nullptr, s);
}

void moe_up(const MoeW& W, MoeScratch* sc, const bf16* y, const int* ids, int T, bool dec, half* xq, long ldq,
            cudaStream_t s) {
  if (T <= 0) return;
  check(W, sc, T, dec);
  if (ldq < kMoeXq || ldq % 8) qlog::fail("moe", "up: ldq %ld (≥ %d, a multiple of 8)", ldq, kMoeXq);
  ExpArgs a = args(W, sc, ids);
  a.xq = xq, a.ldq = ldq;
  const int P = T * TOPK, items = max_items(T, dec);
  if (!dec && patch::on(patch::moe_pf_swap)) {  // P2950: the rotation inside the up kernel
    launch_pf2<true, false>(W.k2u, items, s, a, make_int2(0, 0), y, 0);  // the first launch after the plan
    return;
  }
  if (!dec) {  // P2950 off: in member ranges that fit xh
    up_ranges<2>(W, sc, y, T, 0, P, a, s);
    return;
  }
  launch(k_rot<false>, dim3(P), dim3(256), 0, s, y, a, 0);  // (P ≤ 8 × 128 ≤ xh_rows)
  launch(W.k2u == kMoeMix ? k_mm_dec_mix<true>
         : W.k2u == 4     ? k_mm_dec<4, true>
         : W.k2u == 6     ? k_mm_dec<6, true>
                          : k_mm_dec<8, true>,
         dim3(items, IQ / 256), dim3(256), 0, s, a);
}

void moe_down(const MoeW& W, MoeScratch* sc, const half* xg, int T, bool dec, cudaStream_t s) {
  if (T <= 0) return;
  check(W, sc, T, dec);
  ExpArgs a = args(W, sc, nullptr);
  a.xg = xg;
  const int items = max_items(T, dec);
  if (dec)
    launch(W.k2d == kMoeMix ? k_mm_dec_mix<false> : W.k2d == 6 ? k_mm_dec<6, false> : k_mm_dec<8, false>,
           dim3(items, HQ / 256), dim3(256), 0, s, a);
  else if (patch::on(patch::moe_pf_swap))
    launch_pf2<false, false>(W.k2d, items, s, a, make_int2(0, 0), nullptr, 1);  // xg: the previous launch's
  else
    launch(W.k2d == kMoeMix ? k_mm_pf_mix<false, 0> : W.k2d == 6 ? k_mm_pf<6, false, 0> : k_mm_pf<8, false, 0>,
           dim3(HQ / 256, items), dim3(256), size_t(kSmemPf), s, a, make_int2(0, 0));
}

// P4500: moe_up in member ranges (prefill kind)
void moe_up_rot(const MoeW& W, MoeScratch* sc, const bf16* y, const int* ids, int T, cudaStream_t s) {
  if (T <= 0) return;
  check(W, sc, T, false);
  // no launch: each moe_up_part rotates its own members' rows (P2950: in the up kernel; off: into xh, a range at a time)
  sc->y = y, sc->yids = ids, sc->nup = 0, sc->ndn = 0;
  (void)s;
}
namespace {
void part_check(int T, int m0, int m1) {
  if (m0 < 0 || m1 <= m0 || m1 > T * TOPK) qlog::fail("moe", "part: members [%d, %d) of %d", m0, m1, T * TOPK);
}
}  // namespace
void moe_up_part(const MoeW& W, MoeScratch* sc, int T, int m0, int m1, half* xm, long ldm, cudaStream_t s) {
  if (T <= 0) return;
  check(W, sc, T, false);
  part_check(T, m0, m1);
  if (ldm < IQ || ldm % 8) qlog::fail("moe", "up_part: ldm %ld (≥ %d, a multiple of 8)", ldm, IQ);
  if (!sc->y) qlog::fail("moe", "up_part: no moe_up_rot before it (its y and ids)");
  ExpArgs a = args(W, sc, sc->yids);
  a.xq = xm, a.ldq = ldm;
  if (patch::on(patch::moe_pf_swap)) {
    // the chain's first up_part is the first launch after the plan (wait first); a later one reads only what that one
    // waited for and writes its own members (wait at the end: it runs under the previous range's tail)
    launch_pf2<true, true>(W.k2u, max_items(T, false), s, a, make_int2(m0, m1), sc->y, sc->nup++ ? 2 : 0);
    return;
  }
  up_ranges<1>(W, sc, sc->y, T, m0, m1, a, s);  // (a range larger than xh: in pieces)
}
void moe_down_part(const MoeW& W, MoeScratch* sc, const half* xgm, int T, int m0, int m1, cudaStream_t s) {
  if (T <= 0) return;
  check(W, sc, T, false);
  part_check(T, m0, m1);
  ExpArgs a = args(W, sc, nullptr);
  a.xg = xgm;
  if (patch::on(patch::moe_pf_swap)) {
    // the chain's first down_part waits before its operand (every up_part ended with its wait: all ranges written); a
    // later one's range came with it or by the caller's join (P4500: the range's all-gather event): wait at the end
    launch_pf2<false, true>(W.k2d, max_items(T, false), s, a, make_int2(m0, m1), nullptr, sc->ndn++ ? 2 : 1);
    return;
  }
  launch(W.k2d == kMoeMix ? k_mm_pf_mix<false, 1> : W.k2d == 6 ? k_mm_pf<6, false, 1> : k_mm_pf<8, false, 1>,
         dim3(HQ / 256, max_items(T, false)), dim3(256), size_t(kSmemPf), s, a, make_int2(m0, m1));
}

// ---- prefill_8bit ----
namespace {
void q8_check(int fm) {
  if (fm != kMoeQ8Int && fm != kMoeQ8Fp8) qlog::fail("moe", "prefill_8bit form %d", fm);
}
void q8_ptr(const void* p, long ld, long need, const char* what) {
  if ((reinterpret_cast<uintptr_t>(p) & 15) || ld < need || ld % 16)
    qlog::fail("moe", "%s: %p, ld %ld (16-byte aligned, ≥ %ld, a multiple of 16)", what, p, ld, need);
}
}  // namespace
void moe_up8(const MoeW& W, MoeScratch* sc, const bf16* y, const int* ids, int T, int fm, uint8_t* xq, long ldq,
             cudaStream_t s) {
  if (T <= 0) return;
  check(W, sc, T, false);
  q8_check(fm);
  q8_ptr(xq, ldq, 8L * moe_q8_piece(fm), "up8");
  ExpArgs a = args(W, sc, ids);
  a.xq8 = xq, a.ldq8 = ldq, a.raw = g_q8_raw;
  launch_q8<true, false>(fm, W.k2u, max_items(T, false), s, a, make_int2(0, 0), y, 0);  // the first launch after the plan
}
void moe_down8(const MoeW& W, MoeScratch* sc, const uint8_t* xg, int T, int fm, cudaStream_t s) {
  if (T <= 0) return;
  check(W, sc, T, false);
  q8_check(fm);
  q8_ptr(xg, moe_q8_row(fm), moe_q8_row(fm), "down8");
  ExpArgs a = args(W, sc, nullptr);
  a.xg8 = xg, a.raw = g_q8_raw;
  launch_q8<false, false>(fm, W.k2d, max_items(T, false), s, a, make_int2(0, 0), nullptr, 1);  // xg: the previous launch's
}
void moe_up_part8(const MoeW& W, MoeScratch* sc, int T, int m0, int m1, int fm, uint8_t* xm, long ldm, cudaStream_t s) {
  if (T <= 0) return;
  check(W, sc, T, false);
  part_check(T, m0, m1);
  q8_check(fm);
  q8_ptr(xm, ldm, moe_q8_piece(fm), "up_part8");
  if (!sc->y) qlog::fail("moe", "up_part8: no moe_up_rot before it (its y and ids)");
  ExpArgs a = args(W, sc, sc->yids);
  a.xq8 = xm, a.ldq8 = ldm, a.raw = g_q8_raw;
  launch_q8<true, true>(fm, W.k2u, max_items(T, false), s, a, make_int2(m0, m1), sc->y, sc->nup++ ? 2 : 0);
}
void moe_down_part8(const MoeW& W, MoeScratch* sc, const uint8_t* xgm, int T, int m0, int m1, int fm, cudaStream_t s) {
  if (T <= 0) return;
  check(W, sc, T, false);
  part_check(T, m0, m1);
  q8_check(fm);
  q8_ptr(xgm, 4L * moe_q8_piece(fm), 4L * moe_q8_piece(fm), "down_part8");
  ExpArgs a = args(W, sc, nullptr);
  a.xg8 = xgm, a.raw = g_q8_raw;
  launch_q8<false, true>(fm, W.k2d, max_items(T, false), s, a, make_int2(m0, m1), nullptr, sc->ndn++ ? 2 : 1);
}

void moe_ss(MoeScratch* sc, const bf16* sd, long lsd, int T, float* ss, cudaStream_t s) {
  if (T <= 0) return;
  if (T > sc->max_rows) qlog::fail("moe", "ss: %d rows > scratch %d", T, sc->max_rows);
  if (lsd < HQ || lsd % 8) qlog::fail("moe", "ss: lsd %ld", lsd);
  launch(k_ss, dim3(T), dim3(256), 0, s, (const float*)sc->bsq, sd, lsd, ss);
}

void moe_combine(const MoeW& W, const float* snorm, MoeScratch* sc, const float* ss, const bf16* sd, long lsd,
                 const int* ids, const float* wts, int T, bf16* out, long ldo, cudaStream_t s, int t0) {
  if (T <= 0) return;
  if (t0 < 0 || t0 + T > sc->max_rows) qlog::fail("moe", "combine: rows %d + %d > scratch %d", t0, T, sc->max_rows);
  if (lsd < HQ || lsd % 4 || ldo < HQ || ldo % 4) qlog::fail("moe", "combine: lsd %ld, ldo %ld", lsd, ldo);
  launch(k_comb, dim3(T, HQ / 1024), dim3(256), 0, s, (const bf16*)moe_yq(sc) + size_t(t0) * TOPK * HQ, ss, sd, lsd,
         ids, wts, W.enorm, snorm, out, ldo);
}

}  // namespace PLUS_NS
