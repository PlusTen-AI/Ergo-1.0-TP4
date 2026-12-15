// p2950_pf.cuh — P2950 moe_pf_swap: the prefill-kind routed up / down quarters (moe.h) with the decoded weight tile as
// the MMA's A operand and the pairs' activations as B, the up's input rotation done on the staged rows in shared
// memory. Included by moe.cu inside its anonymous namespace (G, Mat, MatM, ExpArgs, cp16, ldsm4, mma, cvt8).
//
// Why (moepf probes, layer 10, 2048 rows, rank 0; tests/test_moe.py --pf2): the base up was k_rot (xh, 256 MiB out and in
// again a layer: 1.40 ms) + k_mm_pf 6.15 ms, whose operand stream cost ~2 ms (weights + operand loads alone 5.26, the
// weights alone 3.32); both kernels padded the pairs to 16-row MMA tiles (1.12× the rows). Here the kernels are
// issue-bound (no weight loads at all: up 6.42 of 6.70 ms, down 4.70 of 4.90): every non-MMA instruction (the EXL3
// decode, ~40 a 16×16 tile once per 64-row item; the rotation; staging) takes tensor issue slots on GB10. Here:
//   - every (pair, 16-column tile) chain is the base's: acc from 0, k tiles ascending, one mma.m16n8k16 a k tile — with
//     A = W'^T (16 columns × 16 k: the decoded tile's two B fragments are exactly its A fragment, {b0[0], b1[0], b0[1],
//     b1[1]}) and B = 8 rows' operand (k16 × n8): D = the transposed tile of the same sums. The tensor core's sum of a
//     k tile does not depend on which operand a value sits in (probe: 4096 random wide-range cases × 256 outputs ×
//     32-tile chains, 0 differ), so the bits are the base's; rows come in 8-row groups (1.06× the rows)
//   - the up's operand never goes to memory: each chunk of 128 k (one Hadamard block) is staged as the rows of y
//     (bf16, cp.async) and rotated in place, fp16(H128(y · suh_up[e]) · 2^-3.5) — rot4's operations in rot4's order
//     (8 threads a row, 16 values each: strides 1 … 8 in registers, 16 … 64 by shuffles, the butterfly's add / subtract
//     across threads as one FMA by ±1: exact) between two barriers at the top of its chunk (1.4 ms of the up's 6.7: no
//     rotation 5.33); k_rot and xh are not used
//   - CTA = (64-row item, 32·NW of the quarter's columns), warp w = 32 columns (the same Grp pair of weight words as
//     k_mm_pf); NW 8: 256 columns, 3 operand stages, 2 CTAs an SM · NW 16: 512 columns (the operand staged and rotated
//     by half as many CTAs), 4 stages, 1 CTA an SM — the up 16, the down 8 (moe.cu g_pf_nw_*: measured); operand rows
//     unpadded, 16-B pieces XOR-swizzled by row; weights one chunk ahead in registers; loads with an explicit L2
//     evict_normal policy (the down 5.32 → 4.90 ms against plain loads)
//   - epilogue: the accumulators through shared memory to rows, then k_mm_pf's own finish per row (same code)
// Tried, slower (same bits): 128-row items (1 CTA an SM: up 9.1, down 5.6 ms), L2 evict_first weights / evict_last y
// rows (+0.2…0.5 ms), the rotation of chunk c + 1 inside chunk c's MMA steps instead of a phase (up 7.55 vs 6.70).
// PART (P4500 member ranges): as k_mm_pf's — rows outside [mr.x, mr.y) staged as zeros and not stored.
// wm (griddepcontrol.wait): 0 first (the up after the plan), 1 after the item and the first weights (the plan finished
// ≥ 2 launches back; the operand is the previous launch's), 2 at the end (P4500's later ranges and downs: their inputs
// are older or joined by events — the launch runs under the previous range's tail; the CTAs that work still wait before
// they exit, so the grid ends after its predecessor). Probe flags (fl, timing only, wrong values): 2 no rotation, 4 no
// weight loads (words from registers).
#pragma once

template <int NW>
struct Pf2Shape {
  static constexpr int ST = NW == 8 ? 3 : 4;                   // operand stages
  static constexpr int kSmem = ST * 64 * 256;                  // [ST][64 rows][256 B], swizzled
  static constexpr int ES = 32 * NW + 4;                       // epilogue row stride (fp32)
  static constexpr int RP = kSmem / (4 * ES) >= 32 ? 32 : 16;  // epilogue rows a pass
  static constexpr int NB = NW / 4;                            // 128-column blocks a row
};
// halves offset of (row, k) in a stage: 16-B piece k / 8 XOR (row & 7)
__device__ __forceinline__ int pf2_at(int row, int k) { return row * 128 + (((k >> 3) ^ (row & 7)) << 3) + (k & 7); }

// one row's 16 values k = 16 q … 16 q + 15 (q = lane & 7; the row's 8 threads are lanes 8j … 8j + 7) of a staged bf16
// chunk → fp16(H128(y · suh) · 2^-3.5) in place (st: store). Each value's operations are rot4's: y · suh, then the
// butterfly by strides 1, 2, 4, …, 64 (lo + hi where the stride bit is clear, lo − hi where set), · 2^-3.5, fp16.
__device__ __forceinline__ void pf2_rot16(half* S, int r, const half* suh, int lane, bool st) {
  const int q = lane & 7;
  uint4* p0 = reinterpret_cast<uint4*>(S + pf2_at(r, 16 * q));
  uint4* p1 = reinterpret_cast<uint4*>(S + pf2_at(r, 16 * q + 8));
  float v[16];
  {
    float x[16];
    cvt8(*p0, *reinterpret_cast<float(*)[8]>(x)), cvt8(*p1, *reinterpret_cast<float(*)[8]>(x + 8));
    const uint4 s0 = *reinterpret_cast<const uint4*>(suh + 16 * q), s1 = *reinterpret_cast<const uint4*>(suh + 16 * q + 8);
    const uint32_t sw[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float2 sf = __half22float2(*reinterpret_cast<const half2*>(&sw[j]));
      v[2 * j] = __fmul_rn(x[2 * j], sf.x), v[2 * j + 1] = __fmul_rn(x[2 * j + 1], sf.y);
    }
  }
#pragma unroll
  for (int s = 1; s < 16; s <<= 1)
#pragma unroll
    for (int i = 0; i < 16; ++i)
      if (!(i & s)) {
        const float lo = v[i], hi = v[i + s];
        v[i] = __fadd_rn(lo, hi), v[i + s] = __fsub_rn(lo, hi);
      }
#pragma unroll
  for (int m = 1; m < 8; m <<= 1) {
    const float sg = (q & m) ? -1.f : 1.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = __fmaf_rn(sg, v[i], __shfl_xor_sync(0xffffffffu, v[i], m));
  }
  uint32_t h[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const half2 x = __floats2half2_rn(__fmul_rn(v[2 * j], kHad), __fmul_rn(v[2 * j + 1], kHad));
    h[j] = *reinterpret_cast<const uint32_t*>(&x);
  }
  if (st) *p0 = make_uint4(h[0], h[1], h[2], h[3]), *p1 = make_uint4(h[4], h[5], h[6], h[7]);
}

// the weight and operand loads with an explicit L2 evict_normal policy (faster than without a hint: header)
__device__ __forceinline__ uint64_t pf2_pol() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint4 pf2_ldw(const uint32_t* p, uint64_t pol) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.b32 {%0, %1, %2, %3}, [%4], %5;\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p), "l"(pol));
  return v;
}
__device__ __forceinline__ void pf2_cp(void* smem, const void* g, bool ok, uint64_t pol) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" ::"r"(s), "l"(g), "r"(ok ? 16 : 0),
               "l"(pol));
}

// k_pf2 / k_pf2_mix (moe.h mixed widths): the preamble (wm 0's wait, the item, PART's skip), then pf2_run's body at the
// expert's K2 (wb: its packed quarter; smem: the stages; sm: the static rows)
struct Pf2Sm {
  int rm[64], rp[64], ra[64];
};
template <int K2, bool UP, bool PART, int NW>
__device__ __forceinline__ void pf2_run(const ExpArgs& a, const int2 mr, const bf16* __restrict__ y, const int wm,
                                    const int fl, const int4 it, const uint32_t* wb, unsigned char* smem, Pf2Sm& sm) {
  using GG = G<K2>;
  using MT = std::conditional_t<PART, MatM<UP>, Mat<UP>>;
  using SH = Pf2Shape<NW>;
  constexpr int KT = GG::KT, GPC = 8 / KT, kC = MT::K / 128, ST = SH::ST, NT = NW * 32;
  half* As = reinterpret_cast<half*>(smem);
  float* ey = reinterpret_cast<float*>(smem);
  int* rm = sm.rm;
  int* rp = sm.rp;
  int* ra = sm.ra;
  const int e = it.x, nb = blockIdx.x;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, t = lane & 3, g = lane >> 2;
  const uint64_t pol = pf2_pol();
  const uint32_t* wg = wb + size_t(nb * NW + warp) * GG::kGW + 4 * GG::hold(lane);
  constexpr size_t kStride = size_t(MT::NP) * GG::kGW;
  uint4 wn[GPC];
#pragma unroll
  for (int q = 0; q < GPC; ++q)
    wn[q] = fl & 4 ? make_uint4(lane * 0x9e3779b9u + q, e, nb, q) : pf2_ldw(wg + size_t(q) * kStride, pol);
  if (threadIdx.x < 64) {
    int m = (int)threadIdx.x < it.z ? it.y + (int)threadIdx.x : -1;
    if constexpr (PART)
      if (m < mr.x || m >= mr.y) m = -1;
    const int p = m >= 0 ? a.members[m] : 0;
    int o = 0;
    if (m >= 0) {
      if constexpr (UP) o = (p >> 3) * H;  // the pair's token row of y
      else if constexpr (PART) o = int(MT::aoff(p, m));
      else o = int(MT::aoff(p));
    }
    rm[threadIdx.x] = m, rp[threadIdx.x] = p, ra[threadIdx.x] = o;
  }
  if (wm == 1) pdl_wait();
  pdl_trigger();
  __syncthreads();
  const int ng = (it.z + 7) >> 3, nr = 8 * ng;  // 8-row groups, staged rows
  const half* A0 = UP ? reinterpret_cast<const half*>(y) : MT::act(a);
  auto stage = [&](int c, int buf) {  // nr rows × 16 pieces of 16 B (rows outside: zeros)
    const int kc = UP ? c * 128 : MT::kof(c * 128);
    half* S = As + buf * 64 * 128;
#pragma unroll
    for (int q = 0; q < 64 * 16 / NT; ++q) {
      const int s = q * NT + threadIdx.x, r = s >> 4, seg = s & 15;
      if (r < nr) pf2_cp(S + pf2_at(r, seg * 8), A0 + ra[r] + kc + seg * 8, rm[r] >= 0, pol);
    }
    cp_commit();
  };
  // the up: this warp's rows of chunk c (NW 16: rows 4w … 4w + 3; NW 8: 4w … and 32 + 4w …), 8 threads a row
  auto rot = [&](int c) {
    if (!UP || (fl & 2)) return;
    half* S = As + (c % ST) * 64 * 128;
    const half* suh = a.W.suh_u + size_t(e) * H + c * 128;
#pragma unroll
    for (int h = 0; h < 64 / (NT / 8); ++h) {
      const int r = h * (NT / 8) + (threadIdx.x >> 3);
      if (h * (NT / 8) + warp * 4 < nr) pf2_rot16(S, r, suh, lane, r < nr && rm[r] >= 0);
    }
  };
  float acc[8][2][4] = {};  // [row group][column tile][4]
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (s < kC) stage(s, s);
    else cp_commit();
  }
  for (int c = 0; c < kC; ++c) {
    cp_wait<ST - 2>();  // chunk c landed
    __syncthreads();    // visible to all; every warp done with chunk c − 1's buffer
    if (c + ST - 1 < kC) stage(c + ST - 1, (c + ST - 1) % ST);
    else cp_commit();
    if constexpr (UP) {  // the rotation phase: chunk c's rows in place, then a barrier before its MMAs
      rot(c);
      __syncthreads();
    }
    const half* A = As + (c % ST) * 64 * 128;
#pragma unroll
    for (int q = 0; q < GPC; ++q) {
      const uint4 w = wn[q];
      if (c + 1 < kC)
        wn[q] = fl & 4 ? make_uint4(w.x ^ (c + 1), w.y, w.z ^ 7u, w.w)
                       : pf2_ldw(wg + size_t((c + 1) * GPC + q) * kStride, pol);
#pragma unroll
      for (int kk = 0; kk < KT; ++kk) {
        const int i = q * KT + kk;
        uint32_t aw[2][4];
#pragma unroll
        for (int n = 0; n < 2; ++n) {
          uint32_t b0[2], b1[2];
          GG::dec(w, kk, n, lane, b0, b1);
          aw[n][0] = b0[0], aw[n][1] = b1[0], aw[n][2] = b0[1], aw[n][3] = b1[1];
        }
#pragma unroll
        for (int gp = 0; gp < 4; ++gp) {
          if (2 * gp >= ng) break;
          uint32_t bx[4];
          const int row = 16 * gp + (lane & 7) + ((lane >> 4) << 3);
          ldsm4(bx, A + pf2_at(row, i * 16 + ((lane >> 3) & 1) * 8));
          const uint32_t b0[2] = {bx[0], bx[1]}, b1[2] = {bx[2], bx[3]};
          mma(acc[2 * gp][0], aw[0], b0);
          mma(acc[2 * gp][1], aw[1], b0);
          if (2 * gp + 1 < ng) {
            mma(acc[2 * gp + 1][0], aw[0], b1);
            mma(acc[2 * gp + 1][1], aw[1], b1);
          }
        }
      }
    }
  }
  cp_wait<0>();
  // epilogue: passes of RP rows through ey [RP][ES] fp32 (the stages' memory), then k_mm_pf's finish per row
  constexpr int RP = SH::RP, ES = SH::ES;
#pragma unroll
  for (int hf = 0; hf < 64 / RP; ++hf) {
    if (hf * RP >= nr) break;
    __syncthreads();
#pragma unroll
    for (int q = 0; q < RP / 8; ++q)
#pragma unroll
      for (int n = 0; n < 2; ++n) {  // D[column][row]: column 16 n + g (+ 8), rows 2t, 2t + 1 of group hf·RP/8 + q
        const int col = warp * 32 + n * 16 + g, row = 8 * q + 2 * t;
        const float(&d)[4] = acc[hf * (RP / 8) + q][n];
        ey[row * ES + col] = d[0], ey[(row + 1) * ES + col] = d[1];
        ey[row * ES + col + 8] = d[2], ey[(row + 1) * ES + col + 8] = d[3];
      }
    __syncthreads();
    for (int j = warp; j < RP * SH::NB; j += NW) {
      const int r = j / SH::NB, b = j % SH::NB, row = hf * RP + r;
      if (row >= it.z || rm[row] < 0) continue;
      float v[4];
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) v[jj] = ey[r * ES + b * 128 + 4 * lane + jj];
      if constexpr (PART) MT::finish(a, v, lane, e, rp[row], rm[row], nb * 32 * NW + b * 128);
      else MT::finish(a, v, lane, e, rp[row], nb * 32 * NW + b * 128);
    }
  }
  if (wm == 2) pdl_wait();
}
template <int K2, bool UP, bool PART, int NW>
__global__ void __launch_bounds__(NW * 32, NW == 8 ? 2 : 1)
    k_pf2(const ExpArgs a, const int2 mr, const bf16* __restrict__ y, const int wm, const int fl) {
  extern __shared__ __align__(128) unsigned char smem[];
  __shared__ Pf2Sm sm;
  if (wm == 0) pdl_wait();
  if ((int)blockIdx.y >= a.info[0]) return;
  const int4 it = a.items[blockIdx.y];
  if constexpr (PART)
    if (it.y + it.z <= mr.x || it.y >= mr.y) return;
  pf2_run<K2, UP, PART, NW>(a, mr, y, wm, fl, it, Mat<UP>::template w<K2>(a.W, it.x), smem, sm);
}
template <bool UP, bool PART, int NW>
__global__ void __launch_bounds__(NW * 32, NW == 8 ? 2 : 1)
    k_pf2_mix(const ExpArgs a, const int2 mr, const bf16* __restrict__ y, const int wm, const int fl) {
  extern __shared__ __align__(128) unsigned char smem[];
  __shared__ Pf2Sm sm;
  if (wm == 0) pdl_wait();
  if ((int)blockIdx.y >= a.info[0]) return;
  const int4 it = a.items[blockIdx.y];
  if constexpr (PART)
    if (it.y + it.z <= mr.x || it.y >= mr.y) return;
  const uint2 x = Mat<UP>::ent(a.W, it.x);
  const uint32_t* wb = Mat<UP>::wmix(a.W, x);
  with_k2(int(x.y),
          [&](auto k) { pf2_run<decltype(k)::value, UP, PART, NW>(a, mr, y, wm, fl, it, wb, smem, sm); });
}
