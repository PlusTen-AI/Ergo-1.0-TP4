// attn_pf_fp8.cuh — server.prefill_attn_fp8 (attn.h g_attn_pf_fp8; a lossy setting, not a patch): the prefill-kind core
// of the full layers (FP8 cache: e4m3 K / V, unit scale) on e4m3 × e4m3 → f32 m16n8k32 MMAs (GB10: 206 TFLOPS, bf16 103).
// Included by attn.cu inside its anonymous namespace after P2911 (CoreArgs, the constants, helpers). Sliding layers, the
// decode kind and the setting off never come here (their code and bits are unchanged).
//
// Numerics, per q row r = (token, q head) of KV head g (attn.h's otherwise):
//   q8       x = fp32 of the prep's bf16 q; amax = max |x| over the head's 128 dims; inv = fl(448 / amax), s_q =
//            fl(amax / 448) (amax 0: inv 0); q8 = e4m3_rn_satfinite(fl(x · inv)); c = fl(s_q · fl(128^-½ · log2 e))
//            (amax 0: c = 1 — q8 is 0, the scores 0 either way)
//   scores   a_j = q8 · k8_j: the k32 MMA chain d = 0 … 127 from +0 (fp32 out) on the cache's e4m3 K; s_j = a_j · c (log2
//            domain), masked keys −inf
//   softmax  online over the 64-key tiles u = 0 … in order (the bf16 core's): m_u = max(m_{u−1}, fl(c · max_j∈u a_j))
//            (= max fl(a_j · c): c > 0), α_u = ex2(m_{u−1} − m_u), p'_j = e4m3_rn_satfinite(ex2(fma(a_j, c, −fl(m_u −
//            log2 448)))) (ex2.approx.ftz) — p ≤ 1 scaled by 448, e4m3's largest finite: the row's largest p is 448
//            exactly, p ≥ 2^-14.8 stays normal (3 mantissa bits), p < 2^-18.8 becomes 0 (0.8 binade more than a scale 256)
//   sums     O_u = O_{u−1}·α_u + p'·V and l_u = l_{u−1}·α_u + Σ_j p'_j, both in the MMAs' fp32 accumulators (the cache's
//            e4m3 V; l = the same MMAs with a column of e4m3 1.0), the k32 steps in key order; ·α skipped when every α
//            of the warp is 1 (exact). l sums the quantized p': the weights p'_j / l sum to 1, so y stays a convex
//            combination of the V rows (a part common to the V rows comes out exact; Σ of the fp32 p would scale y by
//            Σp' / Σp). The e4m3 MMA's sums are fp32 grade (test_attn --fp8 probe: one MMA from +0 == fp32 of the exact
//            sum; onto C within 1.5e-7 of Σ|terms|), so the accumulators run across tiles as the bf16 core's
//   final    y = bf16(O ⊘ l)
// A row's bits depend only on its q, its keys and the tile order: a 4096-row chunk == 2 × 2048 (tests/test_attn.py --fp8).
//
// Kernel: P2911's schedule (two groups of 4 warps, a group's turn = P'·V of tile u − 1 then QK of tile u, its softmax
// under the other group's turn; one CTA an item of 128 (token, head) rows × one KV head, the longest row tiles first).
// The e4m3 rows are read in place: K (group 0) and V (group 1) three stages each of 64 keys × 128 B, 16-B chunks XOR-
// swizzled by key & 7 (48 KiB; tile u + 2 issued after turn u into the stage of tile u − 1, P2911's sliding-layer
// form). QK: K by ldmatrix (8 keys × 16 B a matrix = a k32 step's B fragment, d in order). P'·V: V by ldmatrix.trans
// (b16) + two byte_perm a register — the b16 transpose gives keys {2t, 2t + 1} × d {2g, 2g + 1}; byte_perm 0x6420 /
// 0x7531 of two such (keys + 8) give B fragments of keys {2t, 2t + 1, 2t + 8, 2t + 9} for d 2g (even) / 2g + 1 (odd),
// and P' takes the same key order straight from the QK accumulators (S[4kb][…], S[4kb + 1][…]); a lane's O holds
// d = 16dg + 4t … 4t + 3 of its two rows. P2902 / P2912's load forms (the same rows) follow their patches.
#pragma once

namespace pf8 {

using p2905::bar_arrive;
using p2905::bar_sync;

constexpr int NW = 8, TN = 64, NT = TN / 8, RT = NW * 16;
constexpr int kTile = TN * 128;            // a tile's e4m3 K (or V) of one KV head: 64 keys × 8 swizzled 16-B chunks
constexpr int kNSt = 3;                    // stages a tensor (K, V)
constexpr int kSmem = 2 * kNSt * kTile;    // 49,152
constexpr float kL448 = 8.8073549220576f;  // fp32(log2 448)
constexpr uint32_t kOne4 = 0x38383838u;    // four e4m3 1.0

// d (f32) = A · B + d: A 16 × 32 e4m3, B 32 × 8 e4m3 (gemm_prim.cuh's 8-bit fragment layout); mma0: + 0 (a chain's first)
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma0(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(0.f));
}

__global__ void __launch_bounds__(NW * 32, 1) pf8_k(CoreArgs A) {
  extern __shared__ __align__(128) uint8_t sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, t4 = lane & 3;
  const int grp = warp >> 2, gt = tid & 127;
  const int me = 1 + grp, other = 2 - grp;  // named barriers: this group's turn, the other group's turn
  const AttnRows& R = A.R;
  const int pv = A.pv;

  // ---- the item (P2911's: one a CTA, the longest row tiles first) ----
  int b, rem = blockIdx.x, r0 = 0, n = 0, p0 = 0;
  bool found = false;
  for (b = 0; b < R.B; ++b) {
    r0 = R.seq[b], n = R.seq[b + 1] - r0;
    if (n <= 0) continue;
    p0 = R.pos[r0];
    if (p0 < 0) continue;
    const int items = (kG * n + RT - 1) / RT * kKvH;
    if (rem < items) {
      found = true;
      break;
    }
    rem -= items;
  }
  if (!found) return;
  const int slot = R.slot[r0];
  const int g = rem % kKvH, rt = (kG * n + RT - 1) / RT - 1 - rem / kKvH;
  const int RT0 = rt * RT, RTe = min(RT0 + RT, kG * n);
  const int hi = p0 + (RTe - 1) / kG, ntl = hi / TN + 1;  // keys 0 … hi: tiles 0 … ntl − 1

  // ---- this warp's rows (P2911's) ----
  const int wr0 = RT0 + 16 * warp;
  const bool wact = wr0 < RTe;
  const int wrl = min(wr0 + 15, RTe - 1);
  const int twf = p0 + wr0 / kG, twl = p0 + wrl / kG;
  const int rowA = wr0 + g8, rowB = rowA + 8;
  const bool vA = wact && rowA < RTe, vB = wact && rowB < RTe;
  const int tA = vA ? p0 + rowA / kG : twf, tB = vB ? p0 + rowB / kG : twf;
  // O[dg][d even / odd][C fragment]; L: the ones column's accumulator (L[0] = L[1] = row A's l, L[2] = L[3] = row B's)
  float m[2] = {-INFINITY, -INFINITY}, L[4] = {0.f, 0.f, 0.f, 0.f}, O[8][2][4];
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int e = 0; e < 4; ++e) O[i][0][e] = O[i][1][e] = 0.f;

  auto stage = [&](int isv, int i) { return sm + (isv * kNSt + i % kNSt) * kTile; };
  // tile i's K (isv 0, group 0) or V (isv 1, group 1) rows of KV head g → its stage, chunk c of key k at
  // k·128 + ((c ^ (k & 7)) << 4); keys above hi zero-filled; this thread's 16-B pieces p = gt + 128k
  auto load = [&](int isv, int i) {
    if (i >= ntl) return;
    const int j0 = i * TN;
    uint8_t* base = stage(isv, i);
    const PageView& P = A.kv.pages;
    const int hoff = (isv ? kAttnKvCols : 0) + g * kHd;
    if ((pv & 16) && (pv & 8) && P.page_rows >= TN && j0 + TN - 1 <= hi) {  // P2912: 64 keys on one page, one pointer
      const int g0 = j0 / P.page_rows, off0 = j0 - g0 * P.page_rows;
      if (off0 + TN <= P.page_rows) {
        const uint8_t* t0 = P.table[slot * P.pages + g0] + (long)off0 * kAttnRowFull + hoff;
#pragma unroll
        for (int k = 0; k < TN * 8 / 128; ++k) {
          const int p = gt + 128 * k, key = p >> 3, c16 = p & 7;
          gk::cp16(base + key * 128 + ((c16 ^ (key & 7)) << 4), t0 + (long)key * kAttnRowFull + c16 * 16, true);
        }
        return;
      }
    }
    const bool look = (pv & 8) && P.page_rows >= TN;
    const uint8_t *pg0 = nullptr, *pg1 = nullptr;
    int off0 = 0, prw = 0;
    if (look) {  // the tile's keys lie on page j0 / page_rows and maybe the next one (P2902's lookup)
      prw = P.page_rows;
      const int g0 = j0 / prw;
      off0 = j0 - g0 * prw;
      pg0 = P.table[slot * P.pages + g0];
      if (off0 + TN > prw && g0 + 1 < P.pages) pg1 = P.table[slot * P.pages + g0 + 1];
    }
#pragma unroll
    for (int k = 0; k < TN * 8 / 128; ++k) {
      const int p = gt + 128 * k, key = p >> 3, c16 = p & 7, j = j0 + key;
      const bool ok = j <= hi;
      const uint8_t* row = nullptr;
      if (ok) {
        if (look) {
          const int e = off0 + key;
          row = e < prw ? pg0 + (long)e * kAttnRowFull : pg1 + (long)(e - prw) * kAttnRowFull;
        } else {
          row = P.at(slot, j);
        }
      }
      gk::cp16(base + key * 128 + ((c16 ^ (key & 7)) << 4),
               ok ? row + hoff + c16 * 16 : reinterpret_cast<const uint8_t*>(A.q), ok);
    }
  };
  auto act_of = [&](int i) { return wact && i * TN <= twl; };  // a tile none of the warp's rows sees: skipped (exact)

  load(grp, 0);
  gk::cp_commit();
  load(grp, 1);
  gk::cp_commit();
  if (grp == 1) bar_arrive(1, 256);  // group 0 takes the first turn

  // ---- q → e4m3 A fragments (k32 step ks: a0 / a2 = row A d 32ks + 4t … + 3 / + 16, a1 / a3 = row B), c per row ----
  uint32_t qf[4][4];
  float cq[2];
#pragma unroll
  for (int hr = 0; hr < 2; ++hr) {
    const int row = hr ? rowB : rowA;
    const bool v = hr ? vB : vA;
    const bf16* qp = A.q + (long)(r0 + row / kG) * A.ldq + (g * kG + row % kG) * kHd + 4 * t4;
    uint2 w[8];  // d = 16i + 4t … + 3
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      w[i] = v ? *reinterpret_cast<const uint2*>(qp + 16 * i) : make_uint2(0u, 0u);
      am = fmaxf(am, fmaxf(fmaxf(fabsf(bf16_lo(w[i].x)), fabsf(bf16_hi(w[i].x))),
                           fmaxf(fabsf(bf16_lo(w[i].y)), fabsf(bf16_hi(w[i].y)))));
    }
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    const float inv = am > 0.f ? __fdiv_rn(448.f, am) : 0.f;
    cq[hr] = am > 0.f ? __fmul_rn(__fdiv_rn(am, 448.f), kC1) : 1.f;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      qf[i >> 1][(i & 1) * 2 + hr] = fp8x4(__fmul_rn(bf16_lo(w[i].x), inv), __fmul_rn(bf16_hi(w[i].x), inv),
                                           __fmul_rn(bf16_lo(w[i].y), inv), __fmul_rn(bf16_hi(w[i].y), inv));
  }
  gk::cp_wait<1>();  // tile 0's pieces of this thread

  uint32_t pa[2][4];           // the previous tile's p' (A fragments of P'·V, keys in the V fragments' order)
  bool actp = false;           // the previous tile's act
  for (int u = 0; u <= ntl; ++u) {
    const bool act = u < ntl && act_of(u);
    const uint8_t* Kb = stage(0, u);
    const uint8_t* Vb = stage(1, max(u - 1, 0));
    float S[NT][4];

    // ---- this group's turn: O += P'·V, L += Σ P' of tile u − 1 (the k32 steps in order), then S = q8 · K(u)ᵀ ----
    bar_sync(me, 256);
    if (actp) {
#pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
#pragma unroll
        for (int dg = 0; dg < 8; ++dg) {  // matrix i = keys 32kb + 8i … + 7, d 16dg … + 15 (lane: key 32kb + lane)
          uint32_t r0_, r1_, r2_, r3_;
          ldsm_x4_t(r0_, r1_, r2_, r3_, Vb + (32 * kb + lane) * 128 + ((dg ^ (lane & 7)) << 4));
          mma(O[dg][0], pa[kb], __byte_perm(r0_, r1_, 0x6420), __byte_perm(r2_, r3_, 0x6420));
          mma(O[dg][1], pa[kb], __byte_perm(r0_, r1_, 0x7531), __byte_perm(r2_, r3_, 0x7531));
        }
        mma(L, pa[kb], kOne4, kOne4);
      }
    }
    if (act) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {  // keys 8j … 8j + 7; matrix i = d chunk 4h + i: k32 steps 2h, 2h + 1
          uint32_t b0, b1, b2, b3;
          gk::ldsm_x4(b0, b1, b2, b3, Kb + (8 * j + (lane & 7)) * 128 + (((4 * h + (lane >> 3)) ^ (lane & 7)) << 4));
          if (h == 0) mma0(S[j], qf[0], b0, b1);
          else mma(S[j], qf[2], b0, b1);
          mma(S[j], qf[2 * h + 1], b2, b3);
        }
      }
    }
    if (grp == 0 || u < ntl) bar_arrive(other, 256);  // (group 1's last one has no taker)
    if (u == ntl) break;

    // ---- softmax of tile u (under the other group's turn): m, α, p' → e4m3 ----
    if (act) {
      const int j0 = u * TN;
      if (!(wrl - wr0 == 15 && j0 + TN - 1 <= twf)) {  // not every key visible to all 16 rows: the causal mask
#pragma unroll
        for (int jn = 0; jn < NT; ++jn) {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int hr = e >> 1, j = j0 + 8 * jn + 2 * t4 + (e & 1);
            if (!((hr ? vB : vA) && j <= (hr ? tB : tA))) S[jn][e] = -INFINITY;
          }
        }
      }
      float mt[2] = {-INFINITY, -INFINITY}, msub[2], al[2];
#pragma unroll
      for (int jn = 0; jn < NT; ++jn) {
#pragma unroll
        for (int e = 0; e < 4; ++e) mt[e >> 1] = fmaxf(mt[e >> 1], S[jn][e]);
      }
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        mt[hr] = fmaxf(mt[hr], __shfl_xor_sync(0xffffffffu, mt[hr], 1));
        mt[hr] = fmaxf(mt[hr], __shfl_xor_sync(0xffffffffu, mt[hr], 2));
        const float mn = fmaxf(m[hr], __fmul_rn(mt[hr], cq[hr])), ms = mn == -INFINITY ? 0.f : mn;
        al[hr] = ex2a(m[hr] - ms);
        m[hr] = mn;
        msub[hr] = __fsub_rn(ms, kL448);
      }
      // O·α, L·α — skipped when every α of the warp is 1 (no row's max moved: ·1 is exact; P2912's shortcut)
      if (__any_sync(0xffffffffu, al[0] != 1.f || al[1] != 1.f)) {
#pragma unroll
        for (int x = 0; x < 8; ++x) {
#pragma unroll
          for (int e = 0; e < 4; ++e) O[x][0][e] *= al[e >> 1], O[x][1][e] *= al[e >> 1];
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) L[e] *= al[e >> 1];
      }
#pragma unroll
      for (int jn = 0; jn < NT; ++jn) {
#pragma unroll
        for (int e = 0; e < 4; ++e) S[jn][e] = ex2a(__fmaf_rn(S[jn][e], cq[e >> 1], -msub[e >> 1]));
      }
#pragma unroll
      for (int kb = 0; kb < 2; ++kb) {  // keys 32kb + {2t, 2t + 1, 2t + 8, 2t + 9} (+ 16 for a2 / a3)
        pa[kb][0] = fp8x4(S[4 * kb][0], S[4 * kb][1], S[4 * kb + 1][0], S[4 * kb + 1][1]);
        pa[kb][1] = fp8x4(S[4 * kb][2], S[4 * kb][3], S[4 * kb + 1][2], S[4 * kb + 1][3]);
        pa[kb][2] = fp8x4(S[4 * kb + 2][0], S[4 * kb + 2][1], S[4 * kb + 3][0], S[4 * kb + 3][1]);
        pa[kb][3] = fp8x4(S[4 * kb + 2][2], S[4 * kb + 2][3], S[4 * kb + 3][2], S[4 * kb + 3][3]);
      }
    }
    actp = act;

    // ---- the next tiles' rows (under the other group's turn; P2911's sliding-layer form) ----
    // K (group 0): tile u − 1 was read by both groups' turns ≤ u − 1. V (group 1): tile u − 1 was read by group 0's turn
    // u and by the group's own warps in turn u — the group barrier.
    if (grp == 1) bar_sync(3, 128);
    load(grp, u + 2);  // into the stage of tile u − 1
    gk::cp_commit();
    gk::cp_wait<1>();  // tile u + 1's pieces of this thread
  }
  gk::cp_wait<0>();

  // ---- out: y = bf16(O ⊘ l); this lane's d = 16dg + 4t … + 3 ----
#pragma unroll
  for (int hr = 0; hr < 2; ++hr) {
    const bool v = hr ? vB : vA;
    if (!v) continue;
    const int row = hr ? rowB : rowA, srow = r0 + row / kG, qh = g * kG + row % kG;
    const float l = L[2 * hr];
    bf16* yp = A.y + srow * A.ldy + qh * kHd + 4 * t4;
#pragma unroll
    for (int dg = 0; dg < 8; ++dg) {
      const float y0 = __fdiv_rn(O[dg][0][2 * hr], l), y1 = __fdiv_rn(O[dg][1][2 * hr], l);
      const float y2 = __fdiv_rn(O[dg][0][2 * hr + 1], l), y3 = __fdiv_rn(O[dg][1][2 * hr + 1], l);
      *reinterpret_cast<uint2*>(yp + 16 * dg) = make_uint2(pack_bf16x2(y0, y1), pack_bf16x2(y2, y3));
    }
  }
}

void launch(const CoreArgs& a, int grid, cudaStream_t s) {
  static bool set = false;
  if (!set) {
    CUDA_CHECK(cudaFuncSetAttribute(pf8_k, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    set = true;
  }
  pf8_k<<<grid, NW * 32, kSmem, s>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace pf8
