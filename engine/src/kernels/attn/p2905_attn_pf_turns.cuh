// p2905_attn_pf_turns.cuh — P2905 attn_pf_turns: the prefill-kind attention core (attn.cu core_k<8, 64, KF, true, …>) as
// two groups of 4 warps taking turns on the tensor cores (Inkling's P2905, HY4 P2021's schedule; here without the
// relative bias, gate and sink). Included by attn.cu inside its anonymous namespace (CoreArgs, the constants, helpers),
// selected by patch::on(attn_pf_turns).
//
// Bitwise contract — every output element is the base's: the same item (row tile of 128 (token, head) rows, KV head),
// the same 64-key tiles ta … tb with the same zero-filled keys, each warp's 16 rows with the same q fragments, the same
// QK chain (k-steps in order), masked scores, online softmax, bf16(P)·V chain and final y. Scheduling only:
//  - group 0 = warps 0–3 (the item's rows 0–63), group 1 = warps 4–7 (rows 64–127): one warp of each on every SM
//    sub-partition; per tile the tensor-core turns G0 QK, G1 QK, G0 P·V, G1 P·V (named barriers 1 | 2), so each
//    group's softmax runs under the other group's MMAs (the base: 8 warps in step between __syncthreads, the tensor
//    cores idle during the softmax and the e4m3 conversion)
//  - group 0 loads the tiles' K rows, group 1 the V rows (cp.async, two tiles ahead); sliding layers (bf16 rows): the
//    stages are read in place; full layers (e4m3): each thread converts exactly the pieces it loaded (no barrier on the
//    raw stages), K of tile i + 1 by G0 under G1's P·V of tile i, V of tile i + 1 by G1 under G0's QK of tile i + 1
#pragma once

namespace p2905 {

__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive(int id, int n) {
  asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory");
}

constexpr int NW = 8, TN = 64, NT = TN / 8, KT = TN / 16, RT = NW * 16;
constexpr int kTile = TN * 256;  // a tile's bf16 K (or V): 64 rows of 16 swizzled 16-B chunks

// stages K0 K1 V0 V1 (sliding: the bf16 tiles themselves; full: raw e4m3 rows), then (full) the converted K ‖ V
template <int KF>
struct Smem {
  static constexpr bool SL = KF == kRowBf;
  static constexpr int kRaw = SL ? kTile : TN * 128;
  static constexpr int kConv = 4 * kRaw;
  static constexpr int bytes = kConv + (SL ? 0 : 2 * kTile);  // 65,536 both
};

template <int KF>
__global__ void __launch_bounds__(NW * 32, 1) turns_k(CoreArgs A) {
  using SM = Smem<KF>;
  constexpr bool SL = SM::SL;
  constexpr int RB = SL ? kAttnRowSlid : kAttnRowFull, HB = SL ? 256 : 128;
  extern __shared__ __align__(128) uint8_t sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, t4 = lane & 3;
  const int grp = warp >> 2, gt = tid & 127;
  const int me = 1 + grp, other = 2 - grp;  // named barriers: this group's turn, the other group's turn
  const AttnRows& R = A.R;
  constexpr bool local = SL;
  const int pv = A.pv;

  // ---- the item (the base's prefill-kind order: one a CTA, the longest row tiles first) ----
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
  const int Pf = p0 + RT0 / kG, Pl = p0 + (RTe - 1) / kG;
  const int lo = local ? max(0, Pf - (kAttnWindow - 1)) : 0, hi = Pl;
  const int ta = lo / TN, tb = hi / TN, ntl = tb - ta + 1;

  // ---- this warp's rows (the base's) ----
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

  auto stage = [&](int isv, int i) { return sm + (2 * isv + (i & 1)) * SM::kRaw; };
  // tile ta + i's K (isv 0, group 0) or V (isv 1, group 1) rows of KV head g → stage i & 1 (the base's addresses and
  // zero fill for keys outside [lo, hi]); this thread's 16-B pieces p = gt + 128k (HB / 16 a key)
  auto load = [&](int isv, int i) {
    if (i >= ntl) return;
    const int j0 = (ta + i) * TN;
    uint8_t* base = stage(isv, i);
    const PageView& P = A.kv.pages;
    const bool pa = (pv & 8) && !local && P.page_rows >= TN;
    const uint8_t *pg0 = nullptr, *pg1 = nullptr;
    int off0 = 0, prw = 0;
    if (pa) {  // the tile's keys lie on page j0 / page_rows and maybe the next one (P2902's lookup)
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
      if (!local) return P.at(slot, j);
      return static_cast<const uint8_t*>(A.kv.ring + slot * A.kv.ring_stride + (long long)(j % kAttnRing) * RB);
    };
    constexpr int PPH = HB / 16;
#pragma unroll
    for (int k = 0; k < TN * PPH / 128; ++k) {
      const int p = gt + 128 * k, key = p / PPH, c16 = p % PPH, j = j0 + key;
      const bool ok = j >= lo && j <= hi;
      const uint8_t* src = ok ? rowp(key) + (isv ? 2 * HB : 0) + g * HB + c16 * 16 : reinterpret_cast<const uint8_t*>(A.q);
      gk::cp16(SL ? base + key * 256 + ((c16 ^ (key & 7)) << 4) : base + key * 128 + c16 * 16, src, ok);
    }
  };
  // full layers: the pieces this thread loaded of tile i (stage i & 1) → bf16, the base's swizzled rows (exact)
  auto convert = [&](int isv, int i) {
    if (SL || i >= ntl) return;
    const uint8_t* src = stage(isv, i);
    uint8_t* dstb = sm + SM::kConv + isv * kTile;
#pragma unroll
    for (int k = 0; k < TN * 8 / 128; ++k) {
      const int p = gt + 128 * k, key = p >> 3, c16 = p & 7;
      const uint4 v = *reinterpret_cast<const uint4*>(src + key * 128 + c16 * 16);
      const uint2 a = fp8x4_bf16(v.x), bq = fp8x4_bf16(v.y), cq = fp8x4_bf16(v.z), dq = fp8x4_bf16(v.w);
      uint8_t* row = dstb + key * 256;
      *reinterpret_cast<uint4*>(row + (((2 * c16) ^ (key & 7)) << 4)) = make_uint4(a.x, a.y, bq.x, bq.y);
      *reinterpret_cast<uint4*>(row + (((2 * c16 + 1) ^ (key & 7)) << 4)) = make_uint4(cq.x, cq.y, dq.x, dq.y);
    }
  };

  load(grp, 0);
  gk::cp_commit();
  load(grp, 1);
  gk::cp_commit();
  if (grp == 1) bar_arrive(1, 256);  // group 0 takes the first turn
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
  gk::cp_wait<1>();  // tile 0's pieces of this thread
  if constexpr (!SL) {
    convert(grp, 0);
    load(grp, 2);  // into stage 0: its pieces read just now by this thread
    gk::cp_commit();
  }

  for (int i = 0; i < ntl; ++i) {
    const int j0 = (ta + i) * TN;
    const uint8_t* Kb = SL ? stage(0, i) : sm + SM::kConv;
    const uint8_t* Vb = SL ? stage(1, i) : sm + SM::kConv + kTile;
    // a tile where none of the warp's rows sees a key is an exact no-op (the base skips it): the turns only
    const bool act = wact && j0 <= twl && (!local || j0 + TN - 1 >= twf - (kAttnWindow - 1));

    // ---- this group's turn: S = q · kᵀ (16 rows × 64 keys, k-steps in order) ----
    float S[NT][4];
#pragma unroll
    for (int j = 0; j < NT; ++j) S[j][0] = S[j][1] = S[j][2] = S[j][3] = 0.f;
    uint32_t pfr[KT][4];
    bar_sync(me, 256);
    if (act) {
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
    }
    bar_arrive(other, 256);

    // ---- softmax (under the other group's MMAs) ----
    if (act) {
      float mt[2] = {-INFINITY, -INFINITY};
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
      for (int x = 0; x < 16; ++x) {
        O[x][0] *= alpha[0], O[x][1] *= alpha[0], O[x][2] *= alpha[1], O[x][3] *= alpha[1];
      }
#pragma unroll
      for (int kk = 0; kk < KT; ++kk) {
        pfr[kk][0] = pack_bf16x2(S[2 * kk][0], S[2 * kk][1]), pfr[kk][1] = pack_bf16x2(S[2 * kk][2], S[2 * kk][3]);
        pfr[kk][2] = pack_bf16x2(S[2 * kk + 1][0], S[2 * kk + 1][1]);
        pfr[kk][3] = pack_bf16x2(S[2 * kk + 1][2], S[2 * kk + 1][3]);
      }
    }

    // ---- this group's turn: O += bf16(P) · V ----
    bar_sync(me, 256);
    if (act) {
#pragma unroll
      for (int kk = 0; kk < KT; ++kk) {
#pragma unroll
        for (int np = 0; np < 8; ++np) {
          const int mi = lane >> 3, key = 16 * kk + 8 * (mi & 1) + (lane & 7), dc = 2 * np + (mi >> 1);
          uint32_t b0, b1, b2, b3;
          ldsm_x4_t(b0, b1, b2, b3, Vb + key * 256 + ((dc ^ (key & 7)) << 4));
          gk::mma_bf16(O[2 * np], pfr[kk][0], pfr[kk][1], pfr[kk][2], pfr[kk][3], b0, b1);
          gk::mma_bf16(O[2 * np + 1], pfr[kk][0], pfr[kk][1], pfr[kk][2], pfr[kk][3], b2, b3);
        }
      }
    }
    if (grp == 0 || i + 1 < ntl) bar_arrive(other, 256);  // (group 1's last one has no taker)

    // ---- the next tiles' operands (under the other group's turn) ----
    // K (group 0): tile i was read by both groups' QK (group 1's before this group's P·V turn). V (group 1): tile i was
    // read by group 0's P·V (before this turn) and by the group's own warps — the group barrier.
    if (grp == 1) bar_sync(3, 128);
    if constexpr (SL) {
      load(grp, i + 2);  // into stage i & 1 (tile i read by both groups, above)
      gk::cp_commit();
      gk::cp_wait<1>();  // tile i + 1's pieces of this thread
    } else {
      gk::cp_wait<1>();  // tile i + 1's pieces of this thread (tile i + 2's may be in flight)
      convert(grp, i + 1);
      load(grp, i + 3);  // into stage (i + 1) & 1: its pieces read just now by this thread
      gk::cp_commit();
    }
  }
  gk::cp_wait<0>();

  // ---- out: the final y (the base's arithmetic) ----
#pragma unroll
  for (int hr = 0; hr < 2; ++hr) {
    const bool v = hr ? vB : vA;
    if (!v) continue;
    const int row = hr ? rowB : rowA, srow = r0 + row / kG, qh = g * kG + row % kG;
    bf16* yp = A.y + srow * A.ldy + qh * kHd;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      const float y0 = __fdiv_rn(O[dt][2 * hr], l[hr]), y1 = __fdiv_rn(O[dt][2 * hr + 1], l[hr]);
      *reinterpret_cast<uint32_t*>(yp + 8 * dt + 2 * t4) = pack_bf16x2(y0, y1);
    }
  }
}

template <int KF>
void launch(const CoreArgs& a, int grid, cudaStream_t s) {
  constexpr int smem = Smem<KF>::bytes;
  static bool set = false;
  if (!set) {
    CUDA_CHECK(cudaFuncSetAttribute(turns_k<KF>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    set = true;
  }
  turns_k<KF><<<grid, NW * 32, smem, s>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace p2905
