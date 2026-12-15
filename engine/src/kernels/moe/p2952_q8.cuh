// p2952_q8.cuh — prefill_8bit (a lossy model setting, not a patch; moe.h "prefill_8bit"): the prefill-kind routed up /
// down quarters with 8-bit weights and activations — fmt_exl3.cuh "8-bit forms", one template on the policy Q (Q8I int8:
// s8 × s8 → s32 and the zero-point term Z; Q8F fp8: e4m3 × e4m3 → f32, no Z) — in P2950's form (p2950_pf.cuh: the
// decoded tile as the MMA's A, 8-row groups of the item's pairs as B; here mma.m16n8k32). Included by moe.cu inside its
// anonymous namespace after p2950_pf.cuh (G, ExpArgs, cvt8, ldsm4, cp_*, pf2_at, pf2_pol, pf2_ldw, pf2_cp, dn_finish).
//   - CTA = (64-row item, 32·NW of the quarter's columns), warp w = 32 columns (one Grp pair of weight words, as k_pf2)
//   - per 128-k chunk (one Hadamard / scale block), per column tile n of the warp's two: the chunk's GPC weight groups
//     decoded by Q::grp into tile n's A fragments of the 4 k32 steps {T0.c0, T0.c1, T1.c0, T1.c1} (each tile decoded
//     once: k_pf2's decode count); then per pair of 8-row groups the 4 k32 MMAs from 0 (Q::mma0, Q::mma) and
//     F = Q::blk(F, s_row, acc) — the rule's per-block chain, F from +0, blocks in order. Registers: F 64 + the chunk's
//     weight words 16 + A 16 + acc 8 (≤ 128, no spills: decoding both tiles at once and holding the next chunk's words
//     beside the current ones spilled 144–216 B a thread)
//   - the weight words by k_pf2's loads (L2 evict_normal) into registers: chunk c + 1's issued right after this lane
//     decoded tile 1 of chunk c (the words' registers are free then); the operand by cp.async, 2 stages. (cp.async for
//     the weights, and pf2_cp's L2-hinted copy for the down's operand: ptxas folded the shared address into LDGSTS
//     [R + UR0 + imm], desc[UR1] with UR0 / UR1 never set — an illegal instruction on GB10, compute-sanitizer 12-09 — so
//     the down stages by cp16, no hint)
//   - up: the chunk's y rows staged (bf16, cp.async, ST stages, pf2_at's swizzle); then a phase between two barriers:
//     8 threads a row turn their 16 values into x = H128(y · suh_up) · 2^-3.5 with pf2_rot16's operations in fp32 (no
//     fp16 step), the row's amax by 3 shuffles, Q::scale, Q::pack4 → 16 bytes in q8_slot order into the 8-bit stage
//     [64][128 B] (16-B pieces XOR-swizzled by row: q8_at), s → sv[row]; int8: zr[row] += s · Σq (the row's thread
//     holding k 0 … 15, chunks in order: Z from +0)
//   - down: the operand's 128-byte blocks staged as they are (ST stages); every (row, block) s once (after the wait) into
//     a table [32 blocks][64 rows]; int8: Z = the row's 32 zs added in block order from +0 (one thread a row)
//   - epilogue: F through shared memory to rows (k_pf2's passes), y = Q::out(F, Z); up: up_finish's math in fp32 (H128,
//     · 2^-3.5 · svh_up, bf16, relu², bf16, · suh_down, H128, · 2^-3.5) → the 128-block's amax (warp), Q::pack4 of the
//     lane's 4 columns, the bytes of lanes l and l ^ 2 merged into two q8_slot storage words, s and (int8) zs = s · Σq →
//     the pair's piece (moe.h layouts); down: dn_finish unchanged (yq, the block squares)
// Rows outside the item / the member range: staged as zeros (q 0, s 0), never stored. wm: as k_pf2 (0 first, 1 before
// the operand, 2 at the end). a.raw (tests): y = Q::out(F, Z) stored fp32 by pair instead of the epilogue.
#pragma once

template <bool UP, int NW>
struct Q8Shape {
  static constexpr int ST = UP ? (NW == 8 ? 2 : 3) : 4;        // staged chunks (2 CTAs an SM at NW 8)
  static constexpr int kRow = UP ? 256 : 128;                   // staged bytes a row a chunk (bf16 y / 8-bit operand)
  static constexpr int kStage = 64 * kRow;
  static constexpr int kQ = ST * kStage;                        // up: the 8-bit stage [64][128 B]; down: s [32][64] fp32
  static constexpr int kSmem = kQ + 8192;
  static constexpr int ES = 32 * NW + 4;                        // epilogue row stride (fp32), over the stages
  static constexpr int RP = kSmem / (4 * ES) >= 32 ? 32 : 16;   // epilogue rows a pass
  static constexpr int NB = NW / 4;                             // 128-column blocks a row
};
// byte offset of (row, 16-B piece) in an 8-bit stage [64][128 B]: piece XOR (row & 7) (ldmatrix of 8 rows: no conflict)
__device__ __forceinline__ int q8_at(int row, int piece) { return row * 128 + ((piece ^ (row & 7)) << 4); }
// one row's 16 values k = 16 q … 16 q + 15 of a staged bf16 chunk → x = H128(y · suh) · 2^-3.5 in fp32 (pf2_rot16's
// operations without its fp16 step) → the row's 8-bit block: 16 bytes (storage word t = k 2t, 2t + 1, 2t + 8, 2t + 9) at
// piece q of row r of Q8s, s → sv[r], int8: zr[r] += s · Σq. st: store (r inside the staged rows).
template <class Q>
__device__ __forceinline__ void q8_rot16(const half* S, int r, const half* suh, int lane, unsigned char* Q8s, float* sv,
                                         float* zr, bool st) {
  const int q = lane & 7;
  float v[16];
  {
    float x[16];
    cvt8(*reinterpret_cast<const uint4*>(S + pf2_at(r, 16 * q)), *reinterpret_cast<float(*)[8]>(x));
    cvt8(*reinterpret_cast<const uint4*>(S + pf2_at(r, 16 * q + 8)), *reinterpret_cast<float(*)[8]>(x + 8));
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
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = __fmul_rn(v[i], kHad), amax = fmaxf(amax, fabsf(v[i]));
#pragma unroll
  for (int m = 1; m < 8; m <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
  float inv, s;
  Q::scale(amax, inv, s);
  int sum = 0;
  uint32_t w[4];
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    const float x4[4] = {v[2 * t], v[2 * t + 1], v[2 * t + 8], v[2 * t + 9]};
    w[t] = Q::pack4(x4, inv, sum);
  }
  if (st) *reinterpret_cast<uint4*>(Q8s + q8_at(r, q)) = make_uint4(w[0], w[1], w[2], w[3]);
  if constexpr (Q::kZ) {
#pragma unroll
    for (int m = 1; m < 8; m <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, m);
  }
  if (st && q == 0) {
    sv[r] = s;
    if constexpr (Q::kZ) zr[r] = __fadd_rn(zr[r], __fmul_rn(s, float(sum)));
  }
}

// the up's epilogue of one row's 128-column block blk (lane: columns 4·lane + j) in an 8-bit form: up_finish's math in
// fp32 to x, the block's amax, the bytes (lane l's 4 columns are storage bytes {0, 1, 4, 5} + … of its 16-group: merged
// with lane l ^ 2's into words 2·(l & 1) + (l & 3) / 2), s and (int8) zs into the pair's piece pc (moe.h)
template <class Q>
__device__ __forceinline__ void q8_up_finish(float (&v)[4], int lane, const half* svu, const half* sud,
                                             unsigned char* pc, int blk) {
  fwht128(v, lane);
  float su[4], sd[4], x[4];
  load4(svu + 4 * lane, su);
  load4(sud + 4 * lane, sd);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float u = bf16r(__fmul_rn(__fmul_rn(v[j], kHad), su[j]));
    const float r = u > 0.f ? u : 0.f;
    x[j] = __fmul_rn(bf16r(__fmul_rn(r, r)), sd[j]);
  }
  fwht128(x, lane);
  float amax = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) x[j] = __fmul_rn(x[j], kHad), amax = fmaxf(amax, fabsf(x[j]));
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
  float inv, s;
  Q::scale(amax, inv, s);
  int sum = 0;
  const uint32_t P = Q::pack4(x, inv, sum);  // bytes = columns 4·lane + 0 … 3
  const uint32_t O = __shfl_xor_sync(0xffffffffu, P, 2);
  const int u = lane & 3;
  const uint32_t wd = u < 2 ? __byte_perm(P, O, 0x5410) : __byte_perm(O, P, 0x7632);
  *reinterpret_cast<uint32_t*>(pc + blk * 128 + 16 * (lane >> 2) + 4 * (((u & 1) << 1) | (u >> 1))) = wd;
  if constexpr (Q::kZ) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, m);
  }
  if (lane == 0) {
    reinterpret_cast<float*>(pc + 1024)[blk] = s;
    if constexpr (Q::kZ) reinterpret_cast<float*>(pc + 1056)[blk] = __fmul_rn(s, float(sum));
  }
}

// k_q8 / k_q8_mix (moe.h mixed widths; half-integer K through fmt_exl3.cuh tile_dec8): the preamble (wm 0's wait, the
// item, PART's skip), then q8_run's body at the expert's K2 (wb: its packed quarter; smem: the stages; sm: the static rows)
struct __align__(16) Q8Sm {
  int rm[64], rp[64];
  long long ra[64];
  float sv[64];  // (16-byte aligned: float2 reads)
  float zr[64];
};
template <class Q, int K2, bool UP, bool PART, int NW>
__device__ __forceinline__ void q8_run(const ExpArgs& a, const int2 mr, const bf16* __restrict__ y, const int wm,
                                   const int4 it, const uint32_t* wb, unsigned char* smem, Q8Sm& sm) {
  using GG = G<K2>;
  using SH = Q8Shape<UP, NW>;
  using Acc = typename Q::Acc;
  constexpr int KT = GG::KT, GPC = 8 / KT, kC = (UP ? H : I) / 128, ST = SH::ST, NT = NW * 32;
  constexpr int PC = Q::kZ ? 1088 : 1056;                           // a pair's rank piece (moe_q8_piece)
  constexpr long long RS = PART ? PC : 8LL * PC;                    // down: from one rank's piece to the next
  constexpr size_t kStride = size_t((UP ? IQ : HQ) / 32) * GG::kGW;  // words a group row (kg)
  static_assert(PC % 16 == 0 && 4 * SH::ES * SH::RP <= SH::kSmem, "q8 layout");
  unsigned char* Ys = smem;
  unsigned char* Q8s = smem + SH::kQ;
  float* ey = reinterpret_cast<float*>(smem);
  int* rm = sm.rm;
  int* rp = sm.rp;
  long long* ra = sm.ra;
  float* sv = sm.sv;
  float* zr = sm.zr;
  const int e = it.x, nb = blockIdx.x;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, t = lane & 3, g = lane >> 2;
  const uint64_t pol = pf2_pol();
  const uint32_t* wg = wb + size_t(nb * NW + warp) * GG::kGW + 4 * GG::hold(lane);
  uint4 wr[GPC];  // the chunk's weight words (chunk c + 1's loaded once tile 1 of chunk c is decoded)
#pragma unroll
  for (int q = 0; q < GPC; ++q) wr[q] = pf2_ldw(wg + size_t(q) * kStride, pol);
  if (threadIdx.x < 64) {
    int m = (int)threadIdx.x < it.z ? it.y + (int)threadIdx.x : -1;
    if constexpr (PART)
      if (m < mr.x || m >= mr.y) m = -1;
    const int p = m >= 0 ? a.members[m] : 0;
    long long o = 0;
    if (m >= 0) {
      if constexpr (UP) o = (long long)(p >> 3) * H * 2;  // the pair's token row of y (bytes)
      else if constexpr (PART) o = (long long)m * 4 * PC;
      else o = (long long)(p >> 3) * 32 * PC + (p & 7) * PC;
    }
    rm[threadIdx.x] = m, rp[threadIdx.x] = p, ra[threadIdx.x] = o, zr[threadIdx.x] = 0.f;
  }
  if (wm == 1) pdl_wait();
  pdl_trigger();
  __syncthreads();
  const int ng = (it.z + 7) >> 3, nr = 8 * ng;  // 8-row groups, staged rows
  const unsigned char* A0 = UP ? reinterpret_cast<const unsigned char*>(y) : a.xg8;
  auto stage = [&](int c, int buf) {
    unsigned char* S = Ys + buf * SH::kStage;
    if constexpr (UP) {  // nr rows × 16 pieces of 16 B (bf16), pf2_at's swizzle
#pragma unroll
      for (int q = 0; q < 64 * 16 / NT; ++q) {
        const int s = q * NT + threadIdx.x, r = s >> 4, seg = s & 15;
        if (r < nr) pf2_cp(S + 2 * pf2_at(r, seg * 8), A0 + ra[r] + c * 256 + seg * 16, rm[r] >= 0, pol);
      }
    } else {  // nr rows × 8 pieces of 16 B: block c = rank piece c / 8, its block c % 8
      const long long kc = (c >> 3) * RS + (c & 7) * 128;
#pragma unroll
      for (int q = 0; q < 64 * 8 / NT; ++q) {
        const int s = q * NT + threadIdx.x, r = s >> 3, seg = s & 7;
        if (r < nr) cp16(S + q8_at(r, seg), A0 + ra[r] + kc + seg * 16, rm[r] >= 0);  // (no L2 hint: see below)
      }
    }
    cp_commit();
  };
  if constexpr (!UP) {  // s of every (row, block) → [32 blocks][64 rows]; Z (int8): one thread a row, blocks in order
    float* sd = reinterpret_cast<float*>(Q8s);
    for (int i = threadIdx.x; i < nr * 4; i += NT) {
      const int r = i >> 2, pc = i & 3;
      float4 s0 = make_float4(0.f, 0.f, 0.f, 0.f), s1 = s0;
      if (rm[r] >= 0) {
        const float4* src = reinterpret_cast<const float4*>(A0 + ra[r] + pc * RS + 1024);
        s0 = src[0], s1 = src[1];
      }
      const float sb[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
      for (int j = 0; j < 8; ++j) sd[(pc * 8 + j) * 64 + r] = sb[j];
    }
    if constexpr (Q::kZ) {
      if ((int)threadIdx.x < nr && rm[threadIdx.x] >= 0) {
        float z = 0.f;
#pragma unroll
        for (int pc = 0; pc < 4; ++pc) {
          const float4* src = reinterpret_cast<const float4*>(A0 + ra[threadIdx.x] + pc * RS + 1056);
          const float4 z0 = src[0], z1 = src[1];
          const float zb[8] = {z0.x, z0.y, z0.z, z0.w, z1.x, z1.y, z1.z, z1.w};
#pragma unroll
          for (int j = 0; j < 8; ++j) z = __fadd_rn(z, zb[j]);
        }
        zr[threadIdx.x] = z;
      }
    }
  }
  // the up: this warp's rows of chunk c (NW 16: rows 4w … 4w + 3; NW 8: 4w … and 32 + 4w …), 8 threads a row
  auto quant = [&](int c) {
    const half* S = reinterpret_cast<const half*>(Ys + (c % ST) * SH::kStage);
    const half* suh = a.W.suh_u + size_t(e) * H + c * 128;
#pragma unroll
    for (int h = 0; h < 64 / (NT / 8); ++h) {
      const int r = h * (NT / 8) + (threadIdx.x >> 3);
      if (h * (NT / 8) + warp * 4 < nr) q8_rot16<Q>(S, r, suh, lane, Q8s, sv, zr, r < nr);
    }
  };
  float F[8][2][4] = {};  // [row group][column tile][4]
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    if (s < kC) stage(s, s);
    else cp_commit();
  }
  for (int c = 0; c < kC; ++c) {
    cp_wait<ST - 2>();  // chunk c landed
    __syncthreads();    // visible to all; every warp done with chunk c − 1's buffers
    if (c + ST - 1 < kC) stage(c + ST - 1, (c + ST - 1) % ST);
    else cp_commit();
    if constexpr (UP) {  // chunk c's rows → the 8-bit stage, then a barrier before its MMAs
      quant(c);
      __syncthreads();
    }
    const unsigned char* Sq = UP ? Q8s : Ys + (c % ST) * SH::kStage;
    const float* scl = UP ? sv : reinterpret_cast<const float*>(Q8s) + c * 64;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      uint32_t A[4][4];  // tile n's A fragments by k32 step: {T0.c0, T0.c1, T1.c0, T1.c1}
#pragma unroll
      for (int q = 0; q < GPC; ++q) {
#pragma unroll
        for (int kk = 0; kk < KT; ++kk) {
          const int i = q * KT + kk, j = i >> 1, h = i & 1;  // k tile i of the chunk: k32 step j, T0 / T1
          Q::template grp<K2>(wr[q], kk, n, lane, A[j][2 * h], A[j][2 * h + 1]);
        }
        if (n == 1 && c + 1 < kC) wr[q] = pf2_ldw(wg + size_t((c + 1) * GPC + q) * kStride, pol);
      }
#pragma unroll
      for (int gp = 0; gp < 4; ++gp) {
        if (2 * gp >= ng) break;
        const bool two = 2 * gp + 1 < ng;
        Acc acc[2][4];
        const int row = 16 * gp + (lane & 7) + ((lane >> 4) << 3);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t bx[4];
          ldsm4(bx, reinterpret_cast<const half*>(Sq + q8_at(row, 2 * j + ((lane >> 3) & 1))));
          const uint32_t b0[2] = {bx[0], bx[1]}, b1[2] = {bx[2], bx[3]};
          if (j == 0) {
            Q::mma0(acc[0], A[0], b0);
            if (two) Q::mma0(acc[1], A[0], b1);
          } else {
            Q::mma(acc[0], A[j], b0);
            if (two) Q::mma(acc[1], A[j], b1);
          }
        }
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          if (hh && !two) break;
          const int rg = 2 * gp + hh;
          const float2 s2 = *reinterpret_cast<const float2*>(scl + 8 * rg + 2 * t);  // rows 2t, 2t + 1 of the group
          F[rg][n][0] = Q::blk(F[rg][n][0], s2.x, acc[hh][0]);
          F[rg][n][1] = Q::blk(F[rg][n][1], s2.y, acc[hh][1]);
          F[rg][n][2] = Q::blk(F[rg][n][2], s2.x, acc[hh][2]);
          F[rg][n][3] = Q::blk(F[rg][n][3], s2.y, acc[hh][3]);
        }
      }
    }
  }
  cp_wait<0>();
  // epilogue: passes of RP rows through ey [RP][ES] fp32 (the stages' memory), y = Q::out(F, Z), the finish per row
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
        const float(&d)[4] = F[hf * (RP / 8) + q][n];
        ey[row * ES + col] = d[0], ey[(row + 1) * ES + col] = d[1];
        ey[row * ES + col + 8] = d[2], ey[(row + 1) * ES + col + 8] = d[3];
      }
    __syncthreads();
    for (int j = warp; j < RP * SH::NB; j += NW) {
      const int r = j / SH::NB, b = j % SH::NB, row = hf * RP + r;
      if (row >= it.z || rm[row] < 0) continue;
      const float Z = Q::kZ ? zr[row] : 0.f;
      float v[4];
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) v[jj] = Q::out(ey[r * ES + b * 128 + 4 * lane + jj], Z);
      const int col = nb * 32 * NW + b * 128, p = rp[row];
      if (a.raw) {  // tests: y before the output transform, by pair
        float* o = a.raw + size_t(p) * (UP ? IQ : HQ) + col + 4 * lane;
        *reinterpret_cast<float4*>(o) = make_float4(v[0], v[1], v[2], v[3]);
        continue;
      }
      if constexpr (UP) {
        unsigned char* pc = a.xq8 + (PART ? (long long)rm[row] * a.ldq8 : (long long)(p >> 3) * a.ldq8 + (p & 7) * PC);
        q8_up_finish<Q>(v, lane, a.W.svh_u + size_t(e) * IQ + col, a.W.suh_d + size_t(e) * IQ + col, pc, col >> 7);
      } else {
        dn_finish(v, lane, a.W.svh_d + size_t(e) * HQ + col, a.yq + size_t(p) * HQ + col,
                  a.bsq + size_t(p) * kNBQ + col / 128);
      }
    }
  }
  if (wm == 2) pdl_wait();
}
template <class Q, int K2, bool UP, bool PART, int NW>
__global__ void __launch_bounds__(NW * 32, NW == 8 ? 2 : 1)
    k_q8(const ExpArgs a, const int2 mr, const bf16* __restrict__ y, const int wm) {
  extern __shared__ __align__(128) unsigned char smem[];
  __shared__ Q8Sm sm;
  if (wm == 0) pdl_wait();
  if ((int)blockIdx.y >= a.info[0]) return;
  const int4 it = a.items[blockIdx.y];
  if constexpr (PART)
    if (it.y + it.z <= mr.x || it.y >= mr.y) return;
  q8_run<Q, K2, UP, PART, NW>(a, mr, y, wm, it, Mat<UP>::template w<K2>(a.W, it.x), smem, sm);
}
template <class Q, bool UP, bool PART, int NW>
__global__ void __launch_bounds__(NW * 32, NW == 8 ? 2 : 1)
    k_q8_mix(const ExpArgs a, const int2 mr, const bf16* __restrict__ y, const int wm) {
  extern __shared__ __align__(128) unsigned char smem[];
  __shared__ Q8Sm sm;
  if (wm == 0) pdl_wait();
  if ((int)blockIdx.y >= a.info[0]) return;
  const int4 it = a.items[blockIdx.y];
  if constexpr (PART)
    if (it.y + it.z <= mr.x || it.y >= mr.y) return;
  const uint2 x = Mat<UP>::ent(a.W, it.x);
  const uint32_t* wb = Mat<UP>::wmix(a.W, x);
  with_k2(int(x.y),
          [&](auto k) { q8_run<Q, decltype(k)::value, UP, PART, NW>(a, mr, y, wm, it, wb, smem, sm); });
}
