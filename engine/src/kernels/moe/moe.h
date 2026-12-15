// moe.h — Ergo MoE on this rank (TP4, "quarter split", brief s2): router + top-8 (replicated), and this rank's output
// quarter of EVERY routed expert and of the shared expert, with the per-expert output RMSNorm completed by one small
// fp32 all-reduce of partial sums of squares (docs/model.md § MoE; vLLM post_expert_norm.py finalize; transformers
// models/ergo modeling_ergo.py ErgoTopkRouter / ErgoExperts / ErgoExpertNorm / ErgoSharedExpert / ErgoMoE).
//
// Placement (rank r of 4; tensor table rules in moe-api.md): every rank holds, of every routed expert e (all 256), the
// up projection's output columns [1024 r, +1024) (its intermediate quarter) and the down projection's output columns
// [2048 r, +2048) (its hidden quarter, full 4096 input); of the shared expert the up's output columns [2048 r, +2048)
// and the down's output columns [2048 r, +2048) (full 8192 input). Every rank computes every (row, slot) pair: the bytes
// a rank reads are a quarter of each distinct expert hit — the same on every rank (no EP wait).
//
// A layer on each rank, in order (Q = 1024, P = 8 T pairs, pair p = 8 t + k; [·]_r = rank r's quarter):
//   1 moe_route         ℓ, s, ids, w (bits as before, the same on every rank) + the plan: all P pairs grouped by expert
//   2 moe_up            xq[t][k][0..1024) = fp16(H128([a]_r · suh_down[e][1024 r …]) · 2^-3.5)   (the down operand)
//     moe_shared_up     saq[t] = bf16(relu(bf16(y @ [shared_up]_r))²)                               [T, 2048]
//   3 AG (model)        xq → xg [T][4][8][1024] fp16, saq → sa [T, 8192] bf16                       (moe-api.md)
//   4 moe_down          yq[p] = bf16(H128(xg[p] @ [W'_down[e]]_r) · 2^-3.5 · [svh_down[e]]_r)   [P, 2048] (scratch),
//                       S_{p,b} = Σ of the 128 squares of yq[p]'s block b (b = 0 … 15)
//     moe_shared_down   sd[t] = bf16(sa[t] @ [shared_down]_r)                                       [T, 2048]
//   5 moe_ss            ss[t][k] = Σ_b S_{p,b} (fixed tree), ss[t][8] = Σ sd[t]² (fixed tree)   [T][12] fp32
//   6 AR fp32 (model)   ss = ((ss_0 + ss_1) + ss_2) + ss_3 (the ring's rank order, fp32 kept)
//   7 moe_combine       out[t] = bf16(R + S) on this rank's 2048 columns                            [T, 2048]
//   8 AG (model)        out → [T, 8192] → ffn_gate (post_ffn_norm, residual gate: the dense layer's path)
//
//   router   ℓ[t][e] = L0 + L1 (fp32), L_h = Σ_{k ∈ [4096 h, 4096 h + 4096)} fp32(x[t][k]) · fp32(W_r[e][k])  (bf16 × bf16:
//            every product exact in fp32 — the official ErgoLinearWithFP32Output bf16 GEMM with fp32 out). Fixed order:
//            lane c of a warp sums k = 4096 h + 256 i + 8 c + j (i = 0..15, j = 0..7 ascending) by fmaf from 0, the 32 lane
//            partials by xor-butterfly 16, 8, 4, 2, 1 (out = own + other); then ℓ = L0 + L1. Same bits at any T, either kind.
//            vLLM's rule (docs/model.md § MoE; vllm csrc/moe/topk_softmax_kernels.cu, sigmoid scoring, renormalize):
//            s = div_rn(1, 1 + __expf(−ℓ)) (fp32; NaN / Inf → 0); choice = s + router_bias (fp32); slots = the 8 largest
//            choices, descending, equal choices → the lower expert id (moe_common topk_strided<8, 8>); Σ = the 8
//            selected s (unbiased) added in slot order from 0 (fp32);
//            w_k = s_k · div_rn(2.8284271247461903f, Σ > 0 ? Σ : 1)   (fp32, not rounded; no epsilon)
//   experts  per pair (t, k), e = ids[t][k] (EXL3 mul1, A16; kernels/expert/fmt_exl3.cuh), on rank r:
//            xh  = fp16(H128(x[t] · suh_up[e]) · 2^-3.5)                         (suh_up whole: every rank rotates x)
//            u   = bf16(H128(xh @ W'_up[e][:, 1024 r …]) · 2^-3.5 · svh_up[e][1024 r …])        [1024]
//            a   = bf16(relu(u)²)                                                (ACT2FN relu2 in bf16)
//            xq  = fp16(H128(a · suh_down[e][1024 r …]) · 2^-3.5)                (128-blocks never cross a quarter)
//            — after the AG every rank has the whole down operand xd = [xq_0 | xq_1 | xq_2 | xq_3] (4096) —
//            yq  = bf16(H128(xd @ W'_down[e][:, 2048 r …]) · 2^-3.5 · svh_down[e][2048 r …])     [2048]
//            S_b = the 128 squares of yq's block b: lane fmaf chain over its 4 values from y0², then the xor tree 16 … 1
//            ss  = Σ over the 4 ranks (AR, rank order) of Σ_{b=0..15} S_b (lane b < 16 holds S_b, xor tree 16 … 1)
//            v_k = bf16((yq · rsqrtf(ss · 2^-13 + 1e-12)) · enorm[e][2048 r …])   (ErgoExpertNorm: rms_norm fp32, × scale)
//            R   = bf16(acc), acc = fmaf(v_k, w_k, acc) over k = 0 … 7 from 0      (post_expert_norm finalize: fp32 sum
//                  in slot order, the Triton contraction acc += z·w — tools/ref/ergo_ref.py e.)
//   shared   sd = bf16(sa @ [shared_down]_r) (dense library); ss_s = Σ_r of thread j's fmaf chain over sd[8 j + i]
//            (i = 0..7), the xor tree a warp, warps 0..7 in order; S = bf16((sd · rsqrtf(ss_s · 2^-13 + 1e-12)) · snorm_r)
//   out      bf16(R + S)                                                         (routed + shared in bf16)
// Every (pair, 16×16 output tile) is one MMA chain: acc = 0; for kt = 0 … K/16 − 1 ascending: acc = mma(A_kt, B_kt, acc)
// — the same in the decode and prefill kernels, whatever T, the other rows or the step kind: rows are bitwise batch
// invariant and a prefill row == the same row decoded. Grouping by expert is an integer counting sort.
// Numerics vs the EP base: the Σ y² order (per rank quarter, then the AR's rank order) and the routed sum (now the
// official finalize over all 8 slots on one rank, fmaf, one bf16 rounding) — a new base, deterministic.
//
// Kernel ladder (docs/ladder.md) — Family: MoE experts + routing  Format: EXL3 mul1 (up K 2 / 3 / 4, down K 3 / 4 a
// layer; or K 2 / 2.5 / 3 / 3.5 / 4 an expert — "mixed widths" below), A16
// Regimes: decode ≤ 16 | mid 17–128 (the dec kind: 16-row items, operands from L2) | prefill > 128 (64-row items staged
// by cp.async) | long ctx n/a.
// Mixed widths (a pack whose experts differ in width inside a layer: quantization_config.widths expert_up[L][e] /
// expert_down[L][e], half-integer K 2.5 / 3.5 among them): every kernel family has a _mix form — ONE launch a layer side
// as before; a CTA works on one item = one expert, so it reads that expert's (offset, k2) from MoeW::eu / ed and runs the
// same templated body as the one-width kernel at that width (a CTA-uniform switch; registers / shared memory = the
// largest width's). Per pair the chains, epilogues and bits are those of the one-width kernel at the expert's width (the
// decoded W' under the base's chains). A layer side whose experts share one width the one-width kernels take (up 2 / 3
// / 4, down 3 / 4 — every layer of the HBP 2.90 pack) runs the one-width kernels as before (moe_load decides).
//   - kind flag dec from the model (decode / verify / draft: true, T ≤ 128; prompt chunk: false); T picks tiles only
//   - PDL entry everywhere: the router requests its weights before griddepcontrol.wait, the up / down kernels their item
//     and first weight groups (the plan finished ≥ 2 launches back); x / xh / xg / yq / ss read after it
//   - workspaces (MoeScratch) reserved at load per concurrent stream, sized by rows only (never by patch state)
//   - graph-capturable: no host sync, no allocation; the plan and the counts are device-side
//   - router on a side stream (P757, the frame) beside moe_shared_up; join before moe_up
// Patches (P2950–2959 this family's): P2950 moe_pf_swap — the prefill kind's up / down kernels (p2950_pf.cuh: the
// decoded tile as the MMA's A, 8-row groups of pairs as B, the up's rotation on the staged y rows; same chains, same
// bits; also for P4500's member ranges). The model's P4500 moe_pf_ag calls the member-range entries below.
// Setting (not a patch): prefill_8bit — the prefill kind's up / down with 8-bit weights and activations (p2952_q8.cuh,
// "prefill_8bit" below; lossy, other bits), the down operand and its all-gather as 8-bit pieces.
#pragma once
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/common.h"
#include "core/weights.h"
#include "kernels/exl3/exl3_dense.h"
#include "kernels/moe/widths.h"

namespace PLUS_NS {

constexpr int kMoeH = 8192;                  // hidden
constexpr int kMoeE = 256;                   // routed experts (all on every rank)
constexpr int kMoeTopK = 8;
constexpr int kMoeI = 4096;                  // routed expert intermediate
constexpr int kMoeWorld = 4;                 // ranks
constexpr int kMoeIQ = kMoeI / kMoeWorld;    // 1024: a rank's intermediate quarter (up output columns)
constexpr int kMoeHQ = kMoeH / kMoeWorld;    // 2048: a rank's hidden quarter (down output columns, MoE output columns)
constexpr int kMoeSI = 8192;                 // shared intermediate
constexpr int kMoeSIQ = kMoeSI / kMoeWorld;  // 2048: the shared up's output columns a rank
constexpr int kMoeDecMax = 128;              // dec kind: rows a call
constexpr float kMoeScale = 2.8284271247461903f;  // moe_routed_scaling_factor as fp32 (the tensor op's scalar)
constexpr float kMoeEps = 1e-12f;            // rms_norm_eps
// Buffer layouts the model allocates (moe-api.md):
//   xq  fp16 [T][kMoeXq]  a token's row = its 8 pairs' quarters, pair (t, k) at xq + t·ldq + k·1024 (ldq ≥ kMoeXq)
//   xg  fp16 [T][kMoeXg]  gathered: xg + t·kMoeXg + r·kMoeXq + k·1024 + c = rank r's xq of pair (t, k), column c — the
//                         down input column 1024 r + c (128-column input block b lies in rank piece b / 8)
//   ss  fp32 [T][kMoeSsRow]  [0 … 7] the pairs' Σ y² (slot order), [8] the shared Σ sd², [9 … 11] 0 (48-byte rows:
//                         any row range is a 16-byte-aligned piece for the AR)
constexpr int kMoeXq = kMoeTopK * kMoeIQ;    // 8192
constexpr int kMoeXg = kMoeWorld * kMoeXq;   // 32768
constexpr int kMoeSsRow = 12;

// One MoE layer's routed part on this rank (device memory). k2u / k2d = 2·K of the layer's up / down trellises when all
// its experts share one width the one-width kernels take — up K 2 / 3 / 4, down K 3 / 4 → k2u ∈ {4, 6, 8}, k2d ∈ {6, 8}
// (moe_k2u_one / moe_k2d_one) — or kMoeMix: the experts' widths are in eu / ed (each K 2 / 2.5 / 3 / 3.5 / 4 → k2 4 … 8,
// moe_k2_any; config.json quantization_config.widths expert_up[L][e] / expert_down[L][e], or the trellis shapes: 16·K
// int16 a tile, half-integer K 40 / 56). An expert's quarters packed by moe_pack_q as fmt_exl3.cuh Grp<k2, mul1> groups
// (KT k tiles × a pair of adjacent 16-column tiles, Grp<k2>::kGW uint32 a group; the same layout for one width or mixed):
//   tu  expert e at tu + off_u(e): [512/KT kg][32 np][kGW]   up quarter tiles (2 np, 2 np + 1) at k tiles kg·KT …
//   td  expert e at td + off_d(e): [256/KT kg][64 np][kGW]   down quarter tiles
// One width: off(e) = e · moe_tu_words(k2) (moe_td_words); mixed: off(e) = eu[e].x / ed[e].x = Σ_{e' < e} words(k2_e'),
// the experts back to back in id order (moe_load; widths.h moe_side_plan — kMoeMix, moe_k2u_one / moe_k2d_one /
// moe_k2_any / moe_k2_ok are there).
struct MoeW {
  const bf16* router = nullptr;  // feed_forward.gate_kernel transposed: bf16 [256][8192] (the loader transposes; replicated)
  const float* bias = nullptr;   // feed_forward.router_bias fp32 [256] (replicated)
  int rank = 0;                  // r
  const uint32_t* tu = nullptr;  // [256] packed up quarters
  const uint32_t* td = nullptr;  // [256] packed down quarters
  const half* suh_u = nullptr;   // up_proj.<e>.suh   fp16 [256][8192] (whole)
  const half* svh_u = nullptr;   // up_proj.<e>.svh   fp16 [256][1024] (columns [1024 r, +1024))
  const half* suh_d = nullptr;   // down_proj.<e>.suh fp16 [256][1024] (entries [1024 r, +1024): this rank's xq rotation)
  const half* svh_d = nullptr;   // down_proj.<e>.svh fp16 [256][2048] (columns [2048 r, +2048))
  const float* enorm = nullptr;  // feed_forward.expert_output_norm.scale fp32 [256][2048] (columns [2048 r, +2048))
  int k2u = 6, k2d = 6;          // one width (moe_k2u_one / moe_k2d_one) or kMoeMix
  const uint2* eu = nullptr;     // k2u == kMoeMix: device [256] (word offset of expert e's up quarter in tu, its k2)
  const uint2* ed = nullptr;     // k2d == kMoeMix: device [256] (… down quarter in td, its k2)
};
// uint32 of one packed expert quarter: up [8192 → 1024] / down [4096 → 2048] (a 16×16 tile = 4·k2 uint32; the two are
// equal: widths.h moe_q_words)
constexpr size_t moe_tu_words(int k2u) { return size_t(kMoeH / 16) * (kMoeIQ / 16) * (4 * k2u); }
constexpr size_t moe_td_words(int k2d) { return size_t(kMoeI / 16) * (kMoeHQ / 16) * (4 * k2d); }
static_assert(moe_tu_words(5) == moe_q_words(5) && moe_td_words(7) == moe_q_words(7), "widths.h moe_q_words");
// One expert's quarters as the rank's tensors store them (int16 trellis slices, rule d1: up [512][64][8·k2u], down
// [256][128][8·k2d]; device memory) → its tu / td (device, stream-ordered). k2u, k2d: any moe_k2_any width.
void moe_pack_q(int k2u, int k2d, const int16_t* up, const int16_t* down, uint32_t* tu, uint32_t* td, cudaStream_t s);

// The shared expert's quarter on this rank (kernels/exl3/exl3_dense.h Exl3Lin, the tensor table's "out" splits):
// up = shared_up_proj output columns [2048 r, +2048) (in 8192, out 2048), down = shared_down_proj output columns
// [2048 r, +2048) (in 8192, out 2048); snorm = shared_expert_output_norm.scale entries [2048 r, +2048) fp32 [2048].
struct MoeSharedW {
  Exl3Lin up, down;
  const float* snorm = nullptr;
};

// Load (host + device, the load stream): layer L's router (feed_forward.gate_kernel bf16 [8192, 256] → transposed),
// router_bias, and this rank's quarters of all 256 experts (up_proj / down_proj.<e>.{trellis, suh, svh, mul1} as the
// tensor table gives them on this rank, moe-api.md) packed by moe_pack_q, expert_output_norm.scale [256, 2048].
// Device memory goes to allocs (the caller frees it). Checks shapes, K (moe_k2_ok) and the mul1 codebook constant.
void moe_load(const Weights& w, int layer, MoeW& W, std::vector<void*>& allocs, cudaStream_t s);

// Scratch of one call chain (route … combine) for up to max_rows rows (stream-ordered: one per concurrent stream,
// reserved at load): logits, ids / w (when the caller passes none), the plan, xh [X][8192] fp16 ∪ yq [8T][2048] bf16
// (X = max(2 max_rows, 8 min(max_rows, 128)): the up operand of one member range — the prefill kind with P2950 off runs
// its up in ranges of ≤ X members, the decode kind's ≤ 1024 pairs in one — and yq after the up), the block squares,
// sd [T][2048] (moe_sd_buf) — ≈ 39 KB a row: 128 rows ≈ 17 MiB, 2112 rows ≈ 80 MiB, 4096 rows ≈ 155 MiB.
struct MoeScratch;
size_t moe_scratch_bytes(int max_rows);
MoeScratch* moe_scratch(int max_rows);
void moe_scratch_free(MoeScratch* s);
bf16* moe_sd_buf(MoeScratch* s);  // a [max_rows][2048] bf16 slot the model may use for sd (row stride 2048)

// 1. Routing (replicated): y bf16 [T, 8192] (the MoE input: ffn_norm's output, contiguous) → ids int32 [T, 8] (expert
// ids, slot order), wts fp32 [T, 8] (null: the scratch's own) and the plan in the scratch (all pairs grouped by expert:
// experts in id order, pairs ascending; items of ≤ 16 (dec) / 64 (prefill) pairs). dec = the step kind (decode /
// verify / draft: true, T ≤ 128; prompt chunk: false) — it picks the kernels, never the bits (same logits, ids,
// weights at any T, either kind).
void moe_route(const MoeW& W, MoeScratch* sc, const bf16* y, int T, bool dec, int* ids, float* wts, cudaStream_t s);
// The plan from given ids (int32 [T, 8], slot order — e.g. a prefill lane's rows: ids + 8·row0) into the scratch,
// without the router: the same plan kernels as moe_route's on the same kind (an integer function of the ids).
void moe_plan_ids(const MoeW& W, MoeScratch* sc, const int* ids, int T, bool dec, cudaStream_t s);
// 2. Routed up quarter: y, ids (moe_route's / moe_plan_ids' — same T / dec, its plan in sc) → xq (layout above; ldq in
// elements, ≥ kMoeXq, a multiple of 8). xq may be this rank's piece of xg itself (xg + r·kMoeXq, ldq = kMoeXg).
void moe_up(const MoeW& W, MoeScratch* sc, const bf16* y, const int* ids, int T, bool dec, half* xq, long ldq,
            cudaStream_t s);
// 4. Routed down quarter: xg (all four ranks' xq gathered, layout above, row stride kMoeXg) → yq and the block squares
// in the scratch (the plan of the same call).
void moe_down(const MoeW& W, MoeScratch* sc, const half* xg, int T, bool dec, cudaStream_t s);
// P4500 (prefill kind only): moe_up / moe_down over ranges of the plan's members (member m = a pair's place in the plan:
// pairs grouped by expert), so a range's all-gather runs under the next range's up and its down starts once it landed.
// moe_up_rot: records y and ids (no launch); moe_up_part: members [m0, m1) → xm + m·ldm (this rank's 1024 columns,
// fp16; e.g. its piece of xgm in place: xgm + 1024 r, ldm 4096) — P2950 off: the range's rows rotated into the scratch
// and its up, in pieces of ≤ X members (Scratch below) when the range is larger; moe_down_part: xgm [8 T][4096]
// fp16 (member m's down operand: rank r's xq piece at 1024 r) → yq and the block squares of members [m0, m1) (by pair,
// as moe_down). The same per-pair chains and epilogues as moe_up / moe_down: an integer partition of the plan's members
// (all ranges, every up range before any down range: yq lives in the up operand's memory) gives their bits; an item
// across a range bound runs in both ranges, each storing its own rows. moe_up_rot starts the chain. P2950: each up_part
// rotates its rows in the up kernel; the chain's first up_part waits on its predecessor first, the later
// up_parts and down_parts at their end (they run under the previous range's tail) — so a down_part after the first
// reads its xgm range without waiting on the previous launch: that range must come from this chain's up_parts or a
// join the caller made (P4500: the range's all-gather event).
void moe_up_rot(const MoeW& W, MoeScratch* sc, const bf16* y, const int* ids, int T, cudaStream_t s);
void moe_up_part(const MoeW& W, MoeScratch* sc, int T, int m0, int m1, half* xm, long ldm, cudaStream_t s);
void moe_down_part(const MoeW& W, MoeScratch* sc, const half* xgm, int T, int m0, int m1, cudaStream_t s);

// ---- prefill_8bit (lossy, a model setting — not a patch; the prefill kind only; p2952_q8.cuh) --------------------------
// The routed up / down with 8-bit weights and activations, fmt_exl3.cuh "8-bit forms" (fm: kMoeQ8Int = Q8I, kMoeQ8Fp8 =
// Q8F), in P2950's form (the decoded tile as the MMA's A, 8-row groups of pairs as B, 64-row items of the same plan):
//   up    x = H128(y · suh_up[e]) · 2^-3.5 in fp32 on the staged rows (no fp16 step) → per (row, 128-block) amax → the
//         8-bit operand + s (+ Z = Σ zs, int8) in shared memory; per 128-block the 4 k32 MMAs from 0, F = fmaf(s, acc, F);
//         y = Q::out(F, Z), then up_finish's math (svh_up, bf16, relu², bf16, suh_down, H128, · 2^-3.5) in fp32 → the down's
//         operand as 8 bits: per (pair, 128-block) amax → bytes in q8_slot order + s (+ zs = s · Σq, int8)
//   down  reads those bytes as they are (no quantization), F per 128-block over the 32 blocks, Z = the 32 zs in block
//         order; y = Q::out(F, Z), then dn_finish (unchanged: yq, the block squares)
// A pair's down operand from one rank ("piece", moe_q8_piece bytes): 1024 operand bytes (8 blocks of 128 in q8_slot
// order) | 8 fp32 s | int8 only: 8 fp32 zs — 1088 B (int8) / 1056 B (fp8, no zero-point term), against 2048 B of fp16.
//   plain (moe_up8 / moe_down8)   a token's row = [rank r][slot k] pieces: rank r's 8 pieces back to back at r · 8 PC
//                                 (row stride 32 PC); moe_up8 writes pair (t, k) at xq + t · ldq + k · PC (xq: e.g. rank
//                                 r's piece of the row in place, ldq = 32 PC)
//   members (P4500 *_part8)       member m's row = its 4 ranks' pieces back to back (4 PC; rank r at r · PC); up_part8
//                                 writes member m at xm + m · ldm (e.g. xgm + r · PC, ldm = 4 PC)
// The same per-row bits in either layout, at any T, in any member partition (the quantization is per row and block, the
// sums per row: batch invariant, deterministic); not equal to the A16 bits. moe_up_rot starts a *_part8 chain as for the
// A16 parts (the same waits). The decode kind never runs these.
enum MoeQ8 : int { kMoeQ8Int = 0, kMoeQ8Fp8 = 1 };  // = fmt_exl3.cuh exl3::Q8Form
constexpr int moe_q8_piece(int fm) { return fm == kMoeQ8Fp8 ? 1056 : 1088; }  // PC: bytes of a pair's rank piece
constexpr long moe_q8_row(int fm) { return 32L * moe_q8_piece(fm); }          // bytes of a gathered token row (plain)
void moe_up8(const MoeW& W, MoeScratch* sc, const bf16* y, const int* ids, int T, int fm, uint8_t* xq, long ldq,
             cudaStream_t s);
void moe_down8(const MoeW& W, MoeScratch* sc, const uint8_t* xg, int T, int fm, cudaStream_t s);
void moe_up_part8(const MoeW& W, MoeScratch* sc, int T, int m0, int m1, int fm, uint8_t* xm, long ldm, cudaStream_t s);
void moe_down_part8(const MoeW& W, MoeScratch* sc, const uint8_t* xgm, int T, int m0, int m1, int fm, cudaStream_t s);
// 5. The partial sums of squares: the scratch's block squares + sd bf16 [T, lsd] (columns 0 … 2047) → ss [T][12] fp32
// (layout above; 16-byte aligned) — then the model's fp32 all-reduce of ss (T·12 floats, in place).
void moe_ss(MoeScratch* sc, const bf16* sd, long lsd, int T, float* ss, cudaStream_t s);
// 7. Combine on this rank's quarter: ss (all-reduced), the scratch's yq, sd, ids, wts → out bf16 [T, ldo] columns
// 0 … 2047 (may be this rank's piece of the AG target: out + 2048 r, ldo 8192). snorm = MoeSharedW::snorm.
// t0 (P4502, a prefill lane): rows [t0, t0 + T) of the chain — ss, sd, ids, wts and out given at row t0, the scratch's
// yq read from pair 8 t0 on. Row-wise (a CTA = a row's 1024 columns): any split of the rows gives the bits of one call.
void moe_combine(const MoeW& W, const float* snorm, MoeScratch* sc, const float* ss, const bf16* sd, long lsd,
                 const int* ids, const float* wts, int T, bf16* out, long ldo, cudaStream_t s, int t0 = 0);

// Shared quarter (shared.cu, the dense library). ws: moe_shared_ws_bytes(SW, max_rows) bytes (one per concurrent
// stream, reserved at load). up: saq = bf16(relu(bf16(y @ up))²) → sa bf16 [T, lsa] columns 0 … 2047 (may be this
// rank's piece of the AG target: sa + 2048 r, lsa 8192). down: sa bf16 [T, lsa] (all 8192 columns, gathered) →
// sd bf16 [T, lsd] columns 0 … 2047.
// kind: the dense library's step kind (kExl3Dec; a prompt chunk kExl3Prefill, or kExl3Prefill8 / kExl3PrefillF8 under
// prefill_8bit).
size_t moe_shared_ws_bytes(const MoeSharedW& SW, int max_rows);
void moe_shared_up(const MoeSharedW& SW, const bf16* y, int T, Exl3Kind kind, bf16* sa, long lsa, void* ws,
                   cudaStream_t s);
void moe_shared_down(const MoeSharedW& SW, const bf16* sa, long lsa, int T, Exl3Kind kind, bf16* sd, long lsd, void* ws,
                     cudaStream_t s);
// P4511 — sa as the shared down's 8-bit operand (prompt chunks under prefill_8bit: kind kExl3Prefill8 / kExl3PrefillF8;
// kernels/exl3 exl3_dense.h "rows layout": row t = [8192 operand bytes][64 {s, zs}] at oq + t · ldq, ldq ≥ kMoeSaQ8Row,
// 16-byte aligned). up: su = bf16(y @ up) → su [T, lsu] (scratch: columns 0 … 2047), and in place of the relu² pass
// rank r's part of the rows — bytes [2048 r, +2048), blocks [16 r, +16) — from bf16(relu(su)²) with the down's suh
// (whole on every rank): 2,176 B a row for the model's gather instead of 4,096. down: the gathered rows as they are,
// no operand pass. The rows are bitwise exl3_rotate8(down, the gathered sa), so sd is moe_shared_down's.
constexpr int kMoeSaQ8Row = kMoeSI + kMoeSI / 16;  // 8,704 B
void moe_shared_up_q8(const MoeSharedW& SW, const bf16* y, int T, Exl3Kind kind, int rank, bf16* su, long lsu, uint8_t* oq,
                      long ldq, void* ws, cudaStream_t s);
void moe_shared_down_q8(const MoeSharedW& SW, const uint8_t* oq, long ldq, int T, Exl3Kind kind, bf16* sd, long lsd,
                        cudaStream_t s);

// ---- tests ---------------------------------------------------------------------------------------------------------
// Device views of the last route / plan: logit halves fp32 [T][2][256] (ℓ = L0 + L1), info int32 [3] (items, distinct
// experts, pairs = 8 T), items int4 [info[0]] (expert, first member, count, 0), members int32 [8 T] (pair index t·8 + k
// of each member), yq bf16 [8 T][2048] (by pair), block squares fp32 [8 T][16] (by pair)
const float* moe_logits(const MoeScratch* sc);
const int* moe_info(const MoeScratch* sc);
const int4* moe_items(const MoeScratch* sc);
const int* moe_members(const MoeScratch* sc);
const bf16* moe_yq(const MoeScratch* sc);
// One packed expert quarter → W' fp16 row-major as the kernels decode it: up [8192][1024], down [4096][2048] (tu / td:
// the expert's own quarter — mixed widths: tu + eu[e].x; k2u / k2d its widths, any moe_k2_any)
void moe_wprime(const uint32_t* tu, const uint32_t* td, int k2u, int k2d, half* wu, half* wd, cudaStream_t s);
// The intermediates (xh ∪ yq, block squares) filled with a NaN pattern, so a kernel that skips a store shows
void moe_scratch_poison(MoeScratch* sc, cudaStream_t s);
// A plain read of n packed expert quarters (device int32 [n] ids: their tu + td words, 16-byte streaming loads over the
// whole GPU) — the bytes the expert kernels read, for the plain-read ratio
void moe_read_experts(const MoeW& W, const int* experts, int n, cudaStream_t s);
// The router kernel's CTA shape for tests: warps (experts) a CTA, 4 (default) or 8 — the same bits (timing only)
void moe_test_router_warps(int w);
// P2950's CTA shapes (warps of the up / the down: 8 or 16; default 16 / 8) and probe flags (timing only, wrong values:
// 2 no input rotation, 4 no weight loads) for tests, and the resident CTAs an SM of a shape (up, K 3)
void moe_test_pf_form(int nw_up, int nw_dn, int fl);
int moe_test_pf_occ(int nw);
// prefill_8bit's CTA shapes (warps of the up / the down: 8 or 16) and its raw probe: raw non-null — the *8 kernels store
// y = Q::out(F, Z) fp32 (before the output transform) at raw + p · (1024 up / 2048 down) + column (by pair) instead of
// finishing (tests; null: off)
void moe_test_q8_form(int nw_up, int nw_dn, float* raw);

}  // namespace PLUS_NS
