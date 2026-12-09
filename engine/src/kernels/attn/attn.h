// attn.h — Ergo attention on this rank (TP4, heads split: rank r = q heads [16r, 16r + 16), KV heads [2r, 2r + 2),
// GQA 8:1, head dim 128), both layer kinds: sliding window 512 (48 layers, RoPE) and full (16 layers: i % 4 == 3, no
// position embedding). Math: docs/model.md § One layer, § Attention details, § KV cache — vLLM b338d208 (vllm/models/ergo,
// fused_qknorm_rope_kernel.cu: q / k rounded once after norm + RoPE; the official recipe's KV: global layers FP8 e4m3,
// sliding layers bf16), the RoPE angle in fp64 as transformers (sliding: key j visible from query t iff t − 512 < j ≤ t).
// Not here: wqkv / wo (EXL3 linears), the norms around the block.
//
// One layer, per step (rows = this step's tokens; rows of one sequence are consecutive positions, one cache slot):
//   attn_rope    once a step (pos only): cs[r][i] = (cos, sin)(pos_r · inv_freq_i), i < 64 — read by every sliding layer
//   attn_prep    q, k = bf16( [RoPE]( RMSNorm(x) · w ) ) per head (q_norm / k_norm, eps 1e-12; RoPE on sliding layers;
//                one rounding); q → qo (bf16, may be in place); K, V → the cache row (full: e4m3, sliding: bf16)
//   attn_core    per q head h (KV head h / 8): y = Σ_j softmax_j(q·k_j · 128^-½) v_j over the visible keys → bf16
//                [M][2048] (wo's input; head h at columns 128h …) — prefill-kind: final; decode-kind: chunk partials
//                into the workspace, then a fold launch writes y
//   attn_ring_store  prefill-kind sliding layers only, after the core: each sequence's last 512 rows → the ring
//
// Rounding points (vLLM's; the branch dtype is bf16):
//   norm     x = fp32(bf16 in); ss = Σx² (fixed order: 4 dims a lane, then the warp's xor tree 16, 8, 4, 2, 1);
//            r = rsqrt_rn(ss·2^-7 + 1e-12); n = (x·r)·w in fp32 (w = the F32 [128] weight as stored); full layers:
//            y = bf16(n)
//   inv_freq fp32: torch's 1.0 / (base ** (arange(0, 128, 2).float() / 128)) on the CPU, i < 64 (attn_inv_freq: its
//            bit patterns; a correctly rounded pow differs in one entry)
//   cos/sin  fp32( cos / sin in fp64 of double(pos) · double(inv_freq_i) )   (the ref: fp64 angles, cast to the fp32
//            dtype of the fp32 embedding stream)
//   RoPE     sliding layers, pairs (2i, 2i + 1) (GPT-J interleaved) of the fp32 n: a = n_2i, b = n_2i+1;
//            y_2i = bf16( fl(a·c) − fl(b·s) ), y_2i+1 = bf16( fl(b·c) + fl(a·s) )   (no rounding between norm and RoPE)
//   KV row   full (kv_dtype fp8, the official recipe's form): e4m3 = cvt.rn.satfinite of the bf16 k and v (the
//            projection), unit scale; sliding: the bf16 k, v
//   scores   log2 domain: s = fl(q·k · fp32(128^-½ · log2 e)), q·k a bf16 MMA chain over d = 0 … 127 (fp32) on the
//            stored values (bf16, or e4m3 exact in bf16), masked −inf
//   softmax  online over key tiles at absolute positions (ascending): m' = max(m, max s), α = ex2(m − m'),
//            p = ex2(s − m') (ex2.approx.ftz), l = l·α + Σp (fixed order), o = o·α + bf16(p)·V (bf16 MMA, fp32)
//   final    y = bf16(o ⊘ l)   (decode-kind: the fold first combines the chunks, below)
//
// Determinism / batch invariance: a row's result is a function of its own q and its keys only. Prefill-kind: one online
// pass over all the row's 64-key tiles (independent of the chunking: a 4096 chunk == 2 × 2048 bit for bit, with
// attn_ring_store between them on sliding layers). Decode-kind: a row's keys cut into chunks of `tpc` 64-key units at
// absolute unit indices, tpc from its sequence's last position in the step only (full: max(4, ⌈units / 48⌉), sliding:
// 2), one partial (m, l, o) a chunk (32-key tiles), folded in chunk order: M = max m_c, L = Σ l_c·ex2(m_c − M),
// o = Σ o_c·ex2(m_c − M), y = bf16(o ⊘ L) — a sequence alone == the same sequence with any others in the step.
// Decode-kind and prefill-kind differ in the last bits (split vs one pass: the prefill rule).
//
// Caches (core/cache.h; one layer's view each call):
//   full     paged positional rows (PageView, ratio 1, split 1): a row = K[2][128] ‖ V[2][128] e4m3 = 512 B
//            (kAttnRowFull)
//   sliding  a ring a slot (Caches::ring_kind, kAttnRing rows of kAttnRowSlid a slot): a row = K[2][128] ‖ V[2][128]
//            bf16 = 1 KiB; position p → row p mod kAttnRing.
//            kAttnRing = 512 + kAttnSpecRows ≥ the window + the rows one decode-kind step adds, so a step's writes never
//            land on a row a row of the step still reads, and a rejected verify row is rewritten before it is read:
//            nothing rolls back. A prefix checkpoint = the full rows below q + the ring's rows below min(q, kAttnRing).
//
// Speed patches (patches.def, same bits as the base; tests/test_attn.py checks each against it):
//   P2900 attn_dec_pre   decode-kind core with PDL: launch_dependents at entry, the cache tiles older than the step's
//                        first row requested before griddepcontrol.wait, q after it
//   P2902 attn_kv_addr   full layers: a tile's row addresses from one page lookup instead of PageView::at a 16-B piece
//   P2905 attn_pf_turns  prefill-kind core as two groups of 4 warps taking turns on the tensor cores
//                        (p2905_attn_pf_turns.cuh)
//   P2910 attn_dec_tile  decode-kind core, full layers: the row tile from the step's rows a sequence (⌈M / B⌉ ≤ 8: 4 warps,
//                        64 rows; 9–10: 5 warps, 80 rows; more: 8 warps, 128 rows, 1 CTA an SM) — a 9-row verify reads
//                        its keys once (the base: two 64-row tiles, every key twice)
//   P2911 attn_pf_pvqk   prefill-kind core: P2905's groups with one turn a tile — P·V(u − 1) then QK(u), the softmax under
//                        the other group's whole turn (p2911_attn_pf_pvqk.cuh; 96 KiB of shared memory)
//   P2912 attn_pf_lean   with P2911: O·α skipped when a warp's α are all 1 (exact), a tile of consecutive rows loaded from
//                        one base pointer
// Every decode-kind launch (M ≤ 64) is PDL when P380 dec_pdl is on. All launches are graph-capturable (no host sync,
// rows from device arrays, workspaces from the caller).
#pragma once
#include "core/cache.h"
#include "core/common.h"

namespace PLUS_NS {

enum AttnKind : int { kAttnDec = 0, kAttnPrefill = 1 };  // the step kind (model): decode / verify vs prompt chunks

constexpr int kAttnQHeads = 16;    // q heads a rank
constexpr int kAttnKvHeads = 2;    // KV heads a rank
constexpr int kAttnHd = 128;       // head dim
constexpr int kAttnGqa = 8;        // q heads a KV head
constexpr int kAttnQCols = kAttnQHeads * kAttnHd;    // 2048: q columns of wqkv's rank output (also y's width)
constexpr int kAttnKvCols = kAttnKvHeads * kAttnHd;  // 256: k (and v) columns
constexpr int kAttnWindow = 512;   // sliding layers: keys t − 511 … t
constexpr int kAttnSpecRows = 64;  // rows of one sequence a decode-kind step at most (the model checks it)
constexpr int kAttnRing = kAttnWindow + kAttnSpecRows;  // 576 ring rows a slot
constexpr int kAttnRowFull = 2 * kAttnKvCols;           // 512 B a full layer's KV row: K[2][128] ‖ V[2][128] e4m3
constexpr int kAttnRowSlid = 4 * kAttnKvCols;           // 1 KiB a sliding layer's KV row: K[2][128] ‖ V[2][128] bf16
constexpr int kAttnTile = 64;      // keys a prefill tile / a decode chunk unit (absolute: keys 64u … 64u + 63)
constexpr int kAttnMaxCh = 48;     // decode-kind chunks a sequence at most (full: ⌈units / tpc⌉ ≤ 48; sliding ≤ 6)
constexpr int kAttnFreqs = kAttnHd / 2;  // 64 RoPE frequencies
constexpr float kAttnEps = 1e-12f;
constexpr double kAttnTheta = 1e6;

// The step's rows (device arrays). Rows of sequence b are seq[b] … seq[b + 1] − 1, consecutive positions, one slot.
// A sequence whose first position is < 0 is padding (no cache writes, outputs unspecified); a sequence of no rows
// (seq[b] == seq[b + 1]) is skipped — a graph step pads B to the slots with them, so its launches hold no B.
struct AttnRows {
  const int* pos = nullptr;   // [M] absolute position
  const int* slot = nullptr;  // [M] the sequence's cache slot
  const int* seq = nullptr;   // [B + 1] first row of each sequence, seq[B] = M
  int M = 0, B = 0;
  int est = 0;                // decode-kind: rows a sequence for P2910's tile (0: ⌈M / B⌉; a padded B sets it)
};

// P2910 attn_dec_tile's warps of a decode-kind core on a full layer for est rows a sequence (4 / 5 / 8; 4 with the patch
// off) — the step graph's key carries it (model.cc)
int attn_dec_warps(int est);

// server.prefill_attn_fp8 (lossy, off by default): the prefill-kind core of the full layers with q and p as e4m3 and the
// FP8 cache's K / V straight into e4m3 × e4m3 → f32 MMAs (sliding layers and the decode kind unchanged). Set by the
// engine (EngineCfg::prefill_attn8; tests: Engine::set_prefill_attn8); prompt steps are never graphs. Its numbers
// (attn_pf_fp8.cuh): q8 = e4m3(q · 448 / amax) a (row, q head), s = (q8 · k8) · amax / 448 · 128^-½ · log2 e, the same
// online softmax and tiles, p' = e4m3(448 · ex2(s − m)), O += p'·V and l += Σ p' (the quantized p) in the MMAs' fp32
// accumulators (·α as the bf16 core); y = bf16(O ⊘ l). Not bit-equal to the bf16 core; a row's bits depend only on its
// q and keys (batch invariant).
extern bool g_attn_pf_fp8;

// wqkv's rank output rows (bf16; row r of x at x + r·ldx elements): q [M][2048] (16 heads), k / v [M][256] (2 heads).
// With one [M][2560] buffer: q = buf, k = buf + 2048, v = buf + 2304, every ld 2560.
struct AttnIn {
  const bf16* q = nullptr;  long ldq = 0;
  const bf16* k = nullptr;  long ldk = 0;
  const bf16* v = nullptr;  long ldv = 0;
};

// A layer's small weights (replicated, F32 as stored) and kind.
struct AttnW {
  bool full = false;               // full layer (no RoPE, all keys) vs sliding (RoPE, window 512)
  const float* q_norm = nullptr;   // [128] attention.q_norm.weight
  const float* k_norm = nullptr;   // [128] attention.k_norm.weight
};

// A layer's cache (attn.h "Caches"): full layers `pages` (rows of kAttnRowFull), sliding layers `ring` (slot s at
// ring + s·ring_stride bytes, rows of kAttnRowSlid).
struct AttnKv {
  PageView pages;
  uint8_t* ring = nullptr;
  long long ring_stride = 0;  // bytes (≥ kAttnRing · kAttnRowSlid)
};

// inv_freq (host, load time): out[i] = the reference's fp32 1 / (1e6 ^ (2i / 128)), i < 64 → copy to the device once.
void attn_inv_freq(float out[kAttnFreqs]);

// Once a step, before the first sliding layer (reads only rows.pos): cs [M][64] float2 (cos, sin) — the step's rotary
// table every sliding layer of the step reads (a per-step buffer of M · 512 B). inv_freq: device [64] (attn_inv_freq).
void attn_rope(const AttnRows& rows, const float* inv_freq, float2* cs, AttnKind kind, cudaStream_t s);

// The prep, one launch: per row the q / k norms (+ RoPE on sliding layers from cs; cs unused on full layers), q → qo
// [M][2048] bf16 (ldqo; may be in.q: in place), the row's K / V (full: e4m3, sliding: bf16):
//   kAttnDec      → the cache (full: pages; sliding: the ring) — each sequence ≤ kAttnSpecRows rows
//   kAttnPrefill  full: → the pages; sliding: → kvw [M][kAttnRowSlid] (the chunk's own rows, read by attn_core; the ring is
//                 written by attn_ring_store after the core: a long chunk's rows would overwrite ring rows its first
//                 rows still read)
void attn_prep(const AttnRows& rows, const AttnIn& in, const AttnW& w, const AttnKv& kv, const float2* cs, bf16* qo,
               long ldqo, uint8_t* kvw, AttnKind kind, cudaStream_t s);

// Workspace of a decode-kind core (fp32 chunk partials) for up to M rows a call: one per stream that runs it, reserved
// at load (Caches::workspace) whatever the patch state. Prefill-kind needs none (kvw: M × kAttnRowSlid, the model's).
size_t attn_ws_bytes(int M);

// The core: q = the prep's qo; kvw the prefill-kind sliding rows (null otherwise); y [M][2048] bf16 (ldy).
//   kAttnDec      chunk partials → ws, then the fold (a second launch, PDL) writes y
//   kAttnPrefill  y directly (P2905: the turns kernel; full layers with g_attn_pf_fp8: attn_pf_fp8.cuh)
void attn_core(const AttnRows& rows, const bf16* q, long ldq, const AttnW& w, const AttnKv& kv, const uint8_t* kvw,
               void* ws, bf16* y, long ldy, AttnKind kind, cudaStream_t s);

// Prefill-kind sliding layers, after attn_core: rows of position > (the sequence's last) − 512 from kvw → the ring.
// (A prefill in lanes: prep → core → ring_store per lane, lanes in position order.)
void attn_ring_store(const AttnRows& rows, const AttnKv& kv, const uint8_t* kvw, cudaStream_t s);

}  // namespace PLUS_NS
