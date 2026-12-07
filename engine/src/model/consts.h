// consts.h — Ergo's part of core/common.h (included at its end, namespace PLUS_NS = ergo): config.json's numbers, the
// TP4 shares, the cache rows, read by every kernel family and the step assembly. Math: docs/model.md (transformers
// models/ergo/modeling_ergo.py v5.26.0; HF Amazon-FMR/Ergo).
//
// Weight formats on this rank (tools/tensor_table.py --world 4; the HBP EXL3 pack "ergoq-1", mul1 codebook, A16):
//   EXL3   wqkv (this rank's q | k | v columns, 2560), wo (its 2048 input rows), the shared expert up / down (2048 of
//          the 8192 intermediate), layer 0's dense up / down (8192 of 32768), the head `output` (65,536 of the
//          vocabulary): kernels/exl3 (common dense library, kExl3Dec / kExl3Prefill by step kind); the routed experts
//          (the quarter split, rules "ergo-split 2": every expert's output quarter — up columns [1024r, +1024), down
//          columns [2048r, +2048) over the full 4096 input — kernels/moe)
//   F32    tok_embeddings (its 65,536 rows; bf16 when every value is bf16-exact — the table's dtype says), every norm,
//          q / k norms, residual-gate scales, the shared output norm scale, the expert output norm scales (every
//          expert's columns [2048r, +2048)), router_bias
//   BF16   gate_kernel (the router, [8192, 256], replicated)
//   KV     full layers FP8 e4m3 unit scale (K ‖ V of this rank's 2 KV heads, 512 B a token a layer); the sliding
//          layers' rings bf16 (1 KiB a row) — the official recipe
#pragma once
#include <cstdint>

namespace PLUS_NS {

// ---- model constants (config.json; checked against the config at load) ---------------------------------------------
constexpr int kHidden = 8192, kLayers = 64, kVocab = 262144;
constexpr int kBos = 2, kEos = 1, kPad = 0;
constexpr int kHeads = 64, kKvHeads = 8, kHeadDim = 128, kWindow = 512;
constexpr float kEps = 1e-12f, kRopeTheta = 1e6f;
constexpr int kExperts = 256, kTopK = 8, kExpInter = 4096, kSharedInter = 8192, kDenseInter = 32768;
constexpr float kRouteScale = 2.8284271247461903f;  // moe_routed_scaling_factor (√8)
// layer kinds (configuration_ergo.py): full attention when (i + 1) % global_attention_every_n_layers (4) == 0 —
// 3, 7, …, 63 (16 layers, no position embedding: rope_parameters full_attention = None) — sliding window 512 with RoPE
// θ 1e6 elsewhere (48 layers); the MLP dense in the first num_dense_blocks (1) layers, MoE after
inline constexpr bool is_full(int i) { return (i + 1) % 4 == 0; }
inline constexpr bool is_dense(int i) { return i < 1; }
constexpr int kFullLayers = kLayers / 4, kLocalLayers = kLayers - kFullLayers;
inline constexpr int full_index(int i) { return i / 4; }        // 0 … 15 (full layers)
inline constexpr int local_index(int i) { return i - i / 4; }   // 0 … 47 (sliding layers)

// ---- TP4 shares (rank r of kWorld) ----------------------------------------------------------------------------------
constexpr int kWorld = 4;
constexpr int kHeadsR = kHeads / kWorld, kKvHeadsR = kKvHeads / kWorld;  // 16 q heads [16r, …), 2 KV heads [2r, …)
constexpr int kQR = kHeadsR * kHeadDim, kKR = kKvHeadsR * kHeadDim;     // 2048 · 256
constexpr int kQkvR = kQR + 2 * kKR;                                    // wqkv's columns a rank: q 2048 | k 256 | v 256
constexpr int kOffQ = 0, kOffK = kQR, kOffV = kQR + kKR;                // in a qkv row
constexpr int kHiddenR = kHidden / kWorld;                              // 2048: the MoE layer's output quarter
constexpr int kSharedR = kSharedInter / kWorld, kDenseR = kDenseInter / kWorld;  // 2048 · 8192
constexpr int kVocabR = kVocab / kWorld;                                // 65,536: head columns, embedding rows
// The MoE layer (quarter split, brief-s2; kernels/moe/moe.h): up quarters → all-gather (routed xq ‖ shared sa) → down
// quarters (output columns [2048r, +2048)) and their partial sums of squares → fp32 all-reduce of those (kMoeSsRow a
// row) → combine on the quarter → all-gather of the MoE output [rows, 8192]

// ---- caches a rank (docs/model.md "Caches"; every row addressed by absolute position: a rejected verify row is
// overwritten by the next round, nothing rolled back — commit only moves the history) ------------------------------
// (rows: kernels/attn/attn.h kAttnRowFull — FP8 e4m3 K[2][128] ‖ V[2][128], 512 B; kAttnRowSlid — bf16, 1 KiB)
constexpr int kSpecRows = 64;                            // rows of one sequence a decode-kind step at most
constexpr int kLocalRing = kWindow + kSpecRows;          // sliding layers: ring rows a slot (row = pos mod kLocalRing)
// (the DSpark drafter's taps — the residual after layers 1, 16, 31, 46, 61 — model/draft.h kDrTapLayer)

}  // namespace PLUS_NS
