// draft.h — Ergo's drafter: Amazon-FMR/Ergo-dspark (@dd6ea892; DSparkDraftModel, vLLM qwen3_dspark.py) at 4 bits
// (<models>/Ergo-dspark-q4, tools/draft_q4.py: every matrix NVFP4 W4A16, RTN; norms bf16) on the common drafter library
// (core/drafter.h, kernels/dsk). The official forward and accept rule: docs/model.md (drafter); reference
// tools/ref/dspark_ergo_ref.py; test engine/tests/test_dsk.py.
//   shape     5 Qwen3 layers (hidden 8192, GQA 64 / 8 × 128, q / k norm, RoPE θ 1e6 neox, SwiGLU 16384), every layer
//             "sliding_attention" → causal inside the block, window 32768; eps 1e-12; block 8, anchor-first (8 drafts
//             a round, a verify of 9 rows), mask token 4; vanilla Markov rank 256; confidence head [8192 + 256] → 1
//   taps      the target's residual stream after layers 1, 16, 31, 46, 61 (vLLM's aux layers 2, 17, 32, 47, 62: the
//             residual entering them), each rounded to bf16, concatenated: taps [M][5 · 8192] (row stride 40960)
//   target    Hooks::embed — bf16 of the target's embedding rows (its F32 / bf16 vocabulary-split table + the gather);
//             Hooks::head — this rank's vocabulary quarter of the head's logits (fp32 [M][65536]): the target's EXL3
//             6-bit head itself (model.cc hk.head; no draft copy)
//   drafts    greedy for T 0; else drawn at the sequence's temperature only (vLLM DSpark's Gumbel draws — no top-k /
//             top-p on the drafts), q rows kept: the accept (P016 block verification) is exact for that q
//   TP4       q 16 / kv 2 heads, inter 4096, fc 2048 output rows a rank (+ a row gather), markov_w2 / head vocabulary
//             quarters
//   KV        a ring per slot and layer: ring_rows() (32 896) rows of row_bytes() — K e4m3 (after k_norm |k| ≤ ~13),
//             V bf16 (context v = hidden_norm(fc) · v_projᵀ reaches ~1e4 – 8e4 with these weights: past e4m3's 448 —
//             SGLang keeps the draft KV bf16 for this, model_overrides/ergo.py:55-58): 768 B a row, 120 MiB a slot a rank
#pragma once
#include <string>

#include "core/drafter.h"

namespace PLUS_NS {

constexpr int kDrLayers = 5, kDrTaps = 5;
constexpr int kDrTapLayer[kDrTaps] = {1, 16, 31, 46, 61};  // target layers whose output residual is a tap

struct ErgoDraft {
  struct Init {
    std::string dir;  // <models>/Ergo-dspark-q4 (config.json, model.safetensors)
    int rank = 0, world = 4;
    PComm* comm = nullptr;
    int slots = 4, ctx_rows = 8192;
  };
  static dsk::Config config();  // Ergo-dspark's shape (load checks it against <dir>/config.json)
  void load(const Init& in, const dsk::Hooks& hooks, cudaStream_t s);
  dsk::Drafter d;
};

}  // namespace PLUS_NS
