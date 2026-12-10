// layer.h — one decoder layer's weights on this rank (load_layer reads them through the tensor table,
// tools/tensor_table.py --world 4) and the layer's calls, in the reference's order (docs/model.md; transformers
// ErgoDecoderLayer.forward). The engine's op table (model.cc build_program) and the one-GPU gate
// (engine/tests/bind/layer.cpp: the four ranks of a layer on one GPU, their partials summed in rank order as the ring
// does) run these same functions — the gate checks the engine's own calls.
//
//   attention  x = bf16(rms(h)·attention_norm) → qkv = wqkv(x) [M][2560] (this rank's q | k | v columns) → prep (q / k
//              norms, RoPE on sliding layers, the e4m3 KV row) → core (sliding 512 / full) → o [M][2048] →
//              wo(o) [M][8192] (this rank's input rows: a partial) → all-reduce #1 → n = rms(a)·post_attention_norm,
//              h = bg·n + rg·h → y = bf16(rms(h)·ffn_norm)
//   FFN (MoE)  the quarter split (brief-s2; kernels/moe): router (replicated: sigmoid + bias, top-8, weights × 2.828)
//              · shared up (2048 columns [2048r, …)) → relu² → sa's quarter · routed up (every expert's columns
//              [1024r, …) of every (row, slot)) → relu² → a's quarter → all-gather #2 (a ‖ sa) · shared down (columns
//              [2048r, …), full 8192 input) and its Σ s² partial · routed down (columns [2048r, …), full 4096 input) and
//              each pair's Σ y² partial → fp32 all-reduce #3 of the partials [M][kSsRow] · combine on the quarter
//              (each expert's output RMS norm × its weight, summed over the 8 slots in fp32; the shared output norm;
//              routed + shared) → m's columns [2048r, …) → all-gather #4 of m [M][8192] → n = rms(m)·post_ffn_norm,
//              h = bg·n + rg·h → the next layer's x (or the final norm's bf16 rows for the head)
//   FFN (L0)   up (8192 columns) → relu² → down (8192 rows: a partial) → all-reduce #2 of [M][8192] = m → as above
#pragma once
#include <string>
#include <vector>

#include "core/common.h"
#include "core/weights.h"
#include "kernels/attn/attn.h"
#include "kernels/exl3/exl3_dense.h"
#include "kernels/glue/glue.h"
#include "kernels/moe/moe.h"

namespace PLUS_NS {

struct Layer {
  int i = 0;
  bool full = false, dense = false;
  Exl3Lin qkv, wo;           // attention.wqkv (out 2560: q 2048 | k 256 | v 256 of heads 16r … / KV heads 2r …),
                             // attention.wo (in 2048: rows 2048r …, out 8192)
  AttnW a;                   // q_norm / k_norm (F32 [128]), the layer kind
  Exl3Lin up, down;          // layer 0: feed_forward.up / down (8192 of 32768); MoE: shared_up_proj (out 2048 of
                             // 8192) / shared_down_proj (in 8192, out 2048: its output columns [2048r, …))
  MoeW moe;                  // MoE layers: router + every expert's quarter (kernels/moe)
  MoeSharedW sh;             // MoE layers: the shared quarter (up, down above) + its output norm's entries [2048r, …)
                             // (shared_expert_output_norm.scale is stored whole [8192]: rules "ergo-split 2")
  const float* attn_norm = nullptr;  // attention_norm (layer 0's: the embedding's next norm)
  const float* ffn_norm = nullptr;
  GateArgs ag, fg;           // the two gates: post norm, bg / rg, next norm (attention: ffn_norm; FFN: the next
                             // layer's attention_norm or the final norm); fg.w_sh null (the combine applies the shared
                             // output norm on the quarter)
};

// Device memory of the loader (freed by the owner: the engine at close, the gate binding at its end)
struct Alloc {
  std::vector<void*> p;
  std::vector<std::string> tag;  // (tests) the tensor a buffer holds — load_dev's name; "" for others
  void* get(size_t bytes);
  void free_all();
};
// One EXL3 linear's slice on this rank (<key>.trellis / .suh / .svh / .mul1, the table's split) → device
Exl3Lin load_exl3(const Weights& w, const std::string& key, Alloc& a);
// A tensor's slice on this rank → device (expect: its bytes, 0 = any)
void* load_dev(const Weights& w, const std::string& name, size_t expect, Alloc& a);
// Layer i of rank w.rank(): every weight above; final_norm: the model's norm.weight on the device (layer 63's next
// norm), next_attn_norm: layer i + 1's attention_norm (null for the last layer). s: the load stream (gate_coef).
void load_layer(const Weights& w, int i, Layer& l, const float* next_attn_norm, const float* final_norm, Alloc& a,
                cudaStream_t s);

// ---- the layer's calls (rows already offset to the call's first row; pf: a prefill-kind step) ----------------------
// prefill_8bit ([model] prefill_8bit, lossy): a prompt chunk's EXL3 linears and routed experts with 8-bit weights and
// activations (fmt_exl3.cuh "8-bit forms"): 0 off (A16), 1 int8 (Q8I), 2 fp8 (Q8F); the engine sets it from EngineCfg
// (tests: Engine::set_prefill8)
extern int g_prefill8;
inline int exl3_kind(bool pf) {
  return !pf ? kExl3Dec : g_prefill8 == 1 ? kExl3Prefill8 : g_prefill8 == 2 ? kExl3PrefillF8 : kExl3Prefill;
}
// x [M][8192] → qkv [M][2560]
void l_qkv(const Layer& l, const bf16* x, int M, bf16* qkv, bool pf, void* ws, cudaStream_t s);
// prep + core (+ ring store, prefill sliding): qkv → o [M][2048]; q normed in place in qkv
void l_attn(const Layer& l, const AttnRows& rows, bf16* qkv, const float2* cs, const AttnKv& kv, uint8_t* kvw,
            void* aws, bf16* o, bool pf, cudaStream_t s);
// o → part [M][8192] (this rank's partial)
void l_wo(const Layer& l, const bf16* o, int M, bf16* part, bool pf, void* ws, cudaStream_t s);
// all-reduced part, h → h, y
void l_attn_out(const Layer& l, const bf16* part, float* h, bf16* y, int M, bool pf, cudaStream_t s);
// layer 0: y → act [M][8192] (relu²) → dn [M][8192] (this rank's partial)
void l_dense(const Layer& l, const bf16* y, int M, bf16* act, bf16* dn, bool pf, void* ws, cudaStream_t s);
// MoE: y → ids, wts [M][8] (replicated) and the plan (every (row, slot) pair grouped by expert) in sc
void l_route(const Layer& l, MoeScratch* sc, const bf16* y, int M, int* ids, float* wts, bool pf, cudaStream_t s);
// MoE (kernels/moe/moe.h, moe-api.md; one scratch chain route → combine, the same M and kind): y → this rank's shared up
// quarter, relu² → saq (row stride lsa; e.g. its piece of sa [M][8192] in place)
void l_sup(const Layer& l, const bf16* y, int M, bf16* saq, long lsa, bool pf, void* ws, cudaStream_t s);
// y, ids (the plan in sc) → xq, every pair's down operand quarter (fp16; row stride ldq: e.g. its piece of xg in place)
void l_up(const Layer& l, MoeScratch* sc, const bf16* y, const int* ids, int M, half* xq, long ldq, bool pf,
          cudaStream_t s);
// the gathered sa [M][8192] → sd [M][2048] (this rank's output columns)
void l_sdown(const Layer& l, const bf16* sa, int M, bf16* sd, bool pf, void* ws, cudaStream_t s);
// the gathered xg [M][32768] → yq (in sc), then the partial sums of squares (with sd [M][2048]) → ss [M][kMoeSsRow]
void l_down(const Layer& l, MoeScratch* sc, const half* xg, const bf16* sd, int M, float* ss, bool pf, cudaStream_t s);
// P4500 (prefill lanes): l_up / l_down in member ranges (kernels/moe moe_up_rot, moe_up_part, moe_down_part): the up
// operand of every pair, then each range's up quarter → xm + m·ldm; each range's down over the gathered xgm [8 M][4096];
// then the partial sums of squares (with sd) → ss as l_down
void l_up_rot(const Layer& l, MoeScratch* sc, const bf16* y, const int* ids, int M, cudaStream_t s);
void l_up_part(const Layer& l, MoeScratch* sc, int M, int m0, int m1, half* xm, long ldm, cudaStream_t s);
void l_down_part(const Layer& l, MoeScratch* sc, const half* xgm, int M, int m0, int m1, cudaStream_t s);
// prefill_8bit: the routed experts' 8-bit form of a prompt chunk (moe.h kMoeQ8Int / kMoeQ8Fp8), −1: A16 (decode kinds,
// or off). The *8 calls are l_up / l_down / l_up_part / l_down_part with the down operand as 8-bit pieces (moe.h
// "prefill_8bit" layouts: xq / xm bytes, ldq / ldm in bytes)
inline int moe_q8(bool pf) { return pf && (g_prefill8 == 1 || g_prefill8 == 2) ? g_prefill8 - 1 : -1; }
void l_up8(const Layer& l, MoeScratch* sc, const bf16* y, const int* ids, int M, int fm, uint8_t* xq, long ldq,
           cudaStream_t s);
void l_down8(const Layer& l, MoeScratch* sc, const uint8_t* xg, const bf16* sd, int M, int fm, float* ss, cudaStream_t s);
void l_up_part8(const Layer& l, MoeScratch* sc, int M, int m0, int m1, int fm, uint8_t* xm, long ldm, cudaStream_t s);
void l_down_part8(const Layer& l, MoeScratch* sc, const uint8_t* xgm, int M, int m0, int m1, int fm, cudaStream_t s);
void l_ss(MoeScratch* sc, const bf16* sd, int M, float* ss, cudaStream_t s);
// l_comb (below) on rows [t0, t0 + M) of the chain in sc (P4502: a prefill lane; ss, sd, ids, wts, m given at row t0)
void l_comb_at(const Layer& l, MoeScratch* sc, int t0, const float* ss, const bf16* sd, const int* ids, const float* wts,
               int M, bf16* m, long ldm, cudaStream_t s);
// the all-reduced ss, yq (sc), sd, ids, wts → m's quarter (row stride ldm: e.g. its piece of m [M][8192] in place)
void l_comb(const Layer& l, MoeScratch* sc, const float* ss, const bf16* sd, const int* ids, const float* wts, int M,
            bf16* m, long ldm, cudaStream_t s);
// m [M][8192] (layer 0: the all-reduced dn; MoE: the gathered combine), h → h, x (next layer / final norm), tap (null:
// none) — row m's 8192 columns at tap + m · ldt (the drafter's taps buffer: ldt = 5 · 8192)
void l_ffn_out(const Layer& l, const bf16* m, float* h, bf16* x, bf16* tap, long ldt, int M, bool pf, cudaStream_t s);

// ---- P4510 pf_opx / P4511 pf_opsa: 8-bit operands written by the producer (prompt chunks under prefill_8bit, lanes
// plans; fm = moe_q8's form). A row = [8192 operand bytes][64 {s, zs}] (kernels/exl3 exl3_dense.h "rows layout",
// kOpRow bytes, rows contiguous): bitwise what the consumer's own operand pass makes of the bf16 rows (exl3_rotate8),
// so every bit after it is unchanged — the rank that makes a row writes it, and that is what the model gathers.
constexpr int kOpRow = kHidden + kHidden / 16;  // 8,704 B (a bf16 row: 16,384)
inline int exl3_kind8(int fm) { return fm == 0 ? kExl3Prefill8 : kExl3PrefillF8; }
// l_ffn_out with x as the operand rows xq of the next wqkv (suh: that wqkv's input signs); h and tap as l_ffn_out
void l_ffn_out8(const Layer& l, const bf16* m, float* h, const half* suh, int fm, uint8_t* xq, bf16* tap, long ldt, int M,
                cudaStream_t s);
// l_qkv on x's operand rows
void l_qkv8(const Layer& l, const uint8_t* xq, int M, int fm, bf16* qkv, cudaStream_t s);
// l_sup with, in place of saq, rank r's part of the shared down's operand rows oq (bytes [2048 r, …), blocks [16 r, …));
// su [M][2048]: scratch (the up quarter before relu²)
void l_sup8(const Layer& l, const bf16* y, int M, int rank, int fm, bf16* su, uint8_t* oq, void* ws, cudaStream_t s);
// l_sdown on the gathered operand rows
void l_sdown8(const Layer& l, const uint8_t* oq, int M, int fm, bf16* sd, cudaStream_t s);

}  // namespace PLUS_NS
