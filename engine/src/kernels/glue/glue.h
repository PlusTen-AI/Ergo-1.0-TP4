// glue.h — Ergo's step-assembly kernels around the projections: the boundary (the shared expert's output norm + routed,
// the post norm, the gated residual, the next norm — one kernel a boundary, vLLM ops/norm.py's), relu², the
// vocabulary-split embedding. Math: docs/model.md (the numeric reference: vLLM models/ergo/nvidia @b338d208).
//
// The residual stream h is fp32 through all 64 layers; it is rounded only where a projection reads it (the next norm's
// output). Rounding points (one row = one CTA of 256 threads, the same chain whatever M — deterministic,
// batch-invariant):
//   rms(v)   ss = Σ_c v_c² (each thread its 32 columns c = 2048 p + 8 t + j, p = 0…3, j = 0…7 in that order by fmaf
//            from 0; the 32 lanes by xor-butterfly 16, 8, 4, 2, 1; the 8 warps' sums in warp order) ·
//            r = rsqrtf(ss · 2^-13 + eps) · rms(v)_c = (v_c · r) · w_c (fp32)
//   attn in  x = bf16(rms(h))                                   (attention_norm)
//   gate     n = rms(fp32 a) (post norm, not rounded); h' = fl(c_b·n) + fl(c_r·h) — c_b = σ(s), c_r = √(1 − σ²) (s < 1)
//            or σ·√(2e^{−s} + e^{−2s}) (s ≥ 1), fp32, made once at load (gate_coef; vLLM norm.py)
//   ffn in   y = bf16(rms(h'))                                  (ffn_norm)
//   MoE      after the all-reduce of [routed ‖ shared] (bf16 rows of 2 × 8192): s = bf16(rms(fp32 shared)) (the shared
//            expert's output norm), m = bf16(fp32(routed) + fp32(s)); then the post-FFN gate as above on m; layer 0
//            (dense): m = the all-reduced down output
//   relu²    bf16(r · r), r = max(fp32 x, 0) (one rounding)
// The last layer's "next norm" is the final `norm` (its output bf16: the head's input).
#pragma once
#include "core/common.h"

namespace PLUS_NS {

// load: per hidden dim, the residual gate's two coefficients c_b, c_r from its scale s (fp32 [n])
void gate_coef(const float* w, int n, float* bg, float* rg, cudaStream_t s);

// One row-wise boundary kernel (rows m < M, row strides in elements). dec: a decode-kind step (P380 dec_pdl may launch
// it as a programmatic dependent). In every form h is read and written in place ([M][8192] fp32, ldh), x = bf16(rms(h')
// · w_next) ([M][8192] bf16, ldx), tap (optional, null: none) = bf16(h') ([M][8192], ldt: the drafter's target taps).
struct GateArgs {
  const float* w_post = nullptr;  // the branch's post norm (post_attention_norm / post_ffn_norm)
  const float* bg = nullptr;      // gate_coef of post_attention_residual / post_ffn_residual scale
  const float* rg = nullptr;
  const float* w_next = nullptr;  // the next norm: ffn_norm, the next layer's attention_norm, or the final norm
  const float* w_sh = nullptr;    // MoE layers: shared_expert_output_norm.scale (null: dense layer 0)
};
// attention branch: a = the all-reduced o_proj rows (bf16, lda)
void attn_gate(const bf16* a, long lda, const GateArgs& g, float* h, long ldh, bf16* x, long ldx, int M, bool dec,
               cudaStream_t s);
// FFN branch: mo = the all-reduced MoE row (routed ‖ shared, ldm = kMoeRow) or layer 0's dense down rows (g.w_sh null:
// mo is m itself, ldm = 8192)
void ffn_gate(const bf16* mo, long ldm, const GateArgs& g, float* h, long ldh, bf16* x, long ldx, bf16* tap, long ldt,
              int M, bool dec, cudaStream_t s);
// P4510 — x as the next projection's 8-bit operand (a prompt chunk under prefill_8bit; kernels/exl3 exl3_dense.h "rows
// layout"): the same boundary, but instead of x = bf16(rms(h') · w_next) the row holds that x's operand for the EXL3
// linear whose input signs are suh [8192] fp16 — form 0 int8 / 1 fp8 (fmt_exl3.cuh Q8Form): 8192 bytes (q8_slot order),
// then its 64 blocks' {s, zs} — row m at xq + m · ldq bytes (ldq ≥ kGlueQ8Row, 16-byte aligned). Bitwise
// exl3_rotate8(…, x) of the bf16 form's x (q8_pf.cuh's rule in the row kernel's thread layout), so that linear fed with
// it (exl3_linear_q8) gives the bits it gives on x; h and tap exactly as the bf16 form. ffn_gate_q8: the dense form
// only (g.w_sh null).
constexpr int kGlueQ8Row = kHidden + kHidden / 16;  // 8,704 B
void ffn_gate_q8(const bf16* mo, long ldm, const GateArgs& g, float* h, long ldh, const half* suh, int form, uint8_t* xq,
                 long ldq, bf16* tap, long ldt, int M, cudaStream_t s);
void embed_out_q8(const float* e, long ld, float* h, const float* w, const half* suh, int form, uint8_t* xq, long ldq,
                  int M, cudaStream_t s);

// x = bf16(rms(h) · w) (no gate)
void rms_bf16(const float* h, long ldh, const float* w, bf16* x, long ldx, int M, bool dec, cudaStream_t s);

// Embedding, vocabulary split: this rank's table rows [v0, v0 + nv) (f32: fp32, else bf16 — exact copies of the F32
// values; [nv][8192]). Rows whose token is in that range get the table row as fp32 (ld floats a row), the others 0 —
// then an fp32 all-reduce of the rows (exactly one rank adds a non-zero row, every other adds 0: the row itself)
void embed_part(const int* tok, int M, const void* table, bool f32, int v0, int nv, float* out, long ld, bool dec,
                cudaStream_t s);
// after it: h = e (fp32 rows, ld), x = bf16(rms(h) · w) (layer 0's attention_norm)
void embed_out(const float* e, long ld, float* h, const float* w, bf16* x, int M, bool dec, cudaStream_t s);

// x [M][n] (ld) in place: bf16(relu(x)²)
void relu2(bf16* x, long ld, int M, int n, bool dec, cudaStream_t s);

// Tests (engine/tests/gate.py, one GPU): out = bf16(((p_0 + p_1) + p_2) + …) in fp32 — W partials p_r [n] bf16 at
// p + r·n, summed in rank order with one rounding: the ring all-reduce's bits (core/transport.h)
void sum_ranks(const bf16* p, int W, size_t n, bf16* out, cudaStream_t s);
void sum_ranks_f32(const float* p, int W, size_t n, float* out, cudaStream_t s);

}  // namespace PLUS_NS
