// layer.cc — model/layer.h: a layer's weights on this rank and its calls (shared by the engine's op table and the
// one-GPU gate binding).
#include "model/layer.h"

#include <algorithm>
#include <cstring>

#include "core/log.h"
#include "core/stage.h"

namespace PLUS_NS {

int g_prefill8 = 0;

void* Alloc::get(size_t bytes) {
  void* x = nullptr;
  CUDA_CHECK(cudaMalloc(&x, std::max<size_t>(bytes, 16)));
  p.push_back(x);
  tag.emplace_back();
  return x;
}
void Alloc::free_all() {
  for (void* x : p) cudaFree(x);
  p.clear(), tag.clear();
}

void* load_dev(const Weights& w, const std::string& name, size_t expect, Alloc& a) {
  if (!w.has(name)) qlog::fail("load", "%s: not in the tensor table", name.c_str());
  const auto b = w.slice(name);
  if (expect && b.size() != expect)
    qlog::fail("load", "%s: %zu bytes on rank %d, expected %zu", name.c_str(), b.size(), w.rank(), expect);
  void* d = a.get(b.size());
  a.tag.back() = name;
  // landed on return: a plain cudaMemcpy from pageable memory returns once the bytes are staged, its DMA may still run
  // (CUDA's API sync behavior), and a kernel on a non-blocking stream (gate_coef here, the head's svh in the gate) does
  // not wait for the legacy stream — it read the tail early under a concurrent GPU process
  CUDA_CHECK(cudaMemcpyAsync(d, b.data(), b.size(), cudaMemcpyHostToDevice, cudaStreamLegacy));
  CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));
  return d;
}

Exl3Lin load_exl3(const Weights& w, const std::string& k, Alloc& a) {
  for (const char* p : {".trellis", ".suh", ".svh", ".mul1"})
    if (!w.has(k + p)) qlog::fail("load", "%s%s: not in the tensor table", k.c_str(), p);
  const auto ts = w.local_shape(k + ".trellis");
  if (ts.size() != 3 || ts[2] % 16 || ts[2] / 16 < 4 || ts[2] / 16 > 8)
    qlog::fail("load", "%s.trellis: local shape is not [in/16, out/16, 16·bits], bits 4 … 8", k.c_str());
  Exl3Lin L;
  L.in = int(ts[0] * 16), L.out = int(ts[1] * 16), L.bits = int(ts[2] / 16), L.cb = kExl3Mul1;
  if (L.in % 128 || L.out % 128) qlog::fail("load", "%s: %d × %d on rank %d (not 128 blocks)", k.c_str(), L.in, L.out, w.rank());
  L.trellis = static_cast<const uint16_t*>(load_dev(w, k + ".trellis", size_t(L.in) * L.out * L.bits / 8, a));
  L.suh = static_cast<const half*>(load_dev(w, k + ".suh", size_t(L.in) * 2, a));
  L.svh = static_cast<const half*>(load_dev(w, k + ".svh", size_t(L.out) * 2, a));
  return L;
}

namespace {
const float* vec(const Weights& w, const std::string& name, int n, Alloc& a) {
  return static_cast<const float*>(load_dev(w, name, size_t(n) * 4, a));
}
void gate(const Weights& w, const std::string& name, GateArgs& g, Alloc& a, cudaStream_t s) {
  const float* sc = vec(w, name, kHidden, a);
  float* bg = static_cast<float*>(a.get(size_t(kHidden) * 4));
  float* rg = static_cast<float*>(a.get(size_t(kHidden) * 4));
  gate_coef(sc, kHidden, bg, rg, s);
  g.bg = bg, g.rg = rg;
}
void want(const Exl3Lin& L, int in, int out, const std::string& k) {
  if (L.in != in || L.out != out) qlog::fail("load", "%s: %d × %d on this rank, expected %d × %d", k.c_str(), L.in, L.out, in, out);
}
}  // namespace

void load_layer(const Weights& w, int i, Layer& l, const float* next_attn_norm, const float* final_norm, Alloc& a,
                cudaStream_t s) {
  const std::string p = "layers." + std::to_string(i) + ".", at = p + "attention.", ff = p + "feed_forward.";
  l.i = i, l.full = is_full(i), l.dense = is_dense(i);
  l.qkv = load_exl3(w, at + "wqkv", a), want(l.qkv, kHidden, kQkvR, at + "wqkv");
  l.wo = load_exl3(w, at + "wo", a), want(l.wo, kQR, kHidden, at + "wo");
  l.a.full = l.full;
  l.a.q_norm = vec(w, at + "q_norm.weight", kHeadDim, a);
  l.a.k_norm = vec(w, at + "k_norm.weight", kHeadDim, a);
  l.attn_norm = vec(w, p + "attention_norm.weight", kHidden, a);
  l.ffn_norm = vec(w, p + "ffn_norm.weight", kHidden, a);
  l.ag.w_post = vec(w, p + "post_attention_norm.weight", kHidden, a);
  gate(w, p + "post_attention_residual.scale", l.ag, a, s);
  l.ag.w_next = l.ffn_norm;
  l.fg.w_post = vec(w, p + "post_ffn_norm.weight", kHidden, a);
  gate(w, p + "post_ffn_residual.scale", l.fg, a, s);
  l.fg.w_next = next_attn_norm ? next_attn_norm : final_norm;
  if (!l.fg.w_next) qlog::fail("load", "layer %d: no next norm", i);
  if (l.dense) {
    l.up = load_exl3(w, ff + "up", a), want(l.up, kHidden, kDenseR, ff + "up");
    l.down = load_exl3(w, ff + "down", a), want(l.down, kDenseR, kHidden, ff + "down");
  } else {  // the quarter split (rules "ergo-split 2"): shared up and down both by output columns [2048r, +2048)
    l.up = load_exl3(w, ff + "shared_up_proj", a), want(l.up, kHidden, kSharedR, ff + "shared_up_proj");
    l.down = load_exl3(w, ff + "shared_down_proj", a), want(l.down, kSharedInter, kHiddenR, ff + "shared_down_proj");
    l.sh.up = l.up, l.sh.down = l.down;
    l.sh.snorm = vec(w, ff + "shared_expert_output_norm.scale", kHidden, a) + size_t(w.rank()) * kHiddenR;
    moe_load(w, i, l.moe, a.p, s);
  }
  CUDA_CHECK(cudaStreamSynchronize(s));
}

// ---- calls ----------------------------------------------------------------------------------------------------------
void l_qkv(const Layer& l, const bf16* x, int M, bf16* qkv, bool pf, void* ws, cudaStream_t s) {
  exl3_linear(l.qkv, exl3_kind(pf), x, M, kHidden, qkv, s, ws);
}

void l_attn(const Layer& l, const AttnRows& rows, bf16* qkv, const float2* cs, const AttnKv& kv, uint8_t* kvw,
            void* aws, bf16* o, bool pf, cudaStream_t s) {
  AttnIn in;
  in.q = qkv + kOffQ, in.ldq = kQkvR, in.k = qkv + kOffK, in.ldk = kQkvR, in.v = qkv + kOffV, in.ldv = kQkvR;
  const AttnKind kind = pf ? kAttnPrefill : kAttnDec;
  const bool own = pf && !l.full;  // prefill-kind sliding: the chunk's rows in kvw, the ring after the core
  attn_prep(rows, in, l.a, kv, cs, qkv + kOffQ, kQkvR, own ? kvw : nullptr, kind, s);
  chk_stage(s, "attn.prep", __LINE__);
  attn_core(rows, qkv + kOffQ, kQkvR, l.a, kv, own ? kvw : nullptr, pf ? nullptr : aws, o, kQR, kind, s);
  chk_stage(s, "attn.core", __LINE__);
  if (own) attn_ring_store(rows, kv, kvw, s), chk_stage(s, "attn.ring_store", __LINE__);
}

void l_wo(const Layer& l, const bf16* o, int M, bf16* part, bool pf, void* ws, cudaStream_t s) {
  exl3_linear(l.wo, exl3_kind(pf), o, M, kQR, part, s, ws);
}

void l_attn_out(const Layer& l, const bf16* part, float* h, bf16* y, int M, bool pf, cudaStream_t s) {
  attn_gate(part, kHidden, l.ag, h, kHidden, y, kHidden, M, !pf, s);
}

void l_dense(const Layer& l, const bf16* y, int M, bf16* act, bf16* dn, bool pf, void* ws, cudaStream_t s) {
  exl3_linear(l.up, exl3_kind(pf), y, M, kHidden, act, s, ws);
  relu2(act, kDenseR, M, kDenseR, !pf, s);
  exl3_linear(l.down, exl3_kind(pf), act, M, kDenseR, dn, s, ws);
}

void l_route(const Layer& l, MoeScratch* sc, const bf16* y, int M, int* ids, float* wts, bool pf, cudaStream_t s) {
  moe_route(l.moe, sc, y, M, !pf, ids, wts, s);
}

void l_sup(const Layer& l, const bf16* y, int M, bf16* saq, long lsa, bool pf, void* ws, cudaStream_t s) {
  moe_shared_up(l.sh, y, M, Exl3Kind(exl3_kind(pf)), saq, lsa, ws, s);
}

void l_up(const Layer& l, MoeScratch* sc, const bf16* y, const int* ids, int M, half* xq, long ldq, bool pf,
          cudaStream_t s) {
  moe_up(l.moe, sc, y, ids, M, !pf, xq, ldq, s);
}

void l_sdown(const Layer& l, const bf16* sa, int M, bf16* sd, bool pf, void* ws, cudaStream_t s) {
  moe_shared_down(l.sh, sa, kSharedInter, M, Exl3Kind(exl3_kind(pf)), sd, kHiddenR, ws, s);
}

void l_down(const Layer& l, MoeScratch* sc, const half* xg, const bf16* sd, int M, float* ss, bool pf, cudaStream_t s) {
  moe_down(l.moe, sc, xg, M, !pf, s);
  chk_stage(s, "moe.down", __LINE__);
  moe_ss(sc, sd, kHiddenR, M, ss, s);
}

void l_up_rot(const Layer& l, MoeScratch* sc, const bf16* y, const int* ids, int M, cudaStream_t s) {
  moe_up_rot(l.moe, sc, y, ids, M, s);
}
void l_up_part(const Layer& l, MoeScratch* sc, int M, int m0, int m1, half* xm, long ldm, cudaStream_t s) {
  moe_up_part(l.moe, sc, M, m0, m1, xm, ldm, s);
}
void l_down_part(const Layer& l, MoeScratch* sc, const half* xgm, int M, int m0, int m1, cudaStream_t s) {
  moe_down_part(l.moe, sc, xgm, M, m0, m1, s);
}
void l_ss(MoeScratch* sc, const bf16* sd, int M, float* ss, cudaStream_t s) { moe_ss(sc, sd, kHiddenR, M, ss, s); }

void l_up8(const Layer& l, MoeScratch* sc, const bf16* y, const int* ids, int M, int fm, uint8_t* xq, long ldq,
           cudaStream_t s) {
  moe_up8(l.moe, sc, y, ids, M, fm, xq, ldq, s);
}
void l_down8(const Layer& l, MoeScratch* sc, const uint8_t* xg, const bf16* sd, int M, int fm, float* ss, cudaStream_t s) {
  moe_down8(l.moe, sc, xg, M, fm, s);
  chk_stage(s, "moe.down", __LINE__);
  moe_ss(sc, sd, kHiddenR, M, ss, s);
}
void l_up_part8(const Layer& l, MoeScratch* sc, int M, int m0, int m1, int fm, uint8_t* xm, long ldm, cudaStream_t s) {
  moe_up_part8(l.moe, sc, M, m0, m1, fm, xm, ldm, s);
}
void l_down_part8(const Layer& l, MoeScratch* sc, const uint8_t* xgm, int M, int m0, int m1, int fm, cudaStream_t s) {
  moe_down_part8(l.moe, sc, xgm, M, m0, m1, fm, s);
}
void l_comb_at(const Layer& l, MoeScratch* sc, int t0, const float* ss, const bf16* sd, const int* ids, const float* wts,
               int M, bf16* m, long ldm, cudaStream_t s) {
  moe_combine(l.moe, l.sh.snorm, sc, ss, sd, kHiddenR, ids, wts, M, m, ldm, s, t0);
}

void l_comb(const Layer& l, MoeScratch* sc, const float* ss, const bf16* sd, const int* ids, const float* wts, int M,
            bf16* m, long ldm, cudaStream_t s) {
  moe_combine(l.moe, l.sh.snorm, sc, ss, sd, kHiddenR, ids, wts, M, m, ldm, s);
}

void l_ffn_out(const Layer& l, const bf16* m, float* h, bf16* x, bf16* tap, long ldt, int M, bool pf, cudaStream_t s) {
  ffn_gate(m, kHidden, l.fg, h, kHidden, x, kHidden, tap, ldt, M, !pf, s);  // (fg.w_sh null: the dense form, m as is)
}

// ---- P4510 / P4511 (layer.h) ----------------------------------------------------------------------------------------
static_assert(kOpRow == kGlueQ8Row && kOpRow == kMoeSaQ8Row, "one operand row for 8192-in linears");
void l_ffn_out8(const Layer& l, const bf16* m, float* h, const half* suh, int fm, uint8_t* xq, bf16* tap, long ldt, int M,
                cudaStream_t s) {
  ffn_gate_q8(m, kHidden, l.fg, h, kHidden, suh, fm, xq, kOpRow, tap, ldt, M, s);
}
void l_qkv8(const Layer& l, const uint8_t* xq, int M, int fm, bf16* qkv, cudaStream_t s) {
  exl3_linear_q8(l.qkv, exl3_kind8(fm), xq, kOpRow, reinterpret_cast<const float*>(xq + kHidden), kOpRow, M, qkv, s);
}
void l_sup8(const Layer& l, const bf16* y, int M, int rank, int fm, bf16* su, uint8_t* oq, void* ws, cudaStream_t s) {
  moe_shared_up_q8(l.sh, y, M, Exl3Kind(exl3_kind8(fm)), rank, su, kSharedR, oq, kOpRow, ws, s);
}
void l_sdown8(const Layer& l, const uint8_t* oq, int M, int fm, bf16* sd, cudaStream_t s) {
  moe_shared_down_q8(l.sh, oq, kOpRow, M, Exl3Kind(exl3_kind8(fm)), sd, kHiddenR, s);
}

}  // namespace PLUS_NS
