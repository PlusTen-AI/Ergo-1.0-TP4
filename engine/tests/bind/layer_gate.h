// layer_gate.h — the gate's one-GPU layer calls (engine/tests/gate.py), part of the engine binding: the four TP4 ranks
// of ONE layer on one GPU — each rank's slices loaded by its own tensor-table view (Weights(model, table, r, 4): the
// same placement the ranks load), each rank's calls the engine's own (model/layer.h l_*), the partials summed in rank
// order exactly as the ring all-reduce does (fp32 ((p0 + p1) + p2) + p3, one bf16 rounding: kernels/glue sum_ranks) —
// so a layer's outputs here are the TP4 engine's bits for the same input rows. Replicated pieces (the norms, the
// residual gates, the router) run once with rank 0's copy (every rank's is the same tensor).
//
//   gate_load(model, table, layer, max_rows)        the layer's 4 rank parts (+ a slot's caches, workspaces)
//   gate_attn(h, pos0, dec) → {…}                   rows at positions pos0 … (slot 0; the caches hold < pos0):
//                                                   x, qkv (rank-major [4][T][2560]), o ([T][8192], heads in order),
//                                                   a (the all-reduced o_proj rows), h (after the gate), y (ffn_norm)
//   gate_ffn(h, dec) → {…}                          y, ids / wts (MoE), m [T][8192] (the MoE output — the quarter
//                                                   split: each rank's quarters written in place in the gathered
//                                                   buffers, the Σ² partials summed in rank order — or the all-reduced
//                                                   dense down rows), h (after the gate)
//   gate_head(model, table, h) → logits [R][262144]     the final norm + each rank's head quarter (R ≤ 64 rows)
//   gate_reset() · gate_free()
// dec: the decode-kind kernels (verify / decode rows: ≤ 64 rows) — else prefill-kind.
#pragma once
#include <cuda.h>
#include <torch/extension.h>

#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "core/log.h"
#include "core/weights.h"
#include "model/layer.h"

namespace PLUS_NS {
namespace layer_gate {

struct Rank {
  std::unique_ptr<Weights> w;
  Layer l;
  Alloc a;
  MoeScratch* sc = nullptr;
  uint8_t* kv = nullptr;   // this rank's cache of slot 0: full rows [ctx][512] or the ring [576][512]
  const uint8_t** tbl = nullptr;
};
struct State {
  int layer = -1, rows = 0, ctx = 0;
  std::vector<Rank> r;
  cudaStream_t s = nullptr;
  Alloc a;                 // shared buffers
  void *xws = nullptr, *aws = nullptr;
  uint8_t* kvw = nullptr;
  float* inv = nullptr;
  float2* cs = nullptr;
  int *pos = nullptr, *slot = nullptr, *seq = nullptr;
  bool sync = false;  // tests: the stream synchronized after each rank's calls (no launch overlaps the previous rank's)
};
inline State& st() {
  static State g;
  return g;
}

inline void free_all() {
  State& g = st();
  if (g.s) cudaStreamSynchronize(g.s);
  for (Rank& r : g.r) {
    if (r.sc) moe_scratch_free(r.sc);
    r.a.free_all();
  }
  g.r.clear();
  g.a.free_all();
  if (g.s) cudaStreamDestroy(g.s), g.s = nullptr;
  g.layer = -1;
}

inline py::dict load(const std::string& model, const std::string& table, int layer, int rows, int ctx) {
  free_all();
  State& g = st();
  CUDA_CHECK(cudaStreamCreateWithFlags(&g.s, cudaStreamNonBlocking));
  g.layer = layer, g.rows = rows, g.ctx = ctx;
  g.r.resize(kWorld);
  size_t xws = 0;
  py::dict info;
  {
    py::gil_scoped_release nogil;
    for (int k = 0; k < kWorld; k++) {
      Rank& R = g.r[k];
      R.w = std::make_unique<Weights>(model, table, k, kWorld);
      const float* fn = static_cast<const float*>(load_dev(*R.w, "norm.weight", size_t(kHidden) * 4, R.a));
      load_layer(*R.w, layer, R.l, nullptr, fn, R.a, g.s);
      for (const Exl3Lin* m : {&R.l.qkv, &R.l.wo, &R.l.up, &R.l.down}) xws = std::max(xws, exl3_ws_bytes(*m, rows));
      if (!R.l.dense) xws = std::max(xws, moe_shared_ws_bytes(R.l.sh, rows));
      if (!R.l.dense) R.sc = moe_scratch(rows);
      const size_t kvb = R.l.full ? size_t(ctx) * kAttnRowFull : size_t(kAttnRing) * kAttnRowSlid;
      R.kv = static_cast<uint8_t*>(R.a.get(kvb));
      CUDA_CHECK(cudaMemsetAsync(R.kv, 0, kvb, g.s));
      R.tbl = static_cast<const uint8_t**>(R.a.get(sizeof(void*)));
      const uint8_t* base = R.kv;
      CUDA_CHECK(cudaMemcpyAsync(R.tbl, &base, sizeof base, cudaMemcpyHostToDevice, g.s));
      CUDA_CHECK(cudaStreamSynchronize(g.s));
      R.w.reset();
    }
    g.xws = g.a.get(std::max<size_t>(xws, 256));
    g.aws = g.a.get(attn_ws_bytes(kSpecRows));
    g.kvw = static_cast<uint8_t*>(g.a.get(size_t(rows) * kAttnRowSlid));
    float f[kAttnFreqs];
    attn_inv_freq(f);
    g.inv = static_cast<float*>(g.a.get(sizeof f));
    CUDA_CHECK(cudaMemcpy(g.inv, f, sizeof f, cudaMemcpyHostToDevice));
    g.cs = static_cast<float2*>(g.a.get(size_t(rows) * kAttnFreqs * sizeof(float2)));
    g.pos = static_cast<int*>(g.a.get(size_t(rows) * 4));
    g.slot = static_cast<int*>(g.a.get(size_t(rows) * 4));
    g.seq = static_cast<int*>(g.a.get(8));
    CUDA_CHECK(cudaMemset(g.slot, 0, size_t(rows) * 4));
    exl3_init();
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  const Layer& l = g.r[0].l;
  info["full"] = l.full, info["dense"] = l.dense;
  info["bits"] = py::make_tuple(l.qkv.bits, l.wo.bits, l.up.bits, l.down.bits);
  if (!l.dense) info["k2"] = py::make_tuple(l.moe.k2u, l.moe.k2d);
  return info;
}

inline State& need(int T) {
  State& g = st();
  if (g.layer < 0) qlog::fail("gate", "gate_load first");
  if (T < 1 || T > g.rows) qlog::fail("gate", "%d rows (loaded for ≤ %d)", T, g.rows);
  return g;
}
inline torch::Tensor dev(std::vector<int64_t> shape, torch::Dtype t) {
  return torch::empty(shape, torch::dtype(t).device(torch::kCUDA));
}
template <class T>
inline T* P(torch::Tensor& t) {
  return reinterpret_cast<T*>(t.data_ptr());
}

// the attention half at positions pos0 … pos0 + T − 1 (slot 0)
inline py::dict attn(torch::Tensor h, int pos0, bool dec) {
  TORCH_CHECK(h.is_cuda() && h.dtype() == torch::kFloat32 && h.dim() == 2 && h.size(1) == kHidden, "h fp32 [T, 8192]");
  const int T = int(h.size(0));
  State& g = need(T);
  if (dec && T > kSpecRows) qlog::fail("gate", "a decode-kind call of %d rows (≤ %d)", T, kSpecRows);
  if (pos0 + T > g.ctx) qlog::fail("gate", "positions past ctx %d", g.ctx);
  const bool pf = !dec;
  auto hh = h.contiguous().clone();
  auto x = dev({T, kHidden}, torch::kBFloat16), y = dev({T, kHidden}, torch::kBFloat16);
  auto qkv = dev({kWorld, T, kQkvR}, torch::kBFloat16), o = dev({kWorld, T, kQR}, torch::kBFloat16);
  auto part = dev({kWorld, T, kHidden}, torch::kBFloat16), a = dev({T, kHidden}, torch::kBFloat16);
  CUDA_CHECK(cudaDeviceSynchronize());  // (torch's work on its stream)
  {
    py::gil_scoped_release nogil;
    cudaStream_t s = g.s;
    std::vector<int> pos(T);
    for (int i = 0; i < T; i++) pos[i] = pos0 + i;
    const int seq[2] = {0, T};
    CUDA_CHECK(cudaMemcpyAsync(g.pos, pos.data(), size_t(T) * 4, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(g.seq, seq, sizeof seq, cudaMemcpyHostToDevice, s));
    AttnRows rows;
    rows.pos = g.pos, rows.slot = g.slot, rows.seq = g.seq, rows.M = T, rows.B = 1;
    attn_rope(rows, g.inv, g.cs, pf ? kAttnPrefill : kAttnDec, s);
    rms_bf16(P<float>(hh), kHidden, g.r[0].l.attn_norm, P<bf16>(x), kHidden, T, dec, s);
    for (int k = 0; k < kWorld; k++) {
      Rank& R = g.r[k];
      bf16* q = P<bf16>(qkv) + size_t(k) * T * kQkvR;
      l_qkv(R.l, P<bf16>(x), T, q, pf, g.xws, s);
      AttnKv kv;
      if (R.l.full) kv.pages = PageView{R.tbl, 1, g.ctx, kAttnRowFull, 1, 1, 0, (long long)g.ctx * kAttnRowFull};
      else kv.ring = R.kv, kv.ring_stride = (long long)kAttnRing * kAttnRowSlid;
      // (the prep normalizes q in place: keep the projection's rows for the gate in qkv, run on a copy)
      bf16* qc = P<bf16>(part) + size_t(k) * T * kHidden;  // (scratch: part is written after the attention)
      CUDA_CHECK(cudaMemcpyAsync(qc, q, size_t(T) * kQkvR * 2, cudaMemcpyDeviceToDevice, s));
      l_attn(R.l, rows, qc, g.cs, kv, g.kvw, g.aws, P<bf16>(o) + size_t(k) * T * kQR, pf, s);
      l_wo(R.l, P<bf16>(o) + size_t(k) * T * kQR, T, P<bf16>(part) + size_t(k) * T * kHidden, pf, g.xws, s);
      if (g.sync) CUDA_CHECK(cudaStreamSynchronize(s));
    }
    sum_ranks(P<bf16>(part), kWorld, size_t(T) * kHidden, P<bf16>(a), s);
    l_attn_out(g.r[0].l, P<bf16>(a), P<float>(hh), P<bf16>(y), T, pf, s);
    CUDA_CHECK(cudaStreamSynchronize(s));
  }
  py::dict d;
  d["x"] = x, d["qkv"] = qkv, d["o"] = o.permute({1, 0, 2}).reshape({T, kWorld * kQR}), d["a"] = a, d["h"] = hh;
  d["y"] = y;
  return d;
}

// the FFN half on h (the stream after the attention gate)
inline py::dict ffn(torch::Tensor h, bool dec) {
  TORCH_CHECK(h.is_cuda() && h.dtype() == torch::kFloat32 && h.dim() == 2 && h.size(1) == kHidden, "h fp32 [T, 8192]");
  const int T = int(h.size(0));
  State& g = need(T);
  if (dec && T > 128) qlog::fail("gate", "a decode-kind MoE call of %d rows (≤ 128)", T);
  const bool pf = !dec;
  const Layer& l0 = g.r[0].l;
  auto hh = h.contiguous().clone();
  auto y = dev({T, kHidden}, torch::kBFloat16), x = dev({T, kHidden}, torch::kBFloat16);
  auto m = dev({T, kHidden}, torch::kBFloat16);
  auto parts = dev({l0.dense ? kWorld : 1, T, kHidden}, torch::kBFloat16);  // (dense: the ranks' down partials)
  auto ids = dev({kWorld, T, kTopK}, torch::kInt32), wts = dev({kWorld, T, kTopK}, torch::kFloat32);
  auto act = dev({T, kDenseR}, torch::kBFloat16);
  // MoE (quarter split): sa, xg gathered as the ring leaves them (each rank writes its own piece), sd and the Σ²
  // partials per rank, their fp32 rank-order sum
  auto sa = dev({T, kSharedInter}, torch::kBFloat16), xg = dev({T, kMoeXg}, torch::kFloat16);
  auto sd = dev({kWorld, T, kHiddenR}, torch::kBFloat16), ssp = dev({kWorld, T, kMoeSsRow}, torch::kFloat32);
  auto ss = dev({T, kMoeSsRow}, torch::kFloat32);
  CUDA_CHECK(cudaDeviceSynchronize());
  {
    py::gil_scoped_release nogil;
    cudaStream_t s = g.s;
    // y = bf16(rms(h) · ffn_norm): the same row kernel as the engine's attention gate's second norm
    rms_bf16(P<float>(hh), kHidden, l0.ffn_norm, P<bf16>(y), kHidden, T, dec, s);
    if (l0.dense) {
      for (int k = 0; k < kWorld; k++) {
        l_dense(g.r[k].l, P<bf16>(y), T, P<bf16>(act), P<bf16>(parts) + size_t(k) * T * kHidden, pf, g.xws, s);
        if (g.sync) CUDA_CHECK(cudaStreamSynchronize(s));
      }
      sum_ranks(P<bf16>(parts), kWorld, size_t(T) * kHidden, P<bf16>(m), s);
    } else {  // each rank routes (replicated: the same ids / weights on every rank — gate.py checks) for its plan
      for (int k = 0; k < kWorld; k++) {
        Rank& R = g.r[k];
        int* ik = P<int>(ids) + size_t(k) * T * kTopK;
        l_route(R.l, R.sc, P<bf16>(y), T, ik, P<float>(wts) + size_t(k) * T * kTopK, pf, s);
        l_sup(R.l, P<bf16>(y), T, P<bf16>(sa) + size_t(k) * kSharedR, kSharedInter, pf, g.xws, s);
        l_up(R.l, R.sc, P<bf16>(y), ik, T, P<half>(xg) + size_t(k) * kMoeXq, kMoeXg, pf, s);
        if (g.sync) CUDA_CHECK(cudaStreamSynchronize(s));
      }
      for (int k = 0; k < kWorld; k++) {
        Rank& R = g.r[k];
        bf16* sk = P<bf16>(sd) + size_t(k) * T * kHiddenR;
        l_sdown(R.l, P<bf16>(sa), T, sk, pf, g.xws, s);
        l_down(R.l, R.sc, P<half>(xg), sk, T, P<float>(ssp) + size_t(k) * T * kMoeSsRow, pf, s);
      }
      sum_ranks_f32(P<float>(ssp), kWorld, size_t(T) * kMoeSsRow, P<float>(ss), s);
      for (int k = 0; k < kWorld; k++) {
        Rank& R = g.r[k];
        l_comb(R.l, R.sc, P<float>(ss), P<bf16>(sd) + size_t(k) * T * kHiddenR, P<int>(ids) + size_t(k) * T * kTopK,
               P<float>(wts) + size_t(k) * T * kTopK, T, P<bf16>(m) + size_t(k) * kHiddenR, kHidden, s);
        if (g.sync) CUDA_CHECK(cudaStreamSynchronize(s));
      }
    }
    l_ffn_out(l0, P<bf16>(m), P<float>(hh), P<bf16>(x), nullptr, 0, T, pf, s);
    CUDA_CHECK(cudaStreamSynchronize(s));
  }
  py::dict d;
  d["y"] = y, d["m"] = m, d["h"] = hh;
  if (!l0.dense) d["ids"] = ids, d["wts"] = wts;
  return d;
}

// the head of rows h (fp32 [R][8192], R ≤ 64 — the stream after layer 63): x = bf16(rms(h) · norm), each rank's
// vocabulary quarter of `output` (its table view, the decode chain as the engine's head) written at its columns of
// [R][262144] fp32 — the engine's gathered logits
inline torch::Tensor head(const std::string& model, const std::string& table, torch::Tensor h) {
  TORCH_CHECK(h.is_cuda() && h.dtype() == torch::kFloat32 && h.dim() == 2 && h.size(1) == kHidden && h.size(0) <= 64,
              "h fp32 [R ≤ 64, 8192]");
  const int R = int(h.size(0));
  auto hh = h.contiguous();
  auto out = dev({R, kVocab}, torch::kFloat32), x = dev({R, kHidden}, torch::kBFloat16);
  CUDA_CHECK(cudaDeviceSynchronize());
  {
    py::gil_scoped_release nogil;
    cudaStream_t s = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    for (int k = 0; k < kWorld; k++) {
      Weights w(model, table, k, kWorld);
      Alloc a;
      const float* nw = static_cast<const float*>(load_dev(w, "norm.weight", size_t(kHidden) * 4, a));
      const Exl3Lin H = load_exl3(w, "output", a);
      if (H.in != kHidden || H.out != kVocabR) qlog::fail("gate", "output: %d × %d on rank %d", H.in, H.out, k);
      void* ws = a.get(std::max<size_t>(exl3_ws_bytes(H, R), 256));
      rms_bf16(P<float>(hh), kHidden, nw, P<bf16>(x), kHidden, R, true, s);
      exl3_linear(H, kExl3Dec, P<bf16>(x), R, kHidden, P<float>(out) + size_t(k) * kVocabR, s, ws, kVocab);
      CUDA_CHECK(cudaStreamSynchronize(s));
      a.free_all();
    }
    CUDA_CHECK(cudaStreamDestroy(s));
  }
  return out;
}

// tests (determinism): per rank, two sums over every device buffer of the loaded layer (each allocation's bytes as
// uint8 and as int32 words) — the same load twice must give the same pairs
inline std::vector<std::vector<int64_t>> checksum() {
  State& g = st();
  std::vector<std::vector<int64_t>> out;
  CUDA_CHECK(cudaDeviceSynchronize());
  for (Rank& R : g.r) {
    int64_t s8 = 0, s32 = 0, bytes = 0;
    for (void* p : R.a.p) {
      CUdeviceptr base = 0;
      size_t n = 0;
      if (cuMemGetAddressRange(&base, &n, CUdeviceptr(p)) != CUDA_SUCCESS || !n) continue;
      auto t = torch::from_blob(reinterpret_cast<void*>(base), {int64_t(n)}, torch::dtype(torch::kUInt8).device(torch::kCUDA));
      s8 += t.sum(torch::kInt64).item<int64_t>();
      if (n % 4 == 0) s32 += t.view(torch::kInt32).sum(torch::kInt64).item<int64_t>();
      bytes += int64_t(n);
    }
    out.push_back({bytes, s8, s32});
  }
  return out;
}
// tests: per rank, per buffer of the load (its tensor name or "#index"): (bytes asked, sum of the asked bytes)
inline std::vector<std::vector<std::tuple<std::string, int64_t, int64_t>>> checksums() {
  State& g = st();
  std::vector<std::vector<std::tuple<std::string, int64_t, int64_t>>> out;
  CUDA_CHECK(cudaDeviceSynchronize());
  for (Rank& R : g.r) {
    std::vector<std::tuple<std::string, int64_t, int64_t>> v;
    for (size_t i = 0; i < R.a.p.size(); i++) {
      CUdeviceptr base = 0;
      size_t n = 0;
      if (cuMemGetAddressRange(&base, &n, CUdeviceptr(R.a.p[i])) != CUDA_SUCCESS || !n) continue;
      auto t = torch::from_blob(reinterpret_cast<void*>(base), {int64_t(n)}, torch::dtype(torch::kUInt8).device(torch::kCUDA));
      const std::string nm = i < R.a.tag.size() && !R.a.tag[i].empty() ? R.a.tag[i] : "#" + std::to_string(i);
      v.emplace_back(nm, int64_t(n), t.sum(torch::kInt64).item<int64_t>());
    }
    out.push_back(v);
  }
  return out;
}

// tests: every workspace and scratch of the loaded layer filled with a NaN pattern (0xFF bytes) — a call whose result
// then changes read memory it did not write first
inline void poison() {
  State& g = st();
  CUDA_CHECK(cudaDeviceSynchronize());
  for (void* p : g.a.p) {
    CUdeviceptr base = 0;
    size_t n = 0;
    if (p != g.inv && p != g.pos && p != g.slot && p != g.seq && cuMemGetAddressRange(&base, &n, CUdeviceptr(p)) == CUDA_SUCCESS)
      CUDA_CHECK(cudaMemset(reinterpret_cast<void*>(base), 0xFF, n));
  }
  for (Rank& R : g.r)
    if (R.sc) moe_scratch_poison(R.sc, g.s);
  CUDA_CHECK(cudaDeviceSynchronize());
}

inline void reset() {
  State& g = st();
  for (Rank& R : g.r)
    CUDA_CHECK(cudaMemset(R.kv, 0, R.l.full ? size_t(g.ctx) * kAttnRowFull : size_t(kAttnRing) * kAttnRowSlid));
}

inline void def(py::module_& m) {
  m.def("gate_load", &load, py::arg("model"), py::arg("table"), py::arg("layer"), py::arg("rows") = 4096,
        py::arg("ctx") = 8192);
  m.def("gate_attn", &attn, py::arg("h"), py::arg("pos0") = 0, py::arg("dec") = false);
  m.def("gate_ffn", &ffn, py::arg("h"), py::arg("dec") = false);
  m.def("gate_reset", &reset);
  m.def("gate_free", &free_all);
  m.def("gate_head", &head, py::arg("model"), py::arg("table"), py::arg("h"));
  m.def("gate_checksum", &checksum);
  m.def("gate_poison", &poison);
  m.def("gate_checksums", &checksums);
  m.def("gate_sync", [](bool on) { st().sync = on; });
}

}  // namespace layer_gate
}  // namespace PLUS_NS
