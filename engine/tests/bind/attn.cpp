// Test binding for the attention family (engine/src/kernels/attn/attn.cu): every entry of attn.h on caller-owned
// tensors (empty tensor = null pointer). Caches: full = a page pool [pages, page_rows, 512] (e4m3 rows) + a page table
// [slots, np] (int64 device addresses); sliding = a ring [slots, kAttnRing, 1024] (bf16 rows as uint8).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include "kernels/attn/attn.h"
#include "model/patches.h"

namespace PLUS_NS {
extern int g_attn_dec_nw;  // attn.cu: test override of P2910's warps (0: the rule)
}

namespace {
namespace E = PLUS_NS;
using E::bf16;
cudaStream_t st() { return c10::cuda::getCurrentCUDAStream().stream(); }
bool has(const torch::Tensor& t) { return t.defined() && t.numel(); }
bf16* B(const torch::Tensor& t) { return has(t) ? reinterpret_cast<bf16*>(t.data_ptr()) : nullptr; }
long L(const torch::Tensor& t) { return has(t) ? long(t.stride(0)) : 0; }
uint8_t* U(const torch::Tensor& t) { return has(t) ? reinterpret_cast<uint8_t*>(t.data_ptr()) : nullptr; }
float* F(const torch::Tensor& t) { return has(t) ? t.data_ptr<float>() : nullptr; }

E::AttnRows rows_of(const torch::Tensor& pos, const torch::Tensor& slot, const torch::Tensor& seq) {
  TORCH_CHECK(pos.dtype() == torch::kInt32 && slot.dtype() == torch::kInt32 && seq.dtype() == torch::kInt32);
  E::AttnRows r;
  r.pos = pos.data_ptr<int>(), r.slot = slot.data_ptr<int>(), r.seq = seq.data_ptr<int>();
  r.M = int(pos.numel()), r.B = int(seq.numel()) - 1;
  return r;
}
E::AttnW w_of(bool full, const torch::Tensor& qn, const torch::Tensor& kn) {
  E::AttnW w;
  w.full = full, w.q_norm = F(qn), w.k_norm = F(kn);
  return w;
}
E::AttnKv kv_of(const torch::Tensor& table, int page_rows, const torch::Tensor& ring) {
  E::AttnKv kv;
  if (has(table)) {
    TORCH_CHECK(table.dtype() == torch::kInt64 && table.dim() == 2);
    kv.pages.table = reinterpret_cast<const uint8_t* const*>(table.data_ptr());
    kv.pages.pages = int(table.size(1)), kv.pages.page_rows = page_rows, kv.pages.row = E::kAttnRowFull;
    kv.pages.page_bytes = (long long)page_rows * E::kAttnRowFull;
  }
  if (has(ring)) {
    TORCH_CHECK(ring.dim() == 3 && ring.size(1) == E::kAttnRing && ring.size(2) == E::kAttnRowSlid);
    kv.ring = U(ring), kv.ring_stride = ring.stride(0);
  }
  return kv;
}

torch::Tensor inv_freq() {
  auto t = torch::empty({E::kAttnFreqs}, torch::TensorOptions().dtype(torch::kFloat32));
  E::attn_inv_freq(t.data_ptr<float>());
  return t;
}

void rope(torch::Tensor pos, torch::Tensor slot, torch::Tensor seq, torch::Tensor invf, torch::Tensor cs, int kind) {
  TORCH_CHECK(cs.dtype() == torch::kFloat32 && cs.numel() >= pos.numel() * 2 * E::kAttnFreqs);
  E::attn_rope(rows_of(pos, slot, seq), F(invf), reinterpret_cast<float2*>(cs.data_ptr()), E::AttnKind(kind), st());
}

// q, k, v: bf16 views with row strides; qo may alias q
void prep(torch::Tensor pos, torch::Tensor slot, torch::Tensor seq, torch::Tensor q, torch::Tensor k, torch::Tensor v,
          bool full, torch::Tensor qn, torch::Tensor kn, torch::Tensor table, int page_rows, torch::Tensor ring,
          torch::Tensor cs, torch::Tensor qo, torch::Tensor kvw, int kind) {
  E::AttnIn in;
  in.q = B(q), in.ldq = L(q), in.k = B(k), in.ldk = L(k), in.v = B(v), in.ldv = L(v);
  E::attn_prep(rows_of(pos, slot, seq), in, w_of(full, qn, kn), kv_of(table, page_rows, ring),
               has(cs) ? reinterpret_cast<const float2*>(cs.data_ptr()) : nullptr, B(qo), L(qo), U(kvw),
               E::AttnKind(kind), st());
}

int64_t ws_bytes(int M) { return int64_t(E::attn_ws_bytes(M)); }

void core(torch::Tensor pos, torch::Tensor slot, torch::Tensor seq, torch::Tensor q, bool full, torch::Tensor table,
          int page_rows, torch::Tensor ring, torch::Tensor kvw, torch::Tensor ws, torch::Tensor y, int kind) {
  E::attn_core(rows_of(pos, slot, seq), B(q), L(q), w_of(full, {}, {}), kv_of(table, page_rows, ring), U(kvw),
               has(ws) ? ws.data_ptr() : nullptr, B(y), L(y), E::AttnKind(kind), st());
}

void ring_store(torch::Tensor pos, torch::Tensor slot, torch::Tensor seq, torch::Tensor ring, torch::Tensor kvw) {
  E::attn_ring_store(rows_of(pos, slot, seq), kv_of({}, 0, ring), U(kvw), st());
}

// an L2 flush for cold timings: read + write a 64 MiB buffer
torch::Tensor g_flush;
void flush() {
  if (!g_flush.defined()) g_flush = torch::empty({64 << 20}, torch::TensorOptions().device(torch::kCUDA).dtype(torch::kUInt8));
  g_flush.add_(1);
}
void patch(std::string name, bool on) { E::patch::set(name, on); }
void dec_nw(int nw) { E::g_attn_dec_nw = nw; }
void fp8(bool on) { E::g_attn_pf_fp8 = on; }  // server.prefill_attn_fp8 (attn.h)
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("inv_freq", &inv_freq);
  m.def("rope", &rope);
  m.def("prep", &prep);
  m.def("ws_bytes", &ws_bytes);
  m.def("core", &core);
  m.def("ring_store", &ring_store);
  m.def("flush", &flush);
  m.def("patch", &patch);
  m.def("dec_nw", &dec_nw);
  m.def("fp8", &fp8);
  m.attr("RING") = E::kAttnRing;
}
