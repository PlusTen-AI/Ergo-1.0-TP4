// Test binding for P4510 / P4511 (tests/test_op8.py; synthetic weights, one GPU, no checkpoint): the row kernel's
// forms that write the next projection's 8-bit operand (kernels/glue: ffn_gate_q8, embed_out_q8) beside its bf16
// forms, the shared quarter's operand forms (kernels/moe shared.cu: moe_shared_up_q8 / _down_q8) beside its bf16 forms,
// and the dense library's calls they are compared with (built with tests/bind/exl3d_k.cu at the library's defaults:
// exl3_rotate8, exl3_linear, exl3_linear_q8). Every output is the caller's tensor (no allocation in a timed call but
// the library's workspace, made once).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <vector>

#include "kernels/exl3/exl3_dense.h"
#include "kernels/glue/glue.h"
#include "kernels/moe/moe.h"

namespace ns = PLUS_NS;

namespace {
using ns::bf16;
constexpr int kR = ns::kMoeWorld, kH = ns::kHidden, kRow = ns::kGlueQ8Row;
ns::MoeSharedW g_sw[kR];
std::vector<torch::Tensor> g_keep[kR];
torch::Tensor g_ws;
cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }

void want(const torch::Tensor& t, at::ScalarType dt, int64_t cols, const char* what) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == dt && (cols < 0 || t.size(-1) == cols), what);
}
ns::Exl3Lin lin(const torch::Tensor& tr, const torch::Tensor& suh, const torch::Tensor& svh) {
  want(tr, torch::kInt16, -1, "trellis int16");
  want(suh, torch::kHalf, -1, "suh fp16"), want(svh, torch::kHalf, -1, "svh fp16");
  ns::Exl3Lin L;
  L.in = int(tr.size(0)) * 16, L.out = int(tr.size(1)) * 16, L.bits = int(tr.size(2)) / 16, L.cb = ns::kExl3Mul1;
  TORCH_CHECK(suh.numel() == L.in && svh.numel() == L.out, "suh / svh sizes");
  L.trellis = reinterpret_cast<const uint16_t*>(tr.data_ptr());
  L.suh = reinterpret_cast<const half*>(suh.data_ptr());
  L.svh = reinterpret_cast<const half*>(svh.data_ptr());
  return L;
}
void* ws_for(size_t bytes) {
  if (!g_ws.defined() || size_t(g_ws.numel()) < bytes)
    g_ws = torch::empty({int64_t(bytes) + 256}, torch::TensorOptions().device(torch::kCUDA).dtype(torch::kUInt8));
  return g_ws.data_ptr();
}
ns::GateArgs gate(const torch::Tensor& w_post, const torch::Tensor& bg, const torch::Tensor& rg, const torch::Tensor& w_next) {
  for (const auto* t : {&w_post, &bg, &rg, &w_next}) want(*t, torch::kFloat32, kH, "gate vectors fp32 [8192]");
  ns::GateArgs g;
  g.w_post = w_post.data_ptr<float>(), g.bg = bg.data_ptr<float>(), g.rg = rg.data_ptr<float>();
  g.w_next = w_next.data_ptr<float>();
  return g;
}

// ---- kernels/glue ---------------------------------------------------------------------------------------------------
std::vector<torch::Tensor> gate_coef(torch::Tensor scale) {
  want(scale, torch::kFloat32, kH, "scale fp32 [8192]");
  auto bg = torch::empty_like(scale), rg = torch::empty_like(scale);
  ns::gate_coef(scale.data_ptr<float>(), kH, bg.data_ptr<float>(), rg.data_ptr<float>(), cur());
  return {bg, rg};
}
// m bf16 [M, 8192], h fp32 [M, 8192] (in place), x bf16 [M, 8192] out, tap bf16 [M, 8192] out or an empty tensor
void ffn(torch::Tensor m, torch::Tensor h, torch::Tensor w_post, torch::Tensor bg, torch::Tensor rg, torch::Tensor w_next,
         torch::Tensor x, torch::Tensor tap) {
  want(m, torch::kBFloat16, kH, "m"), want(h, torch::kFloat32, kH, "h"), want(x, torch::kBFloat16, kH, "x");
  const bool t = tap.numel() > 0;
  ns::ffn_gate(reinterpret_cast<const bf16*>(m.data_ptr()), kH, gate(w_post, bg, rg, w_next), h.data_ptr<float>(), kH,
               reinterpret_cast<bf16*>(x.data_ptr()), kH, t ? reinterpret_cast<bf16*>(tap.data_ptr()) : nullptr, kH,
               int(m.size(0)), false, cur());
}
// … rows uint8 [M, 8704] out (form 0 int8 / 1 fp8, suh fp16 [8192])
void ffn_q8(torch::Tensor m, torch::Tensor h, torch::Tensor w_post, torch::Tensor bg, torch::Tensor rg,
            torch::Tensor w_next, torch::Tensor suh, int form, torch::Tensor rows, torch::Tensor tap) {
  want(m, torch::kBFloat16, kH, "m"), want(h, torch::kFloat32, kH, "h"), want(rows, torch::kUInt8, kRow, "rows");
  want(suh, torch::kHalf, kH, "suh");
  const bool t = tap.numel() > 0;
  ns::ffn_gate_q8(reinterpret_cast<const bf16*>(m.data_ptr()), kH, gate(w_post, bg, rg, w_next), h.data_ptr<float>(), kH,
                  reinterpret_cast<const half*>(suh.data_ptr()), form, rows.data_ptr<uint8_t>(), kRow,
                  t ? reinterpret_cast<bf16*>(tap.data_ptr()) : nullptr, kH, int(m.size(0)), cur());
}
// e fp32 [M, 8192] → h fp32 [M, 8192], x bf16 [M, 8192] / rows
void embed(torch::Tensor e, torch::Tensor w, torch::Tensor h, torch::Tensor x) {
  want(e, torch::kFloat32, kH, "e"), want(h, torch::kFloat32, kH, "h"), want(x, torch::kBFloat16, kH, "x");
  want(w, torch::kFloat32, kH, "w");
  ns::embed_out(e.data_ptr<float>(), kH, h.data_ptr<float>(), w.data_ptr<float>(), reinterpret_cast<bf16*>(x.data_ptr()),
                int(e.size(0)), false, cur());
}
void embed_q8(torch::Tensor e, torch::Tensor w, torch::Tensor suh, int form, torch::Tensor h, torch::Tensor rows) {
  want(e, torch::kFloat32, kH, "e"), want(h, torch::kFloat32, kH, "h"), want(rows, torch::kUInt8, kRow, "rows");
  want(w, torch::kFloat32, kH, "w"), want(suh, torch::kHalf, kH, "suh");
  ns::embed_out_q8(e.data_ptr<float>(), kH, h.data_ptr<float>(), w.data_ptr<float>(),
                   reinterpret_cast<const half*>(suh.data_ptr()), form, rows.data_ptr<uint8_t>(), kRow, int(e.size(0)),
                   cur());
}

// ---- kernels/moe shared.cu (four ranks on one GPU) ------------------------------------------------------------------
// rank r: up trellis [512, 128, 16 K] (its 2048 output columns), down [512, 128, 16 K] (its 2048 output columns);
// suh [8192] / svh [2048] fp16
void set_shared(int r, torch::Tensor ut, torch::Tensor us, torch::Tensor uv, torch::Tensor dt, torch::Tensor ds,
                torch::Tensor dv, int max_rows) {
  TORCH_CHECK(r >= 0 && r < kR);
  g_keep[r] = {ut, us, uv, dt, ds, dv};
  g_sw[r].up = lin(ut, us, uv), g_sw[r].down = lin(dt, ds, dv);
  ns::exl3_init();
  ws_for(ns::moe_shared_ws_bytes(g_sw[r], max_rows));
}
// y bf16 [T, 8192] → sa quarter bf16 [T, 2048] (kind 2 int8 / 3 fp8)
void sup(int r, torch::Tensor y, int kind, torch::Tensor saq) {
  want(y, torch::kBFloat16, kH, "y"), want(saq, torch::kBFloat16, ns::kMoeSIQ, "saq");
  ns::moe_shared_up(g_sw[r], reinterpret_cast<const bf16*>(y.data_ptr()), int(y.size(0)), ns::Exl3Kind(kind),
                    reinterpret_cast<bf16*>(saq.data_ptr()), ns::kMoeSIQ, g_ws.data_ptr(), cur());
}
// … → rank r's part of the shared down's operand rows uint8 [T, 8704] (su bf16 [T, 2048]: scratch)
void sup_q8(int r, torch::Tensor y, int kind, torch::Tensor su, torch::Tensor rows) {
  want(y, torch::kBFloat16, kH, "y"), want(su, torch::kBFloat16, ns::kMoeSIQ, "su"), want(rows, torch::kUInt8, kRow, "rows");
  ns::moe_shared_up_q8(g_sw[r], reinterpret_cast<const bf16*>(y.data_ptr()), int(y.size(0)), ns::Exl3Kind(kind), r,
                       reinterpret_cast<bf16*>(su.data_ptr()), ns::kMoeSIQ, rows.data_ptr<uint8_t>(), kRow,
                       g_ws.data_ptr(), cur());
}
// sa bf16 [T, 8192] / rows → sd bf16 [T, 2048]
void sdown(int r, torch::Tensor sa, int kind, torch::Tensor sd) {
  want(sa, torch::kBFloat16, ns::kMoeSI, "sa"), want(sd, torch::kBFloat16, ns::kMoeHQ, "sd");
  ns::moe_shared_down(g_sw[r], reinterpret_cast<const bf16*>(sa.data_ptr()), ns::kMoeSI, int(sa.size(0)),
                      ns::Exl3Kind(kind), reinterpret_cast<bf16*>(sd.data_ptr()), ns::kMoeHQ, g_ws.data_ptr(), cur());
}
void sdown_q8(int r, torch::Tensor rows, int kind, torch::Tensor sd) {
  want(rows, torch::kUInt8, kRow, "rows"), want(sd, torch::kBFloat16, ns::kMoeHQ, "sd");
  ns::moe_shared_down_q8(g_sw[r], rows.data_ptr<uint8_t>(), kRow, int(rows.size(0)), ns::Exl3Kind(kind),
                         reinterpret_cast<bf16*>(sd.data_ptr()), ns::kMoeHQ, cur());
}

// ---- the dense library ----------------------------------------------------------------------------------------------
// the operand as the call on x computes it, as rows: [M, in + in/16] uint8
torch::Tensor rotate8_rows(torch::Tensor tr, torch::Tensor suh, torch::Tensor svh, torch::Tensor x, int kind) {
  const auto w = lin(tr, suh, svh);
  const int M = int(x.size(0));
  want(x, torch::kBFloat16, w.in, "x [M, in] bf16");
  auto xq = torch::empty({M, w.in}, x.options().dtype(torch::kUInt8));
  auto sz = torch::empty({w.in / 128, M, 2}, x.options().dtype(torch::kFloat32));
  ns::exl3_rotate8(w, kind, reinterpret_cast<const bf16*>(x.data_ptr()), M, w.in, xq.data_ptr<uint8_t>(),
                   sz.data_ptr<float>(), cur());
  auto zb = sz.permute({1, 0, 2}).contiguous().view(torch::kUInt8).reshape({M, w.in / 16});  // [M][in/128]{s, zs}
  return torch::cat({xq, zb}, 1).contiguous();
}
// y bf16 [M, out] = the kind's call on x (with the workspace: its operand pass + GEMM)
void linear(torch::Tensor tr, torch::Tensor suh, torch::Tensor svh, torch::Tensor x, int kind, torch::Tensor y) {
  const auto w = lin(tr, suh, svh);
  want(x, torch::kBFloat16, w.in, "x"), want(y, torch::kBFloat16, w.out, "y");
  ns::exl3_init();
  void* ws = ws_for(ns::exl3_ws_bytes(w, int(x.size(0))));
  ns::exl3_linear(w, kind, reinterpret_cast<const bf16*>(x.data_ptr()), int(x.size(0)), w.in,
                  reinterpret_cast<bf16*>(y.data_ptr()), cur(), ws);
}
// … on operand rows [M, in + in/16]
void linear_q8(torch::Tensor tr, torch::Tensor suh, torch::Tensor svh, torch::Tensor rows, int kind, torch::Tensor y) {
  const auto w = lin(tr, suh, svh);
  const long ld = w.in + w.in / 16;
  want(rows, torch::kUInt8, ld, "rows"), want(y, torch::kBFloat16, w.out, "y");
  ns::exl3_init();
  const auto* q = rows.data_ptr<uint8_t>();
  ns::exl3_linear_q8(w, kind, q, ld, reinterpret_cast<const float*>(q + w.in), ld, int(rows.size(0)),
                     reinterpret_cast<bf16*>(y.data_ptr()), cur());
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gate_coef", &gate_coef);
  m.def("ffn", &ffn);
  m.def("ffn_q8", &ffn_q8);
  m.def("embed", &embed);
  m.def("embed_q8", &embed_q8);
  m.def("set_shared", &set_shared);
  m.def("sup", &sup);
  m.def("sup_q8", &sup_q8);
  m.def("sdown", &sdown);
  m.def("sdown_q8", &sdown_q8);
  m.def("rotate8_rows", &rotate8_rows);
  m.def("linear", &linear);
  m.def("linear_q8", &linear_q8);
}
