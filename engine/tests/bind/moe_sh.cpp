// Test binding for kernels/moe shared.cu (moe_shared_up / moe_shared_down: the shared expert's output quarter on the
// dense EXL3 library, built with tests/bind/exl3d_k.cu at the library's defaults) — four ranks on one GPU
// (tests/test_moe.py only).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <vector>

#include "kernels/moe/moe.h"

namespace ns = PLUS_NS;

namespace {
constexpr int kR = ns::kMoeWorld;
ns::MoeSharedW g_sw[kR];
std::vector<torch::Tensor> g_keep[kR];
torch::Tensor g_ws;
cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }

ns::Exl3Lin lin(torch::Tensor tr, torch::Tensor suh, torch::Tensor svh) {
  TORCH_CHECK(tr.is_cuda() && tr.is_contiguous() && tr.dtype() == torch::kInt16 && tr.dim() == 3);
  ns::Exl3Lin L;
  L.in = int(tr.size(0)) * 16, L.out = int(tr.size(1)) * 16, L.bits = int(tr.size(2)) / 16, L.cb = ns::kExl3Mul1;
  L.trellis = reinterpret_cast<const uint16_t*>(tr.data_ptr());
  L.suh = reinterpret_cast<const half*>(suh.data_ptr());
  L.svh = reinterpret_cast<const half*>(svh.data_ptr());
  return L;
}

// rank r: up trellis [512, 128, 16 K] (its 2048 output columns), down [512, 128, 16 K] (its 2048 output columns);
// suh [8192] / svh [2048] fp16; snorm [2048] fp32 (its entries)
void set_shared(int r, torch::Tensor ut, torch::Tensor us, torch::Tensor uv, torch::Tensor dt, torch::Tensor ds,
                torch::Tensor dv, torch::Tensor snorm, int max_rows) {
  TORCH_CHECK(r >= 0 && r < kR);
  g_keep[r] = {ut, us, uv, dt, ds, dv, snorm};
  for (auto& t : g_keep[r]) TORCH_CHECK(t.is_cuda() && t.is_contiguous());
  g_sw[r].up = lin(ut, us, uv), g_sw[r].down = lin(dt, ds, dv);
  g_sw[r].snorm = reinterpret_cast<const float*>(snorm.data_ptr());
  ns::exl3_init();
  const int64_t need = int64_t(ns::moe_shared_ws_bytes(g_sw[r], max_rows));
  if (!g_ws.defined() || g_ws.numel() < need) g_ws = torch::empty({need}, ut.options().dtype(torch::kUInt8));
}
ns::Exl3Kind kind(bool dec) { return dec ? ns::kExl3Dec : ns::kExl3Prefill; }
void up_into(int r, torch::Tensor y, bool dec, torch::Tensor sa, int64_t lsa) {
  ns::moe_shared_up(g_sw[r], reinterpret_cast<const ns::bf16*>(y.data_ptr()), int(y.size(0)), kind(dec),
                    reinterpret_cast<ns::bf16*>(sa.data_ptr()), lsa, g_ws.data_ptr(), cur());
}
void down_into(int r, torch::Tensor sa, bool dec, torch::Tensor sd) {
  ns::moe_shared_down(g_sw[r], reinterpret_cast<const ns::bf16*>(sa.data_ptr()), sa.size(1), int(sa.size(0)), kind(dec),
                      reinterpret_cast<ns::bf16*>(sd.data_ptr()), sd.size(1), g_ws.data_ptr(), cur());
}
// W' [in, out] fp16 of rank r's up (0) / down (1) quarter as the dense kernels decode it
torch::Tensor wprime(int r, int which) {
  const ns::Exl3Lin& L = which ? g_sw[r].down : g_sw[r].up;
  auto o = torch::empty({L.in, L.out}, torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat16));
  ns::exl3_reconstruct(L, reinterpret_cast<half*>(o.data_ptr()), cur());
  return o;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("set_shared", &set_shared);
  m.def("up_into", &up_into);
  m.def("down_into", &down_into);
  m.def("wprime", &wprime);
}
