// Test binding for kernels/moe (moe.h, quarter split): the four ranks' layers and scratches on one GPU — pack a rank's
// expert quarters, route, plan, up, down (and P4500's member ranges), the partial sums of squares, combine
// (tests/test_moe.py only).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <tuple>
#include <vector>

#include "kernels/moe/moe.h"
#include "model/patches.h"

namespace ns = PLUS_NS;

namespace {
constexpr int kR = ns::kMoeWorld;
ns::MoeW g_w[kR];
ns::MoeScratch* g_s[kR] = {};
std::vector<torch::Tensor> g_keep[kR];

cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }
template <class T>
const T* P(const torch::Tensor& t) { return reinterpret_cast<const T*>(t.data_ptr()); }
template <class T>
T* M(torch::Tensor& t) { return reinterpret_cast<T*>(t.data_ptr()); }
void chk(const torch::Tensor& t) { TORCH_CHECK(t.is_contiguous() && t.is_cuda(), "tensor layout"); }
int rk(int r) {
  TORCH_CHECK(r >= 0 && r < kR, "rank");
  return r;
}
torch::TensorOptions opt(torch::ScalarType t) { return torch::TensorOptions().device(torch::kCUDA).dtype(t); }

// one expert's stored quarter slices (int16 CUDA: up [512, 64, 8·k2u], down [256, 128, 8·k2d]) → (tu, td) int32
std::vector<torch::Tensor> pack_q(torch::Tensor up, torch::Tensor down) {
  chk(up), chk(down);
  TORCH_CHECK(up.dtype() == torch::kInt16 && down.dtype() == torch::kInt16 && up.dim() == 3 && down.dim() == 3);
  TORCH_CHECK(up.size(0) == 512 && up.size(1) == 64 && down.size(0) == 256 && down.size(1) == 128, "quarter shapes");
  const int k2u = int(up.size(2)) / 8, k2d = int(down.size(2)) / 8;
#ifdef PLUS_MOE_MIXED
  TORCH_CHECK(up.size(2) % 8 == 0 && down.size(2) % 8 == 0 && ns::moe_k2_any(k2u) && ns::moe_k2_any(k2d), "widths");
#else
  TORCH_CHECK(ns::moe_k2_ok(k2u, k2d));
#endif
  auto tu = torch::empty({int64_t(ns::moe_tu_words(k2u))}, opt(torch::kInt32));
  auto td = torch::empty({int64_t(ns::moe_td_words(k2d))}, opt(torch::kInt32));
  ns::moe_pack_q(k2u, k2d, P<int16_t>(up), P<int16_t>(down), M<uint32_t>(tu), M<uint32_t>(td), cur());
  return {tu, td};
}

// rank r's layer: router [256, 8192] bf16, bias [256], tu [256, words], td [256, words], suh_u [256, 8192],
// svh_u [256, 1024], suh_d [256, 1024] (the rank's entries), svh_d [256, 2048], enorm [256, 2048] fp32
void set_rank(int r, torch::Tensor router, torch::Tensor bias, torch::Tensor tu, torch::Tensor td, torch::Tensor suh_u,
              torch::Tensor svh_u, torch::Tensor suh_d, torch::Tensor svh_d, torch::Tensor enorm, int k2u, int k2d) {
  rk(r);
  g_keep[r] = {router, bias, tu, td, suh_u, svh_u, suh_d, svh_d, enorm};
  for (auto& t : g_keep[r]) chk(t);
  ns::MoeW& W = g_w[r];
  W.router = P<ns::bf16>(router), W.bias = P<float>(bias), W.rank = r;
  W.tu = P<uint32_t>(tu), W.td = P<uint32_t>(td);
  W.suh_u = P<half>(suh_u), W.svh_u = P<half>(svh_u), W.suh_d = P<half>(suh_d), W.svh_d = P<half>(svh_d);
  W.enorm = P<float>(enorm);
  W.k2u = k2u, W.k2d = k2d;
#ifdef PLUS_MOE_MIXED
  W.eu = W.ed = nullptr;  // (one width; set_mix after this for tables)
#endif
}

// mixed widths (moe.h): rank r's sides read through tables — eu / ed int32 CUDA [256, 2] (word offset of expert e's
// packed quarter in the rank's tu / td, its k2), or an empty tensor: that side keeps set_rank's one width. A module
// built against kernels/moe sources from before mixed widths (test_moe.py --xh): set_mix with a table fails, side_plan
// gives the one-width layout (one width, e · words) or fails
torch::Tensor g_eu[kR], g_ed[kR];
void set_mix(int r, torch::Tensor eu, torch::Tensor ed) {
  rk(r);
#ifdef PLUS_MOE_MIXED
  ns::MoeW& W = g_w[r];
  auto one = [&](torch::Tensor& keep, torch::Tensor t, const uint2*& tab, int& k2) {
    if (!t.defined() || t.numel() == 0) return;
    chk(t);
    TORCH_CHECK(t.dtype() == torch::kInt32 && t.dim() == 2 && t.size(0) == ns::kMoeE && t.size(1) == 2, "[256, 2] int32");
    keep = t, tab = reinterpret_cast<const uint2*>(t.data_ptr()), k2 = ns::kMoeMix;
  };
  one(g_eu[r], eu, W.eu, W.k2u);
  one(g_ed[r], ed, W.ed, W.k2d);
#else
  TORCH_CHECK((!eu.defined() || eu.numel() == 0) && (!ed.defined() || ed.numel() == 0),
              "these kernels have no mixed widths");
#endif
}
// widths.h moe_side_plan: k2 [256] → (one width or 0 = mixed, offsets [256], words)
std::tuple<int, std::vector<int64_t>, int64_t> side_plan(std::vector<int> k2, bool up) {
  int one = -1;
  std::vector<int64_t> off(k2.size());
#ifdef PLUS_MOE_MIXED
  std::vector<uint32_t> o32;
  size_t words = 0;
  TORCH_CHECK(ns::moe_side_plan(k2.data(), int(k2.size()), up, one, o32, words), "a width outside 4 … 8");
  for (size_t e = 0; e < k2.size(); ++e) off[e] = o32[e];
#else
  for (int k : k2) TORCH_CHECK(k == k2[0] && (up ? ns::moe_k2_ok(k, 6) : ns::moe_k2_ok(4, k)), "one width only");
  one = k2[0];
  const size_t words = k2.size() * ns::moe_tu_words(one);
  for (size_t e = 0; e < k2.size(); ++e) off[e] = int64_t(e * ns::moe_tu_words(one));
#endif
  return {one, off, int64_t(words)};
}

void scratch(int r, int max_rows) {
  rk(r);
  if (g_s[r]) ns::moe_scratch_free(g_s[r]);
  g_s[r] = ns::moe_scratch(max_rows);
}

std::vector<torch::Tensor> route(int r, torch::Tensor y, bool dec) {
  chk(y);
  const int T = int(y.size(0));
  auto ids = torch::empty({T, ns::kMoeTopK}, opt(torch::kInt32));
  auto w = torch::empty({T, ns::kMoeTopK}, opt(torch::kFloat32));
  ns::moe_route(g_w[rk(r)], g_s[r], P<ns::bf16>(y), T, dec, M<int>(ids), M<float>(w), cur());
  return {ids, w};
}
void route_into(int r, torch::Tensor y, bool dec, torch::Tensor ids, torch::Tensor w) {
  ns::moe_route(g_w[rk(r)], g_s[r], P<ns::bf16>(y), int(y.size(0)), dec, M<int>(ids), M<float>(w), cur());
}
void plan_ids(int r, torch::Tensor ids, bool dec) {
  chk(ids);
  ns::moe_plan_ids(g_w[rk(r)], g_s[r], P<int>(ids), int(ids.size(0)), dec, cur());
}
void up_into(int r, torch::Tensor y, torch::Tensor ids, bool dec, torch::Tensor xq, int64_t ldq) {
  ns::moe_up(g_w[rk(r)], g_s[r], P<ns::bf16>(y), P<int>(ids), int(y.size(0)), dec, M<half>(xq), ldq, cur());
}
torch::Tensor up(int r, torch::Tensor y, torch::Tensor ids, bool dec) {
  chk(y), chk(ids);
  auto xq = torch::empty({y.size(0), ns::kMoeXq}, opt(torch::kFloat16));
  up_into(r, y, ids, dec, xq, ns::kMoeXq);
  return xq;
}
void down(int r, torch::Tensor xg, bool dec) {
  chk(xg);
  TORCH_CHECK(xg.dtype() == torch::kFloat16 && xg.size(1) == ns::kMoeXg, "xg [T, 32768] fp16");
  ns::moe_down(g_w[rk(r)], g_s[r], P<half>(xg), int(xg.size(0)), dec, cur());
}
// P4500: the member-range entries (prefill kind) — xm / xgm fp16 [8 T, ld] by member
void up_rot(int r, torch::Tensor y, torch::Tensor ids) {
  chk(y), chk(ids);
  ns::moe_up_rot(g_w[rk(r)], g_s[r], P<ns::bf16>(y), P<int>(ids), int(y.size(0)), cur());
}
void up_part(int r, int T, int m0, int m1, torch::Tensor xm, int64_t off, int64_t ld) {
  chk(xm);
  ns::moe_up_part(g_w[rk(r)], g_s[r], T, m0, m1, M<half>(xm) + off, ld, cur());
}
void down_part(int r, int T, int m0, int m1, torch::Tensor xgm) {
  chk(xgm);
  TORCH_CHECK(xgm.dtype() == torch::kFloat16 && xgm.size(1) == ns::kMoeI, "xgm [8 T, 4096] fp16");
  ns::moe_down_part(g_w[rk(r)], g_s[r], P<half>(xgm), T, m0, m1, cur());
}
// prefill_8bit (fm 0 int8, 1 fp8): byte tensors (uint8) in moe.h's layouts — plain xq [T, 8 PC] (a rank's pieces of each
// token row; the test gathers [T, 4, 8 PC]), xg [T, 32 PC]; members xm / xgm [8 T, 4 PC] (rank r's piece at off r·PC)
void up8_into(int r, torch::Tensor y, torch::Tensor ids, int fm, torch::Tensor xq, int64_t off, int64_t ldq) {
  chk(y), chk(ids), chk(xq);
  ns::moe_up8(g_w[rk(r)], g_s[r], P<ns::bf16>(y), P<int>(ids), int(y.size(0)), fm, M<uint8_t>(xq) + off, ldq, cur());
}
void down8(int r, torch::Tensor xg, int fm) {
  chk(xg);
  TORCH_CHECK(xg.dtype() == torch::kUInt8 && xg.size(1) == ns::moe_q8_row(fm), "xg [T, 32 PC] uint8");
  ns::moe_down8(g_w[rk(r)], g_s[r], P<uint8_t>(xg), int(xg.size(0)), fm, cur());
}
void up_part8(int r, int T, int m0, int m1, int fm, torch::Tensor xm, int64_t off, int64_t ld) {
  chk(xm);
  ns::moe_up_part8(g_w[rk(r)], g_s[r], T, m0, m1, fm, M<uint8_t>(xm) + off, ld, cur());
}
void down_part8(int r, int T, int m0, int m1, int fm, torch::Tensor xgm) {
  chk(xgm);
  TORCH_CHECK(xgm.dtype() == torch::kUInt8 && xgm.size(1) == 4 * ns::moe_q8_piece(fm), "xgm [8 T, 4 PC] uint8");
  ns::moe_down_part8(g_w[rk(r)], g_s[r], P<uint8_t>(xgm), T, m0, m1, fm, cur());
}
// the raw probe: raw fp32 (CUDA, contiguous) or an empty tensor (off)
torch::Tensor g_raw;
void q8_form(int nw_up, int nw_dn, torch::Tensor raw) {
  g_raw = raw;
  float* p = nullptr;
  if (raw.defined() && raw.numel() > 0) {
    chk(raw);
    TORCH_CHECK(raw.dtype() == torch::kFloat32, "raw fp32");
    p = M<float>(raw);
  }
  ns::moe_test_q8_form(nw_up, nw_dn, p);
}
void ss_into(int r, torch::Tensor sd, torch::Tensor ss) {
  ns::moe_ss(g_s[rk(r)], P<ns::bf16>(sd), sd.size(1), int(sd.size(0)), M<float>(ss), cur());
}
torch::Tensor ss(int r, torch::Tensor sd) {
  chk(sd);
  auto o = torch::empty({sd.size(0), ns::kMoeSsRow}, opt(torch::kFloat32));
  ss_into(r, sd, o);
  return o;
}
void combine_into(int r, torch::Tensor snorm, torch::Tensor ss, torch::Tensor sd, torch::Tensor ids, torch::Tensor w,
                  torch::Tensor out, int64_t ldo) {
  ns::moe_combine(g_w[rk(r)], P<float>(snorm), g_s[r], P<float>(ss), P<ns::bf16>(sd), sd.size(1), P<int>(ids),
                  P<float>(w), int(sd.size(0)), M<ns::bf16>(out), ldo, cur());
}
torch::Tensor combine(int r, torch::Tensor snorm, torch::Tensor ss, torch::Tensor sd, torch::Tensor ids,
                      torch::Tensor w) {
  chk(snorm), chk(ss), chk(sd), chk(ids), chk(w);
  auto out = torch::empty({sd.size(0), ns::kMoeHQ}, opt(torch::kBFloat16));
  combine_into(r, snorm, ss, sd, ids, w, out, ns::kMoeHQ);
  return out;
}
torch::Tensor logits(int r, int T) {
  auto o = torch::empty({T, 2, ns::kMoeE}, opt(torch::kFloat32));
  cudaMemcpyAsync(o.data_ptr(), ns::moe_logits(g_s[rk(r)]), size_t(T) * 2 * ns::kMoeE * 4, cudaMemcpyDeviceToDevice,
                  cur());
  return o;
}
std::vector<int> info(int r) {
  int v[3];
  cudaMemcpy(v, ns::moe_info(g_s[rk(r)]), 12, cudaMemcpyDeviceToHost);
  return {v[0], v[1], v[2]};
}
// the plan of the last route / plan_ids: info [3], items int32 [items, 4], members [8 T]
std::vector<torch::Tensor> plan_state(int r) {
  const auto inf = info(r);
  auto items = torch::empty({inf[0], 4}, opt(torch::kInt32)), members = torch::empty({inf[2]}, opt(torch::kInt32));
  cudaMemcpyAsync(items.data_ptr(), ns::moe_items(g_s[r]), size_t(inf[0]) * 16, cudaMemcpyDeviceToDevice, cur());
  cudaMemcpyAsync(members.data_ptr(), ns::moe_members(g_s[r]), size_t(inf[2]) * 4, cudaMemcpyDeviceToDevice, cur());
  return {torch::tensor({inf[0], inf[1], inf[2]}, opt(torch::kInt32)), items, members};
}
torch::Tensor yq(int r, int T) {
  auto o = torch::empty({int64_t(T) * ns::kMoeTopK, ns::kMoeHQ}, opt(torch::kBFloat16));
  cudaMemcpyAsync(o.data_ptr(), ns::moe_yq(g_s[rk(r)]), size_t(T) * ns::kMoeTopK * ns::kMoeHQ * 2,
                  cudaMemcpyDeviceToDevice, cur());
  return o;
}
// one packed quarter (CUDA int32) → (W'_up [8192, 1024], W'_down [4096, 2048]) fp16
std::vector<torch::Tensor> wprime(torch::Tensor tu, torch::Tensor td, int k2u, int k2d) {
  chk(tu), chk(td);
  auto wu = torch::empty({ns::kMoeH, ns::kMoeIQ}, opt(torch::kFloat16));
  auto wd = torch::empty({ns::kMoeI, ns::kMoeHQ}, opt(torch::kFloat16));
  ns::moe_wprime(P<uint32_t>(tu), P<uint32_t>(td), k2u, k2d, M<half>(wu), M<half>(wd), cur());
  return {wu, wd};
}
void read_experts(int r, torch::Tensor ex) {
  chk(ex);
  ns::moe_read_experts(g_w[rk(r)], P<int>(ex), int(ex.numel()), cur());
}
void poison(int r) { ns::moe_scratch_poison(g_s[rk(r)], cur()); }
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("pack_q", &pack_q);
  m.def("set_rank", &set_rank);
  m.def("set_mix", &set_mix);
  m.def("side_plan", &side_plan);
  m.def("scratch", &scratch);
  m.def("scratch_bytes", [](int r) { return ns::moe_scratch_bytes(r); });
  m.def("route", &route);
  m.def("route_into", &route_into);
  m.def("plan_ids", &plan_ids);
  m.def("up", &up);
  m.def("up_into", &up_into);
  m.def("down", &down);
  m.def("up_rot", &up_rot);
  m.def("up_part", &up_part);
  m.def("down_part", &down_part);
  m.def("up8_into", &up8_into);
  m.def("down8", &down8);
  m.def("up_part8", &up_part8);
  m.def("down_part8", &down_part8);
  m.def("q8_form", &q8_form);
  m.def("q8_piece", [](int fm) { return ns::moe_q8_piece(fm); });
  m.def("ss", &ss);
  m.def("ss_into", &ss_into);
  m.def("combine", &combine);
  m.def("combine_into", &combine_into);
  m.def("logits", &logits);
  m.def("info", &info);
  m.def("plan_state", &plan_state);
  m.def("yq", &yq);
  m.def("wprime", &wprime);
  m.def("read_experts", &read_experts);
  m.def("poison", &poison);
  m.def("router_warps", [](int w) { ns::moe_test_router_warps(w); });
  m.def("patch", [](std::string name, bool on) { ns::patch::set(name, on); });
  m.def("pf_form", [](int nw_up, int nw_dn, int fl) { ns::moe_test_pf_form(nw_up, nw_dn, fl); });
  m.def("pf_occ", [](int nw) { return ns::moe_test_pf_occ(nw); });
}
