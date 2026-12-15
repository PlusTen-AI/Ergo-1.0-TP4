// load.cu — moe.h moe_load (host code): one MoE layer's router and this rank's quarters of all 256 experts from the
// tensor table (tools/tensor_table.py --world 4, moe-api.md: gate_kernel / router_bias rep; up_proj / down_proj.<e>.*
// the "out" linear rule — trellis d1, svh d0, suh / mul1 rep; expert_output_norm.scale d1). Experts are read in batches
// (Weights::read_many), uploaded as stored and packed on the device (moe_pack_q), each at its own width (moe.h mixed
// widths: a side of one width the one-width kernels take keeps them; else its (offset, k2) table).
#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

#include "core/log.h"
#include "kernels/moe/moe.h"

namespace PLUS_NS {

namespace {
constexpr int32_t kMul1 = int32_t(0x83DCD12Du);  // the mul1 codebook's multiplier (the checkpoint's `mul1` scalar)
constexpr int kBatch = 16;                         // experts a read / upload batch

std::vector<uint8_t> get(const Weights& w, const std::string& n, size_t expect) {
  if (!w.has(n)) qlog::fail("moe", "%s: not in the tensor table", n.c_str());
  auto b = w.slice(n);
  if (expect && b.size() != expect)
    qlog::fail("moe", "%s: %zu bytes on rank %d, expected %zu", n.c_str(), b.size(), w.rank(), expect);
  return b;
}
void need(const Weights& w, const std::string& n, size_t expect) {
  if (!w.has(n)) qlog::fail("moe", "%s: not in the tensor table", n.c_str());
  const size_t b = w.local_bytes(n);
  if (b != expect) qlog::fail("moe", "%s: %zu bytes on rank %d, expected %zu", n.c_str(), b, w.rank(), expect);
}
}  // namespace

void moe_load(const Weights& w, int layer, MoeW& W, std::vector<void*>& allocs, cudaStream_t s) {
  if (w.world() != kMoeWorld) qlog::fail("moe", "quarter split over %d ranks, the table is for %d", kMoeWorld, w.world());
  const int r = w.rank();
  const std::string ff = "layers." + std::to_string(layer) + ".feed_forward.";
  auto dev = [&](size_t n) {
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 16)));
    allocs.push_back(p);
    return p;
  };
  auto put = [&](const void* h, size_t n) {
    void* d = dev(n);
    CUDA_CHECK(cudaMemcpy(d, h, n, cudaMemcpyHostToDevice));
    return d;
  };
  CUDA_CHECK(cudaStreamSynchronize(s));
  {  // router: gate_kernel bf16 [8192, 256] → [256][8192]
    const auto g = get(w, ff + "gate_kernel", size_t(kMoeH) * kMoeE * 2);
    std::vector<uint16_t> t(size_t(kMoeE) * kMoeH);
    const uint16_t* src = reinterpret_cast<const uint16_t*>(g.data());
    for (int k = 0; k < kMoeH; ++k)
      for (int e = 0; e < kMoeE; ++e) t[size_t(e) * kMoeH + k] = src[size_t(k) * kMoeE + e];
    W.router = static_cast<const bf16*>(put(t.data(), t.size() * 2));
  }
  {
    const auto b = get(w, ff + "router_bias", size_t(kMoeE) * 4);
    W.bias = static_cast<const float*>(put(b.data(), b.size()));
  }
  W.rank = r;
  {
    const auto b = get(w, ff + "expert_output_norm.scale", size_t(kMoeE) * kMoeHQ * 4);
    W.enorm = static_cast<const float*>(put(b.data(), b.size()));
  }
  auto ex = [&](int e, const char* proj, const char* part) { return ff + proj + "." + std::to_string(e) + "." + part; };
  // every expert's width from its quarter's shape (rule d1: up [512, 64, 16 K], down [256, 128, 16 K] int16; K 2 / 2.5 /
  // 3 / 3.5 / 4 → k2 = 2 K = shape[2] / 8, 4 … 8 — config.json widths expert_up[L][e] / expert_down[L][e] say the
  // same: tools/tensor_table.py checks them), then the side's plan (widths.h: one width the one-width kernels take, else
  // mixed — the experts back to back in id order either way)
  std::vector<int> ku(kMoeE), kd(kMoeE);
  for (int e = 0; e < kMoeE; ++e) {
    const auto su = w.local_shape(ex(e, "up_proj", "trellis")), sd = w.local_shape(ex(e, "down_proj", "trellis"));
    if (su.size() != 3 || su[0] != kMoeH / 16 || su[1] != kMoeIQ / 16 || sd.size() != 3 || sd[0] != kMoeI / 16 ||
        sd[1] != kMoeHQ / 16)
      qlog::fail("moe", "layer %d expert %d: trellis quarters are not [512, 64, 16 K] / [256, 128, 16 K] (rule d1)",
                 layer, e);
    if (su[2] % 8 || sd[2] % 8 || !moe_k2_any(int(su[2] / 8)) || !moe_k2_any(int(sd[2] / 8)))
      qlog::fail("moe", "layer %d expert %d: widths up %.2f / down %.2f bits (trellis %lld / %lld int16 a tile) — the "
                 "kernels take K 2 / 2.5 / 3 / 3.5 / 4", layer, e, su[2] / 16.0, sd[2] / 16.0, (long long)su[2],
                 (long long)sd[2]);
    ku[e] = int(su[2] / 8), kd[e] = int(sd[2] / 8);
  }
  std::vector<uint32_t> ou, od;
  size_t wu = 0, wd = 0;
  if (!moe_side_plan(ku.data(), kMoeE, true, W.k2u, ou, wu) || !moe_side_plan(kd.data(), kMoeE, false, W.k2d, od, wd))
    qlog::fail("moe", "layer %d: expert widths outside K 2 … 4", layer);
  // staging a batch: the side's widest expert a slot (one width: its bytes — as before)
  const size_t ub = moe_tu_words(*std::max_element(ku.begin(), ku.end())) * 4;
  const size_t db = moe_td_words(*std::max_element(kd.begin(), kd.end())) * 4;
  uint32_t* tu = static_cast<uint32_t*>(dev(wu * 4));  // stored bytes = packed bytes
  uint32_t* td = static_cast<uint32_t*>(dev(wd * 4));
  std::vector<uint16_t> suh_u(size_t(kMoeE) * kMoeH), svh_u(size_t(kMoeE) * kMoeIQ), suh_d(size_t(kMoeE) * kMoeIQ),
      svh_d(size_t(kMoeE) * kMoeHQ), sdw(size_t(kBatch) * kMoeI);
  std::vector<uint8_t> hu(kBatch * ub), hd(kBatch * db);
  std::vector<int32_t> mul(2 * kBatch);
  int16_t *du = nullptr, *dd = nullptr;
  CUDA_CHECK(cudaMalloc(&du, kBatch * ub));
  CUDA_CHECK(cudaMalloc(&dd, kBatch * db));
  for (int b0 = 0; b0 < kMoeE; b0 += kBatch) {
    std::vector<Weights::Job> jobs;
    for (int i = 0; i < kBatch; ++i) {
      const int e = b0 + i;
      need(w, ex(e, "up_proj", "trellis"), moe_tu_words(ku[e]) * 4);
      need(w, ex(e, "down_proj", "trellis"), moe_td_words(kd[e]) * 4);
      need(w, ex(e, "up_proj", "suh"), kMoeH * 2), need(w, ex(e, "up_proj", "svh"), kMoeIQ * 2);
      need(w, ex(e, "down_proj", "suh"), kMoeI * 2), need(w, ex(e, "down_proj", "svh"), kMoeHQ * 2);
      need(w, ex(e, "up_proj", "mul1"), 4), need(w, ex(e, "down_proj", "mul1"), 4);
      jobs.push_back({ex(e, "up_proj", "trellis"), hu.data() + i * ub});
      jobs.push_back({ex(e, "down_proj", "trellis"), hd.data() + i * db});
      jobs.push_back({ex(e, "up_proj", "suh"), suh_u.data() + size_t(e) * kMoeH});
      jobs.push_back({ex(e, "up_proj", "svh"), svh_u.data() + size_t(e) * kMoeIQ});
      jobs.push_back({ex(e, "down_proj", "suh"), sdw.data() + size_t(i) * kMoeI});
      jobs.push_back({ex(e, "down_proj", "svh"), svh_d.data() + size_t(e) * kMoeHQ});
      jobs.push_back({ex(e, "up_proj", "mul1"), &mul[2 * i]});
      jobs.push_back({ex(e, "down_proj", "mul1"), &mul[2 * i + 1]});
    }
    w.read_many(jobs);
    for (int i = 0; i < 2 * kBatch; ++i)
      if (mul[i] != kMul1)
        qlog::fail("moe", "layer %d expert %d: mul1 %d is not the mul1 codebook's", layer, b0 + i / 2, mul[i]);
    for (int i = 0; i < kBatch; ++i)  // the down input signs of this rank's intermediate quarter (its xq rotation)
      std::memcpy(suh_d.data() + size_t(b0 + i) * kMoeIQ, sdw.data() + size_t(i) * kMoeI + size_t(r) * kMoeIQ,
                  kMoeIQ * 2);
    // on s, the pack's stream: a plain cudaMemcpy (legacy stream, pageable) returns before its DMA lands and the pack on
    // the non-blocking s did not wait for it — the batch's last experts were packed from the previous batch's bytes
    // under a concurrent GPU process
    CUDA_CHECK(cudaMemcpyAsync(du, hu.data(), kBatch * ub, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(dd, hd.data(), kBatch * db, cudaMemcpyHostToDevice, s));
    for (int i = 0; i < kBatch; ++i) {
      const int e = b0 + i;
      moe_pack_q(ku[e], kd[e], du + i * ub / 2, dd + i * db / 2, tu + ou[e], td + od[e], s);
    }
    CUDA_CHECK(cudaStreamSynchronize(s));  // the staging is reused
  }
  cudaFree(du), cudaFree(dd);
  W.tu = tu, W.td = td;
  // a mixed side's table (moe.h MoeW::eu / ed): (word offset, k2) by expert
  auto table = [&](const std::vector<uint32_t>& off, const std::vector<int>& k2) {
    std::vector<uint2> t(kMoeE);
    for (int e = 0; e < kMoeE; ++e) t[e] = make_uint2(off[e], uint32_t(k2[e]));
    return static_cast<const uint2*>(put(t.data(), t.size() * sizeof(uint2)));
  };
  W.eu = W.k2u == kMoeMix ? table(ou, ku) : nullptr;
  W.ed = W.k2d == kMoeMix ? table(od, kd) : nullptr;
  W.suh_u = static_cast<const half*>(put(suh_u.data(), suh_u.size() * 2));
  W.svh_u = static_cast<const half*>(put(svh_u.data(), svh_u.size() * 2));
  W.suh_d = static_cast<const half*>(put(suh_d.data(), suh_d.size() * 2));
  W.svh_d = static_cast<const half*>(put(svh_d.data(), svh_d.size() * 2));
}

}  // namespace PLUS_NS
