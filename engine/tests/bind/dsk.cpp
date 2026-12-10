// dsk.cpp — engine/tests/test_dsk.py: the common DSpark drafter (core/drafter.h) with Ergo's drafter (model/draft.h)
// on one GPU, its own ring caches and synthetic target pieces (a bf16 embedding table, an NVFP4 head). World 1 (one
// instance); world W with every rank in this process (threads; the collectives by an in-process stand-in: fp32
// rank-order sums with one rounding, row gathers); or rank 0 of world W alone with no-op collectives (a rank's work,
// for timing).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <chrono>
#include <condition_variable>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "core/drafter.h"
#include "core/log.h"
#include "core/program.h"
#include "core/spec.h"
#include "kernels/dsk/dsk.h"
#include "kernels/linear/linear.h"
#include "model/draft.h"
#include "model/patches.h"

using namespace PLUS_NS;

namespace {

constexpr int kV = 262144, kH = 8192;

float bf2f(uint16_t x) {
  const uint32_t u = uint32_t(x) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
uint16_t f2bf(float f) {  // round to nearest even (finite values)
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return uint16_t(u >> 16);
}

struct Hub {
  std::mutex m;
  std::condition_variable cv;
  int n = 0, W = 1;
  long gen = 0;
  void* p[8] = {};
  AgPiece pc[8];
  void wait() {
    std::unique_lock<std::mutex> l(m);
    const long g = gen;
    if (++n == W) {
      n = 0, gen++;
      cv.notify_all();
    } else {
      cv.wait(l, [&] { return gen != g; });
    }
  }
};
class HubComm final : public PComm {
 public:
  HubComm(int r, Hub* h) : r_(r), h_(h) {}
  int rank() const override { return r_; }
  int world() const override { return h_->W; }
  int all_reduce(void* buf, size_t n, bool f32, cudaStream_t s, bool) override {
    if (f32) qlog::fail("hub", "all_reduce f32");
    CUDA_CHECK(cudaStreamSynchronize(s));
    h_->p[r_] = buf;
    h_->wait();
    if (r_ == 0) {  // fp32 sums in rank order, one rounding, written to every rank's buffer
      std::vector<uint16_t> x(n);
      std::vector<float> a(n, 0.f);
      for (int q = 0; q < h_->W; q++) {
        CUDA_CHECK(cudaMemcpy(x.data(), h_->p[q], n * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < n; i++) a[i] += bf2f(x[i]);
      }
      for (size_t i = 0; i < n; i++) x[i] = f2bf(a[i]);
      for (int q = 0; q < h_->W; q++) CUDA_CHECK(cudaMemcpy(h_->p[q], x.data(), n * 2, cudaMemcpyHostToDevice));
    }
    h_->wait();
    return -1;
  }
  int reduce_scatter(bf16*, size_t, cudaStream_t, bool) override { qlog::fail("hub", "reduce_scatter"); }
  int gather_rows(const AgPiece* p, int np, int M, cudaStream_t s, bool) override {
    if (np != 1) qlog::fail("hub", "gather of %d pieces", np);
    CUDA_CHECK(cudaStreamSynchronize(s));
    h_->pc[r_] = p[0];
    h_->wait();
    for (int q = 0; q < h_->W; q++) {
      const AgPiece& a = h_->pc[q];
      CUDA_CHECK(cudaMemcpy2DAsync(static_cast<uint8_t*>(p[0].dst) + p[0].off + q * p[0].stride, p[0].dst_ld, a.src,
                                   a.src_ld, a.width, M, cudaMemcpyDeviceToDevice, s));
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    h_->wait();
    return -1;
  }
  void join(int, cudaStream_t) override {}

 private:
  int r_;
  Hub* h_;
};
class NullComm final : public PComm {  // rank 0 of world W alone: the collectives do nothing (timing)
 public:
  explicit NullComm(int W) : W_(W) {}
  int rank() const override { return 0; }
  int world() const override { return W_; }
  int all_reduce(void*, size_t, bool, cudaStream_t, bool) override { return -1; }
  int reduce_scatter(bf16*, size_t, cudaStream_t, bool) override { return -1; }
  int gather_rows(const AgPiece*, int, int, cudaStream_t, bool) override { return -1; }
  void join(int, cudaStream_t) override {}

 private:
  int W_;
};

struct Inst {
  ErgoDraft e;
  std::unique_ptr<Spec> sp;
  std::unique_ptr<PComm> comm;
  Lin head;
  std::vector<uint8_t*> kv;
  cudaStream_t s = nullptr;
};
struct Group {
  std::vector<std::unique_ptr<Inst>> r;
  Hub hub;
  bool null = false;
  int W = 1, slots = 0;
  dsk::Switches sw;
};
std::vector<std::unique_ptr<Group>> G;

// embed: cuda bf16 [V][H] (shared); hc / hs: cpu uint8 NVFP4 head codes [V][H/2] / scales [V][H/16], g — or hc a cpu
// bf16 head [V][H] (a bf16 Lin, the real head's values; hs unused)
int make(const std::string& dir, int world, bool null, int slots, int ctx_rows, torch::Tensor embed, torch::Tensor hc,
         torch::Tensor hs, double g) {
  TORCH_CHECK(embed.is_cuda() && embed.is_contiguous() && embed.size(0) == kV && embed.size(1) == kH);
  const bool hb16 = hc.scalar_type() == torch::kBFloat16;
  TORCH_CHECK(hc.is_cpu() && hc.is_contiguous() && hc.size(0) == kV && (hb16 || (hs.is_cpu() && hs.is_contiguous())));
  auto gr = std::make_unique<Group>();
  gr->W = world, gr->null = null, gr->slots = slots, gr->hub.W = world;
  const int Vp = kV / world;
  const bf16* table = reinterpret_cast<const bf16*>(embed.data_ptr());
  for (int rk = 0; rk < (null ? 1 : world); rk++) {
    auto in = std::make_unique<Inst>();
    CUDA_CHECK(cudaStreamCreateWithFlags(&in->s, cudaStreamNonBlocking));
    if (null) in->comm = std::make_unique<NullComm>(world);
    else if (world > 1) in->comm = std::make_unique<HubComm>(rk, &gr->hub);
    if (hb16)
      in->head = lin_make(WMat::BF16, Vp, kH, reinterpret_cast<const uint8_t*>(hc.data_ptr()) + size_t(rk) * Vp * kH * 2,
                          nullptr, 0, kPack12None);
    else
      in->head = lin_load_nvfp4(Vp, kH, hc.data_ptr<uint8_t>() + size_t(rk) * Vp * kH / 2,
                                hs.data_ptr<uint8_t>() + size_t(rk) * Vp * kH / 16, float(g));
    dsk::Hooks hk;
    hk.embed = [table](const int* tok, int B, bf16* out, cudaStream_t s) { dsk::take_rows(table, kH, tok, B, out, s); };
    const Lin* hp = &in->head;
    hk.head = [hp](const bf16* h, int M, float* out, cudaStream_t s) { lin_forward_f32(*hp, h, out, M, s); };
    ErgoDraft::Init ei;
    ei.dir = dir, ei.rank = rk, ei.world = world, ei.comm = in->comm.get(), ei.slots = slots, ei.ctx_rows = ctx_rows;
    in->e.load(ei, hk, in->s);
    dsk::Drafter& d = in->e.d;
    const long long R = d.ring_rows(), row = (long long)d.row_bytes();
    std::vector<dsk::Cache> v(kDrLayers);
    for (int l = 0; l < kDrLayers; l++) {
      uint8_t* p = nullptr;
      CUDA_CHECK(cudaMalloc(&p, size_t(slots) * R * row));
      CUDA_CHECK(cudaMemset(p, 0, size_t(slots) * R * row));
      in->kv.push_back(p);
      v[l] = dsk::Cache{p, R * row, int(R)};
    }
    d.caches(v.data());
    in->sp = std::make_unique<Spec>(slots, slots * 9, d.drafts(), kV, in->s, world > 1 ? world : 2);  // (P019 records: 2 or 4)
    gr->r.push_back(std::move(in));
  }
  G.push_back(std::move(gr));
  return int(G.size()) - 1;
}
void set_sw(int h, bool graph, bool pdl, bool agree, bool ctx_pin) {
  Group& g = *G.at(h);
  g.sw.graph = graph, g.sw.pdl = pdl, g.sw.agree = agree, g.sw.ctx_pin = ctx_pin;
}
template <typename F>
void each(Group& g, F f) {  // every rank (threads when the collectives pair up)
  if (g.r.size() == 1) {
    f(*g.r[0]);
    return;
  }
  std::vector<std::thread> th;
  for (auto& in : g.r) th.emplace_back([&f, p = in.get()] { f(*p); });
  for (auto& t : th) t.join();
}
// taps: cuda bf16 [M][5 · 8192]
void ctx(int h, torch::Tensor taps, std::vector<int> pos, std::vector<int> slot) {
  TORCH_CHECK(taps.is_cuda() && taps.is_contiguous() && taps.size(1) == kDrTaps * kH && taps.size(0) == long(pos.size()));
  Group& g = *G.at(h);
  dsk::Switches sw = g.sw;
  if (g.W > 1 && !g.null) sw.graph = false;
  each(g, [&](Inst& in) {
    in.e.d.ctx(reinterpret_cast<const bf16*>(taps.data_ptr()), pos, slot, in.s, sw);
    CUDA_CHECK(cudaStreamSynchronize(in.s));
  });
}
// a sequence: (slot, pos, last, temp, top_k, top_p, min_p, seed)
using SeqT = std::tuple<int, int, int, float, int, float, float, int64_t>;
std::vector<SpecSeq> seqs_of(const std::vector<SeqT>& v) {
  std::vector<SpecSeq> q(v.size());
  for (size_t b = 0; b < v.size(); b++) {
    q[b].slot = std::get<0>(v[b]), q[b].pos = std::get<1>(v[b]), q[b].last = std::get<2>(v[b]);
    q[b].temp = std::get<3>(v[b]), q[b].top_k = std::get<4>(v[b]), q[b].top_p = std::get<5>(v[b]);
    q[b].min_p = std::get<6>(v[b]), q[b].seed = uint64_t(std::get<7>(v[b])), q[b].src_ok = true;
  }
  return q;
}
using Out = std::vector<std::tuple<std::vector<std::vector<int>>, std::vector<std::vector<float>>,
                                   std::vector<std::vector<float>>>>;
Out run(Group& g, const std::vector<SeqT>& v, bool adapt, long max_pos) {
  std::vector<std::vector<SpecSeq>> q(g.r.size());
  dsk::Switches sw = g.sw;
  sw.adapt = adapt;
  if (g.W > 1 && !g.null) sw.graph = false;  // (the stand-in's collectives wait on the host: not capturable)
  for (size_t rk = 0; rk < g.r.size(); rk++) q[rk] = seqs_of(v);
  std::vector<std::thread> th;
  auto f = [&](size_t rk) {
    Inst& in = *g.r[rk];
    std::vector<SpecSeq*> p;
    for (auto& x : q[rk]) p.push_back(&x);
    in.e.d.draft(p, in.sp.get(), max_pos, in.s, sw);
    CUDA_CHECK(cudaStreamSynchronize(in.s));
  };
  if (g.r.size() == 1) f(0);
  else {
    for (size_t rk = 0; rk < g.r.size(); rk++) th.emplace_back(f, rk);
    for (auto& t : th) t.join();
  }
  Out out(g.r.size());
  for (size_t rk = 0; rk < g.r.size(); rk++)
    for (auto& x : q[rk]) {
      std::get<0>(out[rk]).push_back(x.drafts), std::get<1>(out[rk]).push_back(x.qp);
      std::get<2>(out[rk]).push_back(x.conf);
    }
  return out;
}
py::object draft(int h, std::vector<SeqT> v, bool adapt, long max_pos) {
  auto o = run(*G.at(h), v, adapt, max_pos);
  py::list l;
  for (auto& r : o) l.append(py::make_tuple(std::get<0>(r), std::get<1>(r), std::get<2>(r)));
  return l;
}
// step i, sequence b of the last draft: the ranks' logit parts joined → bf16 [V] (null: rank 0's part only)
torch::Tensor z(int h, int i, int b) {
  Group& g = *G.at(h);
  const int Vp = kV / g.W;
  auto t = torch::zeros({long(Vp) * long(g.r.size())}, torch::dtype(torch::kBFloat16).device(torch::kCUDA));
  for (size_t rk = 0; rk < g.r.size(); rk++)
    CUDA_CHECK(cudaMemcpy(reinterpret_cast<uint8_t*>(t.data_ptr()) + rk * size_t(Vp) * 2, g.r[rk]->e.d.dbg_z(i, b),
                          size_t(Vp) * 2, cudaMemcpyDeviceToDevice));
  return t;
}
// rank `rank`'s final-norm rows of the last draft call: bf16 [rows][H]
torch::Tensor hrows(int h, int rank, int rows) {
  Inst& in = *G.at(h)->r.at(rank);
  auto t = torch::empty({rows, kH}, torch::dtype(torch::kBFloat16).device(torch::kCUDA));
  CUDA_CHECK(cudaMemcpy(t.data_ptr(), in.e.d.dbg_h(), size_t(rows) * kH * 2, cudaMemcpyDeviceToDevice));
  return t;
}
torch::Tensor qrow(int h, int rank, int slot, int i) {
  Inst& in = *G.at(h)->r.at(rank);
  const int nd = in.e.d.drafts();
  auto t = torch::empty({kV}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  CUDA_CHECK(cudaMemcpy(t.data_ptr(), in.sp->qs + (size_t(slot) * nd + i) * kV, size_t(kV) * 4, cudaMemcpyDeviceToDevice));
  return t;
}
// rank `rank`'s cache rows of a layer: n positions from p0 of a slot (ring addressed) → uint8 [n][row bytes]
torch::Tensor cache_rows(int h, int rank, int layer, int slot, long p0, int n) {
  Inst& in = *G.at(h)->r.at(rank);
  const long long R = in.e.d.ring_rows(), row = (long long)in.e.d.row_bytes();
  auto t = torch::empty({n, long(row)}, torch::dtype(torch::kUInt8).device(torch::kCUDA));
  for (int i = 0; i < n; i++)
    CUDA_CHECK(cudaMemcpy(t.data_ptr<uint8_t>() + size_t(i) * row,
                          in.kv[layer] + slot * R * row + ((p0 + i) % R) * row, row, cudaMemcpyDeviceToDevice));
  return t;
}
double weight_gib(int h) { return G.at(h)->r.at(0)->e.d.weight_gib(); }
// ms per draft call (after a key's eager and capturing calls)
double time_draft(int h, std::vector<SeqT> v, int iters, long max_pos) {
  Group& g = *G.at(h);
  run(g, v, false, max_pos), run(g, v, false, max_pos), run(g, v, false, max_pos);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto t0 = std::chrono::steady_clock::now();
  for (int k = 0; k < iters; k++) run(g, v, false, max_pos);
  CUDA_CHECK(cudaDeviceSynchronize());
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
}
double time_ctx(int h, torch::Tensor taps, std::vector<int> pos, std::vector<int> slot, int iters) {
  Group& g = *G.at(h);
  Inst& in = *g.r.at(0);
  const bf16* tp = reinterpret_cast<const bf16*>(taps.data_ptr());
  in.e.d.ctx(tp, pos, slot, in.s, g.sw);
  CUDA_CHECK(cudaStreamSynchronize(in.s));
  const auto t0 = std::chrono::steady_clock::now();
  for (int k = 0; k < iters; k++) in.e.d.ctx(tp, pos, slot, in.s, g.sw);
  CUDA_CHECK(cudaStreamSynchronize(in.s));
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
}
// kernels/linear: lin_load_nvfp4 of (codes, scales, g) == lin_make_nvfp4 of the bf16 matrix — the device bytes
bool nvfp4_same(torch::Tensor w, torch::Tensor codes, torch::Tensor scales, double g) {
  TORCH_CHECK(w.is_cpu() && w.is_contiguous() && w.scalar_type() == torch::kBFloat16 && codes.is_cpu() && scales.is_cpu());
  const int n = int(w.size(0)), k = int(w.size(1));
  Lin a = lin_make_nvfp4(n, k, reinterpret_cast<const bf16*>(w.data_ptr()));
  Lin b = lin_load_nvfp4(n, k, codes.data_ptr<uint8_t>(), scales.data_ptr<uint8_t>(), float(g));
  // scales: 32 B a (16-row tile, k32 block) — npad · k / 16 bytes (kernels/linear nvfp4_upload)
  const size_t nw = size_t(a.npad) * k / 2, ns = size_t(a.npad) / 16 * (k / 32) * 32;
  std::vector<uint8_t> x(nw), y(nw), u(ns), v(ns);
  CUDA_CHECK(cudaMemcpy(x.data(), a.w, nw, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(y.data(), b.w, nw, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(u.data(), a.s, ns, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(v.data(), b.s, ns, cudaMemcpyDeviceToHost));
  const bool same = x == y && u == v && a.gs == b.gs;
  lin_free(a), lin_free(b);
  return same;
}

// core/spec Spec::round with prob drafts drawn at the temperature only (QDraw tp 1, tk 0 — the dsk drafter's) while
// the sequence samples with top_p / top_k: a stand-in target whose every verify row is p, drafts d_i ~ q (sample_rows
// at T, no truncation); per round the first emitted token, the drafts verified and accepted. trials rounds, k drafts.
py::tuple spec_check(torch::Tensor p, torch::Tensor q, double temp, double top_p, int top_k, int k, int trials,
                     int64_t seed0) {
  TORCH_CHECK(p.is_cpu() && q.is_cpu() && p.numel() == q.numel() && p.scalar_type() == torch::kFloat32 &&
              q.scalar_type() == torch::kFloat32 && k >= 1 && k <= 8);
  const int V = int(p.numel()), LR = k + 1;
  cudaStream_t s = c10::cuda::getCurrentCUDAStream().stream();
  Spec sp(1, LR, 8, V, s, 2);
  sp.qs_alloc();
  float *prow = nullptr, *qrow = nullptr, *tf = nullptr, *pr = nullptr;
  int *ti = nullptr, *tok = nullptr;
  uint64_t *sd = nullptr, *ct = nullptr;
  CUDA_CHECK(cudaMalloc(&prow, size_t(LR) * V * 4));
  CUDA_CHECK(cudaMalloc(&qrow, size_t(k) * V * 4));
  CUDA_CHECK(cudaMalloc(&tf, 3 * 8 * 4));
  CUDA_CHECK(cudaMalloc(&pr, 8 * 4));
  CUDA_CHECK(cudaMalloc(&ti, 8 * 4));
  CUDA_CHECK(cudaMalloc(&tok, 8 * 4));
  CUDA_CHECK(cudaMalloc(&sd, 8 * 8));
  CUDA_CHECK(cudaMalloc(&ct, 8 * 8));
  for (int i = 0; i < LR; i++)
    CUDA_CHECK(cudaMemcpy(prow + size_t(i) * V, p.data_ptr<float>(), size_t(V) * 4, cudaMemcpyHostToDevice));
  for (int i = 0; i < k; i++)
    CUDA_CHECK(cudaMemcpy(qrow + size_t(i) * V, q.data_ptr<float>(), size_t(V) * 4, cudaMemcpyHostToDevice));
  {
    std::vector<float> h(3 * 8);
    for (int i = 0; i < 8; i++) h[i] = float(temp), h[8 + i] = 1.f, h[16 + i] = 0.f;  // T, top_p 1, min_p 0
    CUDA_CHECK(cudaMemcpy(tf, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(ti, 0, 8 * 4));  // top_k 0
  }
  SpecTarget tg;
  tg.reserve = [](const std::vector<int>&, const std::vector<long>&) {};
  tg.verify = [&](const std::vector<int>& ids, const std::vector<int>&, const std::vector<int>&, const std::vector<int>&,
                  bool) -> const float* {
    TORCH_CHECK(int(ids.size()) <= LR);
    return prow;
  };
  tg.commit = [](const std::vector<SpecSeq*>&, const std::vector<int>&, const std::vector<int>&,
                 const std::vector<int>&) {};
  tg.draft = [](const std::vector<SpecSeq*>&) {};
  std::vector<int64_t> first(trials);
  long ver = 0, acc = 0;
  for (int t = 0; t < trials; t++) {
    SpecSeq q_;
    q_.slot = 0, q_.pos = 100, q_.last = 0, q_.temp = float(temp), q_.top_p = float(top_p), q_.top_k = top_k;
    q_.seed = uint64_t(seed0) + uint64_t(t) * 7919u, q_.src_ok = true;
    // the drafts: k draws from q at T (no truncation), their rows kept as the round's q
    std::vector<uint64_t> hs(k, q_.seed ^ 0x5bd1e995ull), hc(k);
    for (int i = 0; i < k; i++) hc[i] = (1ull << 62) | uint64_t(i);
    CUDA_CHECK(cudaMemcpy(sd, hs.data(), k * 8, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ct, hc.data(), k * 8, cudaMemcpyHostToDevice));
    sample_rows(qrow, k, V, tf, ti, tf + 8, tf + 16, sd, ct, tok, pr, s);
    std::vector<int> d(k);
    std::vector<float> qp(k);
    CUDA_CHECK(cudaMemcpyAsync(d.data(), tok, k * 4, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(qp.data(), pr, k * 4, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(sp.qs, qrow, size_t(k) * V * 4, cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    q_.drafts = d, q_.qp = qp;
    sp.qd[0] = Spec::QDraw{true, float(temp), 1.f, 0.f, 0};
    std::vector<SpecSeq*> v{&q_};
    const auto out = sp.round(tg, v, false, false, 0.f);
    first[t] = out.at(0).at(0);
    ver += sp.verified.at(0);
    const int a = int(out[0].size()) - 1;
    acc += a;
  }
  for (void* x : std::initializer_list<void*>{prow, qrow, tf, pr, ti, tok, sd, ct}) cudaFree(x);
  return py::make_tuple(first, ver, acc);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("spec_check", &spec_check);
  m.def("make", &make);
  m.def("set_sw", &set_sw);
  m.def("ctx", &ctx);
  m.def("draft", &draft);
  m.def("z", &z);
  m.def("hrows", &hrows);
  m.def("qrow", &qrow);
  m.def("weight_gib", &weight_gib);
  m.def("cache_rows", &cache_rows);
  m.def("time_draft", &time_draft);
  m.def("time_ctx", &time_ctx);
  m.def("nvfp4_same", &nvfp4_same);
}
