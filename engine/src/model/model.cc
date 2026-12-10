// model.cc — the Ergo engine on this rank (contract: model.h): weights, caches (core/cache), the op table (core/program:
// the eager plan is the forward), the step's inputs and scheduling, the head, the speculative target.
//
// The op table, per layer in the reference's eager order (transformers ErgoDecoderLayer.forward; model/layer.h):
//   pre     attn.rope   (the step's RoPE table from the positions)
//           embed.part  (this rank's vocabulary quarter: its tokens' rows, 0 elsewhere, in h → all-reduce: P702's form)
//           embed.out   (h = those fp32 rows as they are, layer 0's attention_norm → x)
//   layer   attn.qkv    (wqkv: this rank's 2560 columns)
//           attn.core   (q / k norms, RoPE on sliding layers, the e4m3 KV row, sliding 512 / full attention → o)
//           attn.o      (wo: this rank's 2048 input rows, a partial → bf16 all-reduce #1 of [M][8192])
//           attn.out    (post_attention_norm + the residual gate → h, ffn_norm → y)
//           MoE layers, the quarter split (brief-s2; model/layer.h):
//           moe.route   (router, replicated; P757: a side stream beside the shared up)
//           moe.sup     (shared up, this rank's 2048 columns → relu² → sa's quarter)
//           moe.up      (every pair's routed up quarter [1024r, …) → relu² → a's quarter → all-gather (a ‖ sa))
//           moe.sdown   (shared down: output columns [2048r, …) over sa's 8192 → sd, its Σ s² partial)
//           moe.down    (every pair's routed down quarter [2048r, …) over a's 4096 → yq, their Σ y² partials → fp32
//                        all-reduce of the partials [M][16])
//           moe.comb    (each pair's output norm × weight, Σ over the slots, the shared norm, routed + shared → m's
//                        quarter → all-gather of m [M][8192])
//           layer 0: ffn.up / ffn.down (inter 8192 a rank, a partial → all-reduce of m [M][8192]) for the MoE ops
//           ffn.out     (m: post_ffn_norm + the residual gate → h, the next attention_norm → x; layer 63: the final
//                        norm → x; tap layers 1, 16, 31, 46, 61: bf16(h) for the drafter)
//   post    head        (the logit rows of x → this rank's 65,536 vocabulary columns, fp32); the round's head switches
//                        (head_tail) and the logits gather follow outside the step graph
// Scheduling (each a patch over the eager plan, the same bits): decode-kind steps ≤ 128 rows (P530): side streams
// (P757 the router), P350 prefetch windows (0: after the MoE all-reduce, 1: after the attention all-reduce), P201 step
// graphs in P383 parts (P531: 256 kept; P4501: the serving set captured at the warm-up, then frozen — warm_graphs); the
// round's head switches (penalties, strict masks, P019 records) after the step, outside its graph (head_tail); one
// prefill sequence ≥ 2048 rows: P260 lanes (P075 asynchronous collectives),
// P261 SP (the row-wise boundaries and the router on this rank's quarter of each lane; the all-reduces read only by
// them become reduce-scatters, their outputs all-gathered before the projections); the MoE layer's shared up and its
// sa all-gather lane by lane (under moe.up), the experts once over the chunk (kWhole: their weights read once), the
// combine's all-gather lane by lane (coll_lanes) under the next lane's work; P4500 the routed up / down in ranges of
// the plan's members (pairs grouped by expert: each expert's weights still read about once), range g's all-gather of
// xq on the comm stream under range g + 1's up, range g's down once it landed.
// 8-bit operands written by the producer (lanes plans of a prompt chunk under prefill_8bit; layer.h kOpRow, the same
// bits): P4510 pf_opx — embed.out / ffn.out write the next wqkv's operand rows instead of bf16 x (the row's owner under
// P261: 8,704 B a row gathered instead of 16,384; attn.qkv runs no operand pass; the last layer keeps bf16 x for the
// head); P4511 pf_opsa — moe.sup's relu² pass writes this rank's part of the shared down's operand rows instead of its
// sa quarter (2,176 B a row gathered instead of 4,096; moe.sdown runs no operand pass).
#include "model/model.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#include "core/iface.h"
#include "core/log.h"
#include "core/stage.h"
#include "kernels/misc/misc.h"
#include "model/patches.h"

namespace PLUS_NS {

namespace {
constexpr int kCall = 8192;      // rows a step at most (max_rows ≤ kCall)
constexpr int kGraphRows = 128;  // decode-path steps (P201's graphs, P530)
constexpr long kSlack = 64;      // positions mapped past a reservation (kernels may read a tile past a row's position)
constexpr int kRowSlack = 64;    // activation rows past max_rows (P261 Lanes::odd_last: the last rank's part of an
                                 // odd last lane runs past the step)
constexpr int kSides = 2;        // side streams (1: the router)
constexpr int kVerifyRows = 9;   // a DSpark round's verify rows a sequence (anchor + 8 drafts: P4501's serving set)
constexpr int kGraphSetRows = 9;  // P4501: steps of ≤ 9 rows are graphed (one sequence's round, every small step at
                                  // several); larger ones run eagerly — measured 12-07 (4 nodes, 8K): a graph saves
                                  // 1.0–1.7 ms a step at every M (1×1 42.8 vs 43.8, 1×9 83.8 vs 85.2, 4×9 257.3 vs
                                  // 258.8) while a key holds ~33 MiB a rank (the driver's ~11 KB a kernel node)
constexpr int kDraftHeadRows = 64;  // the drafter's head hook: rows a call at most (B · block ≤ 64)
constexpr size_t kStackBytes = 256;  // the CUDA stack a thread (default 1 KiB: × every resident thread; the largest frame
                                     // of this engine's kernels is 160 B, and the driver raises it for a kernel that
                                     // needs more)

double mem_available_gib() {
  FILE* f = std::fopen("/proc/meminfo", "r");
  if (!f) qlog::fail("kv pool", "cannot read /proc/meminfo");
  char k[64], u[8];
  long v = -1, x;
  while (std::fscanf(f, "%63s %ld %7s", k, &x, u) == 3)
    if (!std::strcmp(k, "MemAvailable:")) v = x;
  std::fclose(f);
  if (v < 0) qlog::fail("kv pool", "no MemAvailable in /proc/meminfo");
  return v / 1048576.0;
}
// [rank 0's v, rank 1's v, …]: a 4-byte all-gather on s (every rank calls it)
std::vector<double> all_ranks(Comm& c, float v, cudaStream_t s) {
  const int W = c.world();
  float* d = nullptr;
  CUDA_CHECK(cudaMalloc(&d, (W + 4) * sizeof(float)));
  CUDA_CHECK(cudaMemcpyAsync(d + W, &v, 4, cudaMemcpyHostToDevice, s));
  c.all_gather_f32(d + W, d, 1, s);
  std::vector<float> h(W);
  CUDA_CHECK(cudaMemcpyAsync(h.data(), d, W * 4, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  CUDA_CHECK(cudaFree(d));
  return std::vector<double>(h.begin(), h.end());
}
POp op(std::string n, std::vector<int> rd, std::vector<int> wr, Rows rows) {
  POp o;
  o.name = std::move(n), o.reads = std::move(rd), o.writes = std::move(wr), o.rows = rows;
  o.sp = false;  // P261: only the row-wise boundaries and the router (named below)
  o.pdl = [](int) { return true; };  // every launch may be programmatic (P1300 EXL3, P380 attention / glue, P077)
  return o;
}
template <class T>
T* dzero(size_t n) {
  T* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
  CUDA_CHECK(cudaStreamSynchronize(nullptr));
  return p;
}
void exl3_range(const Exl3Lin& m, std::vector<L2Range>& v) {
  if (m.trellis) v.push_back(L2Range{m.trellis, size_t(m.in) * m.out * m.bits / 8});
}
LoadMem g_mem;  // the load's memory by stage: one [mem] line at the end of the engine's start (core/stage.h)
void mark(const char* what) { g_mem.mark(what); }
}  // namespace

// ---- weights --------------------------------------------------------------------------------------------------------
void Engine::load() {
  {  // the checkpoint's shape (config.json against consts.h)
    std::vector<std::string> bad;
    for (const char* n : {"tok_embeddings.weight", "norm.weight", "output.trellis"})
      if (!w_->has(n)) bad.push_back(n);
    for (int i = 0; i < kLayers && bad.empty(); i++) {
      const std::string p = "layers." + std::to_string(i) + ".feed_forward.";
      if (w_->has(p + "gate_kernel") == is_dense(i)) bad.push_back("layer " + std::to_string(i) + " MLP kind");
    }
    if (!bad.empty()) qlog::fail("load", "the checkpoint is not Ergo's shape (%s)", bad[0].c_str());
  }
  final_norm_ = static_cast<const float*>(load_dev(*w_, "norm.weight", size_t(kHidden) * 4, dev_));
  {  // P702 embed_split: this rank's vocabulary quarter (the whole F32 table, 8 GiB, does not fit beside the weights)
    const std::string n = "tok_embeddings.weight";
    const auto ls = w_->local_shape(n);
    if (!patch::on(patch::embed_split) || ls != std::vector<int64_t>{kVocabR, kHidden})
      qlog::fail("load", "%s: the table must give each rank its %d rows (P702 embed_split; %s on rank %d)", n.c_str(),
                 kVocabR, patch::on(patch::embed_split) ? "other rows" : "the patch off", c_.rank);
    const std::string dt = w_->info(n).dtype;
    auto b = w_->slice(n);
    embed_f32_ = dt == "F32";
    if (embed_f32_) {  // bf16 when every value is bf16-exact (the low 16 bits zero): half the bytes, the same values
      const uint32_t* u = reinterpret_cast<const uint32_t*>(b.data());
      const size_t N = b.size() / 4;
      const int nt = std::max(1, load_threads());
      std::vector<char> ok(nt, 1);
      std::vector<std::thread> th;
      for (int t = 0; t < nt; t++)
        th.emplace_back([&, t] {
          for (size_t i = N * t / nt; i < N * (t + 1) / nt; i++)
            if (u[i] & 0xFFFFu) { ok[t] = 0; return; }
        });
      for (auto& x : th) x.join();
      if (std::all_of(ok.begin(), ok.end(), [](char c) { return c != 0; })) {
        std::vector<uint16_t> h(N);
        for (size_t i = 0; i < N; i++) h[i] = uint16_t(u[i] >> 16);
        void* d = dev_.get(N * 2);
        CUDA_CHECK(cudaMemcpy(d, h.data(), N * 2, cudaMemcpyHostToDevice));
        embed_ = d, embed_f32_ = false;
      }
    } else if (dt != "BF16") {
      qlog::fail("load", "%s: %s (F32 or BF16)", n.c_str(), dt.c_str());
    }
    if (!embed_) {
      void* d = dev_.get(b.size());
      CUDA_CHECK(cudaMemcpy(d, b.data(), b.size(), cudaMemcpyHostToDevice));
      embed_ = d;
    }
  }
  head_ = load_exl3(*w_, "output", dev_);
  if (head_.in != kHidden || head_.out != kVocabR) qlog::fail("load", "output: %d × %d on this rank", head_.in, head_.out);
  mark("embed, head");
  L_.resize(kLayers);
  for (int i = 0; i < kLayers; i++) load_layer(*w_, i, L_[i], nullptr, final_norm_, dev_, s_);
  for (int i = 0; i + 1 < kLayers; i++) L_[i].fg.w_next = L_[i + 1].attn_norm;  // the next layer's attention_norm
  mark("layers");
  {
    float f[kAttnFreqs];
    attn_inv_freq(f);
    inv_freq_ = static_cast<float*>(dev_.get(sizeof f));
    CUDA_CHECK(cudaMemcpy(inv_freq_, f, sizeof f, cudaMemcpyHostToDevice));
  }
  if (c_.draft) draft_load();
  CUDA_CHECK(cudaStreamSynchronize(s_));
  mark("drafter");
}

// ---- the drafter (model/draft.h: Amazon-FMR/Ergo-dspark at 4 bits on core/drafter.h) --------------------------------
// Its hooks: the target's embedding rows of B tokens (this rank's vocabulary quarter + the all-reduce: P702's form, then
// bf16 — the drafter's inputs) and this rank's quarter of the head's logits (the target's EXL3 head, the decode chain).
void Engine::draft_load() {
  const int rows = std::max(64, c_.slots * 16);  // B ≤ slots tokens a call (a block's rows: ≤ 64)
  demb_ = dev_.get(size_t(rows) * kHidden * 4);
  dr_ = std::make_unique<ErgoDraft>();
  ErgoDraft::Init di;
  di.dir = c_.draft_dir, di.rank = c_.rank, di.world = c_.world, di.comm = pc_.get();
  di.slots = c_.slots, di.ctx_rows = c_.max_rows + kRowSlack;
  dsk::Hooks hk;
  hk.embed = [this, rows](const int* tok, int B, bf16* out, cudaStream_t s) {
    if (B > rows) qlog::fail("draft", "embed hook: %d rows > %d", B, rows);
    const size_t n = size_t(B) * kHidden;
    float* e = static_cast<float*>(demb_);
    embed_part(tok, B, embed_, embed_f32_, c_.rank * kVocabR, kVocabR, e, kHidden, true, s);
    pc_->all_reduce(e, n, true, s, false);
    f32_to_bf16(e, n, out, s);
  };
  // (on the steps' EXL3 workspace: the drafter runs on the steps' stream, never beside a step — sized for its 64 rows)
  hk.head = [this](const bf16* h, int M, float* out, cudaStream_t s) {
    if (M > kDraftHeadRows) qlog::fail("draft", "head hook: %d rows > %d", M, kDraftHeadRows);
    exl3_linear(head_, kExl3Dec, h, M, kHidden, out, s, cache_->ws(ws_x3_));
  };
  dr_->load(di, hk, s_);
  {  // its file was read whole (dsk::st_source, 1.8 GB): its pages out of the page cache, as weights_done does for the
     // shards — cached pages past the low watermark cost MemAvailable, which sizes the KV pool (P125)
    const int fd = ::open((c_.draft_dir + "/model.safetensors").c_str(), O_RDONLY | O_CLOEXEC);
    if (fd >= 0) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED), ::close(fd);
  }
}

dsk::Switches Engine::sw() const {
  dsk::Switches w;
  w.graph = patch::on(patch::draft_graph), w.pdl = patch::on(patch::dsp_pdl), w.agree = patch::on(patch::draft_agree);
  w.ctx_pin = patch::on(patch::dsp_ctx_pin), w.adapt = patch::on(patch::spec_adapt);
  return w;
}

void Engine::spec_round_cost(const std::vector<float>& ms, int rmax) {
  if (ms.empty()) {
    rcost_.clear(), rcost_rmax_ = 0;
    return;
  }
  if (rmax < 1 || ms.size() % size_t(rmax + 1))
    qlog::fail("spec", "spec_round_cost: %zu entries is not B × (rmax %d + 1)", ms.size(), rmax);
  // rank 0's numbers on every rank (one small all-gather): the lengths shape the verify step, so a table that differs
  // in the last bit would part the ranks (every decision that sizes a collective from values all ranks hold alike)
  const size_t n = ms.size();
  std::vector<float> t(n * c_.world);
  float* dv = nullptr;
  CUDA_CHECK(cudaMalloc(&dv, (c_.world + 1) * n * sizeof(float)));
  CUDA_CHECK(cudaMemcpyAsync(dv, ms.data(), n * 4, cudaMemcpyHostToDevice, s_));
  comm_->all_gather_f32(dv, dv + n, n, s_);  // [rank 0 ‖ rank 1 ‖ …]
  CUDA_CHECK(cudaMemcpyAsync(t.data(), dv + n, n * 4, cudaMemcpyDeviceToHost, s_));
  CUDA_CHECK(cudaStreamSynchronize(s_));
  CUDA_CHECK(cudaFree(dv));
  t.resize(n);
  const int nb = int(n) / (rmax + 1);
  for (int b = 1; b <= nb; b++)
    for (int r = b; r <= rmax; r++)
      if (!(t[size_t(b - 1) * (rmax + 1) + r] > 0.f)) qlog::fail("spec", "spec_round_cost: ms(B %d, R %d) ≤ 0", b, r);
  rcost_ = t, rcost_rmax_ = rmax;
}

namespace {
float sigm(float x) { return 1.f / (1.f + std::exp(-x)); }
}  // namespace

// The verify length (drafts) of each sequence of a round (SpecTarget::lengths; ERNIE's rule, P803 / P804 / P805):
// P803 conf_gate off — every draft; on with gate > 0 — a sequence's drafts while Π σ(conf) ≥ gate; gate < 0 with P805
// verify_joint and a spec_round_cost table — the round's rows added one at a time, each the largest next product
// Π_{i ≤ j} σ(conf_b,i) of any sequence (a prefix of each), while each raises the round's expected emitted tokens per
// ms(B, R); the first pick that does not ends the rows. Stopping times: whether draft j is verified reads conf ≤ j
// only (conf j reads the drafts before j) — never conf > j (DSpark App. A: a rule that looks past j biases sampled
// output). P804 cap_verify: no row past the cap (cap tokens need cap − 1 drafts). Host fp32 on the drafts' conf, which
// every rank holds alike (P3110 draft_agree: rank 0's), and rank 0's table: the same lengths on every rank.
std::vector<int> Engine::spec_lengths(const std::vector<SpecSeq*>& seqs) const {
  const int B = int(seqs.size()), W = rcost_rmax_ + 1;
  const bool gate = patch::on(patch::conf_gate), capv = patch::on(patch::cap_verify);
  const bool joint = gate && gate_ < 0.f && patch::on(patch::verify_joint) && rcost_rmax_ > 0 &&
                     size_t(B) * W <= rcost_.size();
  std::vector<int> k(B, 0), n(B, 0);
  for (int b = 0; b < B; b++) {
    const SpecSeq& q = *seqs[b];
    n[b] = int(q.drafts.size());
    if (q.cap > 0 && capv) n[b] = std::max(0, std::min(n[b], q.cap - 1));
    if (!gate || gate_ == 0.f || q.conf.size() < q.drafts.size()) {
      k[b] = n[b];
    } else if (gate_ > 0.f) {
      float s = 1.f;
      while (k[b] < n[b] && (s *= sigm(q.conf[k[b]])) >= gate_) k[b]++;
    }
  }
  if (!joint) {
    for (int b = 0; b < B; b++)
      if (gate && gate_ < 0.f) k[b] = n[b];  // (no table: every draft)
    return k;
  }
  int R = B;
  float E = float(B);
  const float* ms = rcost_.data() + size_t(B - 1) * W;
  std::vector<float> p(B, 1.f);
  std::vector<int> nx(B, 0), pick;
  if (R > rcost_rmax_) return n;
  float best = E / ms[R];
  size_t bm = 0;
  while (R < rcost_rmax_) {
    int c = -1;
    float g = -1.f;
    for (int i = 0; i < B; i++)
      if (nx[i] < n[i] && nx[i] < int(seqs[i]->conf.size())) {
        const float v = p[i] * sigm(seqs[i]->conf[nx[i]]);
        if (v > g) g = v, c = i;
      }
    if (c < 0) break;
    if (!((E + g) / ms[R + 1] > best)) break;  // the first pick that does not raise tokens / ms ends the rows
    p[c] = g, nx[c]++, R++, E += g;
    pick.push_back(c);
    best = E / ms[R], bm = pick.size();
  }
  std::fill(k.begin(), k.end(), 0);
  for (size_t i = 0; i < bm; i++) k[pick[i]]++;
  return k;
}

// ---- the engine -----------------------------------------------------------------------------------------------------
Engine::Engine(const EngineCfg& c) : c_(c) {
  const auto t0 = std::chrono::steady_clock::now();
  g_prefill8 = c_.prefill8;
  g_attn_pf_fp8 = c_.prefill_attn8;
  CUDA_CHECK(cudaDeviceSetLimit(cudaLimitStackSize, kStackBytes));  // (local memory: stack × every resident thread)
  if (c_.world != kWorld) qlog::fail("engine", "world %d: this engine runs on %d ranks (server/model.py WORLDS)", c_.world, kWorld);
  if (c_.max_rows > kCall) qlog::fail("engine", "max_rows %d > %d", c_.max_rows, kCall);
  c_.logit_rows = std::max(c_.logit_rows, c_.slots);
  {
    int lo = 0, hi = 0;  // compute one priority below the comm stream's
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
    CUDA_CHECK(cudaStreamCreateWithPriority(&s_, cudaStreamNonBlocking, hi < lo ? hi + 1 : lo));
  }
  g_mem.clear();
  mark("start");
  w_ = std::make_unique<Weights>(c_.model_dir, c_.table, c_.rank, c_.world);
  mark("index");
  {
    Topo t;
    t.world = c_.world, t.rank = c_.rank, t.head_ip = c_.head_ip, t.port = c_.port;
    std::string err;
    if (!c_.links.empty() && !parse_links(c_.links, t, &err)) qlog::fail("engine", "links: %s", err.c_str());
    // staging (P079): 16 MiB a call (bf16 elements) — a 2048-row chunk's 1024-row lane all-reduce / gathers in one call
    // each (only the f32 embedding all-reduce takes two); the ring pins 3 × world × that
    comm_ = std::make_unique<Comm>(t, size_t(16) << 19);
  }
  pc_ = std::make_unique<CommP>(*comm_);
  mark("comm");
  load();

  // ---- caches (core/cache.h): the full layers' KV rows by position (FP8 e4m3, 512 B; a slot's rows contiguous, pool
  // chunks mapped as it grows); the sliding layers' rings (bf16, 1 KiB a row — the official recipe) as ring kinds whose
  // rows are positions mod 576 (nothing rolls back: a verify writes rows by position, a rejected one is rewritten
  // later) — 48 layers of 576 KiB packed in one pool array a slot, mapped at its first step
  if (c_.kv_pool && patch::on(patch::kv_pool)) pool_ = std::make_unique<KvPool>(1);
  cache_ = std::make_unique<Caches>(c_.slots, c_.ctx, kSlack, pool_.get(), c_.rank, c_.world);
  k_kvf_ = cache_->pos_kind("kv.full", kAttnRowFull, kFullLayers);
  k_kvl_ = cache_->ring_kind("kv.ring", kAttnRowSlid, kLocalLayers, kAttnRing);
  // the drafter's 5 layers: a ring a slot each (window 32768 + block + verify rows, positions mod ring_rows), its pool
  // chunks mapped as the slot grows
  if (dr_) k_dsp_ = cache_->ring_kind("dsp.ring", dr_->d.row_bytes(), kDrLayers, dr_->d.ring_rows());
  // workspaces (reserved at load whatever the patch state): the decode-kind attention partials (a decode-kind step: a
  // verify ≤ logit_rows rows, an injection or a copy ≤ kSpecRows — step() fails a larger one), the prefill-kind sliding
  // layers' own K/V rows, the EXL3 calls' (main stream: every EXL3 call is on main)
  dec_rows_ = std::min(c_.max_rows, std::max(c_.logit_rows, kSpecRows));
  ws_attn_ = cache_->workspace("attn.dec", attn_ws_bytes(dec_rows_), 1);
  ws_kvw_ = cache_->workspace("attn.kvw", kAttnRowSlid, c_.max_rows + kRowSlack);
  {
    size_t x3 = exl3_ws_bytes(head_, std::max(c_.logit_rows, dr_ ? kDraftHeadRows : 0));  // (the drafter's head too)
    for (const Layer& l : L_) {
      for (const Exl3Lin* m : {&l.qkv, &l.wo, &l.up, &l.down}) x3 = std::max(x3, exl3_ws_bytes(*m, c_.max_rows + kRowSlack));
      if (!l.dense) x3 = std::max(x3, moe_shared_ws_bytes(l.sh, c_.max_rows + kRowSlack));  // (moe.sup / moe.sdown)
    }
    ws_x3_ = cache_->workspace("exl3", x3, 1);
  }
  if (pool_) {  // the slots' whole contexts when they fit (tests), else a warm-up's room — the same on every rank
    const auto f = all_ranks(*comm_, float(mem_available_gib()), s_);
    size_t want = cache_->need(c_.ctx) * c_.slots + 64;
    if (double(want) * 2 / 1024 > *std::min_element(f.begin(), f.end()) - 20.0)
      want = cache_->need(std::min<long>(c_.ctx, c_.max_rows + 2L * c_.logit_rows + 128)) * c_.slots + 64;
    if (!pool_->resize(want)) qlog::fail("kv pool", "%zu chunks", want);
  }
  cache_->ready(s_);
  {
    std::vector<const uint8_t*> t(size_t(kFullLayers) * c_.slots);
    for (int L = 0; L < kFullLayers; L++) {
      const PosView v = cache_->pos(k_kvf_, L);
      kvf_stride_ = v.stride;
      for (int sl = 0; sl < c_.slots; sl++) t[size_t(L) * c_.slots + sl] = v.base + size_t(v.stride) * sl;
    }
    kvf_tbl_ = static_cast<const uint8_t**>(dev_.get(t.size() * sizeof(void*)));
    CUDA_CHECK(cudaMemcpy(kvf_tbl_, t.data(), t.size() * sizeof(void*), cudaMemcpyHostToDevice));
  }
  if (dr_) {
    dsk::Cache v[kDrLayers];
    for (int l = 0; l < kDrLayers; l++) {
      const RingView r = cache_->ring(k_dsp_, l);
      v[l] = dsk::Cache{r.base, r.stride, r.rows};
    }
    dr_->d.caches(v);
  }
  mark("caches");
  moe_sc_ = moe_scratch(c_.max_rows + kRowSlack);
  hist_.assign(c_.slots, 0);
  mark("moe scratch");

  // ---- activations [max_rows + slack, …] and the step's inputs
  const size_t R = size_t(c_.max_rows) + kRowSlack, LR = c_.logit_rows, S = c_.slots, D = std::min<size_t>(kGraphRows, R);
  const size_t H = kHidden;
  h_ = dzero<float>(R * H);
  x_ = dzero<bf16>(R * H), qkv_ = dzero<bf16>(R * kQkvR), o_ = dzero<bf16>(R * kQR), part_ = dzero<bf16>(R * H);
  y_ = dzero<bf16>(R * H);
  ft_ = dzero<bf16>(R * H), dact_ = dzero<bf16>(R * kDenseR);
  sa_ = dzero<bf16>(R * kSharedInter), xg_ = dzero<half>(R * kMoeXg), sd_ = dzero<bf16>(R * kHiddenR);
  ss_ = dzero<float>(R * kMoeSsRow);
  hl_ = dzero<bf16>(LR * H);
  rid_ = dzero<int>(R * kTopK), rw_ = dzero<float>(R * kTopK);
  cs_ = dzero<float2>(R * kAttnFreqs);
  if (dr_) dtap_ = dzero<bf16>(R * kDrTaps * H);  // [R][5 · 8192]: tap t at column 8192 t (draft.h)
  lg_part_ = dzero<float>(LR * kVocabR);  // this rank's quarter [R][65536] (gathered straight into lg_'s rows)
  cand_send_ = dzero<SparseCand>(LR * kSparseRec), cand_recv_ = dzero<SparseCand>(size_t(kWorld) * LR * kSparseRec);
  lg_ = dzero<float>(LR * kVocab);
  // decode-size arrays first (P201: one pinned copy of [0, at(6))), then the prefill-size ones: ids, pos, row slots,
  // seq, logit rows, the drafter's context rows | ids, pos, row slots, lane seqs, context rows
  const size_t CR = sizeof(dsk::CtxRow);
  si_.init({D * 4, D * 4, D * 4, (S + 1) * 4, LR * 4, D * CR, R * 4, R * 4, R * 4, 16 * 4, R * CR});
  d_seq_ = reinterpret_cast<int*>(si_.at(3));
  d_lrow_ = reinterpret_cast<int*>(si_.at(4));
  d_lseq_ = reinterpret_cast<int*>(si_.at(9));
  mark("activations");
  build_program();
  prog_.init(pc_.get(), s_, {16, 16, 3, 230});  // P350 windows (MiB): after the MoE all-reduce, after the attention's
  cache_->streams({s_});
  exl3_init();
  CUDA_CHECK(cudaDeviceSynchronize());
  mark("program");
  weights_done(w_);  // the shard pages dropped, the index freed, the loader's heap trimmed (core/weights.h)
  mark("index, trim");
  g_mem.line(c_.rank);
  size_t fr, tot;
  CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  qlog::ok("engine", "rank%d · weights and caches loaded · %d slots × %ldK · embedding %s · FP8 KV · %.0f s · GPU free "
           "%.1f GiB · patches %s", c_.rank, c_.slots, c_.ctx / 1024, embed_f32_ ? "F32" : "bf16 (exact)", sec,
           fr / 1073741824.0, patch::active().c_str());
}

Engine::~Engine() {
  cudaDeviceSynchronize();
  graphs_.clear();
  prog_.destroy();
  si_.destroy();
  if (moe_sc_) moe_scratch_free(moe_sc_);
  dr_.reset();
  cache_.reset();
  pool_.reset();
  pc_.reset();
  comm_.reset();
  dev_.free_all();
  for (void* p : std::initializer_list<void*>{h_, x_, qkv_, o_, part_, y_, ft_, dact_, hl_, sa_, xg_, sd_, ss_,
                                              rid_, rw_, cs_, dtap_, lg_part_, lg_, cand_send_, cand_recv_})
    if (p) cudaFree(p);
  if (s_) cudaStreamDestroy(s_);
}

// ---- the op table ---------------------------------------------------------------------------------------------------
// A call covers rows [r0, r0 + n) of the step: the whole step (eager / decode path), one prefill lane (one sequence), or
// under P261 this rank's part of a lane (row-wise ops only).
struct Engine::View {
  int r0, n;
  const int* seq;  // [B + 1] row offsets relative to r0
  int B, maxp;
  int est;         // rows a sequence (P2910's tile; 0: ⌈n / B⌉)
};
template <class F>
void Engine::calls(const PCtx& c, F f) {
  if (c.lane >= 0) return f(View{c.r0, c.n, d_lseq_ + 2 * c.lane, 1, lmax_.at(c.lane), 0});
  f(View{c.r0, c.n, d_seq_, B_, maxp_, est_});
}
AttnRows Engine::attn_rows(const View& v) const {
  AttnRows r;
  r.pos = d_pos_ + v.r0, r.slot = d_rslot_ + v.r0, r.seq = v.seq, r.M = v.n, r.B = v.B, r.est = v.est;
  return r;
}
AttnKv Engine::attn_kv(const Layer& l) const {
  AttnKv kv;
  if (l.full) {
    kv.pages = PageView{kvf_tbl_ + size_t(full_index(l.i)) * c_.slots, 1, int(kvf_stride_ / kAttnRowFull), kAttnRowFull, 1, 1,
                        0, kvf_stride_};
  } else {
    const RingView r = cache_->ring(k_kvl_, local_index(l.i));
    kv.ring = r.base, kv.ring_stride = r.stride;
  }
  return kv;
}

void Engine::build_program() {
  Program& p = prog_;
  const long H2 = kHidden * 2, H4 = kHidden * 4;
  const int rk = c_.rank;
  const int bH = p.buf("h", h_, H4), bX = p.buf("x", x_, H2);
  bx_ = bX;  // (P4510: its rows are kOpRow bytes in a step that writes operand rows — step() set_row)
  const int bCS = p.buf("cs", cs_, kAttnFreqs * 8), bQKV = p.buf("qkv", qkv_, kQkvR * 2), bO = p.buf("o", o_, kQR * 2);
  const int bPART = p.buf("part", part_, H2), bY = p.buf("y", y_, H2), bIDS = p.buf("ids", rid_, kTopK * 4);
  const int bWTS = p.buf("wts", rw_, kTopK * 4);
  // m: the FFN output [R][8192] (layer 0: its dense down partial, all-reduced; MoE: the combine's quarter, gathered),
  // read by ffn.out
  const int bM = p.buf("m", ft_, H2), bDACT = p.buf("dact", dact_, kDenseR * 2);
  // the MoE layer's (quarter split): xg / sa gathered in place by moe.up's collective, ss all-reduced by moe.ss's
  const int bSA = p.buf("sa", sa_, kSharedInter * 2), bXG = p.buf("xg", xg_, long(kMoeXg) * 2);
  const int bSD = p.buf("sd", sd_, kHiddenR * 2), bSS = p.buf("ss", ss_, kMoeSsRow * 4);
  const int bHEAD = p.buf("head", lg_part_, 0);
  const int bKVF = p.buf("kv.full", nullptr, 0, true, true), bKVL = p.buf("kv.ring", nullptr, 0, true, true);
  // the drafter's taps: one buffer [R][5 · 8192] (each tap layer's ffn.out writes its 8192 columns; under P261 the
  // whole rows are gathered once, before the drafter's context op reads them)
  const int bTAP = dtap_ ? p.buf("taps", dtap_, H2 * kDrTaps) : -1;
  auto ar = [](POp& o, int b, int window) {
    o.coll.kind = PColl::kAllReduce, o.coll.buf = b, o.coll.window = window;
  };
  auto ws = [this](int sid) { return cache_->ws(ws_x3_, sid); };
  auto at = [](auto* b, int r, long w) { return b + size_t(r) * w; };
  auto lay = [this](const PCtx& c) -> const Layer& { return L_[c.layer]; };
  // P4510 / P4511: operand rows (kOpRow bytes each) in x_'s / sa_'s memory; sa_'s also holds the shared up quarter
  // before relu² (su [R][2048] bf16) behind its R operand rows: R · (8,704 + 4,096) of its R · 16,384 bytes
  auto xop = [this](int r) { return reinterpret_cast<uint8_t*>(x_) + size_t(r) * kOpRow; };
  auto sop = [this](int r) { return reinterpret_cast<uint8_t*>(sa_) + size_t(r) * kOpRow; };
  auto ssu = [this](int r) {
    return reinterpret_cast<bf16*>(reinterpret_cast<uint8_t*>(sa_) + (size_t(c_.max_rows) + kRowSlack) * kOpRow) +
           size_t(r) * kSharedR;
  };

  // pre: the RoPE table, the embedding (vocabulary quarters + all-reduce, in h: embed.out's h is its input as is), layer
  // 0's attention input
  POp rope = op("attn.rope", {}, {bCS}, Rows::kRep);
  rope.run = [=](const PCtx& c) {
    calls(c, [&](const View& v) {
      attn_rope(attn_rows(v), inv_freq_, cs_ + size_t(v.r0) * kAttnFreqs, pf_ ? kAttnPrefill : kAttnDec, c.s);
    });
  };
  POp ep = op("embed.part", {}, {bH}, Rows::kCols);
  ep.run = [=](const PCtx& c) {
    embed_part(d_ids_ + c.r0, c.n, embed_, embed_f32_, rk * kVocabR, kVocabR, at(h_, c.r0, kHidden), kHidden, !pf_,
               c.s);
  };
  ar(ep, bH, 1);
  ep.coll.f32 = true;
  POp eo = op("embed.out", {bH}, {bH, bX}, Rows::kRep);
  eo.sp = true;
  eo.run = [=](const PCtx& c) {  // (h in place: a row's values loaded, then stored back unchanged by the same thread)
    if (opx_) {  // P4510: layer 0's wqkv operand rows
      embed_out_q8(at(h_, c.r0, kHidden), kHidden, at(h_, c.r0, kHidden), L_[0].attn_norm, L_[0].qkv.suh, moe_q8(pf_),
                   xop(c.r0), kOpRow, c.n, c.s);
      return;
    }
    embed_out(at(h_, c.r0, kHidden), kHidden, at(h_, c.r0, kHidden), L_[0].attn_norm, at(x_, c.r0, kHidden), c.n,
              !pf_, c.s);
  };
  p.pre({rope, ep, eo});

  // attention: wqkv (this rank's heads), the attention itself (attn.h), wo → all-reduce #1, the gate
  POp qkv = op("attn.qkv", {bX}, {bQKV}, Rows::kHeads);
  qkv.run = [=](const PCtx& c) {
    if (opx_) return l_qkv8(lay(c), xop(c.r0), c.n, moe_q8(pf_), at(qkv_, c.r0, kQkvR), c.s);  // P4510
    l_qkv(lay(c), at(x_, c.r0, kHidden), c.n, at(qkv_, c.r0, kQkvR), pf_, ws(c.sid), c.s);
  };
  qkv.weights = [this](int L, std::vector<L2Range>& v) { exl3_range(L_[L].qkv, v); };
  auto core = [&](bool full) {
    const int kv = full ? bKVF : bKVL;
    POp o = op("attn.core", {bQKV, bCS, kv}, {bQKV, bO, kv}, Rows::kHeads);
    o.causal = true;
    o.run = [=](const PCtx& c) {
      const Layer& l = lay(c);
      calls(c, [&](const View& v) {
        l_attn(l, attn_rows(v), at(qkv_, v.r0, kQkvR), cs_ + size_t(v.r0) * kAttnFreqs, attn_kv(l),
               cache_->ws(ws_kvw_), cache_->ws(ws_attn_), at(o_, v.r0, kQR), pf_, c.s);
      });
    };
    return o;
  };
  POp wo = op("attn.o", {bO}, {bPART}, Rows::kCols);
  wo.run = [=](const PCtx& c) { l_wo(lay(c), at(o_, c.r0, kQR), c.n, at(part_, c.r0, kHidden), pf_, ws(c.sid), c.s); };
  wo.weights = [this](int L, std::vector<L2Range>& v) { exl3_range(L_[L].wo, v); };
  ar(wo, bPART, 1);
  POp ao = op("attn.out", {bPART, bH}, {bH, bY}, Rows::kRep);
  ao.sp = true;
  ao.run = [=](const PCtx& c) {
    l_attn_out(lay(c), at(part_, c.r0, kHidden), at(h_, c.r0, kHidden), at(y_, c.r0, kHidden), c.n, pf_, c.s);
  };

  // FFN, MoE layers — the quarter split (model/layer.h): the router (replicated; P757 on a side stream beside the shared
  // up), the up quarters → all-gather (a ‖ sa, in place), the down quarters + their Σ² partials → fp32 all-reduce of
  // the partials, the combine's quarter of m → all-gather of m
  POp route = op("moe.route", {bY}, {bIDS, bWTS}, Rows::kRep);
  route.sp = true;
  route.run = [=](const PCtx& c) {
    l_route(lay(c), moe_sc_, at(y_, c.r0, kHidden), c.n, at(rid_, c.r0, kTopK), at(rw_, c.r0, kTopK), pf_, c.s);
  };
  route.weights = [this](int L, std::vector<L2Range>& v) {
    if (L_[L].moe.router) v.push_back(L2Range{L_[L].moe.router, size_t(kExperts) * kHidden * 2});
  };
  route.side = true, route.stream = 1, route.gate = patch::route_side;
  POp sup = op("moe.sup", {bY}, {bSA}, Rows::kHeads);
  sup.run = [=](const PCtx& c) {  // this rank's quarter straight into its piece of sa
    if (opsa_)  // P4511: its part of the shared down's operand rows instead
      return l_sup8(lay(c), at(y_, c.r0, kHidden), c.n, rk, moe_q8(pf_), ssu(c.r0), sop(c.r0), ws(c.sid), c.s);
    l_sup(lay(c), at(y_, c.r0, kHidden), c.n, at(sa_, c.r0, kSharedInter) + size_t(rk) * kSharedR, kSharedInter, pf_,
          ws(c.sid), c.s);
  };
  sup.weights = [this](int L, std::vector<L2Range>& v) { exl3_range(L_[L].up, v); };
  // prefill lanes: sa all-gathered lane by lane here, under moe.up's compute (moe.sdown then runs under xg's gather);
  // decode / eager plans: not issued (coll.on) — moe.up's gather carries sa with xg, one collective
  sup.coll.kind = PColl::kGather, sup.coll.window = 0;
  sup.coll.writes = {bSA};
  sup.coll.on = [] { return false; };
  sup.coll.pieces = [=](const PCtx& c, AgPiece* pc) {
    if (opsa_) {  // P4511: a rank's 2048 operand bytes and its 16 blocks' {s, zs} (128 B) of each row
      uint8_t* o = sop(c.r0);
      const long nb = kSharedR / 16;
      pc[0] = AgPiece{o + size_t(rk) * kSharedR, o, kOpRow, kOpRow, 0, kSharedR, kSharedR};
      pc[1] = AgPiece{o + kSharedInter + size_t(rk) * nb, o + kSharedInter, kOpRow, kOpRow, 0, nb, int(nb)};
      return 2;
    }
    const long ls = long(kSharedInter) * 2;
    bf16* sa = at(sa_, c.r0, kSharedInter);
    pc[0] = AgPiece{sa + size_t(rk) * kSharedR, sa, ls, ls, 0, ls / kWorld, int(ls / kWorld)};
    return 1;
  };
  // the routed chain on one scratch (moe_route / moe_plan_ids → moe_combine: the same rows and kind) — kWhole ops, so a
  // prefill chunk reads each expert quarter's weights once (lane by lane, measured: 2048 rows @0 1,975 → 2,084 ms — the
  // weights read once a lane cost more than the all-gathers it hides)
  // P4500: member range g's first member of an n-row call (8 n members, pfg_ ranges)
  auto pfg_m = [this](int n, int g) { return int(long(n) * kTopK * g / pfg_); };
  POp up = op("moe.up", {bY, bIDS}, {bXG}, Rows::kWhole);
  up.whole_rows = c_.max_rows + kRowSlack;
  up.run = [=](const PCtx& c) {
    const Layer& l = lay(c);
    // prefill lanes: the router ran lane by lane (P261: on this rank's part of each lane, ids / weights gathered), so
    // the scratch holds the last call's plan — the plan again from all the step's ids (an integer grouping: the
    // experts' bits do not depend on it). Eager / decode: the router's own plan over the same rows.
    if (!lanes_.empty()) moe_plan_ids(l.moe, moe_sc_, at(rid_, c.r0, kTopK), c.n, !pf_, c.s);
    const int fm = moe_q8(pf_);
    if (fm >= 0) {  // prefill_8bit: the down operand as 8-bit pieces (moe.h), PC bytes a pair's rank piece
      const long pcb = moe_q8_piece(fm);
      uint8_t* xg = reinterpret_cast<uint8_t*>(xg_) + size_t(c.r0) * moe_q8_row(fm);
      if (pfg_) {  // P4500's ranges as below; a member's row = its 4 pieces (4 PC)
        l_up_rot(l, moe_sc_, at(y_, c.r0, kHidden), at(rid_, c.r0, kTopK), c.n, c.s);
        for (int g = 0; g < pfg_; g++) {
          const int m0 = pfg_m(c.n, g), m1 = pfg_m(c.n, g + 1);
          pfg_tk_[g] = -1;
          if (m1 <= m0) continue;
          l_up_part8(l, moe_sc_, c.n, m0, m1, fm, xg + size_t(rk) * pcb, 4 * pcb, c.s);
          const AgPiece pc{xg + size_t(m0) * 4 * pcb + size_t(rk) * pcb, xg + size_t(m0) * 4 * pcb, 4 * pcb, 4 * pcb, 0,
                           pcb, int(pcb)};
          pfg_tk_[g] = comm_->all_gather_rows_async(&pc, 1, m1 - m0, c.s);
        }
        return;
      }
      l_up8(l, moe_sc_, at(y_, c.r0, kHidden), at(rid_, c.r0, kTopK), c.n, fm, xg + size_t(rk) * 8 * pcb,
            moe_q8_row(fm), c.s);
      return;
    }
    if (pfg_) {  // P4500: range by range, each range's all-gather (xg by member: [8 n][4096]) under the next one's up
      half* xg = at(xg_, c.r0, kMoeXg);
      const long lb = long(kMoeI) * 2;  // bytes a member row
      l_up_rot(l, moe_sc_, at(y_, c.r0, kHidden), at(rid_, c.r0, kTopK), c.n, c.s);
      for (int g = 0; g < pfg_; g++) {
        const int m0 = pfg_m(c.n, g), m1 = pfg_m(c.n, g + 1);
        pfg_tk_[g] = -1;
        if (m1 <= m0) continue;
        l_up_part(l, moe_sc_, c.n, m0, m1, xg + size_t(rk) * kMoeIQ, kMoeI, c.s);
        const AgPiece pc{xg + size_t(m0) * kMoeI + size_t(rk) * kMoeIQ, xg + size_t(m0) * kMoeI, lb, lb, 0,
                         lb / kWorld, int(lb / kWorld)};
        pfg_tk_[g] = comm_->all_gather_rows_async(&pc, 1, m1 - m0, c.s);
      }
      return;
    }
    l_up(l, moe_sc_, at(y_, c.r0, kHidden), at(rid_, c.r0, kTopK), c.n, at(xg_, c.r0, kMoeXg) + size_t(rk) * kMoeXq,
         kMoeXg, pf_, c.s);
  };
  // all-gather (xq ‖ saq): every rank's quarters in place in every rank's rows (moe-api.md AG #1); prefill lanes: xq
  // only (sa went lane by lane after moe.sup) — the declared writes are the lanes' (decode plans issue every
  // collective on main in order: nothing reads sa before it)
  // (a custom collective only so that P4500's steps skip it: otherwise this gather, the same call on the same stream)
  up.coll.kind = PColl::kCustom, up.coll.window = 0;
  up.coll.writes = {bXG};
  up.coll.custom = [=](const PCtx& c, PComm& cm, bool async) {
    if (pfg_) return -1;  // P4500: moe.up's run gathered xg range by range (moe.ss joins them)
    const int fm = moe_q8(pf_);  // prefill_8bit: a token's row = 4 rank pieces of 8 PC bytes (moe.h)
    const long lx = fm >= 0 ? moe_q8_row(fm) : long(kMoeXg) * 2, ls = long(kSharedInter) * 2;  // bytes a row
    uint8_t* xg = reinterpret_cast<uint8_t*>(xg_) + size_t(c.r0) * lx;
    bf16* sa = at(sa_, c.r0, kSharedInter);
    AgPiece pc[2];
    pc[0] = AgPiece{xg + size_t(rk) * (lx / kWorld), xg, lx, lx, 0, lx / kWorld, int(lx / kWorld)};
    pc[1] = AgPiece{sa + size_t(rk) * kSharedR, sa, ls, ls, 0, ls / kWorld, int(ls / kWorld)};
    return cm.gather_rows(pc, lanes_.empty() ? 2 : 1, c.n, c.s, async);
  };
  POp sdown = op("moe.sdown", {bSA}, {bSD}, Rows::kHeads);
  sdown.run = [=](const PCtx& c) {
    if (opsa_) return l_sdown8(lay(c), sop(c.r0), c.n, moe_q8(pf_), at(sd_, c.r0, kHiddenR), c.s);  // P4511
    l_sdown(lay(c), at(sa_, c.r0, kSharedInter), c.n, at(sd_, c.r0, kHiddenR), pf_, ws(c.sid), c.s);
  };
  sdown.weights = [this](int L, std::vector<L2Range>& v) { exl3_range(L_[L].down, v); };
  // the routed down quarter (stage moe.down) and the partial sums of squares → fp32 all-reduce (P673: lane by lane)
  POp ss = op("moe.ss", {bXG, bSD}, {bSS}, Rows::kWhole);
  ss.whole_rows = c_.max_rows + kRowSlack;
  ss.run = [=](const PCtx& c) {
    const int fm = moe_q8(pf_);
    if (fm >= 0) {  // prefill_8bit: the 8-bit pieces moe.up wrote and gathered
      const uint8_t* xg = reinterpret_cast<const uint8_t*>(xg_) + size_t(c.r0) * moe_q8_row(fm);
      if (pfg_) {
        for (int g = 0; g < pfg_; g++) {
          const int m0 = pfg_m(c.n, g), m1 = pfg_m(c.n, g + 1);
          comm_->join(pfg_tk_[g], c.s), pfg_tk_[g] = -1;
          if (m1 > m0) l_down_part8(lay(c), moe_sc_, xg, c.n, m0, m1, fm, c.s);
        }
        chk_stage(c.s, "moe.down", __LINE__);
        l_ss(moe_sc_, at(sd_, c.r0, kHiddenR), c.n, at(ss_, c.r0, kMoeSsRow), c.s);
        return;
      }
      l_down8(lay(c), moe_sc_, xg, at(sd_, c.r0, kHiddenR), c.n, fm, at(ss_, c.r0, kMoeSsRow), c.s);
      return;
    }
    if (pfg_) {  // P4500: each range's down once its all-gather landed (the later ranges' still travelling)
      const half* xg = at(xg_, c.r0, kMoeXg);
      for (int g = 0; g < pfg_; g++) {
        const int m0 = pfg_m(c.n, g), m1 = pfg_m(c.n, g + 1);
        comm_->join(pfg_tk_[g], c.s), pfg_tk_[g] = -1;
        if (m1 > m0) l_down_part(lay(c), moe_sc_, xg, c.n, m0, m1, c.s);
      }
      chk_stage(c.s, "moe.down", __LINE__);
      l_ss(moe_sc_, at(sd_, c.r0, kHiddenR), c.n, at(ss_, c.r0, kMoeSsRow), c.s);
      return;
    }
    l_down(lay(c), moe_sc_, at(xg_, c.r0, kMoeXg), at(sd_, c.r0, kHiddenR), c.n, at(ss_, c.r0, kMoeSsRow), pf_, c.s);
  };
  ar(ss, bSS, 0);
  ss.coll.f32 = true;
  POp comb = op("moe.comb", {bSS, bSD, bIDS, bWTS}, {bM}, Rows::kWhole);
  comb.whole_rows = c_.max_rows + kRowSlack;
  // P4502 (prefill lanes): the combine is row-wise (a CTA = a row's 1024 columns) — lane by lane, each lane's gather of
  // m issued right after its rows and travelling under the later lanes' combines (c.r0: the lane's rows of the chain)
  comb.by_lane = patch::moe_comb_lanes;
  comb.run = [=](const PCtx& c) {  // this rank's quarter of m straight into its piece
    l_comb_at(lay(c), moe_sc_, c.r0, at(ss_, c.r0, kMoeSsRow), at(sd_, c.r0, kHiddenR), at(rid_, c.r0, kTopK),
              at(rw_, c.r0, kTopK), c.n, at(ft_, c.r0, kHidden) + size_t(rk) * kHiddenR, kHidden, c.s);
  };
  // all-gather of m (moe-api.md AG #2) — prefill lanes: lane by lane (coll_lanes, P673's form) under the next lane's work
  comb.coll.kind = PColl::kGather, comb.coll.window = 1;
  comb.coll.writes = {bM};  // (no reads entry: it sends the piece comb.run just wrote — a read of m would keep layer
                            // 0's all-reduce of m from P261's reduce-scatter)
  comb.coll_lanes = true;
  // P710 (SP lanes): m's only reader is ffn.out, sequence parallel — a rank needs the other ranks' column quarters for
  // its own rows of the lane only: the lane's gather as a row exchange (core/program PColl::xchg: the frame checks that
  // only SP ops read m; a third of the gather's bytes on the ring)
  comb.coll.xchg = patch::sp_xchg;
  comb.coll.pieces = [=](const PCtx& c, AgPiece* pc) {
    bf16* m = at(ft_, c.r0, kHidden);
    pc[0] = AgPiece{m + size_t(rk) * kHiddenR, m, H2, H2, 0, H2 / kWorld, int(H2 / kWorld)};
    return 1;
  };
  // FFN, layer 0: up (8192 of the 32768 columns) → relu² → down (a partial) → all-reduce of m [M][8192]
  POp dup = op("ffn.up", {bY}, {bDACT}, Rows::kHeads);
  dup.run = [=](const PCtx& c) {
    const Layer& l = lay(c);
    exl3_linear(l.up, exl3_kind(pf_), at(y_, c.r0, kHidden), c.n, kHidden, at(dact_, c.r0, kDenseR), c.s, ws(c.sid));
    relu2(at(dact_, c.r0, kDenseR), kDenseR, c.n, kDenseR, !pf_, c.s);
  };
  dup.weights = [this](int L, std::vector<L2Range>& v) { exl3_range(L_[L].up, v); };
  POp ddown = op("ffn.down", {bDACT}, {bM}, Rows::kCols);
  ddown.run = [=](const PCtx& c) {
    const Layer& l = lay(c);
    exl3_linear(l.down, exl3_kind(pf_), at(dact_, c.r0, kDenseR), c.n, kDenseR, at(ft_, c.r0, kHidden), c.s, ws(c.sid));
  };
  ddown.weights = [this](int L, std::vector<L2Range>& v) { exl3_range(L_[L].down, v); };
  ar(ddown, bM, 0);
  // the FFN gate on m → h; the next attention input, or the final norm's rows (layer 63: x too — the head reads them);
  // the drafter's taps
  auto out = [&](bool last, int tap) {
    std::vector<int> wr{bH, bX};
    if (tap >= 0) wr.push_back(bTAP);
    POp o = op("ffn.out", {bM, bH}, wr, Rows::kRep);
    o.sp = true;
    bf16* tp = tap >= 0 ? dtap_ + size_t(tap) * kHidden : nullptr;
    o.run = [=](const PCtx& c) {
      if (opx_ && !last) {  // P4510: the next layer's wqkv operand rows
        l_ffn_out8(lay(c), at(ft_, c.r0, kHidden), at(h_, c.r0, kHidden), L_[c.layer + 1].qkv.suh, moe_q8(pf_),
                   xop(c.r0), tp ? at(tp, c.r0, long(kDrTaps) * kHidden) : nullptr, long(kDrTaps) * kHidden, c.n, c.s);
        return;
      }
      // (P4510, the last layer: bf16 rows for the head — x's rows are bf16 again from here: this call's gather and the
      // later lanes' read the row bytes when they are issued, and every operand row's gather was issued a layer ago)
      if (opx_) prog_.set_row(bx_, kHidden * 2);
      l_ffn_out(lay(c), at(ft_, c.r0, kHidden), at(h_, c.r0, kHidden), at(x_, c.r0, kHidden),
                tp ? at(tp, c.r0, long(kDrTaps) * kHidden) : nullptr, long(kDrTaps) * kHidden, c.n, pf_, c.s);
    };
    return o;
  };

  // layer kinds: (full, dense, last, tap)
  std::vector<int> kinds(kLayers);
  std::vector<std::pair<std::string, int>> made;
  for (int i = 0; i < kLayers; i++) {
    const bool full = is_full(i), dense = is_dense(i), last = i == kLayers - 1;
    int tap = -1;
    for (int t = 0; t < kDrTaps && dtap_; t++)
      if (kDrTapLayer[t] == i) tap = t;
    const std::string name = std::string(full ? "full" : "sliding") + (dense ? ".dense" : ".moe") +
                             (last ? ".last" : "") + (tap >= 0 ? ".tap" + std::to_string(tap) : "");
    auto it = std::find_if(made.begin(), made.end(), [&](const auto& m) { return m.first == name; });
    if (it == made.end()) {
      std::vector<POp> ops{qkv, core(full), wo, ao};
      if (dense) ops.insert(ops.end(), {dup, ddown});
      else ops.insert(ops.end(), {route, sup, up, sdown, ss, comb});
      ops.push_back(out(last, tap));
      made.push_back({name, p.kind(name, ops)});
      it = made.end() - 1;
    }
    kinds[i] = it->second;
  }
  p.layers(kinds);

  // post: (the drafter's context rows from the taps — gathered first under P261) and the head of the logit rows
  std::vector<POp> post;
  if (dr_) {  // the drafter's context rows of every row of the step (graph-capturable; verify rows too — a rejected
              // one is rewritten before any draft reads it)
    POp dc = op("draft.ctx", {bTAP}, {}, Rows::kWhole);
    dc.whole_rows = c_.max_rows + kRowSlack;
    dc.run = [=](const PCtx& c) { dr_->d.ctx_dev(dtap_, d_meta_, M_, c.s, patch::on(patch::dsp_pdl)); };
    post.push_back(dc);
  }
  POp hd = op("head", {bX}, {bHEAD}, Rows::kWhole);
  hd.run = [=](const PCtx& c) { head(c.s); };
  hd.weights = [this](int, std::vector<L2Range>& v) { exl3_range(head_, v); };
  post.push_back(hd);
  p.post(post);
  (void)bKVF, (void)bKVL;
}

// ---- the step -------------------------------------------------------------------------------------------------------
const float* Engine::step(int kind, const std::vector<int>& ids, const std::vector<int>& pos,
                          const std::vector<int>& slot, const std::vector<int>& ss, bool all_logits,
                          const std::vector<int>& rows) {
  const int M = int(ids.size()), B = int(slot.size()), S = c_.slots;
  if (!kind_ok(kind) || M == 0 || M > c_.max_rows || int(pos.size()) != M || int(ss.size()) != B + 1 || ss[0] != 0 ||
      ss[B] != M || B > S)
    qlog::fail("step", "bad input · kind %d · M %d · B %d", kind, M, B);
  const bool pf = kind == kPrompt || kind == kLast;  // prefill-kind (iface §1.3 table: engine.cpp)
  const int R = !rows.empty() ? int(rows.size()) : all_logits ? M : B;
  if (R > c_.logit_rows) qlog::fail("step", "logit rows %d > %d (prefill chunks: the last rows)", R, c_.logit_rows);
  if (!pf && M > dec_rows_)
    qlog::fail("step", "a decode-kind step of %d rows > %d (the attention workspace: max(logit_rows, %d))", M, dec_rows_,
               kSpecRows);
  std::vector<long> end(B);
  std::vector<char> seen(S, 0);
  std::vector<int> rslot(M), lrow(R);
  int mp = 0;
  for (int b = 0; b < B; b++) {
    const int sl = slot[b], n = ss[b + 1] - ss[b];
    if (sl < 0 || sl >= S || seen[sl] || n < 1 || (!pf && n > kSpecRows))
      qlog::fail("step", "sequence %d: slot %d, %d rows (%s)", b, sl, n, kind_name(kind));
    seen[sl] = 1;
    for (int j = 0; j < n; j++) {
      if (pos[ss[b] + j] != hist_[sl] + j)
        qlog::fail("step", "slot %d position %d ≠ history %ld + %d", sl, pos[ss[b] + j], hist_[sl], j);
      rslot[ss[b] + j] = sl;
    }
    end[b] = pos[ss[b + 1] - 1] + 1;
    if (end[b] > c_.ctx) qlog::fail("step", "slot %d position %ld ≥ context %ld", sl, end[b] - 1, c_.ctx);
    mp = std::max(mp, int(end[b]) - 1);
  }
  if (!rows.empty())
    for (int r = 0; r < R; r++) {
      if (rows[r] < 0 || rows[r] >= M) qlog::fail("step", "logit row %d of %d", rows[r], M);
      lrow[r] = rows[r];
    }
  else if (all_logits)
    for (int r = 0; r < M; r++) lrow[r] = r;
  else
    for (int b = 0; b < B; b++) lrow[b] = ss[b + 1] - 1;
  cache_->reserve(slot, end, s_);  // KvFull before anything changed
  for (int b = 0; b < B; b++) hist_[slot[b]] = end[b];
  M_ = M, B_ = B, R_ = R, maxp_ = mp, pf_ = pf, all_ = all_logits, est_ = (M + B - 1) / B;
  // a round's verify (core/spec sets these around SpecTarget::verify): penalties, P807 masks, P019 records — the head's
  // tail after the step (head_tail: outside the step graph, so its key holds none of them)
  sparse_ = spec && spec->sparse && patch::on(patch::sparse_logits);
  hpen_ = spec && spec->pen_on, hstrict_ = spec && spec->strict_live;
  // the scheduling: lanes (one prefill sequence, P260 + P261), the decode path (P530: decode-kind ≤ 128 rows; side
  // streams, P350, the P201 graph in P383 parts), else eager
  const bool sync = sync_mode() != 0;
  PMode pm;
  bool graph = false;
  std::vector<int> lss;
  lmax_.clear();
  lanes_.clear();
  if (!sync && decode_path(M, !pf, 64, patch::on(patch::conc_rows), std::min(c_.logit_rows, kGraphRows))) {
    pm.sides = true, pm.nside = kSides;
    pm.l2pf = patch::on(patch::l2pf);
    if (pm.l2pf) prog_.l2().configure(std::getenv(PLUS_ENV("L2PF")));  // "ffn,attn MiB[,delay µs[,GB/s]]"
    if (patch::on(patch::graph_split)) {  // P383: parts cut before these layers (read each step: tests switch it)
      const char* e = std::getenv(PLUS_ENV("GRAPH_SPLIT"));
      pm.cuts = parse_cuts(e && *e ? e : "4,16,40", kLayers);
    }
    graph = patch::on(patch::step_graph);
  } else if (pf && B == 1 && M >= 2048 && !sync && patch::on(patch::pf_lanes)) {
    const char* e = std::getenv(PLUS_ENV("PF_LANES"));
    // four lanes from 4096 rows (12-10, four nodes, int8 + FP8 attention: 2,610 → 2,490 ms at 0, 3,193 → 3,080 at
    // 131,072; three lanes 2,552 / 3,175); two below (2048 rows: three, four and six lanes measured no gain, 12-07)
    const int want = std::clamp(e && *e ? std::atoi(e) : (M >= 4096 ? 4 : 2), 2, 8);
    lanes_.plan(M, want, 64);
    lanes_.odd_last = true;  // (P261: the last lane's rows need not split in 4; kRowSlack rows past the step)
    if (lanes_.n() >= 2) {
      pm.lanes = &lanes_, pm.sp = patch::on(patch::pf_sp);
      for (int k = 0; k < lanes_.n(); k++) {
        lss.push_back(0), lss.push_back(lanes_.rows(k));
        lmax_.push_back(pos[lanes_.off(k) + lanes_.rows(k) - 1]);
      }
    } else {
      lanes_.clear();
    }
  }
  // P4500: one prefill sequence in lanes — the MoE layers' routed up / down in member ranges under their all-gathers
  pfg_ = 0;
  if (!lanes_.empty() && patch::on(patch::moe_pf_ag)) {
    const char* e = std::getenv(PLUS_ENV("MOE_PF_GROUPS"));
    pfg_ = std::clamp(e && *e ? std::atoi(e) : 4, 1, kPfGroupsMax);
  }
  // P4510 / P4511: a prefill_8bit prompt chunk in lanes — x / sa as their consumer's 8-bit operand rows (x's rows are
  // then kOpRow bytes for the SP gathers; the eager, decode and sync-mode plans keep the bf16 rows)
  const bool q8rows = moe_q8(pf) >= 0 && !lanes_.empty();
  opx_ = q8rows && patch::on(patch::pf_opx), opsa_ = q8rows && patch::on(patch::pf_opsa);
  prog_.set_row(bx_, opx_ ? long(kOpRow) : long(kHidden) * 2);
  // P4501 graph_set: a graph step's sequences padded to the slots with sequences of no rows (the attention skips them;
  // every other launch is sized by M and R) — its launches hold no B, the key carries P2910's tile instead; and once
  // warm_graphs froze the serving set (with this patch state), a shape outside it runs eagerly and is not kept
  const bool gset = graph && patch::on(patch::graph_set);
  std::vector<int> ssp(ss);
  if (gset) ssp.resize(size_t(S) + 1, M), B_ = S;
  if (warm_) graphs_.freeze(patch::active() == warm_patches_);  // (tests that switch patches: the LRU as before)
  const bool small = M <= kGraphRows;
  d_ids_ = reinterpret_cast<int*>(si_.at(small ? 0 : 6));
  d_pos_ = reinterpret_cast<int*>(si_.at(small ? 1 : 7));
  d_rslot_ = reinterpret_cast<int*>(si_.at(small ? 2 : 8));
  d_meta_ = reinterpret_cast<dsk::CtxRow*>(si_.at(small ? 5 : 10));
  const std::vector<dsk::CtxRow> meta = dr_ ? dsk::Drafter::ctx_meta(pos, rslot) : std::vector<dsk::CtxRow>{};
  const StepInputs::Up up[] = {{d_ids_, ids.data(), size_t(M) * 4},
                               {d_pos_, pos.data(), size_t(M) * 4},
                               {d_rslot_, rslot.data(), size_t(M) * 4},
                               {d_seq_, ssp.data(), ssp.size() * 4},
                               {d_lrow_, lrow.data(), size_t(R) * 4},
                               {d_meta_, meta.data(), meta.size() * sizeof(dsk::CtxRow)},
                               {d_lseq_, lss.data(), lss.size() * 4}};
  if (graph) si_.send_pinned(up, 6, size_t(si_.at(6) - si_.at(0)), s_);
  else si_.send(up, int(sizeof up / sizeof up[0]), s_);
  chk_begin(s_);
  const auto& P = prog_.plan(M, pm);
  // the key: everything the launches bake in — the step kind (prefill- vs decode-kind kernels), rows, logit rows, the
  // sequences (P4501: P2910's warps instead); the plan's key (patches, parts) is added by the frame
  if (graph)
    prog_.run(P, &graphs_, {long(pf), M, gset ? -1L : long(B), R, gset && !pf ? long(attn_dec_warps(est_)) : 0L},
              patch::on(patch::graph_cache) ? 256 : 32);
  else prog_.exec(P);
  head_tail();
  head_gather(R);
  if (!pf) {  // a decode-kind step: commit() may keep a prefix of each sequence's rows
    vslots_ = slot, vp0_.assign(B, 0), vn_.assign(B, 0), vr0_.assign(B, 0);
    for (int b = 0; b < B; b++) vp0_[b] = pos[ss[b]], vn_[b] = ss[b + 1] - ss[b], vr0_[b] = ss[b];
  } else {
    vslots_.clear();
  }
  return lg_;
}

// the logit rows (d_lrow_: all rows or each sequence's last) of xf → this rank's 65,536 vocabulary columns, fp32 —
// the decode chain at every step kind (≤ logit_rows rows)
void Engine::head(cudaStream_t s) {
  gather_rows(x_, kHidden * 2, d_lrow_, R_, hl_, kHidden * 2, kHidden * 2, s);  // (layer 63's final-norm rows)
  exl3_linear(head_, kExl3Dec, hl_, R_, kHidden, lg_part_, s, cache_->ws(ws_x3_));
}
// A verify of a round (core/spec): the round's penalties (pen_on) and P807's strict masks (strict_live) on this rank's
// part, then (P019, sparse) its top-64 candidate records (−inf of a strict row allowed) instead of the full rows — on the
// step's stream right after its last op (eager or the graph's launch: the same kernels in the same order as when they
// ended the head op, so the step graph's key holds none of the round's switches)
void Engine::head_tail() {
  float* mine = lg_part_;
  if (hpen_) spec->pen_rows(mine, kVocabR, c_.rank * kVocabR, kVocabR, R_, s_);
  if (hstrict_) spec->strict_part(mine, kVocabR, c_.rank * kVocabR, kVocabR, R_, s_);
  if (sparse_) sample_cands(mine, R_, kVocabR, c_.rank * kVocabR, cand_send_, s_, true);
  if (hpen_ || hstrict_ || sparse_) chk_stage(s_, "head.tail", __LINE__);
}

// after the step (outside its graph): P019 — the ranks' records [world][R][kSparseRec] (520 B a row a rank), this rank's
// part kept in lg_part_ for full() — else the full rows
void Engine::head_gather(int R) {
  if (sparse_) {
    comm_->all_gather_f32(reinterpret_cast<const float*>(cand_send_), reinterpret_cast<float*>(cand_recv_),
                          size_t(R) * kSparseRec * 2, s_);
    return;
  }
  gather_full(R);
}

// this rank's quarter rows (lg_part_) → every rank's rows of lg_ (rank r's quarter at column 65,536 r: one row gather)
void Engine::gather_full(int R) {
  const long q = long(kVocabR) * 4;
  const AgPiece pc{lg_part_, lg_, q, long(kVocab) * 4, 0, q, int(q)};
  comm_->all_gather_rows(&pc, 1, R, s_);
}

// rows [n][kVocab] holding this rank's part in their first kVocabR floats → full rows (P019 halves: a sparse drafter's
// q rows; through lg_part_, free when the round asks: after its accept)
void Engine::parts_to_rows(float* rows, int n) {
  if (n > c_.logit_rows) qlog::fail("spec", "parts_to_rows: %d rows > logit_rows %d", n, c_.logit_rows);
  const long q = long(kVocabR) * 4;
  CUDA_CHECK(cudaMemcpy2DAsync(lg_part_, q, rows, size_t(kVocab) * 4, q, n, cudaMemcpyDeviceToDevice, s_));
  const AgPiece pc{lg_part_, rows, q, long(kVocab) * 4, 0, q, int(q)};
  comm_->all_gather_rows(&pc, 1, n, s_);
}

// ---- speculative rows, slots ----------------------------------------------------------------------------------------
void Engine::commit(const std::vector<int>& slots, const std::vector<int>& keep) {
  if (slots.size() != keep.size()) qlog::fail("commit", "%zu slots, %zu counts", slots.size(), keep.size());
  for (size_t i = 0; i < slots.size(); i++) {
    const auto it = std::find(vslots_.begin(), vslots_.end(), slots[i]);
    if (it == vslots_.end()) qlog::fail("commit", "slot %d was not in the last decode-kind step", slots[i]);
    const size_t b = size_t(it - vslots_.begin());
    if (keep[i] < 0 || keep[i] > vn_[b]) qlog::fail("commit", "slot %d keeps %d of %d rows", slots[i], keep[i], vn_[b]);
    hist_[slots[i]] = vp0_[b] + keep[i];  // every cache row is positional: the rejected rows are rewritten later
  }
  vslots_.clear();
}

void Engine::reset(int s) {
  if (s < 0 || s >= c_.slots) qlog::fail("reset", "slot %d", s);
  cache_->reset(s, s_);
  hist_[s] = 0;
  vslots_.clear();
  CUDA_CHECK(cudaStreamSynchronize(s_));
}

void Engine::set_history(int s, long n) {
  if (s < 0 || s >= c_.slots || n < 0 || n > hist_[s]) qlog::fail("history", "slot %d to %ld of %ld", s, n, hist_[s]);
  hist_[s] = n;
  vslots_.clear();
}

SpecTarget Engine::target() {
  SpecTarget t;
  t.reserve = [this](const std::vector<int>& sl, const std::vector<long>& end) { cache_->reserve(sl, end, s_); };
  t.verify = [this](const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& sl,
                    const std::vector<int>& ss, bool) { return step(kVerify, ids, pos, sl, ss, true); };
  t.commit = [this](const std::vector<SpecSeq*>& q, const std::vector<int>&, const std::vector<int>&,
                    const std::vector<int>& keep) {
    std::vector<int> sl(q.size());
    for (size_t b = 0; b < q.size(); b++) sl[b] = q[b]->slot;
    commit(sl, keep);
  };
  if (patch::on(patch::sparse_logits)) {  // P019 (world 4 records; the target applies the round's penalties / masks)
    t.cands = [this]() -> const SparseCand* { return sparse_ ? cand_recv_ : nullptr; };
    t.full = [this]() -> const float* {
      gather_full(R_);
      return lg_;
    };
    t.halves = [this](float* rows, int n) { parts_to_rows(rows, n); };
  }
  if (dr_) {
    t.draft = [this](const std::vector<SpecSeq*>& q) { dr_->d.draft(q, spec, c_.ctx, s_, sw()); };
    t.lengths = [this](const std::vector<SpecSeq*>& q) { return spec_lengths(q); };
  }
  return t;
}

// ---- prefix checkpoints, the KV pool --------------------------------------------------------------------------------
long Engine::ckpt_restore(int s, int id) {
  const long q = cache_->ckpt_restore(s, id, history(s), s_);
  if (q < 0) return q;
  hist_[s] = q;
  vslots_.clear();
  return q;
}

long Engine::ckpt_share(int dst, int id) {
  const int src = cache_->ckpt_slot(id);
  if (src < 0 || src >= c_.slots || src == dst) qlog::fail("ckpt", "share to slot %d from buffer %d (slot %d)", dst, id, src);
  if (history(dst)) qlog::fail("ckpt", "share: slot %d holds %ld positions (reset it first)", dst, history(dst));
  const long q = cache_->ckpt_share(dst, id, history(src), s_);
  if (q >= 0) hist_[dst] = q;
  return q;
}

std::vector<double> Engine::mem_free() { return all_ranks(*comm_, float(mem_available_gib()), s_); }

double Engine::mem_reclaim(const std::function<void()>& also) {
  const double before = mem_available_gib();
  CUDA_CHECK(cudaDeviceSynchronize());  // (no graph launch in flight)
  // (P4501's frozen set is sized into the pool and never grows: dropping it would only defer its next captures)
  if (!warm_) graphs_.clear();
  if (dr_) dr_->d.drop_graphs();
  if (also) also();
  CUDA_CHECK(cudaDeviceSynchronize());
  return mem_available_gib() - before;
}

// P4501 graph_set — the serving set of step graphs (iface kv_pool_init's warm-up, every rank the same calls): every
// shape a serving decode takes, each run twice (eager, then captured) on zero histories, then the cache frozen — a
// shape outside the set runs eagerly and is never kept, so the graphs' memory is taken before the pool takes the room
// left and nothing grows after start. The set (B padded to the slots: rows M, logit rows R = M, P2910's warps), steps
// of M ≤ kGraphSetRows only (a graph saves ~1–1.7 ms a step at any M, a key costs ~33 MiB a rank of the pool):
//   verify   B = 1 … slots sequences of 1 … kVerifyRows rows (DSpark's 1 + 8; plain decoding's one row a sequence and
//            a one-row injection are its M = B shapes): M 1 … 9 and the one 9-row sequence's tile, 10 keys
//   copy     one sequence of 8 rows (server/copy_draft.py's width 7 + 1; wider copies run eagerly)
//   LAST     the prefill-kind one-row step (a prompt's last row after its P146 checkpoint)
// Prefill-kind chunks of more rows and multi-row injections run the decode plan eagerly (rare; their own kernels).
void Engine::warm_graphs() {
  warm_ = false;
  graphs_.freeze(false);
  graphs_.clear();
  if (!patch::on(patch::step_graph) || !patch::on(patch::graph_set) || sync_mode()) return;
  const auto t0 = std::chrono::steady_clock::now();
  CUDA_CHECK(cudaDeviceSynchronize());
  const double m0 = mem_available_gib();
  const int S = c_.slots, LR = std::min(c_.logit_rows, kGraphRows);
  struct Shape {
    std::vector<int> n;  // rows a sequence
    bool pf;
  };
  std::vector<Shape> sh;
  std::vector<std::vector<long>> keys;
  auto add = [&](std::vector<int> n, bool pf) {
    int M = 0;
    for (int x : n) M += x;
    const int B = int(n.size());
    if (M > LR || M > c_.max_rows || B > S || M > kGraphSetRows) return;
    const std::vector<long> k{long(pf), M, pf ? 0L : long(attn_dec_warps((M + B - 1) / B))};
    if (std::find(keys.begin(), keys.end(), k) != keys.end()) return;
    keys.push_back(k), sh.push_back(Shape{std::move(n), pf});
  };
  for (int B = 1; B <= S; B++)
    for (int M = B; M <= B * kVerifyRows; M++) {
      std::vector<int> n(B, M / B);
      for (int b = 0; b < M % B; b++) n[b]++;
      add(n, false);
    }
  for (int w : {8, 16, 32, 64})
    if (w <= kSpecRows) add({w}, false);
  add({1}, true);
  for (int s = 0; s < S; s++) cache_->reset(s, s_), hist_[s] = 0;
  for (const Shape& x : sh)
    for (int rep = 0; rep < 2; rep++) {  // (eager, then captured and launched)
      std::vector<int> ids, pos, slot, ss{0};
      for (int b = 0; b < int(x.n.size()); b++) {
        for (int j = 0; j < x.n[b]; j++) ids.push_back(1000 + 7 * b + j), pos.push_back(j);
        slot.push_back(b), ss.push_back(ss.back() + x.n[b]);
      }
      step(x.pf ? kLast : kVerify, ids, pos, slot, ss, !x.pf);
      for (int s : slot) hist_[s] = 0;
      vslots_.clear();
    }
  for (int s = 0; s < S; s++) cache_->reset(s, s_), hist_[s] = 0;
  CUDA_CHECK(cudaDeviceSynchronize());
  warm_patches_ = patch::active(), warm_ = true;
  graphs_.freeze(true);
  const double m1 = mem_available_gib();
  qlog::ok("graph", "rank%d · P4501 serving set: %zu step graphs (%zu nodes) captured before the pool · %.2f GiB "
           "(MemAvailable %.2f → %.2f) · %.0f s", c_.rank, graphs_.held(), graphs_.nodes(), m0 - m1, m0, m1,
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

size_t Engine::kv_pool_init(double reserve_gib, double max_gib) {
  if (!pool_) return 0;
  const double held = double(cache_->total_chunks()) * KvPool::kChunk / 1073741824.0;
  const auto f = all_ranks(*comm_, float(mem_available_gib() + held - reserve_gib), s_);
  double gib = *std::min_element(f.begin(), f.end());
  if (max_gib > 0) gib = std::min(gib, max_gib);
  const size_t want = gib > 0 ? size_t(gib * 1073741824.0 / KvPool::kChunk) : 0;
  if (want < cache_->need(16384))
    qlog::fail("kv pool", "room for %.1f GiB of caches (after keeping %.1f GiB free) — not even one 16K-token sequence",
               gib, reserve_gib);
  if (!pool_->resize(std::max(want, cache_->total_chunks() - cache_->free_chunks())))
    qlog::warn("kv pool", "resize to %zu chunks refused", want);
  const size_t n = cache_->total_chunks();
  qlog::ok("kv pool", "rank%d · %zu chunks · %.1f GiB · ≈ %.2fM tokens · MemAvailable now %.1f GiB", c_.rank, n,
           n * double(KvPool::kChunk) / 1073741824.0, double(n) / double(cache_->need(c_.ctx)) * c_.ctx / 1e6,
           mem_available_gib());
  return n;
}

}  // namespace PLUS_NS
