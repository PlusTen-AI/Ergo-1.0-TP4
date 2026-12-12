// engine.cpp — the binding of the whole engine (model/model.h), iface 1 (docs/iface.md): one TP4 rank per process
// (ranks 0 … 3 on a ring of four nodes; cfg.links: this rank's rails). Kind table (iface §1.3) — the kind picks the
// kernels, never the row count:
//   fill(PROMPT) · step(LAST) · run(LAST)                          prefill-kind: prefill kernels
//   fill(INJECT) · step(INJECT / DECODE / VERIFY) · run(DECODE)    decode-kind: decode / verify kernels (≤ 64 rows a
//                                                                   sequence)
// The head's logit rows run the decode chain at every kind. Plain decoding samples each sequence's last row with
// core/spec's first draw. Draft rounds (cfg.draft {kind "dspark", n 8}): core/spec (Spec) with the engine's target
// (verify, commit, the DSpark drafts, the verify lengths: P803 / P804 / P805 — model.cc spec_lengths); every target step
// writes the drafter's context rows (its post op), the drafter needs no source row (anchor-first: the block starts at
// `last`'s position).
// Tests: the gate's one-GPU layer calls (layer_gate.h: the four ranks of one layer, their partials summed in rank order).
#include <torch/extension.h>
#include <c10/cuda/CUDACachingAllocator.h>

#include <cstdlib>
#include <map>
#include <memory>
#include <tuple>

#include "core/log.h"
#include "core/names.h"
#include "core/stage.h"
#include "model/model.h"
#include "model/patches.h"
#include "iface_bind.h"
#include "lp_bind.h"
#include "layer_gate.h"

using namespace PLUS_NS;

// P807 strict_think: the reasoning block's open / close ids (tokenizer.json: 8 <ctrl1>, 9 <ctrl2>) and the special set
// masked while it is open (every special=true added token: 0–3, 7–105, 247, 248)
constexpr int kThinkOpen = 8, kThinkClose = 9;
std::vector<int> think_special() {
  std::vector<int> v{0, 1, 2, 3, 247, 248};
  for (int i = 7; i <= 105; i++) v.push_back(i);
  return v;
}

namespace {
std::unique_ptr<Engine> E;
std::unique_ptr<Spec> g_spec;  // the sampling of run() (core/spec first draws) and the draft rounds
SpecTarget g_tg;
std::map<int, SpecSeq> g_sq;   // per slot: its speculative sequence (spec_begin)
std::vector<PenSeen> g_pen;    // per slot; cnt == nullptr until pen_begin
int* g_ptok = nullptr;         // pen_begin / pen_add tokens
size_t g_ptok_cap = 0;
constexpr int kDrafts = 8;     // DSpark block 8, anchor-first: 8 drafts, a verify of 9 rows (model/draft.h)

torch::Tensor rows_out(const float* lg, int R) {
  auto out = torch::empty({int64_t(R), kVocab}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  CUDA_CHECK(cudaMemcpyAsync(out.data_ptr(), lg, out.numel() * 4, cudaMemcpyDeviceToDevice, E->stream()));
  CUDA_CHECK(cudaStreamSynchronize(E->stream()));
  return out;
}
void spec_make() {
  g_spec = std::make_unique<Spec>(E->cfg().slots, E->cfg().logit_rows, E->drafter() ? E->drafts() : 0, kVocab,
                                  E->stream(), kWorld);  // (P019: the records of 4 vocabulary quarters)
  if (E->drafter()) g_spec->qs_alloc();  // drawn drafts' q rows (PROB_DRAFTS)
  g_spec->rule.fixed = E->drafter() ? E->drafts() : 0;
  E->spec = g_spec.get();
  if (patch::on(patch::strict_think)) g_spec->strict_set(kThinkOpen, kThinkClose, think_special());
  g_tg = E->target();
  g_sq.clear();
}
Spec& spec() {
  if (!g_spec) spec_make();
  return *g_spec;
}
std::vector<SpecSeq*> seqs_of(const std::vector<int>& slots) {
  std::vector<SpecSeq*> v;
  for (int s : slots) {
    auto it = g_sq.find(s);
    if (it == g_sq.end()) qlog::fail("spec", "slot %d has no speculative sequence (spec_begin)", s);
    v.push_back(&it->second);
  }
  return v;
}
SpecSeq seq_of(int slot, double temp, int64_t seed, int top_k, double top_p, double min_p, double rep, double freq,
               double pres) {
  SpecSeq q;
  q.slot = slot, q.temp = float(temp), q.seed = uint64_t(seed), q.top_k = top_k, q.top_p = float(top_p);
  q.min_p = float(min_p), q.rep = float(rep), q.freq = float(freq), q.pres = float(pres);
  if (rep != 1.0 || freq != 0.0 || pres != 0.0) {
    if (!g_pen.at(slot).cnt) qlog::fail("run", "slot %d: penalties without pen_begin", slot);
    q.pen = g_pen[slot];
  }
  return q;
}
void put_tokens(const std::vector<int>& t) {
  if (t.size() > g_ptok_cap) {
    if (g_ptok) CUDA_CHECK(cudaFree(g_ptok));
    g_ptok_cap = std::max<size_t>(t.size(), 4096);
    CUDA_CHECK(cudaMalloc(&g_ptok, g_ptok_cap * sizeof(int)));
  }
  if (!t.empty()) CUDA_CHECK(cudaMemcpyAsync(g_ptok, t.data(), t.size() * 4, cudaMemcpyHostToDevice, E->stream()));
}
void pen_tokens(const PenSeen& p, const std::vector<int>& toks) {  // the counts of toks added to p
  cudaStream_t s = E->stream();
  put_tokens(toks);
  const PenSeq one{p, 1.f, 0.f, 0.f};
  const int ts[2] = {0, int(toks.size())};
  PenSeq* dq = nullptr;
  int* dt = nullptr;
  CUDA_CHECK(cudaMalloc(&dq, sizeof one));
  CUDA_CHECK(cudaMalloc(&dt, sizeof ts));
  CUDA_CHECK(cudaMemcpyAsync(dq, &one, sizeof one, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(dt, ts, sizeof ts, cudaMemcpyHostToDevice, s));
  penalty_add(dq, 1, g_ptok, dt, nullptr, nullptr, kVocab, s);
  CUDA_CHECK(cudaStreamSynchronize(s));
  cudaFree(dq), cudaFree(dt);
}

py::dict init(const py::dict& cfg) {
  const ifb::Cfg k = ifb::read_cfg(cfg);
  if (k.world != kWorld) qlog::fail("init", "world %d: Ergo's engine runs on %d ranks (server/model.py WORLDS)", k.world, kWorld);
  if (k.draft && (k.draft_kind != "dspark" || k.draft_n != kDrafts))
    qlog::fail("init", "drafter %s × %d (this engine: dspark × %d)", k.draft_kind.c_str(), k.draft_n, kDrafts);
  EngineCfg c;
  c.model_dir = k.model, c.table = k.table, c.rank = k.rank, c.world = k.world, c.head_ip = k.head_ip, c.port = k.port;
  c.links = k.links, c.slots = k.slots, c.ctx = k.ctx, c.max_rows = k.max_rows, c.logit_rows = k.logit_rows;
  c.kv_pool = k.pool, c.draft = k.draft;
  // cfg.extra (server/model.py init_extra): the drafter's checkpoint folder
  c.draft_dir = k.get("draft_dir", "/models/Ergo-dspark-q4");
  // and [model] prefill_8bit (lossy 8-bit prompt chunks): "off" | "int8" | "fp8"
  {
    const std::string v = k.get("prefill_8bit", "off");
    if (v != "off" && v != "int8" && v != "fp8") qlog::fail("init", "prefill_8bit \"%s\" (off, int8 or fp8)", v.c_str());
    c.prefill8 = v == "int8" ? 1 : v == "fp8" ? 2 : 0;
    const std::string w = k.get("prefill_attn_fp8", "False");  // a Python bool as str
    c.prefill_attn8 = w == "True" || w == "true" || w == "1";
  }
  {
    py::gil_scoped_release nogil;
    E = std::make_unique<Engine>(c);
    g_pen.assign(k.slots, PenSeen{nullptr, nullptr, nullptr});
  }
  py::dict f = ifb::facts(k.world, kVocab, kSpecRows, E->drafts());
  f["kv"] = "fp8";
  return f;
}

void close_engine() {
  if (!E) return;
  CUDA_CHECK(cudaDeviceSynchronize());
  g_sq.clear();
  g_spec.reset();
  for (auto& p : g_pen)
    if (p.cnt) cudaFree(p.cnt), cudaFree(p.ids), cudaFree(p.n);
  g_pen.clear();
  if (g_ptok) cudaFree(g_ptok), g_ptok = nullptr, g_ptok_cap = 0;
  E.reset();
}

void fill(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
          const std::vector<int>& ss, const std::vector<int>&) {
  ifb::check_kind(kind, ifb::kFillKinds, "fill");
  E->step(kind, ids, pos, slot, ss, false);
  if (g_spec) g_spec->strict_step(kind, ids, slot, ss);
}

torch::Tensor step(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                   const std::vector<int>& ss, bool all_logits, const std::vector<int>& rows) {
  ifb::check_kind(kind, ifb::kStepKinds, "step");
  torch::Tensor out;
  {
    py::gil_scoped_release nogil;
    const float* lg = E->step(kind, ids, pos, slot, ss, all_logits, all_logits ? std::vector<int>{} : rows);
    if (g_spec) g_spec->strict_step(kind, ids, slot, ss);
    out = rows_out(lg, E->logit_rows_last());
  }
  return out;
}

// a step + the draw of each sequence's last row (plain decoding): core/spec's first draw (penalties, temperature,
// min_p, top-k, top-p; key (seed ^ first, ctr)); DECODE rows count as generated tokens for the penalties
std::vector<int> run(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                     const std::vector<int>& ss, const std::vector<double>& temp, const std::vector<int>& top_k,
                     const std::vector<double>& top_p, const std::vector<double>& min_p, const std::vector<int64_t>& seed,
                     const std::vector<int64_t>& ctr, const std::vector<double>& rep, const std::vector<double>& freq,
                     const std::vector<double>& pres) {
  ifb::check_kind(kind, ifb::kRunKinds, "run");
  const int B = int(slot.size());
  std::vector<SpecSeq> q;
  for (int b = 0; b < B; b++) {
    q.push_back(seq_of(slot[b], temp[b], seed[b], top_k[b], top_p[b], min_p[b], rep[b], freq[b], pres[b]));
    q.back().pos = int(ctr[b]);
  }
  Spec& sp = spec();
  py::gil_scoped_release nogil;
  for (int b = 0; b < B; b++)
    if (kind == kDecode && q[b].penal()) pen_tokens(q[b].pen, {ids[ss[b + 1] - 1]});
  float* lg = const_cast<float*>(E->step(kind, ids, pos, slot, ss, false));
  sp.strict_step(kind, ids, slot, ss);
  std::vector<int> out(B);
  for (int b = 0; b < B; b++) out[b] = sp.first(q[b], lg + size_t(b) * kVocab);
  return out;
}

void pen_begin(int slot, const std::vector<int>& prompt) {
  auto& p = g_pen.at(slot);
  cudaStream_t s = E->stream();
  if (!p.cnt) {
    CUDA_CHECK(cudaMalloc(&p.cnt, kVocab * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&p.ids, kVocab * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&p.n, sizeof(int)));
  }
  penalty_reset(p, kVocab, s);
  put_tokens(prompt);
  if (!prompt.empty()) penalty_prompt(p, g_ptok, int(prompt.size()), kVocab, s);
  CUDA_CHECK(cudaStreamSynchronize(s));
}
void pen_add(int slot, const std::vector<int>& toks) {
  auto& p = g_pen.at(slot);
  if (!p.cnt || toks.empty()) return;
  pen_tokens(p, toks);
}

// P684 spec_adapt's rule (core/spec.h SpecRule; every rank): th = [t2, t3, …] (empty: keep), fixed drafts and solo
// sequences (≤ 0: keep) → the rule now as [fixed, solo, t2, t3, …]
std::vector<double> spec_rule(const std::vector<double>& th, int fixed, int solo) {
  SpecRule& r = spec().rule;
  for (size_t i = 0; i < th.size() && i + 2 <= size_t(kSpecRuleMax); i++) r.th[i + 2] = float(th[i]);
  if (fixed > 0) r.fixed = fixed;
  if (solo > 0) r.solo = solo;
  std::vector<double> out{double(r.fixed), double(r.solo)};
  for (int i = 2; i <= kSpecRuleMax; i++) out.push_back(r.th[i]);
  return out;
}

// args (server/model.py draft_args: serve.model.toml [decode]): gate (P803: > 0 the confidence gate, < 0 P805's joint
// choice by round_cost, 0 every draft), round_cost / rmax (P805's table [B][rmax + 1]: a collective — every rank makes
// this mirrored call), th / fixed / solo (P684's rule; XX_SPEC_TH wins over th)
py::dict draft_init(const std::string& kind, const py::dict& args) {
  if (!E->drafter()) qlog::fail("spec", "draft_init: the drafter was not made (init cfg.draft)");
  if (kind != "dspark") qlog::fail("spec", "draft_init %s (this engine: dspark)", kind.c_str());
  const float gate = args.contains("gate") ? args["gate"].cast<float>() : 0.f;
  const auto rc = args.contains("round_cost") ? args["round_cost"].cast<std::vector<float>>() : std::vector<float>{};
  const int rmax = args.contains("rmax") ? args["rmax"].cast<int>() : 0;
  {
    py::gil_scoped_release nogil;
    spec_make();
    E->set_gate(gate);
    E->spec_round_cost(rc, rmax);
  }
  const char* env = std::getenv(PLUS_ENV("SPEC_TH"));
  std::vector<double> th;
  if (args.contains("th") && !(env && *env)) th = args["th"].cast<std::vector<double>>();
  const auto rule = spec_rule(th, args.contains("fixed") ? args["fixed"].cast<int>() : 0,
                              args.contains("solo") ? args["solo"].cast<int>() : 0);
  py::dict f;
  f["drafts"] = E->drafts();
  f["rule"] = rule;
  f["gate"] = gate;
  return f;
}

// the first token from the last step's logit row lrow (its position = the slot's history), then the first drafts at
// that anchor (the drafter's context rows of the prompt are in: every step writes them)
int spec_begin(int slot, double temp, int64_t seed, int lrow, int top_k, double top_p, double min_p, double rep,
               double freq, double pres, bool draft) {
  if (lrow < 0 || lrow >= E->logit_rows_last()) qlog::fail("spec", "logit row %d of %d", lrow, E->logit_rows_last());
  Spec& sp = spec();
  SpecSeq& q = g_sq[slot] = seq_of(slot, temp, seed, top_k, top_p, min_p, rep, freq, pres);
  q.pos = int(E->history(slot));
  py::gil_scoped_release nogil;
  const int tok = sp.first(q, const_cast<float*>(E->step_logits()) + size_t(lrow) * kVocab);
  q.src_ok = true;
  if (draft && E->drafter()) g_tg.draft({&q});
  return tok;
}

std::vector<std::vector<int>> spec_round(const std::vector<int>& slots, bool draft_next, const std::vector<int>& caps) {
  auto v = seqs_of(slots);
  for (size_t i = 0; i < v.size(); i++) v[i]->cap = caps.empty() ? 0 : caps.at(i);
  Spec& sp = spec();
  py::gil_scoped_release nogil;
  return sp.round(g_tg, v, draft_next, false, 0.f);  // (the verify lengths: the target's, P803 / P804 / P805)
}

std::vector<int> spec_copy(int slot, const std::vector<int>& copy, int cap, int follow, bool draft_next) {
  auto v = seqs_of({slot});
  v[0]->cap = cap;
  // ≤ kSpecRows − 1 copied rows (a sequence's rows a decode-kind step), below the cap, the verify rows inside the context
  int k = std::min<int>(int(copy.size()), kSpecRows - 1);
  if (cap > 0) k = std::min(k, cap - 1);
  k = std::max(0, std::min<int>(k, int(E->cfg().ctx) - 2 - v[0]->pos));
  const std::vector<int> c(copy.begin(), copy.begin() + k);
  Spec& sp = spec();
  py::gil_scoped_release nogil;
  if (c.empty()) return sp.round(g_tg, v, draft_next, false, 0.f)[0];
  return sp.copy(g_tg, *v[0], c, follow, draft_next);
}

std::map<std::string, double> spec_stats(bool reset) {
  if (!g_spec) return {};
  const SpecStats s = g_spec->stats;
  if (reset) g_spec->stats = SpecStats{};
  return {{"ms_verify", s.ms_verify}, {"ms_accept", s.ms_accept}, {"ms_commit", s.ms_commit}, {"ms_draft", s.ms_draft},
          {"rounds", double(s.rounds)}, {"seqs", double(s.seqs)}, {"rows", double(s.rows)},
          {"verified", double(s.verified)}, {"accepted", double(s.accepted)}, {"emitted", double(s.emitted)}};
}

std::vector<std::tuple<std::string, int, double, long>> prof() {
  std::vector<std::tuple<std::string, int, double, long>> out;
  for (auto& p : prof_take()) out.emplace_back(p.what, p.line, p.ms, p.n);
  return out;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  // Engine calls release the GIL (the server's HTTP thread keeps serving while a step runs); arguments are converted
  // before and the result after, with the GIL held. One thread drives the engine.
  using nogil = py::call_guard<py::gil_scoped_release>;
  m.def("init", &init, py::arg("cfg"));
  m.def("close", &close_engine, nogil());
  m.def("fill", &fill, py::arg("kind"), py::arg("ids"), py::arg("pos"), py::arg("slot"), py::arg("seq_start"),
        py::arg("next") = std::vector<int>{}, nogil());
  m.def("step", &step, py::arg("kind"), py::arg("ids"), py::arg("pos"), py::arg("slot"), py::arg("seq_start"),
        py::arg("all_logits"), py::arg("rows") = std::vector<int>{});
  m.def("run", &run);
  m.def("verify", [](const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                     const std::vector<int>& ss) {
    return rows_out(E->step(kVerify, ids, pos, slot, ss, true), E->logit_rows_last());
  }, nogil());
  m.def("commit", [](const std::vector<int>& slots, const std::vector<int>& keep) { E->commit(slots, keep); }, nogil());
  m.def("reset", [](int s) {
    E->reset(s);
    g_sq.erase(s);
    if (g_spec) g_spec->gm_set(s, nullptr, 0);  // (P808: no mask outlives the slot's sequence)
  }, nogil());
  m.def("pen_begin", &pen_begin, nogil());
  m.def("pen_add", &pen_add, nogil());
  // *opt* prompt_lp(row0, targets, top) → (lp, rank, ids, lps): prompt log-probabilities (model/lp.cc)
  PLUS_NS::lpb::def(m, [](int row0, const std::vector<int>& t, int top) { return E->prompt_lp(row0, t, top); });
  m.def("draft_init", &draft_init);
  m.def("spec_begin", &spec_begin, py::arg("slot"), py::arg("temp"), py::arg("seed"), py::arg("lrow") = 0,
        py::arg("top_k") = 0, py::arg("top_p") = 1.0, py::arg("min_p") = 0.0, py::arg("rep") = 1.0,
        py::arg("freq") = 0.0, py::arg("pres") = 0.0, py::arg("draft") = true);
  m.def("spec_round", &spec_round, py::arg("slots"), py::arg("draft_next") = true, py::arg("caps") = std::vector<int>{});
  m.def("spec_copy", &spec_copy, py::arg("slot"), py::arg("copy"), py::arg("cap") = 0, py::arg("follow") = -1,
        py::arg("draft_next") = true);
  m.def("spec_draft", [](const std::vector<int>& slots) {
    auto v = seqs_of(slots);
    py::gil_scoped_release nogil;
    if (E->drafter()) g_tg.draft(v);
  });
  // the server put `tok` in place of the slot's last token: the pending drafts stay (proposals for the exact accept
  // test, verified with the q they were drawn from)
  m.def("spec_last", [](int s, int tok) { g_sq.at(s).last = tok; }, py::arg("slot"), py::arg("token"));
  // iface *opt* spec_mask (P808 tool_grammar, the server's call grammar): the slot's next draw (run, spec_begin: one
  // row; spec_round: its verify rows, one mask a row along the drafts) only among the ids whose bit is set in mask (rows
  // of ⌈vocab / 32⌉ little-endian uint32 words; b"" clears) — core/spec gm_set
  m.def("spec_mask", [](int s, const py::bytes& mask) {
    const std::string v = mask;
    py::gil_scoped_release nogil;
    spec().gm_set(s, v.data(), v.size());
  }, py::arg("slot"), py::arg("mask"));
  m.def("spec_drafts", [](int s) { return g_sq.at(s).drafts; });
  m.def("spec_conf", [](int s) { return g_sq.at(s).conf; });
  m.def("spec_qp", [](int s) { return g_sq.at(s).qp; });
  m.def("spec_rule", &spec_rule, py::arg("th") = std::vector<double>{}, py::arg("fixed") = 0, py::arg("solo") = 0);
  m.def("spec_verified", [] { return g_spec ? g_spec->verified : std::vector<int>{}; });
  m.def("spec_stats", &spec_stats, py::arg("reset") = false);
  m.def("spec_pos", [](int s) { return g_sq.at(s).pos; });
  m.def("spec_round_cost", [](const std::vector<float>& ms, int rmax) { E->spec_round_cost(ms, rmax); }, nogil());
  // tests (engine/tests/spec_cal.py): draft_init's gate switched in-process (every rank the same value)
  m.def("set_gate", [](float g) { E->set_gate(g); }, py::arg("gate"));
  m.def("set_prefill8", [](int mode) { E->set_prefill8(mode); }, py::arg("mode"));  // 0 off, 1 int8, 2 fp8
  m.def("set_prefill_attn8", [](bool on) { E->set_prefill_attn8(on); }, py::arg("on"));
  m.def("ckpt_on", [] { return E->ckpt_on(); });
  m.def("ckpt_init", [](int n) { E->ckpt_init(n); }, nogil());
  m.def("ckpt_save", [](int s, int id) { return E->ckpt_save(s, id); }, nogil());
  m.def("ckpt_restore", [](int s, int id) {
    const long q = E->ckpt_restore(s, id);
    if (q >= 0) g_sq.erase(s);
    return q;
  }, nogil());
  m.def("ckpt_share", [](int d, int id) {
    g_sq.erase(d);
    return E->ckpt_share(d, id);
  }, nogil());
  m.def("ckpt_drop", [](int id) { E->ckpt_drop(id); }, nogil());
  m.def("ckpt_need", [](long q) { return E->ckpt_need(q); });
  m.def("ckpt_chunks", [](int id) { return E->ckpt_chunks(id); });
  m.def("ckpt_pos", [](int id) { return E->ckpt_pos(id); });
  m.def("ckpt_slot", [](int id) { return E->ckpt_slot(id); });
  // warm (the server's call): P4501's serving set of step graphs captured first (model.cc warm_graphs), so the pool is
  // sized after their memory
  m.def("kv_pool_init", [](double reserve, double max_gib, bool warm) {
    if (warm) {
      E->warm_graphs();
      g_sq.clear();  // (every slot was reset)
    }
    return E->kv_pool_init(reserve, max_gib);
  }, py::arg("reserve_gib"), py::arg("max_gib") = 0.0, py::arg("warm") = false, nogil());
  m.def("kv_on", [] { return E->kv_on(); });
  m.def("kv_free", [] { return E->kv_free(); });
  m.def("kv_total", [] { return E->kv_total(); });
  m.def("kv_need", [](long t) { return E->kv_need(t); });
  m.def("kv_held", [](int s) { return E->kv_held(s); });
  m.def("kv_sole", [](int s) { return E->kv_sole(s); });
  m.def("kv_shared", [](long q) { return E->kv_shared(q); });
  m.def("kv_copies", [](long q) { return E->kv_copies(q); });
  m.def("mem_free", [] { return E->mem_free(); }, nogil());
  // iface mem_reclaim (*opt*; the server below its memory floor): the step and draft graphs dropped (captured again on
  // their next use) and the torch caching allocator's free blocks released (rows_out's logit tensors) → GiB this rank
  // gave back (MemAvailable after − before)
  m.def("mem_reclaim", [] { return E->mem_reclaim([] { c10::cuda::CUDACachingAllocator::emptyCache(); }); }, nogil());
  m.def("graph_stats", [] {  // tests: the step-graph cache (P4501's frozen set: keys, graphs, their nodes, runs outside)
    const GraphCache& g = E->graphs();
    return std::map<std::string, long>{{"keys", long(g.keys())}, {"held", long(g.held())}, {"nodes", long(g.nodes())},
                                       {"outside", g.outside()}, {"frozen", long(g.frozen())}};
  });
  m.def("history", [](int s) { return E->history(s); });
  m.def("set_history", [](int s, long n) { E->set_history(s, n); }, nogil());
  m.def("table", [] { return E->table(); });
  m.def("patch", [](const std::string& name, bool on) { patch::set(name, on); });
  m.def("patch_on", [](const std::string& name) { return patch::on(name); });
  m.def("sync", [] { CUDA_CHECK(cudaStreamSynchronize(E->stream())); }, nogil());
  m.def("sync_mode", [](int x) { set_sync_mode(x); });
  m.def("prof", &prof);
  layer_gate::def(m);  // tests: the gate's one-GPU layer calls (layer_gate.h)
}
