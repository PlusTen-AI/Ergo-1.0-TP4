// model.h — Ergo on this rank (TP4 on a ring of four nodes), the target model on the frame (core/program + core/cache +
// core/spec). Kernels: kernels/exl3 (common dense EXL3 library: wqkv, wo, shared / dense FFN, head), kernels/attn
// (sliding 512 + full GQA, FP8 KV), kernels/moe (router + every expert's quarter, the combine), kernels/glue (norms,
// residual gates, the embedding). The forward (model.cc) is an op table per layer kind in the reference's eager order
// (a MoE layer: o_proj's bf16 all-reduce, the all-gather of the up quarters, the fp32 all-reduce of the down quarters'
// sums of squares, the all-gather of the combine's quarters — brief-s2's quarter split); the scheduling (decode graphs by parts,
// the router on a side stream, prefill lanes + SP) is the frame's (docs/frame.md). Math: docs/model.md; per layer:
// model/layer.h.
//
// A step takes M = Σ_b T_b rows: rows of sequence b are consecutive positions from the slot's history (seq_start), each
// sequence owns a slot. Every cache row is addressed by absolute position (full layers' KV rows; the sliding layers'
// rings, row = pos mod 576) — a rejected verify row is rewritten by the next round, nothing to roll back (commit only
// moves the history). Output: fp32 logits [R, 262144] on every rank (each rank its 65,536 vocabulary columns of the
// head, all-gathered).
//
// Step kind (iface §1.3, the binding's table): prefill-kind (PROMPT, LAST) runs the prefill kernels; decode-kind
// (INJECT, DECODE, VERIFY) the decode / verify kernels — chosen by kind, never by M (a row's bits never depend on its
// batch inside a kind). The head's rows (≤ logit_rows) run the decode chain at every kind.
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "core/cache.h"
#include "core/comm.h"
#include "core/common.h"
#include "core/kv_pool.h"
#include "core/lanes.h"
#include "core/program.h"
#include "core/spec.h"
#include "core/step.h"
#include "core/weights.h"
#include "kernels/lp/lp.h"
#include "kernels/sample/sample.h"
#include "model/draft.h"
#include "model/layer.h"

namespace PLUS_NS {

struct EngineCfg {
  std::string model_dir, table;
  int rank = 0, world = kWorld;
  std::string head_ip;   // the head's address this rank reaches (bootstrap; the ring uses port + 1)
  int port = 29611;
  std::string links;     // this rank's ring rails (iface cfg.links; core/transport.h parse_links)
  int slots = 4;         // sequences with resident caches
  long ctx = 32768;      // positions a slot holds
  int max_rows = 4096;   // M per step (a prefill chunk; one kernel call)
  int logit_rows = 64;   // rows that can get logits in one step (decode / verify)
  bool kv_pool = false;  // P125: the caches come from a pool sized by kv_pool_init (else ctx positions a slot)
  bool draft = false;    // the DSpark drafter (iface cfg.draft; model/draft.h)
  std::string draft_dir; // its checkpoint (cfg.extra draft_dir: Amazon-FMR/Ergo-dspark)
  int prefill8 = 0;      // cfg.extra prefill_8bit (server., lossy): 0 off, 1 int8, 2 fp8 (layer.h g_prefill8)
  bool prefill_attn8 = false;  // cfg.extra prefill_attn_fp8 (server., lossy): FP8 prefill attention (attn.h g_attn_pf_fp8)
};

class Engine {
 public:
  explicit Engine(const EngineCfg& c);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  // ids / pos [M], slot [B], seq_start [B + 1] (host); kind (core/iface.h) picks prefill- or decode-kind kernels.
  // Logits: `rows` (step rows, any order) when given, else every row (all_logits), else the last row of each sequence
  // (≤ logit_rows). Returns device fp32 [R][kVocab] on every rank (valid until the next step).
  const float* step(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                    const std::vector<int>& seq_start, bool all_logits, const std::vector<int>& rows = {});
  int logit_rows_last() const { return R_; }
  const float* step_logits() const { return lg_; }
  // the last decode-kind step: keep[b] of its rows of sequence b (histories only: every cache row is positional)
  void commit(const std::vector<int>& slots, const std::vector<int>& keep);
  void reset(int slot);
  long history(int slot) const { return hist_.at(slot); }
  void set_history(int slot, long n);  // tests: back to n positions (rows past n are rewritten by the next steps)
  SpecTarget target();                 // the round loop's target (core/spec.h): verify, commit, the DSpark drafts and
                                       // the verify lengths (P803 / P804 / P805)
  bool drafter() const { return dr_ != nullptr; }
  int drafts() const { return dr_ ? dr_->d.drafts() : 0; }
  // P803 conf_gate: > 0 a round verifies a sequence's drafts while Π σ(conf) ≥ gate; < 0 P805 verify_joint — the
  // round's lengths together by spec_round_cost's table; 0 every draft (draft_init's args)
  void set_gate(float g) { gate_ = g; }
  // prefill_8bit for the next prompt chunks: 0 off, 1 int8, 2 fp8 (tests: in one process; prompt steps are never graphs)
  void set_prefill8(int mode) { g_prefill8 = mode; }
  void set_prefill_attn8(bool on) { g_attn_pf_fp8 = on; }  // prefill_attn_fp8 for the next prompt chunks (tests)
  // P805: ms of a whole round [B][rmax + 1] (B = 1 … slots sequences, R = 0 … rmax verify rows) — rank 0's on every
  // rank (a collective: every rank at the same call); empty: none
  void spec_round_cost(const std::vector<float>& ms, int rmax);

  // P146 prefix checkpoints (core/cache.h: the sliding and drafter rings are ring kinds — rows below q copied)
  bool ckpt_on() const { return cache_->ckpt_on(); }
  void ckpt_init(int n) { cache_->ckpt_init(n, s_); }
  bool ckpt_save(int slot, int id) { return cache_->ckpt_save(slot, id, history(slot), s_); }
  long ckpt_restore(int slot, int id);
  long ckpt_share(int dst, int id);
  void ckpt_drop(int id) { cache_->ckpt_drop(id); }
  long ckpt_pos(int id) const { return cache_->ckpt_pos(id); }
  int ckpt_slot(int id) const { return cache_->ckpt_slot(id); }
  size_t ckpt_need(long q) const { return cache_->ckpt_need(q); }
  size_t ckpt_chunks(int id) const { return cache_->ckpt_chunks(id); }
  // P125: the pool after the warm-up — min over the ranks of (MemAvailable + the pool it holds) − reserve, ≤ max_gib
  size_t kv_pool_init(double reserve_gib, double max_gib);
  // P4501 graph_set (kv_pool_init's warm-up, before it; every rank the same call): the serving set of step graphs
  // captured, then the cache frozen (model.cc); every slot reset
  void warm_graphs();
  bool kv_on() const { return cache_->pooled(); }
  size_t kv_free() const { return cache_->free_chunks(); }
  size_t kv_total() const { return cache_->total_chunks(); }
  size_t kv_held(int slot) const { return cache_->held(slot); }
  size_t kv_need(long tokens) const { return cache_->need(tokens); }
  size_t kv_sole(int slot) const { return cache_->sole(slot); }
  size_t kv_shared(long q) const { return cache_->share_maps(q); }
  size_t kv_copies(long q) const { return cache_->share_copies(q); }
  // the optional iface call prompt_lp (docs/iface.md §1.2; model/lp.cc on kernels/lp): the log-probabilities of the
  // last step's rows row0 … under the head, as the step's head op runs it
  LpOut prompt_lp(int row0, const std::vector<int>& targets, int top);
  std::vector<double> mem_free();  // MemAvailable GiB of every rank (a collective)
  // iface mem_reclaim (mirrored: every rank at the same call, so the ranks' graph caches stay alike): the step graphs
  // (not P4501's frozen set: sized before the pool, it never grows) and the drafter's destroyed — a shape runs eagerly
  // once and is captured again on its next use (the same kernels: the same bits; the graph cache's LRU does the same) —
  // then also() (the binding's allocator) → GiB this rank's MemAvailable rose
  double mem_reclaim(const std::function<void()>& also = {});

  const GraphCache& graphs() const { return graphs_; }  // (tests: the step graphs held, frozen-out runs)
  cudaStream_t stream() const { return s_; }
  const EngineCfg& cfg() const { return c_; }
  std::string table() const { return prog_.table(); }
  Spec* spec = nullptr;  // the binding's round loop (penalties)

 private:
  EngineCfg c_;
  std::unique_ptr<Weights> w_;
  std::unique_ptr<Comm> comm_;
  std::unique_ptr<PComm> pc_;
  cudaStream_t s_ = nullptr;
  std::unique_ptr<Lp> lp_;       // prompt_lp's pass (made at its first call)
  std::unique_ptr<KvPool> pool_;
  std::unique_ptr<Caches> cache_;
  Alloc dev_;                          // the loader's device memory
  int k_kvf_ = -1, k_kvl_ = -1;        // cache kinds: full layers' KV rows, sliding layers' rings
  const uint8_t** kvf_tbl_ = nullptr;  // full-layer KV: device [kFullLayers][slots] slot bases (PageView, one page)
  long long kvf_stride_ = 0;           // … bytes a slot
  int ws_attn_ = -1, ws_kvw_ = -1, ws_x3_ = -1, dec_rows_ = 0;  // workspaces; decode-kind rows a step at most
  float* inv_freq_ = nullptr;          // RoPE [64] (attn_inv_freq)
  MoeScratch* moe_sc_ = nullptr;
  Program prog_;
  GraphCache graphs_;
  StepInputs si_;
  Lanes lanes_;
  std::vector<Layer> L_;
  const void* embed_ = nullptr;        // this rank's tok_embeddings rows [65536][8192] (fp32, or bf16 when exact)
  bool embed_f32_ = true;
  const float* final_norm_ = nullptr;
  Exl3Lin head_;                       // output: this rank's 65,536 vocabulary columns
  // activations [max_rows, …] (model.cc build_program names them)
  float* h_ = nullptr;                 // the residual stream, fp32 [R][8192] (first the embedding rows: their all-reduce)
  bf16 *x_ = nullptr, *qkv_ = nullptr, *o_ = nullptr, *part_ = nullptr, *y_ = nullptr;
  bf16 *ft_ = nullptr, *dact_ = nullptr, *hl_ = nullptr;  // ft_: m, the FFN output [R][8192]; x_ after layer 63: the
                                                          // final norm's rows (the head's)
  // the MoE layer (quarter split, kernels/moe/moe.h): sa [R][8192] (the shared up's relu², this rank's quarter written
  // in place, the others all-gathered), xg fp16 [R][kMoeXg] (every pair's down operand: rank r's quarters at r·kMoeXq,
  // written in place, the others all-gathered), sd [R][2048] (the shared down's quarter), ss fp32 [R][kMoeSsRow] (the
  // partial sums of squares, all-reduced); m = ft_ (the combine's quarter in place, the others all-gathered)
  bf16 *sa_ = nullptr, *sd_ = nullptr;
  half* xg_ = nullptr;
  float* ss_ = nullptr;
  bf16* dtap_ = nullptr;               // the drafter's taps [R][5 · 8192]: bf16(h) after layers 1, 16, 31, 46, 61
  int* rid_ = nullptr;
  float* rw_ = nullptr;
  float2* cs_ = nullptr;               // the step's RoPE table [max_rows][64]
  float *lg_part_ = nullptr, *lg_ = nullptr;  // this rank's quarter [R][65536] · every rank's [R][262144]
  SparseCand *cand_send_ = nullptr, *cand_recv_ = nullptr;  // P019: this rank's records [R][65] · all [world][R][65]
  bool sparse_ = false, hpen_ = false, hstrict_ = false;    // the step's head switches (a round's verify: head_tail)
  bool warm_ = false;                  // P4501: warm_graphs froze the serving set (under warm_patches_' patch state)
  std::string warm_patches_;
  // the step's device inputs (StepInputs: decode-size arrays first, then prefill-size)
  int *d_ids_ = nullptr, *d_pos_ = nullptr, *d_rslot_ = nullptr, *d_seq_ = nullptr, *d_lrow_ = nullptr, *d_lseq_ = nullptr;
  // the step (host)
  int M_ = 0, B_ = 0, R_ = 0, maxp_ = 0, est_ = 0;  // (B_: P4501 pads a graph step's to the slots; est_ ⌈M / B⌉)
  bool pf_ = false, all_ = false;
  std::vector<int> lmax_;
  // P4500 moe_pf_ag (prefill lanes): the member ranges a MoE layer's routed up / down run in (0: the base — one call
  // each and the frame's all-gather of xg), their all-gathers' tickets from moe.up to moe.ss
  static constexpr int kPfGroupsMax = 8;
  int pfg_ = 0;
  int pfg_tk_[kPfGroupsMax] = {};
  // P4510 pf_opx / P4511 pf_opsa (this step): x / sa hold their consumer's 8-bit operand rows (layer.h kOpRow)
  bool opx_ = false, opsa_ = false;
  int bx_ = -1;                        // the program's buffer id of x (its row bytes follow opx_)
  std::vector<long> hist_;
  std::vector<int> vslots_, vp0_, vn_, vr0_;  // the last decode-kind step's sequences (commit): slots, first positions,
                                              // rows, first step rows
  // the DSpark drafter (model/draft.h): its rings (a cache ring kind), the step's context rows, its hooks' buffers
  std::unique_ptr<ErgoDraft> dr_;
  int k_dsp_ = -1;
  dsk::CtxRow* d_meta_ = nullptr;      // the step's context rows (StepInputs)
  void* demb_ = nullptr;               // Hooks::embed's rows before their all-reduce [slots · block][8192] (fp32)
  float gate_ = 0.f;
  std::vector<float> rcost_;           // P805: spec_round_cost's table [B][rmax + 1]
  int rcost_rmax_ = 0;
  dsk::Switches sw() const;            // P751 / P3108 / P3110 / P3109 / P684 / P809
  std::vector<int> spec_lengths(const std::vector<SpecSeq*>& seqs) const;

  void load();
  void draft_load();
  struct View;  // one kernel call's rows and sequence views (model.cc)
  template <class F>
  void calls(const PCtx& c, F f);
  AttnRows attn_rows(const View& v) const;
  AttnKv attn_kv(const Layer& l) const;
  void build_program();
  void head(cudaStream_t s);
  void head_tail();
  void head_gather(int R);
  void gather_full(int R);
  void parts_to_rows(float* rows, int n);
};

}  // namespace PLUS_NS
