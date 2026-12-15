"""Ergo's part of the server process (server/main.py and engine/tests read it; the rest of server/ is
model-independent, docs/iface.md §2). Import has no side effects, stdlib only."""
import os

import dspark_cost  # (common server/: P805's round-cost table)
import names  # (common server/: plus.toml)

# the banner's engine name
NAME = "Amazon-FMR/Ergo"

# the model's positions (config.json max_position_embeddings 1,048,576); server.context must be within it
MAX_CONTEXT = 1048576

# ranks the engine builds for: TP4 on a ring of four nodes (heads, the dense intermediate, the head's vocabulary and the
# embedding in quarters; every routed expert and the shared expert by output quarter — rules "ergo-split 2") — init
# fails for any other world
WORLDS = (4,)

# DSpark (Amazon-FMR/Ergo-dspark at 4 bits, model/draft.h): block 8, anchor-first — every block row predicts the next
# position: 8 drafts a round, a verify of 9 rows a sequence (vLLM qwen3_dspark num_speculative_tokens = block_size)
DRAFTS = 8
DRAFTER = "dspark"

# rows of one sequence in one verify step at most: a copy round's (decode.copy_rows ≤ 64; a DSpark round's 9)
VERIFY_ROWS = 64
# rows of the whole verify step at most: the decode-kind MoE's cap (kernels/moe/moe.cu kMoeDecMax 128) — slots ×
# (drafts + 1) must fit (8 drafts: ≤ 14 slots)
STEP_ROWS = 128

# a sampling sequence's drafts are drawn from the drafter's distribution (spec_accept / P016 on the rows they were drawn
# from)
PROB_DRAFTS = True

# no engine calls between init and draft_init
INIT_CALLS = ()

# tests (engine/tests: ext.prompts): tools/ref/prompts.py writes /work/ref/prompts.json (ext.REF_DIRS)
PROMPTS_FALLBACK = ""
DRAFT_PREFIXES = ("draft.",)
CHAT_THINKING = True
# tests (engine/tests/patch_screen.py): patches it does not flip in-process — name → why
PATCH_FIXED = {
    "rdma_ar": "init (core/comm: the transport chosen at start)",
    "ar_staging": "init (core/comm: the RDMA staging sized at start)",
    "rdma_ce": "init in effect (kernels/comm/rdma_ar ce_ok: off for the process once a stream is captured)",
    "kv_pool": "init (the pool made at start)",
    "lin12_prefill": "load (no bf16 linears)",
    "copy_draft": "server (scheduler: copy drafts)",
    "embed_split": "load (P702: the table's vocabulary quarter on each rank; off does not fit)",
    "sparse_logits": "init (P019: the round loop's target hooks, made at draft_init)",
    "strict_think": "init (P807: the rule set when the round loop is made, draft_init)",
    "tool_grammar": "server (P808: the HTTP front's call grammar, server/grammar.py)",
}
# tests (engine/tests/step_prof.py group profile): stage groups by stage name prefix (the op names, model.cc)
PROF_GROUPS = [("collectives", ("embed.part coll", "attn.o coll", "moe.up coll", "moe.ss coll", "moe.comb coll",
                                 "ffn.down coll", "comm_")),
               ("attention", ("attn.",)), ("EXL3 linears", ("attn.qkv", "attn.o", "moe.sup", "moe.sdown", "ffn.up",
                                                            "ffn.down", "head")),
               ("MoE", ("moe.route", "moe.up", "moe.down", "moe.ss", "moe.comb")),
               ("norms / gates", ("embed.out", "attn.out", "ffn.out")), ("drafter", ("draft.",))]

# P805 verify_joint (decode.verify = "cost"): ms of a DSpark round by sequences B and verify rows R, (R, ms) points per
# B (linear between, along the end segments past them), and the rest of a round (context rows, accept, commit, the
# next drafts) by B. Empty: an earlier table was measured with expert-parallel experts and the quarter split changed
# every verify width; measure again (engine/tests/tp4_prof.py --seqs 1,4) before decode.verify "cost". The default is
# the gate (serve.model.toml).
ROUND_VERIFY_MS = {}
ROUND_REST_MS = ()


def round_cost(slots, rmax, verify=None, rest=None):
    """ms of a DSpark round for B = 1 … slots sequences and R = 0 … rmax verify rows, flattened [B][R] (the engine's
    spec_round_cost; server/dspark_cost.py over this model's tables)"""
    return dspark_cost.round_cost(slots, rmax, verify or ROUND_VERIFY_MS, rest or ROUND_REST_MS)


def draft_args(S):
    """draft_init's args (engine/tests/bind/engine.cpp): gate (P803: > 0 a sequence's drafts while Π σ(conf) ≥ gate;
    < 0 P805 — the round's lengths together by round_cost / rmax; 0 every draft), P684's fixed count (the block) and
    its rule (serve.model.toml [decode] spec_th: drafts 2 … 8 — P809's greedy thresholds the same, the binding's
    spec_rule; spec_solo; ERGO_SPEC_TH / ERGO_SPEC_THG win). decode.verify "gate": decode.gate; "cost": the table
    (ROUND_VERIFY_MS must be measured). S None (tests): every draft verified by the gate, P684's rule as
    serve.model.toml's."""
    rule = _spec_rule(S)
    if S is None:
        return dict(rule, gate=0.0)
    dc, slots = S["decode"], S["server"]["slots"]
    v = dc.get("verify", "gate")
    dspark_cost.check_verify(v)
    if v == "gate":
        return dict(rule, gate=float(dc.get("gate", 0.0)))
    if not ROUND_VERIFY_MS or not ROUND_REST_MS:
        raise ValueError("decode.verify \"cost\" needs server/model.py ROUND_VERIFY_MS / ROUND_REST_MS (not measured)")
    rmax = dspark_cost.rmax_of(slots, DRAFTS)
    return dict(rule, gate=-1.0, round_cost=round_cost(slots, rmax), rmax=rmax)


def _spec_rule(S):
    """P684's rule from [decode] spec_th / spec_solo (S None: serve.model.toml's defaults), the fixed count the block"""
    if S is None:
        import settings  # (server/settings.py, stdlib only)
        S = settings.defaults()[0]
    dc = S["decode"]
    return {"th": [float(x) for x in dc.get("spec_th", [])], "solo": int(dc.get("spec_solo", 0)), "fixed": DRAFTS}


def verify_note(S):
    """the start line's words for how a round's drafts are verified"""
    dc = S["decode"]
    return dspark_cost.verify_note(dc.get("verify", "gate"), dc.get("gate", 0.0))


def init_extra(S):
    """init's cfg.extra: draft_dir — the 4-bit drafter's folder (tools/draft_q4.py) as the engine sees it: [model]
    draft_dir, or empty = <the checkpoint>/draft (beside the rank's files). S None (tests): the same folder of the
    default checkpoint (plus.toml ckpt), /models/<ckpt>/draft.
    (server.prefill_8bit reaches the engine in the same extra: the common server adds it.)"""
    if S is None:
        return {"draft_dir": f"/models/{names.CKPT}/draft"}
    d = S.get("model", {}).get("draft_dir", "")
    return {"draft_dir": d or f"/models/{os.path.basename(S['paths']['weights'].rstrip('/'))}/draft"}


# server.prefill_8bit forms this engine has: the EXL3 linears and the routed experts in either (fmt_exl3.cuh)
PREFILL_8BIT = ("int8", "fp8")
# server.prefill_attn_fp8: the full layers' prompt attention over the FP8 cache with q and p as e4m3 (kernels/attn)
PREFILL_ATTN_FP8 = True


# memory: the start check reads MemAvailable (GB10's CUDA reclaims the page cache), kvguard / /health / mem_free too
MEM_FIELD = "MemAvailable"
# memory per rank — ESTIMATE until mem_report measures it (the four-node start): at a 4096-row chunk, 4 slots:
# weights 101.3 (EXL3 experts / attention / shared / dense / head quarters + the F32 embedding quarter 2.0; bf16 when
# exact: 1.0) + the drafter 0.48 + activations 1.01 (h fp32 0.13, the drafter's taps 0.32, the MoE row 0.13, …) + MoE
# scratch 0.73 + EXL3 / attention workspaces 0.17 + logits 0.13 + ring staging 0.38 (pinned) + CUDA context, driver,
# host heap ~1.7 → 105.9 (experts parallel); the quarter split (suh whole for every expert, +0.3 layers) measured
# 106.1 on rank 0 with the drafter
ENGINE_GIB = 106.1
CHUNK_GIB = 1.75    # per 4096 chunk rows above 4096 (activations 1.0, MoE scratch 0.73)
# a token on one rank: 16 full layers × 2 KV heads × (K + V) × 128 B FP8
TOKEN_BYTES = 16 * 512
# a slot's ring state at most on one rank (pool chunks mapped as the slot grows — common ring_kind; counted whole here,
# an upper bound for the start check): 48 sliding layers' bf16 rings (576 rows × 1 KiB) + the drafter's 5 rings (32,896
# rows — window 32768 + block + verify rows — × 768 B: K e4m3 ‖ V bf16)
SLOT_BYTES = 48 * 576 * 1024 + 5 * 32896 * 768
MEM_GROUPS = [("experts", ("expert", "expert_norm")), ("attention", ("attn",)), ("shared + dense", ("shared", "dense")),
              ("router", ("router",)), ("embed + head", ("embed", "head")), ("norms", ("norm",))]

VARIANTS = {}
SHARED = {}
# MemAvailable a node needs before a start: the rank's engine + 4 slots + one 1M-token request's caches
NEED_MEM_GIB = int(-(-(ENGINE_GIB + 4 * SLOT_BYTES / 2**30 + 1048576 * TOKEN_BYTES / 2**30) // 1))
WEIGHT_GLOBS = ("*.safetensors",)


def engine_gib(chunk):
    """GiB one rank takes before its caches at a prefill chunk of `chunk` rows."""
    return ENGINE_GIB + (chunk - 4096) * CHUNK_GIB / 4096


# checks/server_check.py — text only; the chat template's thinking switches and the reply framing: server/chat_model.py
# (agent docs) — these three follow its report
MEDIA = ()
IMAGE_ROWS = 0
THINK_OFF = ()
REUSE_SHORT = 1
ANSWER_FRAME = 0
