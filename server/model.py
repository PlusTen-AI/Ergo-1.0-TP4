"""Ergo's part of the server process (server/main.py and engine/tests read it; the rest of server/ is
model-independent, docs/iface.md §2). Import has no side effects, stdlib only."""
import os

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
    "verify_cost": "server (scheduler: VerifyCost)",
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


def _lerp(pts, x):
    """y at x on the polyline through pts ((x, y), … by x), extended along its end segments"""
    if len(pts) == 1:
        return pts[0][1]
    i = 1
    while i < len(pts) - 1 and x > pts[i][0]:
        i += 1
    (x0, y0), (x1, y1) = pts[i - 1], pts[i]
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def round_cost(slots, rmax, verify=None, rest=None):
    """ms of a DSpark round for B = 1 … slots sequences and R = 0 … rmax verify rows, flattened [B][R] (the engine's
    spec_round_cost; R < B cannot happen: ms(B, B) there)"""
    verify, rest = verify or ROUND_VERIFY_MS, rest or ROUND_REST_MS
    bs, out = sorted(verify), []
    for B in range(1, slots + 1):
        lo = max([b for b in bs if b <= B], default=bs[0])
        hi = min([b for b in bs if b >= B], default=bs[-1])
        w = 0.0 if hi == lo else (B - lo) / (hi - lo)
        e = _lerp(sorted(rest), B)
        for R in range(rmax + 1):
            r = max(R, B)
            out.append((1 - w) * _lerp(verify[lo], r) + w * _lerp(verify[hi], r) + e)
    return out


def draft_args(S):
    """draft_init's args (engine/tests/bind/engine.cpp): gate (P803: > 0 a sequence's drafts while Π σ(conf) ≥ gate;
    < 0 P805 — the round's lengths together by round_cost / rmax; 0 every draft) and P684's fixed count (the block).
    decode.verify "gate": decode.gate; "cost": the table (ROUND_VERIFY_MS must be measured). S None (tests): every
    draft verified."""
    if S is None:
        return {"gate": 0.0, "fixed": DRAFTS}
    dc, slots = S["decode"], S["server"]["slots"]
    v = dc.get("verify", "gate")
    if v not in ("cost", "gate"):
        raise ValueError(f"decode.verify must be \"cost\" or \"gate\", got {v!r}")
    if v == "gate":
        return {"gate": float(dc.get("gate", 0.0)), "fixed": DRAFTS}
    if not ROUND_VERIFY_MS or not ROUND_REST_MS:
        raise ValueError("decode.verify \"cost\" needs server/model.py ROUND_VERIFY_MS / ROUND_REST_MS (not measured)")
    rmax = slots * (DRAFTS + 1)
    return {"gate": -1.0, "round_cost": round_cost(slots, rmax), "rmax": rmax, "fixed": DRAFTS}


def verify_note(S):
    """the start line's words for how a round's drafts are verified"""
    dc = S["decode"]
    return ("verify lengths by cost (P805)" if dc.get("verify", "gate") == "cost"
            else f"verify gate {float(dc.get('gate', 0.0))} a sequence (P803)")


def init_extra(S):
    """init's cfg.extra: draft_dir — the 4-bit drafter's folder (tools/draft_q4.py) as the engine sees it: [model]
    draft_dir, or empty = <the checkpoint>/draft (beside the rank's files). S None (tests): /models/Ergo-dspark-q4.
    (server.prefill_8bit reaches the engine in the same extra: the common server adds it.)"""
    if S is None:
        return {"draft_dir": "/models/Ergo-dspark-q4"}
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
