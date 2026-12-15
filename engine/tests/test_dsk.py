#!/usr/bin/env python3
"""test_dsk.py — Ergo's drafter (model/draft.h on the common core/drafter.h, kernels/dsk) on one GPU: the real 4-bit
drafter (the rank folder's draft/, tools/draft_q4.py), synthetic target pieces (a random bf16 embedding table, a random
NVFP4 head) and synthetic taps (the draft's math does not care where they come from).
  python3 engine/tests/test_dsk.py [--build] [--q4 /models/<ckpt>/draft] [--bf16 /models/Ergo-dspark] [--no-time]
(the bf16 drafter is not on the nodes; --real's whole pack neither: python3 tools/merge_tp4.py <rank dirs…> <out dir>)
  0. tools/draft_q4.py's quantization == kernels/linear lin_make_nvfp4's (markov_w2: the device bytes)
  1. gate: 4 sequences (contexts 1500 / 1100 / 700 / 1300), greedy drafts of the engine (world 1) vs
     tools/ref/dspark_ergo_ref.py on the same 4-bit weights, teacher-forced on the engine's drafts: the final-norm rows,
     every step's logits (max |Δz|), every draft == the reference's argmax (or within the logits' error of it), the
     confidence logits, the cache rows layer by layer; the official bf16 drafter's own greedy chain vs the engine's drafts
     (agreement, informative: synthetic inputs and a random head give flat logits)
  2. TP4 (four ranks in this process, an in-process stand-in for the collectives): every rank the same drafts; drafts
     == world 1's (or a tie within the gate's error), logits within it
  3. batch invariance (world 1): each sequence alone == its row in the 4-sequence call (drafts, the 8 steps' logits,
     bitwise), greedy and drawn (T 1, temperature-only draws; the q rows kept for the accept == the logits drawn from); P751 graph +
     P3108 PDL + P3109 pinned ctx on == off bitwise (a key's eager, capturing and replayed calls)
  4. ms: a draft round (block 8) at c 1 and c 4, contexts 8K, a TP4 rank's work (rank 0 alone, no-op collectives; P751
     + P3108 on), greedy and drawn; the context rows of a verify step (9 / 36 rows); vs the byte floor (273 GB/s)
--build: compile only; --gate-only: 0. and 1. only."""
import argparse
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools", "ref"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--build", action="store_true")
ap.add_argument("--q4", default=os.path.join("/models", ext.nm.CKPT, "draft"),
                help="the 4-bit drafter (default: the rank folder's draft/, tools/split_tp4.py --add-draft)")
ap.add_argument("--bf16", default="/models/Ergo-dspark",
                help="the official bf16 drafter Amazon-FMR/Ergo-dspark@dd6ea892 (not on the nodes: download it first)")
ap.add_argument("--no-time", action="store_true")
ap.add_argument("--gate-only", action="store_true")  # 0. and 1. only
ap.add_argument("--real", default="", help="a dir of tools/ref/ergo_ref.py --taps --head-out outputs: the drafters on "
                "the target's real features (5.)")
ap.add_argument("--names", default="code,reason,tools")
ap.add_argument("--top", default="/models/Ergo-EXL3-2.90bpw/top.safetensors",
                help="--real: the whole pack's top.safetensors (not on the nodes: tools/merge_tp4.py rebuilds the 2.90 "
                     "pack from the rank folders)")
ap.add_argument("--spec", action="store_true", help="6. only: core/spec rounds with temperature-only drafts at top_p "
                "0.99 — drafts verified, the first token's distribution = the target's truncated one")
a = ap.parse_args()
SRC = ["src/model/draft.cc", "src/core/drafter.cc", "src/kernels/dsk/dsk.cu", "src/kernels/dsk/dfl2.cu", "src/kernels/linear/linear.cu",
       "src/kernels/sample/sample.cu", "src/kernels/sample/penalty.cu", "src/kernels/misc/misc.cu", "src/core/spec.cc",
       "src/core/step.cc", "src/core/stage.cc", "src/core/weights.cc", "src/model/patches.cc"]
LM = ext.load("dsk", SRC, log="/tmp/build-dsk.log", ldflags=["-lcuda"])
if a.build:
    print("[dsk] built")
    sys.exit(0)

import dspark_ergo_ref as R  # noqa: E402
from draft_q4 import global_scale, nvfp4, dequant  # noqa: E402
from safetensors import safe_open  # noqa: E402

V, H, B8, ND = R.V, R.H, R.BLOCK, R.BLOCK
t0 = time.time()
ok = True


def say(*x):
    print(f"[dsk {time.time() - t0:5.0f}s]", *x, flush=True)


def real():
    """5. the target's real features (ergo_ref.py --taps: every position's stream after layers 1 · 16 · 31 · 46 · 61,
    the target's top-8 ids; --head-out: the head dense bf16) through the engine's drafter (world 1, 4-bit, the real
    embedding and head), the reference drafter on the official bf16 weights and on the 4-bit file. At every anchor
    P (last = ids[P], context = rows < P): first draft == the target's argmax at P; accepted-length proxy = the
    leading drafts that equal the target's greedy path where that path is the text (top_ids[P + i][0] == ids[P + 1 + i])."""
    with safe_open(a.top, "pt") as f:
        emb = f.get_tensor("tok_embeddings.weight").bfloat16().cuda()
    with safe_open(os.path.join(a.real, "head.safetensors"), "pt") as f:
        hb = f.get_tensor("head").contiguous()
    say(f"5. embedding {tuple(emb.shape)} · head {tuple(hb.shape)} read")
    names = a.names.split(",")
    G = LM.make(a.q4, 1, False, len(names), 8192, emb, hb, torch.empty(0, dtype=torch.uint8), 1.0)
    head = hb.cuda().float()
    del hb
    data = {}
    for n in names:
        with safe_open(os.path.join(a.real, f"{n}.taps.safetensors"), "pt") as f:
            taps, ids, top = (f.get_tensor(k) for k in ("taps", "ids", "top_ids"))
        data[n] = (taps.cuda().contiguous(), ids.tolist(), top[:, 0].tolist())
    anchors = {n: list(range(4, len(d[1]) - B8 - 1)) for n, d in data.items()}
    D = {}  # (drafter, prompt) → [drafts a anchor]
    CF = {}  # (drafter, prompt) → [confidence logits a anchor]
    for slot, n in enumerate(names):  # the engine's drafter
        taps, ids, _ = data[n]
        T = len(ids)
        LM.ctx(G, taps, list(range(T)), [slot] * T)
        out = []
        for P in anchors[n]:
            o_ = LM.draft(G, [(slot, P, ids[P], 0.0, 0, 1.0, 0.0, 7)], False, 1 << 20)[0]
            out.append(o_[0][0])
            CF.setdefault(("engine", n), []).append(o_[2][0])
            LM.ctx(G, taps[P:P + B8].contiguous(), list(range(P, P + B8)), [slot] * B8)  # the context rows back
        D[("engine", n)] = out
        D[("engine", n, "end")] = LM.draft(G, [(slot, T, data[n][2][T - 1], 0.0, 0, 1.0, 0.0, 7)], False, 1 << 20)[0][0][0]
    say("5. engine drafts done")
    for k, path, q4 in (("bf16", a.bf16, False), ("q4", a.q4, True)):  # the reference drafters, one at a time
        r = R.Draft(R.load(path, q4), emb, head)
        for slot, n in enumerate(names):
            taps, ids, _ = data[n]
            r.ctx(slot, taps, list(range(len(ids))))
            out = []
            for P in anchors[n]:
                c_ = r.chain(slot, P, ids[P])
                out.append(c_[0])
                CF.setdefault((k, n), []).append(c_[3])
                r.ctx(slot, taps[P:P + B8], list(range(P, P + B8)))
            D[(k, n)] = out
            D[(k, n, "end")] = r.chain(slot, len(ids), data[n][2][len(ids) - 1])[0]
        del r
        torch.cuda.empty_cache()
        say(f"5. reference ({k}) drafts done")
    tot = {k: [0, 0, 0] for k in ("engine", "bf16", "q4")}  # first-draft hits, proxy accepted, anchors
    agree = {"engine~bf16": 0, "engine~q4": 0, "bf16~q4": 0}
    for n in names:
        _, ids, top1 = data[n]
        st = {k: [0, 0, 0] for k in tot}
        for a_, P in enumerate(anchors[n]):
            for k in tot:
                x = D[(k, n)][a_]
                st[k][0] += int(x[0] == top1[P])
                m = 0
                while m < ND and x[m] == top1[P + m] and top1[P + m] == ids[P + 1 + m]:
                    m += 1
                st[k][1] += m
                st[k][2] += 1
            for pair in agree:
                u, v = pair.split("~")
                agree[pair] += int(D[(u, n)][a_][0] == D[(v, n)][a_][0])
        for k in tot:
            tot[k] = [x + y for x, y in zip(tot[k], st[k])]
        say(f"5. {n} ({len(ids)} tokens): first draft == target argmax — " + " · ".join(
            f"{k} {v[0] / v[2]:.3f} (proxy accepted {v[1] / v[2]:.2f})" for k, v in st.items()))
    # the confidence head on real features: σ(conf_0) when draft 0 is the target's argmax vs not, the survival Π σ
    # (vLLM's adaptive rule) at each depth, how often P803's gate 0.3 lets draft 0 through; engine vs reference logits
    import math
    sg = lambda x: 1.0 / (1.0 + math.exp(-x))  # noqa: E731
    for k in ("engine", "bf16", "q4"):
        right, wrong, surv, pass3 = [], [], [0.0] * ND, 0
        for n in names:
            _, ids, top1 = data[n]
            for a_, P in enumerate(anchors[n]):
                cf, x = CF[(k, n)][a_], D[(k, n)][a_]
                (right if x[0] == top1[P] else wrong).append(sg(cf[0]))
                pr = 1.0
                for i in range(ND):
                    pr *= sg(cf[i])
                    surv[i] += pr
                pass3 += int(sg(cf[0]) >= 0.3)
        na_ = len(right) + len(wrong)
        say(f"5. confidence ({k}): σ(conf_0) mean when draft 0 right {sum(right) / max(1, len(right)):.3f} "
            f"({len(right)}) · wrong {sum(wrong) / max(1, len(wrong)):.3f} ({len(wrong)}) · survival Π σ by depth "
            + " ".join(f"{v / na_:.3f}" for v in surv) + f" · σ(conf_0) ≥ 0.3 at {pass3 / na_:.3f} of the anchors")
    dmax = max(abs(a__ - b__) for n in names for u, v in zip(CF[("engine", n)], CF[("q4", n)]) for a__, b__ in zip(u, v))
    say(f"5. confidence logits engine vs the reference on the same 4-bit weights: max |Δ| {dmax:.3f}")
    for n in names:  # the first round after the prompt (anchor T, last = the target's first token)
        say(f"5. {n} first round (last {data[n][2][-1]}): " + " · ".join(f"{k} {D[(k, n, 'end')]}" for k in tot))
    na = tot["engine"][2]
    say(f"5. all {na} anchors: " + " · ".join(f"{k} first {v[0] / v[2]:.3f} proxy {v[1] / v[2]:.2f}"
                                             for k, v in tot.items()) +
        " · first drafts equal: " + " · ".join(f"{p} {c / na:.3f}" for p, c in agree.items()))

def spec():
    """6. Spec::round, drafts drawn from q at T 1 with no truncation (the dsk drafter's QDraw: tp 1, tk 0), the sequence
    at top_p 0.99: every round verifies its k drafts, and the first emitted token is distributed as the target row
    truncated at 0.99 (p: 20 tokens carry 0.9988, the 20th starts below 0.99; q: 40 tokens, half outside p's kept set)."""
    V, K, N = 4096, 4, 4000
    g = torch.Generator().manual_seed(1)
    pl = torch.full((V,), -10.0)
    pl[:20] = 2.0 + 0.1 * torch.arange(20) + 0.05 * torch.randn(20, generator=g)
    ql = torch.full((V,), -10.0)
    ql[:40] = 1.0 + 0.05 * torch.randn(40, generator=g)
    pp = torch.softmax(pl.double(), 0)
    srt, idx = pp.sort(descending=True)
    keep = idx[torch.cumsum(srt, 0) - srt < 0.99]  # the kept set (cumulative before a token below top_p)
    pt = torch.zeros(V, dtype=torch.float64)
    pt[keep] = pp[keep] / pp[keep].sum()
    first, ver, acc = LM.spec_check(pl.contiguous(), ql.contiguous(), 1.0, 0.99, 0, K, N, 12345)
    cnt = torch.bincount(torch.tensor(first), minlength=V).double()
    out = int(cnt[pt == 0].sum())
    e = pt[pt > 0] * N
    chi = float(((cnt[pt > 0] - e) ** 2 / e).sum())
    dof = int((pt > 0).sum()) - 1
    ok_ = ver == K * N and out == 0 and chi < dof + 4 * (2 * dof) ** 0.5
    say(f"6. spec rounds (temperature-only drafts, top_p 0.99, {N} rounds × {K} drafts): verified {ver / N:.2f} a round, "
        f"accepted {acc / N:.2f} · first token outside the kept set {out} · χ² {chi:.1f} on {dof} dof (bar "
        f"{dof + 4 * (2 * dof) ** 0.5:.1f}) · max |freq − p'| {float((cnt / N - pt).abs().max()):.4f} → "
        f"{'PASS' if ok_ else 'FAIL'}")
    return ok_


if a.spec:
    sys.exit(0 if spec() else 1)
if a.real:
    real()
    sys.exit(0)


def same(x, y):
    return torch.equal(x.view(torch.int16), y.view(torch.int16))


# 0. the quantizer == lin_make_nvfp4
with safe_open(os.path.join(a.bf16, "model.safetensors"), "pt") as f:
    w2 = f.get_tensor("markov_head.markov_w2.weight").contiguous()
with safe_open(os.path.join(a.q4, "model.safetensors"), "pt") as f:
    c2, s2, g2 = (f.get_tensor("markov_head.markov_w2.weight" + x) for x in ("", "_scale", "_scale_2"))
q0 = LM.nvfp4_same(w2, c2.contiguous(), s2.view(torch.uint8).contiguous(), float(g2))
say(f"0. draft_q4 == lin_make_nvfp4 (markov_w2 device bytes): {q0}")
ok &= q0
del w2, c2, s2

# synthetic target: embedding bf16, head NVFP4 (the reference: its dequantized values)
torch.manual_seed(0)
embed = torch.randn(V, H, device="cuda").bfloat16()
hb = (torch.randn(V, H, device="cuda") * 0.02).bfloat16()
hg = global_scale([hb])
hc, hs = nvfp4(hb, hg)
del hb
head = dequant(hc, hs, hg.cuda())
hc, hs = hc.cpu().contiguous(), hs.view(torch.uint8).cpu().contiguous()
say("synthetic embedding and head made")

LENS = [1500, 1100, 700, 1300]
SLOTS, CROWS, MAXPOS = 4, 8192, 1 << 20
TAPS = [(torch.randn(n, 5 * H, device="cuda") * 2.0).bfloat16().contiguous() for n in LENS]
LAST = [int(x) for x in torch.randint(0, V, (4,))]


def seqs(idx, temp=0.0):
    return [(b, LENS[b], LAST[b], temp, 0, 0.99 if temp else 1.0, 0.0, 1234 + b) for b in idx]


def fill(h, lens=LENS, taps=TAPS):
    for b, n in enumerate(lens):
        LM.ctx(h, taps[b], list(range(n)), [b] * n)


G1 = LM.make(a.q4, 1, False, SLOTS, CROWS, embed, hc, hs, float(hg))
say(f"world 1 loaded: {LM.weight_gib(G1):.2f} GiB of drafter weights")
fill(G1)

# 1. gate vs the reference on the same 4-bit weights
d1, qp1, cf1 = LM.draft(G1, seqs(range(4)), False, MAXPOS)[0]
Z1 = [[LM.z(G1, i, b).clone() for i in range(ND)] for b in range(4)]
H1 = LM.hrows(G1, 0, 4 * B8).float()
WQ = R.load(a.q4, True)
ref = R.Draft(dict(WQ), embed, head)                    # FlashAttention's bf16 P (the official kernels')
ref32 = R.Draft(dict(WQ), embed, head, pv_bf16=False)   # fp32 softmax (informative)
del WQ
for b in range(4):
    ref.ctx(b, TAPS[b], list(range(LENS[b]))), ref32.ctx(b, TAPS[b], list(range(LENS[b])))
zerr, herr, h32, cerr, bad = 0.0, 0.0, 0.0, 0.0, 0
for b in range(4):
    dr, zr, Hr, cr = ref.chain(b, LENS[b], LAST[b], teacher=d1[b])
    _, _, H32, _ = ref32.chain(b, LENS[b], LAST[b], teacher=d1[b])
    e = max(float((Z1[b][i].float() - zr[i]).abs().max()) for i in range(ND))
    zerr = max(zerr, e)
    herr = max(herr, float((H1[b * B8:(b + 1) * B8] - Hr).abs().max() / Hr.abs().max()))
    h32 = max(h32, float((H32 - Hr).abs().max() / Hr.abs().max()))
    cerr = max(cerr, max(abs(x - y) for x, y in zip(cf1[b], cr)))
    for i in range(ND):
        top = float(zr[i].max())
        if d1[b][i] != dr[i] and top - float(zr[i][d1[b][i]]) > 2 * e:
            bad += 1
    say(f"1. seq {b}: drafts {d1[b]} · ref argmax {dr} · max |Δz| {e:.4f} (z range {float(zr.abs().max()):.2f})")


def kv_of(rows):  # cache rows [n][768] → K fp32 [n][8][128] (world 1: kvh 8 → K 1024 B e4m3, V 2048 B bf16)
    k = rows[:, :1024].view(torch.float8_e4m3fn).float().view(-1, 8, 128)
    v = rows[:, 1024:].contiguous().view(torch.bfloat16).float().view(-1, 8, 128)
    return k, v


for l in range(R.NL):  # sequence 0: its context rows and block rows, engine vs reference, layer by layer
    n, P = LENS[0], LENS[0]
    ke, ve = kv_of(LM.cache_rows(G1, 0, l, 0, 0, n + B8))
    kr, vr = ref.K[(0, l)][:n + B8], ref.V[(0, l)][:n + B8]
    rel = lambda x, y: float((x - y).abs().max() / y.abs().max())  # noqa: E731
    say(f"1. layer {l}: context K {rel(ke[:n], kr[:n]):.1e} V {rel(ve[:n], vr[:n]):.1e} · block K "
        f"{rel(ke[n:], kr[n:]):.1e} V {rel(ve[n:], vr[n:]):.1e} (max rel. diff)")
# the drafter's numerics amplify rounding (V up to ~1e5, cancelling in P·V): the reference moves H by h32 between two
# legitimate roundings (fp32 softmax / FlashAttention's bf16 P); the engine (e4m3 K flips from other accumulation
# orders, P rounded per tile) must stay within 3× that, every draft its argmax or within the logits' error of it
g1 = bad == 0 and herr < 3 * h32
ok &= g1
say(f"1. gate vs reference (4-bit): drafts off the reference's argmax beyond the error: {bad} · H rel err {herr:.2e} "
    f"(the reference's own spread, fp32 softmax vs bf16 P: {h32:.2e}) · max |Δz| {zerr:.4f} · max |Δconf| {cerr:.4f} → "
    f"{'PASS' if g1 else 'FAIL'}")
say(f"1. context K / V range before rounding: max |k| {ref.kmax:.1f} (e4m3 ≤ 448) · max |v| {ref.vmax:.0f} (kept bf16)")
del ref32
del ref
torch.cuda.empty_cache()
refb = R.Draft(R.load(a.bf16, False), embed, head)
agree, first = 0, []
for b in range(4):
    refb.ctx(b, TAPS[b], list(range(LENS[b])))
    db, _, _, _ = refb.chain(b, LENS[b], LAST[b])
    agree += sum(int(x == y) for x, y in zip(db, d1[b]))
    k = 0
    while k < ND and db[k] == d1[b][k]:
        k += 1
    first.append(k)
say(f"1. official bf16 drafter vs the engine's 4-bit drafts (informative): {agree}/{4 * ND} equal, common prefix {first}")
del refb
torch.cuda.empty_cache()
if a.gate_only:
    say("PASS" if ok else "FAILED")
    sys.exit(0)

# 2. TP4 in this process
G4 = LM.make(a.q4, 4, False, SLOTS, CROWS, embed, hc, hs, float(hg))
fill(G4)
o4 = LM.draft(G4, seqs(range(4)), False, MAXPOS)
rk_same = all(o4[r][0] == o4[0][0] for r in range(4))
d4 = o4[0][0]
bad4, err4 = 0, 0.0
for b in range(4):
    for i in range(ND):
        z4 = LM.z(G4, i, b).float()
        err4 = max(err4, float((z4 - Z1[b][i].float()).abs().max()))
        if d4[b][i] != d1[b][i]:
            zt = Z1[b][i].float()
            if float(zt.max()) - float(zt[d4[b][i]]) > 2 * zerr + 1e-6:
                bad4 += 1
        if d4[b][i] != d1[b][i]:
            break  # (later steps follow a different prefix)
g2 = rk_same and bad4 == 0
say(f"2. TP4 (4 ranks, stand-in collectives): ranks agree {rk_same} · drafts {d4} · vs world 1 beyond the error "
    f"{bad4} · max |Δz| vs world 1 {err4:.4f} → {'PASS' if g2 else 'FAIL'}")
ok &= g2
del G4

# 3. batch invariance and P751 / P3108 / P3109 on == off (world 1)
def call(h, idx, temp=0.0):
    d, qp, cf = LM.draft(h, seqs(idx, temp), False, MAXPOS)[0]
    return d, [[LM.z(h, i, k).clone() for i in range(ND)] for k in range(len(idx))]


bi = True
for temp in (0.0, 1.0):
    dB, zB = call(G1, range(4), temp)
    if temp:
        for b in range(4):
            for i in range(ND):
                bi &= torch.equal(LM.qrow(G1, 0, b, i), zB[b][i].float())
    for b in range(4):
        da, za = call(G1, [b], temp)
        bi &= da[0] == dB[b] and all(same(za[0][i], zB[b][i]) for i in range(ND))
    say(f"3. T {temp}: alone == in 4 so far: {bi}")
gv = True
for temp in (0.0, 1.0):
    for idx in (range(4), [2]):
        LM.set_sw(G1, False, False, False, False)
        d0, z0 = call(G1, idx, temp)
        LM.set_sw(G1, True, True, False, True)
        for _ in range(3):  # eager, capture, replay
            dg, zg = call(G1, idx, temp)
            gv &= dg == d0 and all(same(zg[k][i], z0[k][i]) for k in range(len(idx)) for i in range(ND))
LM.set_sw(G1, False, False, False, False)
g3 = bi and gv
say(f"3. batch invariance (alone == in 4, greedy and drawn, q rows == logits): {bi} · graph + PDL == eager: {gv} → "
    f"{'PASS' if g3 else 'FAIL'}")
ok &= g3
del G1
torch.cuda.empty_cache()

# 4. ms: a TP4 rank's work (rank 0 alone)
if not a.no_time:
    GT = LM.make(a.q4, 4, True, SLOTS, CROWS, embed, hc, hs, float(hg))
    LM.set_sw(GT, True, True, False, True)
    N8 = 8192
    t8 = (torch.randn(N8, 5 * H, device="cuda") * 2.0).bfloat16().contiguous()
    fill(GT, [N8] * 4, [t8] * 4)
    sq = lambda idx, temp: [(b, N8, LAST[b], temp, 0, 0.99 if temp else 1.0, 0.0, 99 + b) for b in idx]  # noqa: E731
    ms = {}
    for c in (1, 4):
        for temp in (0.0, 1.0):
            ms[(c, temp)] = LM.time_draft(GT, sq(range(c), temp), 20, MAXPOS)
    cx = {n: LM.time_ctx(GT, t8[:n].contiguous(), list(range(N8, N8 + n)), [0] * n, 20) for n in (9, 36)}
    # byte floor of a rank's round (NVFP4 0.5625 B a weight): 5 layers' q‖k‖v, o, gate‖up, down slices, the head's
    # vocabulary quarter (this test's NVFP4; Ergo's EXL3 6-bit head: 4/3 of it), markov_w2's quarter × 8 steps, the KV
    lay = 5 * (2560 * 8192 + 8192 * 2048 + 8192 * 8192 + 8192 * 4096) * 0.5625
    hd, w2b = 65536 * 8192 * 0.5625, 8 * 65536 * 256 * 0.5625
    for c in (1, 4):
        kv = c * 5 * (N8 + 8) * 768
        fl = (lay + hd + w2b + kv + c * 8 * 65536 * 4 * 2) / 273e9 * 1e3
        say(f"4. c {c}: draft round greedy {ms[(c, 0.0)]:.2f} ms · drawn {ms[(c, 1.0)]:.2f} ms · byte floor "
            f"{fl:.2f} ms ({(lay + hd + w2b + kv) / 1e6:.0f} MB) · ratio {ms[(c, 1.0)] / fl:.2f}")
    ctxb = (65536 * 40960 / 32 + 2560 * 8192) * 0.5625
    say(f"4. context rows (verify step): 9 rows {cx[9]:.3f} ms · 36 rows {cx[36]:.3f} ms · floor "
        f"{ctxb / 273e9 * 1e3:.3f} ms ({ctxb / 1e6:.1f} MB)")
say("ALL PASS" if ok else "FAILED")
