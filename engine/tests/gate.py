#!/usr/bin/env python3
"""gate.py — Ergo's correctness gate on ONE GPU, layer by layer: the four TP4 ranks of each layer (the engine binding's
gate_* calls, engine/tests/bind/layer_gate.h: each rank's slices through its own tensor-table view, the engine's own
layer calls, the partials summed in rank order as the ring all-reduce does) against the reference dumps of
tools/ref/ergo_ref.py (<ref>/<name>.safetensors: rows pos_sel of ids, the embedding, per layer lNN.attn (after
post_attention_layernorm), lNN.ids / lNN.w (top-8 in slot order, fp32 weights), lNN.routed / lNN.shared (after its norm) or l00.mlp,
lNN.out (the stream after the layer)). One process, through tools/agent.sh on A:
  python3 engine/tests/gate.py [--ref /work/ref] [--names code,reason,tools,long] [--table …] [--layers 0-63]
Per layer (loaded once, then every prompt):
  chain    the layer on the engine's own stream so far (every row: attention needs them; prefill-kind, one call); the
           distance of its out at pos_sel is shown as drift (every earlier layer's in it: no bar)
  attn.o   the attention core alone: the reference's core (ergo_ref's rounding points, bf16 K / V) on the engine's own
           projections of this layer against the engine's o — bar: margin · √(d1_o² + d8²), d1_o = one bf16 rounding
           of o, d8 = on global layers the FP8 e4m3 K / V's own distance (the same core with K / V through e4m3)
  FFN iso  the FFN half alone on the reference's h1 at pos_sel (row-wise: no drift) — routed, shared (after its norm),
           layer 0's mlp, out; the routing: rows with the reference's 8 slots in its order, the weights' distance there,
           every rank the same ids / weights — bar: margin · √(1 + W) · d1, d1 = one bf16 rounding of the layer's
           attention output A (the reference's own dtype distance; the TP4 sum adds W bf16 roundings of partials)
  dec      (--dec-layers) the attention half's last 8 rows decode-kind after a prefill-kind call of the rest, against
           the chain's prefill-kind rows (the prefill rule allows last bits); the FFN half decode-kind: bitwise (MoE)
  head     after layer 63: the final norm + the four vocabulary quarters on the chain's last 8 rows → logits against
           the dump's (distance, top-1; the chain's drift included)
Writes <out>/gate-model.txt."""
import argparse
import math
import os
import sys
import time

import torch
from safetensors import safe_open
from safetensors.torch import load_file

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(os.path.dirname(HERE)), "server")]
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ref", default="/work/ref")
ap.add_argument("--names", default="code,reason,tools,long")
ap.add_argument("--model", default="/models/Ergo-EXL3-3.08bpw", help="the whole pack (each rank's slice cut at load)")
ap.add_argument("--table", default="/work/cache/table-full.tsv", help="tools/tensor_table.py of --model, --world 4")
ap.add_argument("--layers", default="0-63")
ap.add_argument("--dec-layers", default="0,1,3,35,63")
ap.add_argument("--margin", type=float, default=4.0)
ap.add_argument("--tag", default="")
ap.add_argument("--out", default="/work/dev/model", help="where gate-model.txt goes")
ap.add_argument("--repeat", action="store_true",
                help="determinism: each layer loaded twice — its weights' checksums, the same calls twice in one load and "
                     "across the loads bitwise (fixed random rows, prefill- and decode-kind), and the FFN half on the "
                     "first prompt's reference h1 against the dump")
ap.add_argument("--probe", default="", help="layers: the FFN half on the first prompt's reference h1 at rows 128 and "
                "4096 (gate_load's size), before and after every workspace / scratch is poisoned, and the weights' "
                "checksums around the calls")
ap.add_argument("--track", type=int, default=-1, help="chain mode: this position's distance and routing at every layer")
ap.add_argument("--chain", action="store_true",
                help="the chain only (no core / iso / dec checks): per layer the row carrying the drift, its routing "
                     "against the reference's (top-8, the 8th / 9th choice scores), and the chain against "
                     "<ref>/<name>-fp8kv.safetensors (the reference with FP8 global-layer KV) when it is there")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)  # (the report is written at the end: a missing --out folder lost it after the run)
W, H, EPS = 4, 8192, 1e-12


def span(s):
    out = []
    for p in s.split(","):
        if "-" in p:
            lo, hi = map(int, p.split("-"))
            out += list(range(lo, hi + 1))
        elif p:
            out.append(int(p))
    return out


t0 = time.time()
lines = []


def say(*x):
    s = " ".join(str(v) for v in x)
    print(s, flush=True)
    lines.append(s)


def rel(x, y):
    x, y = x.double(), y.double()
    return ((x - y).norm() / y.norm().clamp_min(1e-300)).item()


def bf(x):
    return x.to(torch.bfloat16).float()


E = ext.load("engine", ext.engine_sources(), log="/tmp/build-gate.log", ldflags=ext.ENGINE_LDFLAGS)
say(f"[gate] engine built · {time.time() - t0:.0f} s")
dumps, ok_names = {}, []
for n in a.names.split(","):
    p = os.path.join(a.ref, f"{n}.safetensors")
    if os.path.exists(p):
        dumps[n] = load_file(p)
        ok_names.append(n)
    else:
        say(f"[gate] {n}: no dump at {p} (skipped)")
if not ok_names:
    raise SystemExit("[gate] no reference dumps")
dumps8 = {}  # the reference with FP8 e4m3 K / V on the global layers (agent ref), when there
for n in ok_names:
    p8 = os.path.join(a.ref, f"{n}-fp8kv.safetensors")
    if a.chain and os.path.exists(p8):
        dumps8[n] = load_file(p8)
if a.chain:
    say(f"[gate] chain mode · fp8kv dumps: {sorted(dumps8) or 'none'}")
pack = {}


def pk(name):
    """a tensor of the whole pack (the replicated scales the reference-side formulas need)"""
    f = "top.safetensors" if not name.startswith("layers.") else f"layer-{int(name.split('.')[1]):03d}.safetensors"
    if f not in pack:
        pack[f] = safe_open(os.path.join(a.model, f), framework="pt", device="cpu")
    return pack[f].get_tensor(name)


def gate32(scale, branch, resid):
    """the residual gate (docs/model.md, vLLM norm.py): c_b = σ(s), c_r = √(1 − σ²) (s < 1) or σ·√(2e^{−s} + e^{−2s})
    (s ≥ 1), fp32 — the reference's own value of the same function"""
    s = scale.float()
    cb = s.sigmoid()
    e = torch.exp(-s)
    cr = torch.where(s < 1, torch.sqrt(1 - cb * cb), cb * torch.sqrt(2 * e + e * e))
    return cb * branch + cr * resid


# the stream into layer 0 of every prompt: the embedding rows (F32 as stored), checked against the dump's
emb = safe_open(os.path.join(a.model, "top.safetensors"), framework="pt", device="cpu").get_slice("tok_embeddings.weight")
st = {}
for n in ok_names:
    D = dumps[n]
    ids = D["ids"].long().tolist()
    h = torch.stack([emb[i:i + 1][0] for i in ids]).float().cuda()
    sel = D["pos_sel"].long().cuda()
    same = torch.equal(h[sel].cpu(), D["embed"].float())
    st[n] = {"h": h, "sel": sel, "T": len(ids), "ref_in": D["embed"].float().cuda()}
    say(f"[gate] {n}: {len(ids)} tokens · {sel.numel()} dumped rows · embedding rows == the dump's: {same}")
rows = max(v["T"] for v in st.values())
fails = []
say(f"{'layer':>5} {'prompt':>7} {'stage':>9} {'rel':>10} {'bar':>10}  ok")


def row(L, n, stage, r, bar, extra=""):
    ok = r <= bar
    if not ok:
        fails.append((L, n, stage))
    say(f"{L:5d} {n:>7} {stage:>9} {r:10.3e} {bar:10.3e}  {'ok' if ok else 'FAIL'} {extra}")


torch.backends.cuda.matmul.allow_tf32 = False
F8 = torch.float8_e4m3fn
INV = 1.0 / (1e6 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128))  # fp32 inv_freq (the reference's)


def rope(t, T):
    """pairs (2i, 2i + 1): (a·c − b·s, a·s + b·c), fp32; cos / sin of fp64 angles rounded to fp32"""
    ang = torch.arange(T, dtype=torch.float64).cuda()[:, None] * INV.double().cuda()[None, :]
    c, sn = ang.cos().float()[:, None, :], ang.sin().float()[:, None, :]
    x0, x1 = t[..., 0::2], t[..., 1::2]
    out = torch.empty_like(t)
    out[..., 0::2] = x0 * c - x1 * sn
    out[..., 1::2] = x0 * sn + x1 * c
    return out


def ref_attn(qkv, qn, kn, full, kv8):
    """the reference's attention core (tools/ref/ergo_ref.py: q / k = bf16(rope(x · (rsqrt(Σx²/128 + eps) · w))), one
    rounding; flash form — fp32 scores × 128^-½, causal, sliding key distance < 512, fp32 max / sum, P rounded to bf16
    for P·V) on one rank's projections qkv [T, 2560]; kv8: K / V through FP8 e4m3 (our global layers' cache). → o fp32
    [T, 2048] before its bf16 rounding"""
    T = qkv.shape[0]
    x = qkv.float()
    q, k, v = x[:, :2048].view(T, 16, 128), x[:, 2048:2304].view(T, 2, 128), x[:, 2304:].view(T, 2, 128)
    q = q * (torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + EPS) * qn)
    k = k * (torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + EPS) * kn)
    if not full:
        q, k = rope(q, T), rope(k, T)
    q, k = bf(q), bf(k)
    if kv8:
        k, v = k.to(F8).float(), v.to(F8).float()
    ti = torch.arange(T, device=x.device)
    bad = ti[None, :] > ti[:, None]
    if not full:
        bad |= (ti[:, None] - ti[None, :]) >= 512
    o = torch.empty(T, 16, 128, device=x.device)
    for g in range(2):
        qs = q[:, 8 * g:8 * g + 8].permute(1, 0, 2)
        sc = (qs @ k[:, g].T) * (128 ** -0.5)
        sc.masked_fill_(bad, float("-inf"))
        m = sc.amax(-1, keepdim=True)
        pr = torch.exp(sc - m)
        l_ = pr.sum(-1, keepdim=True)
        o[:, 8 * g:8 * g + 8] = ((bf(pr) @ v[:, g]) / l_).permute(1, 0, 2)
        del sc, pr
    return o.reshape(T, 2048)


def scores(y, L):
    """the router's choice keys of bf16 rows y [n, 8192] (torch: fp32 logits of bf16 × bf16, σ + router_bias) → top-10
    (values, ids) — the order of the official kernel up to last-bit sums"""
    p = f"layers.{L}.feed_forward."
    gk, bias = pk(p + "gate_kernel").float().cuda(), pk(p + "router_bias").float().cuda()
    c = torch.sigmoid(y.float() @ gk) + bias
    return torch.topk(c, 10, dim=-1)


def chain_diag(L, n, info, ra, rf, h1_ref, out_ref, S, D):
    """the chain's distance, the row carrying it (its share of ‖Δ‖², its own distance, its norm against the median
    row's) and, on MoE layers, that row's routing against the reference's; against the fp8kv dump when there"""
    sel, k = S["sel"], f"l{L:02d}."
    eo = rf["h"][sel].double()
    d = eo - out_ref.double()
    dn = d.norm(dim=1) ** 2
    share = dn / dn.sum().clamp_min(1e-300)
    i = int(share.argmax())
    nr = out_ref.double().norm(dim=1)
    ei = (dn[i].sqrt() / nr[i]).item()
    pos = int(sel[i])
    line = (f"{L:5d} {n:>7} {'chain':>9} {rel(eo, out_ref):10.3e} {'':>10}  -- worst row pos {pos}: share "
            f"{share[i].item():.2f}, its distance {ei:.3e}, norm {nr[i].item() / nr.median().item():.1f}× the median")
    say(line)
    if n in dumps8:
        D8 = dumps8[n]
        A8 = D8[k + "attn"].float().cuda()
        b8 = a.margin * math.sqrt(1 + W) * rel(A8, bf(A8))
        r8 = rel(eo, D8[k + "out"].float().cuda())
        say(f"{L:5d} {n:>7} {'chain.f8':>9} {r8:10.3e} {b8:10.3e}  {'in' if r8 <= b8 else 'over'} (vs the FP8-KV reference)")
    if a.track >= 0 and (sel == a.track).any():
        j = int((sel == a.track).nonzero()[0])
        dj = (d[j].norm() / nr[j]).item()
        line = f"{L:5d} {n:>7} {'track':>9} pos {a.track}: distance {dj:.3e}"
        if not info["dense"]:
            te, tr = rf["ids"][0][a.track].long(), D[k + "ids"].long()[a.track].cuda()
            p = f"layers.{L}."
            wn = pk(p + "ffn_norm.weight").float().cuda()
            h1 = h1_ref[j:j + 1].double()
            y_ref = bf((h1 * torch.rsqrt(h1.pow(2).mean(-1, keepdim=True) + EPS) * wn.double()).float())
            ve, xe = scores(ra["y"][a.track:a.track + 1], L)
            vr, xr = scores(y_ref, L)
            line += (f" · same slots {torch.equal(te, tr)} ({len(set(te.tolist()) & set(tr.tolist()))}/8 shared) · engine "
                     f"8th/9th {ve[0, 7].item():.5f}/{ve[0, 8].item():.5f} · reference {vr[0, 7].item():.5f}/"
                     f"{vr[0, 8].item():.5f} · engine {te.tolist()} · reference {tr.tolist()}")
        say(line)
    if info["dense"]:
        return
    ie = rf["ids"][0][pos].long()
    ir = D[k + "ids"].long()[pos].cuda()
    if not torch.equal(ie, ir):
        p = f"layers.{L}."
        wn = pk(p + "ffn_norm.weight").float().cuda()
        h1 = h1_ref[i:i + 1].double()
        y_ref = bf((h1 * torch.rsqrt(h1.pow(2).mean(-1, keepdim=True) + EPS) * wn.double()).float())
        ve, xe = scores(ra["y"][pos:pos + 1], L)
        vr, xr = scores(y_ref, L)
        say(f"{L:5d} {n:>7} {'route':>9} pos {pos}: engine {ie.tolist()} · reference {ir.tolist()}")
        say(f"{'':>15} engine keys 8th / 9th {ve[0, 7].item():.6f} / {ve[0, 8].item():.6f} (ids {xe[0, 7].item()} / "
            f"{xe[0, 8].item()}) · reference {vr[0, 7].item():.6f} / {vr[0, 8].item():.6f} (ids {xr[0, 7].item()} / "
            f"{xr[0, 8].item()})")


if a.probe:
    n = ok_names[0]
    D = dumps[n]
    for L in span(a.probe):
        k, p = f"l{L:02d}.", f"layers.{L}."
        A_ref = D[k + "attn"].float().cuda()
        prev = D["embed"].float().cuda() if L == 0 else D[f"l{L - 1:02d}.out"].float().cuda()
        h1_ref = gate32(pk(p + "post_attention_residual.scale").cuda(), A_ref, prev).contiguous()
        out_ref = D[k + "out"].float().cuda()
        prev_cs = None
        for rows_ in (128, 128, 4096):
            E.gate_load(a.model, a.table, L, rows_, rows_ + 64)
            cs = E.gate_checksums()
            if prev_cs is not None:  # the same layer loaded again: every buffer the same bytes?
                diff = [(r, x[0], x[1]) for r in range(W) for x, y in zip(cs[r], prev_cs[r]) if x != y]
                say(f"{L:5d} {n:>7} {'reload':>9} buffers that differ from the previous load: {len(diff)} "
                    f"{diff[:12]}")
            prev_cs = cs
            c0 = E.gate_checksum()
            f0 = E.gate_ffn(h1_ref, False)["h"]
            c1 = E.gate_checksum()
            fs = [E.gate_ffn(h1_ref, False)["h"] for _ in range(4)]
            E.gate_sync(True)  # each rank's calls finished before the next rank's first launch
            fy = [E.gate_ffn(h1_ref, False)["h"] for _ in range(2)]
            E.gate_sync(False)
            E.gate_poison()
            f2 = E.gate_ffn(h1_ref, False)["h"]
            say(f"{L:5d} {n:>7} {'probe':>9} rows {rows_}: distance {rel(f0, out_ref):.3e} · 4 more calls same "
                f"{[torch.equal(f0, x) for x in fs]} (distances {['%.2e' % rel(x, out_ref) for x in fs]}) · ranks "
                f"synchronized: same as each other {torch.equal(fy[0], fy[1])}, distance {rel(fy[0], out_ref):.3e} · after "
                f"the poison distance {rel(f2, out_ref):.3e} · weights unchanged by the calls {c0 == c1}")
            E.gate_free()
    sys.exit(0)

if a.repeat:
    gen = torch.Generator(device="cuda").manual_seed(7)
    hr = torch.randn(128, H, generator=gen, device="cuda") * 0.5
    n = ok_names[0]
    D, sel = dumps[n], st[n]["sel"]
    bad = []
    for L in span(a.layers):
        k, p = f"l{L:02d}.", f"layers.{L}."
        A_ref = D[k + "attn"].float().cuda()
        prev = D["embed"].float().cuda() if L == 0 else D[f"l{L - 1:02d}.out"].float().cuda()
        h1_ref = gate32(pk(p + "post_attention_residual.scale").cuda(), A_ref, prev).contiguous()
        out_ref = D[k + "out"].float().cuda()
        res = []
        for rep in range(2):
            info = E.gate_load(a.model, a.table, L, 128, 256)
            cs = E.gate_checksum()
            E.gate_reset()
            a1 = E.gate_attn(hr, 0, False)
            f1 = E.gate_ffn(a1["h"], False)
            E.gate_reset()
            a2 = E.gate_attn(hr, 0, False)
            f2 = E.gate_ffn(a2["h"], False)
            E.gate_reset()
            E.gate_attn(hr[:120].contiguous(), 0, False)
            ad = E.gate_attn(hr[120:].contiguous(), 120, True)
            fd = E.gate_ffn(a1["h"][120:].contiguous(), True)
            ri = E.gate_ffn(h1_ref, False)
            same = torch.equal(a1["h"], a2["h"]) and torch.equal(f1["h"], f2["h"])
            res.append((cs, a1["h"], f1["h"], ad["h"], fd["h"], ri["h"], same))
            E.gate_free()
        c0, c1 = res[0][0], res[1][0]
        across = all(torch.equal(x, y) for x, y in zip(res[0][1:6], res[1][1:6]))
        ok = c0 == c1 and res[0][6] and res[1][6] and across
        if not ok:
            bad.append(L)
        say(f"{L:5d} {n:>7} {'repeat':>9} {rel(res[1][5], out_ref):10.3e} {rel(res[0][5], out_ref):10.3e}  "
            f"{'ok' if ok else 'FAIL'} (weights same {c0 == c1} · in a load {res[0][6]} / {res[1][6]} · across loads "
            f"{across}; FFN half on the reference h1: distance load 2 / load 1)")
        if c0 != c1:
            say(f"{'':>15} checksums load 1 {c0} · load 2 {c1}")
        if not across:
            for nm_, x, y in zip(("attn", "ffn", "attn.dec", "ffn.dec", "ffn.iso"), res[0][1:6], res[1][1:6]):
                say(f"{'':>15} {nm_}: {'same' if torch.equal(x, y) else 'differs, distance %.3e' % rel(x, y)}")
    say(f"[gate] repeat {'PASS' if not bad else 'FAIL layers ' + str(bad)} · {time.time() - t0:.0f} s")
    with open(os.path.join(a.out, f"gate-model{a.tag}.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    sys.exit(0)

heads = {}
for L in span(a.layers):
    tl = time.time()
    info = E.gate_load(a.model, a.table, L, rows, rows + 64)
    say(f"[gate] layer {L} · {'full' if info['full'] else 'sliding'} · {'dense' if info['dense'] else 'MoE'} · bits "
        f"{tuple(info['bits'])}{' · K ' + str(tuple(k / 2 if k else 'mixed' for k in info['k2'])) if 'k2' in info else ''} · "
        f"load {time.time() - tl:.0f} s")
    p = f"layers.{L}."
    s_attn = pk(p + "post_attention_residual.scale").cuda()
    qn, kn = pk(p + "attention.q_norm.weight").float().cuda(), pk(p + "attention.k_norm.weight").float().cuda()
    for n in ok_names:
        D, S = dumps[n], st[n]
        sel, k, T = S["sel"], f"l{L:02d}.", S["T"]
        A_ref = D[k + "attn"].float().cuda()
        d1 = rel(A_ref, bf(A_ref))
        bar = a.margin * math.sqrt(1 + W) * d1
        h1_ref = gate32(s_attn, A_ref, S["ref_in"])  # the stream after the attention gate (pos_sel rows)
        out_ref = D[k + "out"].float().cuda()
        # chain: the engine's own stream, every row (the attention needs them)
        E.gate_reset()
        ra = E.gate_attn(S["h"], 0, False)
        rf = E.gate_ffn(ra["h"], False)
        if a.chain:
            chain_diag(L, n, info, ra, rf, h1_ref, out_ref, S, D)
            S["h"], S["ref_in"] = rf["h"], out_ref
            del ra, rf
            continue
        # attention core alone: the reference's core on the engine's own projections (bf16 KV) against the engine's o;
        # bar: one bf16 rounding of o, and on global layers the FP8 KV's own distance (the same core, K / V via e4m3)
        o_ref = torch.cat([ref_attn(ra["qkv"][r], qn, kn, info["full"], False) for r in range(W)], 1)
        d1o = rel(o_ref, bf(o_ref))
        d8 = 0.0
        if info["full"]:
            o8 = torch.cat([ref_attn(ra["qkv"][r], qn, kn, True, True) for r in range(W)], 1)
            d8 = rel(bf(o8), bf(o_ref))
            del o8
        row(L, n, "attn.o", rel(ra["o"].float(), bf(o_ref)), a.margin * math.sqrt(d1o ** 2 + d8 ** 2),
            f"(FP8 KV {d8:.2e})" if info["full"] else "")
        del o_ref
        # the FFN half alone on the reference's h1 (row-wise: the dumped rows)
        ri = E.gate_ffn(h1_ref.contiguous(), False)
        if info["dense"]:
            row(L, n, "mlp", rel(ri["m"], D[k + "mlp"].float().cuda()), bar)
        else:
            # the quarter split: m is the MoE output (routed + shared, the combine's bf16) — vs the reference's sum
            moe_ref = bf(D[k + "routed"].float().cuda() + D[k + "shared"].float().cuda())
            row(L, n, "moe", rel(ri["m"].float(), moe_ref), bar)
            ids, wts = ri["ids"], ri["wts"]
            same_ranks = all(torch.equal(ids[0], ids[r]) and torch.equal(wts[0], wts[r]) for r in range(1, W))
            ir, wr = D[k + "ids"].long()[sel.cpu()].cuda(), D[k + "w"].float()[sel.cpu()].cuda()
            hit = (ids[0].long() == ir).all(dim=1)
            agree = hit.float().mean().item()
            dw = rel(wts[0][hit], wr[hit]) if hit.any() else float("nan")
            say(f"{L:5d} {n:>7} {'top-8':>9} {agree:10.4f} {dw:10.3e}  {'ok' if same_ranks else 'FAIL'} "
                f"(rows with the reference's slots in its order · weight distance there · all ranks the same: {same_ranks})")
            if not same_ranks:
                fails.append((L, n, "ranks"))
        row(L, n, "out.iso", rel(ri["h"], out_ref), bar)
        # chain drift (no bar: every earlier layer's distance is in it)
        say(f"{L:5d} {n:>7} {'chain':>9} {rel(rf['h'][sel], out_ref):10.3e} {'':>10}  -- (h1 {rel(ra['h'][sel], h1_ref):.3e}"
            f" · layer step {rel(out_ref, S['ref_in']):.3e})")
        # dec: the last 8 rows decode-kind (layers asked)
        if L in span(a.dec_layers) and T > 8:
            E.gate_reset()
            E.gate_attn(S["h"][:T - 8].contiguous(), 0, False)
            rd = E.gate_attn(S["h"][T - 8:].contiguous(), T - 8, True)
            row(L, n, "dec.h1", rel(rd["h"], ra["h"][T - 8:]), bar, "(decode-kind vs prefill-kind rows)")
            fd = E.gate_ffn(ra["h"][T - 8:].contiguous(), True)
            if info["dense"]:  # (the dense FFN's wide EXL3 shapes take P1308's prefill rule at prefill: not the dec bits)
                row(L, n, "dec.ffn", rel(fd["h"], rf["h"][T - 8:]), bar, "(decode-kind vs prefill-kind rows)")
            else:
                same = torch.equal(fd["h"], rf["h"][T - 8:])
                say(f"{L:5d} {n:>7} {'dec.ffn':>9} {'':>10} {'':>10}  {'ok' if same else 'FAIL'} (bitwise vs prefill-kind)")
                if not same:
                    fails.append((L, n, "dec.ffn"))
        S["h"], S["ref_in"] = rf["h"], out_ref
        del ra, rf, ri
    E.gate_free()
    torch.cuda.empty_cache()

# the head of the last 8 positions on the chain's stream after layer 63 (drift included): logits against the dump's
if span(a.layers) and span(a.layers)[-1] == 63:
    for n in ok_names:
        D, S = dumps[n], st[n]
        T = S["T"]
        lg = E.gate_head(a.model, a.table, S["h"][T - 8:].contiguous())
        lr = D["logits"].float().cuda()
        top = (lg.argmax(-1) == lr.argmax(-1)).sum().item()
        say(f"   head {n:>7} {'logits':>9} {rel(lg, lr):10.3e} {'':>10}  -- top-1 {top}/8 (chain: 64 layers' drift)")
        if n in dumps8:
            l8 = dumps8[n]["logits"].float().cuda()
            say(f"   head {n:>7} {'logits.f8':>9} {rel(lg, l8):10.3e} {'':>10}  -- top-1 "
                f"{(lg.argmax(-1) == l8.argmax(-1)).sum().item()}/8 (vs the FP8-KV reference)")

say(f"[gate] {'PASS' if not fails else 'FAIL ' + str(len(fails)) + ' stages: ' + str(fails[:12])} · "
    f"{time.time() - t0:.0f} s")
with open(os.path.join(a.out, f"gate-model{a.tag}.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
