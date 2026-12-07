#!/usr/bin/env python3
"""kl_audit.py — an audit of the KV-form KL measurement, with ergo_ref.py's forward (its modules, numerics, EXL3 W').

Arms of the same token sequences in one process, each a fresh pass (prefill only, no cache, the same masks and
weights): base (bf16 KV, P rounded to bf16 for P·V: ergo_ref's reference), base2 (base again: KL must be exactly 0),
p32 (P kept fp32 for P·V), fp8 (the engine's KV: full layers e4m3 scale 1.0), fp8s (full layers e4m3, a scale per
token and KV head). Logits: the same path in every arm (final norm → bf16 → EXL3 head, fp32), log_softmax in fp32 over
all 262,144 ids; KL(base ‖ arm) = Σ p_base (log p_base − log p_arm) per position, top-1 agreement.

Positions are split by who wrote the NEXT token (the one predicted): system / user / assistant / tool / template
(turn labels, <ctrl0>, the newlines between turns) — HBP's model card counts chat rows' assistant tokens only
(tools/chat_eval4.py, card_metrics.py), and its tool-call sessions separately.
For the 20 largest KL(base ‖ p32) positions of the gate prompts: the predicted token and its writer, both arms' top-5
probabilities, per layer the stream distance ‖h_p32 − h_base‖ / ‖h_base‖ (after each layer), the layer of the largest
jump and the layers whose top-8 experts differ between the arms.

  python3 kl_audit.py --model /models/Ergo-EXL3-3.08bpw --prompts prompts.json --rows rows.jsonl --out <dir>
Writes <dir>/kl_audit.json."""
import argparse
import json
import os
import sys
import time

import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ergo_ref as R  # noqa: E402
from prompts import row_messages  # noqa: E402

DEV, BF = R.DEV, R.BF
WRITERS = ("system", "user", "assistant", "tool", "template")
LABELS = {"System": "system", "User": "user", "Assistant": "assistant", "CodeExecutor": "tool"}


def writers(ids, tok):
    """who wrote each token: a turn is `Label<ctrl0>…<ctrl100>`; the label, <ctrl0> and the joins are template;
    the content and the closing <ctrl100> belong to the turn's role (an open last turn: to the end)"""
    c0, c100 = tok.token_to_id("<ctrl0>"), tok.token_to_id("<ctrl100>")
    w, role, start = ["template"] * len(ids), None, 0
    for i, t in enumerate(ids):
        if role is None:
            if t == c0:
                role = LABELS.get(tok.decode(ids[start:i], skip_special_tokens=False).strip(), "template")
        else:
            w[i] = role
            if t == c100:
                role, start = None, i + 1
    return w


def stats(k, a):
    if k.numel() == 0:
        return None
    return {"positions": k.numel(), "kl_mean": float(k.mean()), "kl_median": float(k.median()),
            "kl_p99": float(torch.quantile(k, 0.99)), "kl_max": float(k.max()), "top1_agree": float(a.float().mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--rows", required=True, help="chat rows (jsonl: one OpenAI-style conversation a line)")
    ap.add_argument("--row-tokens", type=int, default=1024)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from exllamav3.ext import exllamav3_ext
    from tokenizers import Tokenizer
    from transformers import AutoConfig, AutoTokenizer
    from transformers.activations import ACT2FN
    from transformers.models.ergo import modeling_ergo as ME
    R.EXT = exllamav3_ext
    cfg = AutoConfig.from_pretrained(a.model)
    NL, H = cfg.num_hidden_layers, cfg.hidden_size
    pk = R.Pack(a.model)
    tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
    ttok = AutoTokenizer.from_pretrained(a.model)
    os.makedirs(a.out, exist_ok=True)

    prompts = json.load(open(a.prompts))
    rows = [json.loads(line) for line in open(a.rows)]
    seqs = {}  # name → (ids, kind, arms)
    for n_, ids in prompts.items():
        seqs[n_] = (ids, "prompt", ["base", "base2", "p32"])
    for r in rows:
        text = ttok.apply_chat_template(row_messages(r), tools=r.get("tools"), add_generation_prompt=False,
                                        tokenize=False)
        ids = ttok(text, add_special_tokens=False)["input_ids"][:a.row_tokens]
        seqs[r["id"]] = (ids, "tools" if r["domain"] == "tools" else "chat", ["base", "p32", "fp8", "fp8s"])
    KV = {"base": "bf16", "base2": "bf16", "p32": "p32", "fp8": "fp8", "fp8s": "fp8s"}
    wr = {n_: writers(ids, tok) for n_, (ids, _, _) in seqs.items()}
    R.log(f"[audit] sequences: {[(n_, len(v[0]), v[1]) for n_, v in seqs.items()]}")

    with torch.inference_mode():
        R.S.xh_max = torch.zeros(65, len(R.KINDS), dtype=torch.float32, device=DEV)
        R.S.xh_inf = torch.zeros(65, len(R.KINDS), dtype=torch.int64, device=DEV)
        rot = ME.ErgoRotaryEmbedding(cfg).to(DEV)
        hs = {(n_, arm): pk.rows("tok_embeddings.weight", ids)[None] for n_, (ids, _, arms) in seqs.items()
              for arm in arms}
        dist = {(n_, arm): torch.zeros(NL, len(ids)) for n_, (ids, _, arms) in seqs.items() for arm in arms[1:]}
        routes = {(n_, arm): {} for n_, (ids, kind, arms) in seqs.items() for arm in ("base", "p32") if kind == "prompt"}
        t_all = time.time()
        for L in range(NL):
            t0 = time.time()
            layer = R.build_layer(cfg, ME, ACT2FN, pk, L)
            lt = cfg.layer_types[L]
            for n_, (ids, kind, arms) in seqs.items():
                pos = torch.arange(len(ids), device=DEV)
                pe = rot(hs[(n_, "base")], pos[None], lt) if lt in rot.rope_type else None
                for arm in arms:  # each arm a fresh prefill pass of its own stream (no cache: keys = the pass's own)
                    R.S.kv, R.S.route, R.S.tap = KV[arm], routes.get((n_, arm)), None
                    hs[(n_, arm)] = layer(hs[(n_, arm)], position_embeddings=pe, attention_mask=None, cache=None,
                                          position_ids=pos[None])
                hb = hs[(n_, "base")][0]
                for arm in arms[1:]:
                    dist[(n_, arm)][L] = ((hs[(n_, arm)][0] - hb).norm(dim=-1) / hb.norm(dim=-1)).cpu()
            R.S.kv, R.S.route = "bf16", None
            R.release(layer)
            del layer
            torch.cuda.synchronize()
            md = {arm: float(torch.cat([dist[k][L] for k in dist if k[1] == arm]).median()) for arm in KV if arm != "base"}
            R.log(f"layer {L:2d} {time.time() - t0:5.1f}s · median stream distance to base: "
                  + " ".join(f"{k} {v:.2e}" for k, v in md.items()))
        torch.cuda.empty_cache()
        R.log(f"[audit] prefill {time.time() - t_all:.0f}s")

        with torch.device("meta"):
            fnorm = ME.ErgoRMSNorm(H, eps=cfg.rms_norm_eps)
        fnorm.weight = nn.Parameter(pk.get("norm.weight"), requires_grad=False)
        hq = pk.quad("output")
        head_wp = R.decode_wp(hq.pop("trellis"))

        def logits_of(n):  # the same tensor path for every arm: final norm (fp32) → bf16 → EXL3 head → fp32
            return R.exl3_apply(n.to(BF), head_wp, hq["suh"], hq["svh"], "head", 64)

        per = {}  # (name, arm) → dict of per-position tensors
        for n_, (ids, kind, arms) in seqs.items():
            T = len(ids)
            nb = fnorm(hs[(n_, "base")][0])
            na = {arm: fnorm(hs[(n_, arm)][0]) for arm in arms[1:]}
            acc = {arm: {"kl": [], "agree": [], "p5": [], "i5": [], "nll": []} for arm in arms[1:]}
            base5 = {"p5": [], "i5": [], "nll": []}
            tgt = torch.tensor(ids[1:] + [ids[-1]], device=DEV)
            for c in range(0, T, 256):
                lp = torch.log_softmax(logits_of(nb[c:c + 256]), -1)
                tv, ti = lp.topk(5, -1)
                base5["p5"].append(tv.exp().cpu())
                base5["i5"].append(ti.int().cpu())
                base5["nll"].append(-lp.gather(1, tgt[c:c + 256, None])[:, 0].cpu())
                for arm in arms[1:]:
                    lq = torch.log_softmax(logits_of(na[arm][c:c + 256]), -1)
                    acc[arm]["kl"].append((lp.exp() * (lp - lq)).sum(-1).cpu())
                    acc[arm]["agree"].append((lp.argmax(-1) == lq.argmax(-1)).cpu())
                    qv, qi = lq.topk(5, -1)
                    acc[arm]["p5"].append(qv.exp().cpu())
                    acc[arm]["i5"].append(qi.int().cpu())
                    acc[arm]["nll"].append(-lq.gather(1, tgt[c:c + 256, None])[:, 0].cpu())
                    del lq
                del lp
            per[(n_, "base")] = {k: torch.cat(v) for k, v in base5.items()}
            for arm in arms[1:]:
                per[(n_, arm)] = {k: torch.cat(v) for k, v in acc[arm].items()}

        # base vs base2: exactly zero?
        b2 = {n_: {"kl_max": float(per[(n_, "base2")]["kl"].max()),
                   "stream_bit_identical_all_layers": bool((dist[(n_, "base2")] == 0).all())}
              for n_, v in seqs.items() if "base2" in v[2]}
        R.log(f"[audit] base vs base2: {json.dumps(b2)}")

        # KL by writer of the predicted token, per group of sequences
        res = {"base_vs_base2": b2, "groups": {}}
        groups = {"prompts": [n_ for n_, v in seqs.items() if v[1] == "prompt"],
                  "chat_rows": [n_ for n_, v in seqs.items() if v[1] == "chat"],
                  "tool_rows": [n_ for n_, v in seqs.items() if v[1] == "tools"]}
        for g, names in groups.items():
            res["groups"][g] = {}
            for arm in ("p32", "fp8", "fp8s"):
                have = [n_ for n_ in names if arm in seqs[n_][2]]
                if not have:
                    continue
                kl = torch.cat([per[(n_, arm)]["kl"][:-1] for n_ in have])
                ag = torch.cat([per[(n_, arm)]["agree"][:-1] for n_ in have])
                who = sum([wr[n_][1:] for n_ in have], [])
                ent = {"all": stats(kl, ag)}
                for w_ in WRITERS:
                    m = torch.tensor([x == w_ for x in who])
                    ent[w_] = stats(kl[m], ag[m])
                nll_b = torch.cat([per[(n_, "base")]["nll"][:-1] for n_ in have])
                nll_a = torch.cat([per[(n_, arm)]["nll"][:-1] for n_ in have])
                m = torch.tensor([x == "assistant" for x in who])
                ent["nll_assistant"] = {"base": float(nll_b[m].mean()) if m.any() else None,
                                        arm: float(nll_a[m].mean()) if m.any() else None}
                res["groups"][g][arm] = ent
                R.log(f"[audit] {g:9s} {arm:4s}: all {json.dumps(ent['all'])} · assistant {json.dumps(ent['assistant'])}")

        # the 20 largest KL(base ‖ p32) positions of the prompts
        cand = []
        for n_ in groups["prompts"]:
            k = per[(n_, "p32")]["kl"][:-1]
            for v, i in zip(*k.topk(min(20, k.numel()))):
                cand.append((float(v), n_, int(i)))
        cand.sort(reverse=True)
        top = []
        for v, n_, i in cand[:20]:
            ids = seqs[n_][0]
            d = dist[(n_, "p32")][:, i]
            nz = (d[:-1] > 0).nonzero()
            ratios = torch.where(d[:-1] > 0, d[1:] / d[:-1].clamp_min(1e-30), torch.zeros_like(d[1:]))
            jl = int(ratios.argmax()) + 1
            first = {f"{th:g}": (int((d > th).nonzero()[0]) if (d > th).any() else None) for th in (1e-3, 1e-2, 1e-1, 1.0)}
            flips = [L for L in routes[(n_, "base")]
                     if not torch.equal(routes[(n_, "base")][L][i].sort().values, routes[(n_, "p32")][L][i].sort().values)]
            dec = lambda t: tok.decode([int(t)], skip_special_tokens=False)  # noqa: E731
            top.append({
                "prompt": n_, "pos": i, "kl": v, "context": tok.decode(ids[max(0, i - 6):i + 1], skip_special_tokens=False),
                "next_token": dec(ids[i + 1]), "next_id": int(ids[i + 1]), "writer": wr[n_][i + 1],
                "base_top5": [(dec(t), round(float(p), 4)) for t, p in zip(per[(n_, "base")]["i5"][i], per[(n_, "base")]["p5"][i])],
                "p32_top5": [(dec(t), round(float(p), 4)) for t, p in zip(per[(n_, "p32")]["i5"][i], per[(n_, "p32")]["p5"][i])],
                "dist_at_layers": {L: float(d[L]) for L in (0, 1, 2, 3, 4, 8, 16, 24, 32, 40, 48, 56, 63)},
                "first_layer_dist_over": first, "first_nonzero_layer": int(nz[0]) if nz.numel() else None,
                "largest_jump_layer": jl, "largest_jump_ratio": float(ratios[jl - 1]),
                "largest_jump_kind": f"{cfg.layer_types[jl]}/{cfg.mlp_layer_types[jl]}",
                "routing_flip_layers": flips})
            t_ = top[-1]
            R.log(f"[top] {n_}@{i} KL {v:.2f} next {t_['next_token']!r} ({t_['writer']}) · base {t_['base_top5'][:3]} · "
                  f"p32 {t_['p32_top5'][:3]} · dist L0 {d[0]:.1e} L8 {d[8]:.1e} L32 {d[32]:.1e} L63 {d[63]:.1e} · first "
                  f">1e-2 at {first['0.01']} · jump L{jl} ×{t_['largest_jump_ratio']:.1f} · flips {flips[:8]}")
        res["top20_p32"] = top
        # the growth of the p32 / fp8 stream distance over the layers (median over every position)
        res["median_dist_per_layer"] = {arm: [float(torch.cat([dist[k][L] for k in dist if k[1] == arm]).median())
                                              for L in range(NL)] for arm in ("p32", "fp8", "fp8s")}
        res["rows"] = {n_: {"tokens": len(v[0]), "kind": v[1]} for n_, v in seqs.items() if v[1] != "prompt"}
        json.dump(res, open(os.path.join(a.out, "kl_audit.json"), "w"), indent=1, default=str)
    R.log(f"[audit] done · {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    main()
