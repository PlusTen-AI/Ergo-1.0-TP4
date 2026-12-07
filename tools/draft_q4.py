#!/usr/bin/env python3
"""draft_q4.py <Ergo-dspark dir> <out dir> — Ergo-dspark (bf16) → its 4-bit form for the engine's drafter
(engine/src/model/draft.h; common core/drafter.h). Every matrix NVFP4 (OCP: e2m1 codes, an e4m3 scale per 16 columns
of a row, one fp32 global scale), round to nearest — exactly kernels/linear lin_make_nvfp4's quantization (no
calibration); the drafter runs them W4A16. Stored as modelopt names: <w> U8 [n, k/2] (element 2j the low nibble of
byte j), <w>_scale F8_E4M3 [n, k/16], <w>_scale_2 F32 []. Norms and the confidence head stay bf16 as in the checkpoint.

Global scales (amax / (448·6)) per group the engine fuses into one Lin: every layer's k_proj together (the context K
Lin), every layer's v_proj together (the context V Lin), each layer's gate ‖ up, each other matrix on its own. A group
scale that would fall in e4m3's subnormal range is raised to its smallest normal value 2^-6 (the decode kernel reads
normal scales only; counted in quant.json: 5602 groups here, in layer 4's k_proj).
Writes <out>/model.safetensors, config.json (the checkpoint's, unchanged), quant.json, SHA256SUMS. CPU only."""
import hashlib
import json
import os
import shutil
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

QUANT = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "fc.", "markov_w1",
         "markov_w2")
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def global_scale(ws):
    """lin_make_nvfp4: g = amax / (448·6) in fp32 (1 for an all-zero matrix)"""
    amax = max(float(w.float().abs().max()) for w in ws)
    a = torch.tensor(amax, dtype=torch.float32)
    return a / torch.tensor(448.0 * 6.0, dtype=torch.float32) if amax > 0 else torch.tensor(1.0, dtype=torch.float32)


def nvfp4(w, g):
    """bf16 [n, k] → (codes u8 [n, k/2], scales e4m3 [n, k/16]) as lin_make_nvfp4 (fp32 arithmetic, its thresholds)"""
    n, k = w.shape
    g = g.to(w.device)
    x = w.float().view(n, k // 16, 16)
    a = x.abs().amax(-1)                                                       # [n, k/16]
    s = (a / (6.0 * g)).clamp(max=448.0).to(torch.float8_e4m3fn)             # satfinite RNE
    sf = s.float()
    sub = (sf > 0) & (sf < 2.0 ** -6)                                         # subnormal: raised to 2^-6
    nsub = int(sub.sum())
    if nsub:
        sf = torch.where(sub, torch.full_like(sf, 2.0 ** -6), sf)
        s = sf.to(torch.float8_e4m3fn)
    zero = sf == 0
    one = torch.ones_like(sf).to(torch.float8_e4m3fn)
    s = torch.where(zero, one.view(torch.uint8), s.view(torch.uint8)).view(torch.float8_e4m3fn)  # zero group: scale 1
    v = x / (sf * g).unsqueeze(-1)
    av = v.abs()
    m = torch.zeros_like(av, dtype=torch.uint8)
    for th, gt, code in ((0.25, True, 1), (0.75, False, 2), (1.25, True, 3), (1.75, False, 4), (2.5, True, 5),
                         (3.5, False, 6), (5.0, True, 7)):
        m = torch.where((av > th) if gt else (av >= th), code, m).to(torch.uint8)
    m = m | ((v < 0).to(torch.uint8) << 3)
    m = torch.where(zero.unsqueeze(-1), 0, m).to(torch.uint8).view(n, k)
    codes = (m[:, 0::2] | (m[:, 1::2] << 4)).contiguous()
    nvfp4.subnormal = getattr(nvfp4, "subnormal", 0) + nsub
    return codes, s.contiguous()


def dequant(codes, scales, g):
    """(codes, scales, g) → fp32 [n, k]: e2m1 · e4m3 · g (the reference's weights)"""
    n = codes.shape[0]
    lo, hi = (codes & 15).long(), (codes >> 4).long()
    c = torch.stack([lo, hi], -1).view(n, -1)
    v = E2M1.to(codes.device)[c & 7] * torch.where(c >= 8, -1.0, 1.0)
    return (v.view(n, -1, 16) * scales.float().unsqueeze(-1)).view(n, -1) * g


def main():
    src, out = sys.argv[1], sys.argv[2]
    torch.set_num_threads(os.cpu_count() or 8)
    os.makedirs(out, exist_ok=True)
    with safe_open(os.path.join(src, "model.safetensors"), "pt") as f:
        W = {k: f.get_tensor(k) for k in f.keys()}
    cfg = json.load(open(os.path.join(src, "config.json")))
    L = cfg["num_hidden_layers"]
    groups = [[f"layers.{l}.self_attn.k_proj.weight" for l in range(L)],
              [f"layers.{l}.self_attn.v_proj.weight" for l in range(L)]]
    for l in range(L):
        groups += [[f"layers.{l}.self_attn.q_proj.weight"], [f"layers.{l}.self_attn.o_proj.weight"],
                   [f"layers.{l}.mlp.gate_proj.weight", f"layers.{l}.mlp.up_proj.weight"],
                   [f"layers.{l}.mlp.down_proj.weight"]]
    groups += [["fc.weight"], ["markov_head.markov_w1.weight"], ["markov_head.markov_w2.weight"]]
    gq = {n for g in groups for n in g}
    assert gq == {k for k in W if any(q in k for q in QUANT)}, sorted(gq ^ {k for k in W if any(q in k for q in QUANT)})
    T, gs = {}, {}
    for grp in groups:
        g = global_scale([W[n] for n in grp])
        for n in grp:
            c, s = nvfp4(W[n], g)
            T[n], T[n + "_scale"], T[n + "_scale_2"] = c, s, g.reshape(()).clone()
            gs[n] = float(g)
            print(f"[q4] {n} {tuple(W[n].shape)} g {float(g):.6g}", flush=True)
    for k, v in W.items():
        if k not in gq:
            T[k] = v.contiguous()
    save_file(T, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    shutil.copy(os.path.join(src, "config.json"), os.path.join(out, "config.json"))
    with open(os.path.join(out, "quant.json"), "w") as f:
        json.dump({"format": "nvfp4 (e2m1, e4m3 scale per 16, fp32 global scale), W4A16, round to nearest = "
                             "kernels/linear lin_make_nvfp4", "source": "Amazon-FMR/Ergo-dspark@dd6ea892",
                   "subnormal_scales_raised": getattr(nvfp4, "subnormal", 0), "global_scales": gs}, f, indent=1)
    print(f"[q4] subnormal group scales raised to 2^-6: {getattr(nvfp4, 'subnormal', 0)}", flush=True)
    sums = []
    for name in ("model.safetensors", "config.json", "quant.json"):
        h = hashlib.sha256()
        with open(os.path.join(out, name), "rb") as f:
            for blk in iter(lambda: f.read(1 << 24), b""):
                h.update(blk)
        sums.append(f"{h.hexdigest()}  {name}\n")
    open(os.path.join(out, "SHA256SUMS"), "w").writelines(sums)
    print("[q4] " + " · ".join(f"{os.path.getsize(os.path.join(out, n)) / 1e9:.3f} GB {n}" for n in
                                ("model.safetensors",)), flush=True)
    print("".join(sums), end="")


if __name__ == "__main__":
    main()
