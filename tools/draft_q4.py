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

from nvfp4_ref import E2M1, dequant, global_scale, nvfp4  # noqa: F401  (common tools/: lin_make_nvfp4's rule, one copy)

QUANT = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "fc.", "markov_w1",
         "markov_w2")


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
