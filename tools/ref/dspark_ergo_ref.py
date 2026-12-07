#!/usr/bin/env python3
"""dspark_ergo_ref.py — one DSpark draft round of Ergo-dspark in plain PyTorch: the answer key of the engine's drafter
(engine/tests/test_dsk.py). Written from the maker-supported serving code, not from this engine: vLLM @b338d208
model_executor/models/qwen3_dflash.py (DFlashQwen3Model: layers, precompute_and_store_context_kv, combine_hidden_states),
qwen3_dspark.py (DSparkMarkovHead, DSparkConfidenceHead), v1/worker/gpu/spec_decode/dspark/speculator.py
(_sample_markov_chain: anchor-first, sequential Markov), spec_decode/eagle/eagle3_utils.py (aux layers = target ids + 1);
cross-checked with SGLang @58859cd8 srt/models/dspark.py + dflash.py (causal sliding layers, vanilla Markov, confidence).

  context    per committed target row r at position p_r: f = bf16(taps(r) @ fcᵀ) (taps = the target's residual after
             layers 1, 16, 31, 46, 61, bf16, concatenated), n = rms_{hidden_norm}(f); per layer l: k = rope(rms_{k_norm_l}(
             bf16(n @ k_projᵀ)), p_r), v = bf16(n @ v_projᵀ) → layer l's K / V at p_r (K e4m3 unit scale, satfinite;
             V bf16: it reaches ~1e4 – 8e4, past e4m3's 448 — SGLang's draft KV is bf16 for this)
  block      anchor P (the position of `last`), rows j = 0 … 7 at P + j: x_0 = bf16(embed[last]), x_j = bf16(embed[4]);
             5 Qwen3 layers: res = x (layer 0) / bf16(res + mlp); h = rms_{input_layernorm}(res); qkv = bf16(h @ Wᵀ);
             q, k per-head rms (q_norm / k_norm) → rope (neox, θ 1e6); the block's K / V at P … P + 7; attention causal
             with the sliding window 32768 (row j: keys [P + j − 32767, P + j]), scale 128^-0.5, P·V with P rounded
             to bf16 as FlashAttention's second GEMM (pv_bf16; the normalizer from the fp32 P); res = bf16(res +
             bf16(o @ o_projᵀ)); h = rms_{post_attention_layernorm}(res); mlp = bf16(bf16(silu(g) · u) @ downᵀ); H =
             rms_{norm}(bf16(res + mlp))
  chain      base_i = H_i @ headᵀ (fp32: the target's head); prev_0 = last; step i: e_i = bf16(markov_w1[prev_i]),
             z_i = bf16(bf16(base_i) + bf16(e_i @ markov_w2ᵀ)), draft_i = argmax z_i (first maximum), prev_{i+1} =
             draft_i (or the teacher's); conf_i = proj · [H_i ; e_i] + b (fp32; σ of it is vLLM's confidence)
rms_w(x) = bf16(bf16(x · rsqrt(mean x² + eps)) · w) (vLLM's rms_norm kernel), eps 1e-12. GEMMs fp32 (TF32 off).
RoPE in fp32 (vLLM: a bf16 cos / sin cache) — the drafter's numerics are free; the engine keeps this convention.
Weights: bf16 (the checkpoint: the official drafter) or the 4-bit file (tools/draft_q4.py, dequantized exactly).
Library: Draft(W, embed, head, k_fp8, v_fp8).ctx(slot, taps, pos) / .chain(slot, P, last, teacher)."""
import json
import math
import os
import sys

import torch

H, NL, NQ, NKV, HD, INTER, BLOCK, RANK, V = 8192, 5, 64, 8, 128, 16384, 8, 256, 262144
WINDOW, MASK, EPS, THETA = 32768, 4, 1e-12, 1e6
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from draft_q4 import dequant  # noqa: E402


def load(path, q4, device="cuda"):
    """the drafter's tensors {name: fp32} — the checkpoint's bf16 (q4 False) or the 4-bit file's dequantized values"""
    from safetensors import safe_open
    W = {}
    with safe_open(os.path.join(path, "model.safetensors"), "pt", device=device) as f:
        keys = list(f.keys())
        for k in keys:
            if k.endswith("_scale") or k.endswith("_scale_2"):
                continue
            t = f.get_tensor(k)
            if q4 and t.dtype == torch.uint8:
                W[k] = dequant(t, f.get_tensor(k + "_scale"), f.get_tensor(k + "_scale_2").float())
            else:
                W[k] = t.float()
    return W


def rbf(x):
    return x.bfloat16().float()


def rms(x, w):
    r = torch.rsqrt((x * x).mean(-1, keepdim=True) + EPS)
    return rbf(rbf(x * r) * w.float())


INV = torch.tensor([1.0 / THETA ** (2 * i / 128.0) for i in range(64)], dtype=torch.float64).float()


def rope(x, pos):
    """neox on [T, heads, 128] fp32 values, pos [T] → fp32 (rounded by the caller)"""
    ang = pos.float()[:, None] * INV.to(x.device)[None, :]
    c, s = ang.cos()[:, None, :], ang.sin()[:, None, :]
    x1, x2 = x[..., :64], x[..., 64:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], -1)


def e4m3(x):
    return x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()


class Draft:
    def __init__(self, W, embed, head, k_fp8=True, v_fp8=False, pv_bf16=True):
        """W: load()'s tensors; embed: bf16 [V, H] (the target's input embedding); head: fp32 [V, H] (its lm head)"""
        torch.backends.cuda.matmul.allow_tf32 = False
        self.W, self.embed, self.head, self.kf8, self.vf8, self.pv16 = W, embed, head, k_fp8, v_fp8, pv_bf16
        self.kmax = self.vmax = 0.0  # the context rows' largest |k|, |v| before rounding
        self.L = []
        for l in range(NL):
            p = f"layers.{l}."
            g = lambda n: W[p + n]  # noqa: E731
            self.L.append(dict(
                qkv=torch.cat([g("self_attn.q_proj.weight"), g("self_attn.k_proj.weight"), g("self_attn.v_proj.weight")]),
                kv=torch.cat([g("self_attn.k_proj.weight"), g("self_attn.v_proj.weight")]),
                o=g("self_attn.o_proj.weight"), gu=torch.cat([g("mlp.gate_proj.weight"), g("mlp.up_proj.weight")]),
                down=g("mlp.down_proj.weight"), in_ln=g("input_layernorm.weight"),
                post_ln=g("post_attention_layernorm.weight"), qn=g("self_attn.q_norm.weight"),
                kn=g("self_attn.k_norm.weight")))
            for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
                W.pop(p + f"self_attn.{n}.weight")
            for n in ("gate_proj", "up_proj", "down_proj"):
                W.pop(p + f"mlp.{n}.weight")
        self.K, self.V = {}, {}  # (slot, layer) → [positions, 8, 128] fp32 (the cache's values)

    def _k(self, x):
        return e4m3(x) if self.kf8 else rbf(x)

    def _v(self, x):
        return e4m3(x) if self.vf8 else rbf(x)

    def _put(self, slot, l, p0, k, v):
        key, n = (slot, l), p0 + k.shape[0]
        if key not in self.K:
            self.K[key] = torch.zeros(0, NKV, HD, device=k.device)
            self.V[key] = torch.zeros(0, NKV, HD, device=k.device)
        if self.K[key].shape[0] < n:
            pad = n - self.K[key].shape[0]
            self.K[key] = torch.cat([self.K[key], torch.zeros(pad, NKV, HD, device=k.device)])
            self.V[key] = torch.cat([self.V[key], torch.zeros(pad, NKV, HD, device=k.device)])
        self.K[key][p0:n], self.V[key][p0:n] = k, v

    @torch.no_grad()
    def ctx(self, slot, taps, pos):
        """committed rows of one slot at consecutive positions pos[0] …: taps bf16 [M, 5 · 8192]"""
        pos = torch.as_tensor(pos, device=taps.device)
        f = rbf(taps.float() @ self.W["fc.weight"].T)
        n = rms(f, self.W["hidden_norm.weight"])
        for l in range(NL):
            L = self.L[l]
            kv = rbf(n @ L["kv"].T)
            k = rope(rms(kv[:, :NKV * HD].view(-1, NKV, HD), L["kn"]), pos)
            v = kv[:, NKV * HD:].view(-1, NKV, HD)
            self.kmax, self.vmax = max(self.kmax, float(k.abs().max())), max(self.vmax, float(v.abs().max()))
            k, v = self._k(k), self._v(v)
            self._put(slot, l, int(pos[0]), k, v)

    @torch.no_grad()
    def block(self, slot, P, last):
        """the 5 layers on the block at anchor P → H [8, H] (bf16 values)"""
        dev = self.head.device
        x = torch.cat([self.embed[last][None].float(), self.embed[MASK][None].float().expand(BLOCK - 1, H)])
        pos = torch.arange(P, P + BLOCK, device=dev)
        res, part = x, None
        for l in range(NL):
            L = self.L[l]
            if l:
                res = rbf(res + part)
            h = rms(res, L["in_ln"])
            qkv = rbf(h @ L["qkv"].T)
            q = rbf(rope(rms(qkv[:, :NQ * HD].view(BLOCK, NQ, HD), L["qn"]), pos))
            k = self._k(rope(rms(qkv[:, NQ * HD:(NQ + NKV) * HD].view(BLOCK, NKV, HD), L["kn"]), pos))
            v = self._v(qkv[:, (NQ + NKV) * HD:].view(BLOCK, NKV, HD))
            self._put(slot, l, P, k, v)
            lo = max(0, P - WINDOW + 1)
            K, Vv = self.K[(slot, l)][lo:P + BLOCK], self.V[(slot, l)][lo:P + BLOCK]
            kp = torch.arange(lo, P + BLOCK, device=dev)
            ok = (kp[None, :] <= pos[:, None]) & (kp[None, :] >= pos[:, None] - WINDOW + 1)  # [8, n] causal, window
            Kq, Vq = K.repeat_interleave(NQ // NKV, 1), Vv.repeat_interleave(NQ // NKV, 1)
            s = torch.einsum("qhd,khd->hqk", q, Kq) * (HD ** -0.5)
            s = s.masked_fill(~ok[None], float("-inf"))
            if self.pv16:  # FlashAttention: P = exp(s − max) rounded to bf16 for P·V, the sum of the fp32 P divides
                pr = torch.exp(s - s.amax(-1, keepdim=True))
                o = torch.einsum("hqk,khd->qhd", rbf(pr), Vq) / pr.sum(-1).transpose(0, 1)[..., None]
            else:
                o = torch.einsum("hqk,khd->qhd", torch.softmax(s, -1), Vq)
            o = rbf(o.reshape(BLOCK, NQ * HD))
            res = rbf(res + rbf(o @ L["o"].T))
            h = rms(res, L["post_ln"])
            gu = rbf(h @ L["gu"].T)
            g, u = gu[:, :INTER], gu[:, INTER:]
            part = rbf(rbf(g / (1 + torch.exp(-g)) * u) @ L["down"].T)
        return rms(rbf(res + part), self.W["norm.weight"])

    @torch.no_grad()
    def chain(self, slot, P, last, teacher=None):
        """drafts at anchor P after `last` → (drafts [8], z [8, V] fp32 of bf16 values, H [8, H], conf [8]); teacher:
        the previous tokens of steps 1 … 7 taken from this list instead of the argmax"""
        Hh = self.block(slot, P, last)
        base = Hh @ self.head.T  # [8, V] fp32
        w1, w2 = self.W["markov_head.markov_w1.weight"], self.W["markov_head.markov_w2.weight"]
        cw, cb = self.W["confidence_head.proj.weight"][0], self.W["confidence_head.proj.bias"][0]
        prev, drafts, zs, conf = last, [], [], []
        for i in range(BLOCK):
            e = rbf(w1[prev])
            z = rbf(rbf(base[i]) + rbf(e @ w2.T))
            zs.append(z)
            conf.append(float(torch.dot(cw, torch.cat([Hh[i], e])) + cb))
            d = int(torch.argmax(z))
            drafts.append(d)
            prev = teacher[i] if teacher is not None else d
        return drafts, torch.stack(zs), Hh, conf


if __name__ == "__main__":
    print(__doc__)
    print(json.dumps({"H": H, "layers": NL, "block": BLOCK}))
    _ = math
