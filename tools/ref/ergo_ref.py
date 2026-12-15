#!/usr/bin/env python3
"""ergo_ref.py — reference forward of Ergo (Amazon-FMR/Ergo) on the HBP EXL3 pack: the answer key of the correctness gate.

Numerics: the model maker's serving code, vLLM b338d208 vllm/models/ergo/nvidia/ (docs/model.md: its rounding places),
run on the structure of transformers v5.26.0 (tag commit 29794f6f) models/ergo/modeling_ergo.py (git blob bc65667a,
cross-check). transformers' modules run as they are where the two agree — ErgoDecoderLayer.forward, ErgoMoE.forward,
ErgoSharedExpert / ErgoMLP (up, relu2, down), ErgoRMSNorm (input / post / ffn / final norms), ErgoExpertNorm,
ErgoRotaryEmbedding (angles in fp64 → fp32 cos / sin: transformers' form, taken on purpose, model.md), the router's
ErgoLinearWithFP32Output. vLLM's form is put in where they differ (model.md "Where vLLM, transformers and SGLang differ"):
  a. ErgoAttention.forward → attn_forward(): q / k RMSNorm (x · (rstd · w)) and rope in fp32, ONE bf16 rounding
     (vLLM fused_qknorm_rope_kernel.cu; transformers rounds after the norm and again after rope).
  b. ErgoTopkRouter → Router: weights fp32, never rounded to bf16 — w_k = s_k · (fp32(2√2) / Σ s), Σ an fp32 chain in
     slot order (topk_softmax_kernels.cu); slots in pick order = descending sigmoid + bias, ties to the lower id.
  c. ErgoResidualGate → VResidual: vLLM's coefficients, made once in fp32 (nvidia/norm.py ErgoResidual):
     c_b = σ(s), c_r = √(1 − σ²) for s < 1, else σ·√(2e^−s + e^−2s); h = c_b·A + c_r·h.
  d. the shared expert's output norm → VSharedNorm: bf16(x / √(Σx²/H + eps) · w) (ops/norm.py residual_norm).
  e. the routed combine (post_expert_norm.py finalize): z_k = bf16(rms_norm32(o_k) · scale[e_k]), acc = fma(z_k, w_k,
     acc) over the slots in order (Triton contracts acc += z·w; emulated as fp64 product + add, one rounding to fp32),
     routed = bf16(acc).
And three things neither code fixes:
  1. Every EXL3 linear (attention wqkv / wo, shared up / down, layer 0's dense up / down, the routed experts, the head):
     W' [in, out] fp16 decoded by exllamav3 v1.7.0's reconstruct kernel (mul1 codebook), checked bit for bit against
     tools/ref/exl3_ref.py wprime() at start; y = H128(xh @ W') · 2^-3.5 · svh, xh = fp16(H128(x · suh) · 2^-3.5)
     (exl3_ref.linear: what the engine's EXL3 kernels compute), fp32 accumulation, rounded once to bf16 where the bf16
     projection rounds (the head: fp32 logits).
  2. Attention (a backend choice in both): flash form — scores fp32 from bf16 q · k (exact products, fp32 sums) ×
     128^-½, causal, sliding layers key distance < 512, softmax max and sum in fp32, P = exp(s − m) rounded to bf16 for
     P·V (fp32 sums), ÷ l, one rounding to bf16.
  3. The KV cache: every position kept in bf16 (K after norm + rope, V) on every layer — the engine's FP8 global-layer
     KV is the gate's tolerance, not the reference's.
Other fp32 expressions are written as plain ops (a compiler may contract some into FMAs: last fp32 bits only).
Rounding points of a layer (h: the fp32 residual stream; bf16(·): one rounding):
  x  = bf16(rms_norm32(h) · w_attention_norm)
  qkv = bf16(EXL3 wqkv x) → q 64 · k 8 · v 8 heads of 128 (columns q 0–8191 | k 8192–9215 | v 9216–10239)
  q, k = bf16(rope(x · (rsqrt(Σx²/128 + eps) · w))) per head, fp32 inside; rope only on sliding layers (l % 4 ≠ 3):
    θ 1e6, pairs (2i, 2i+1): (a·c − b·s, a·s + b·c); full layers 3, 7, …, 63: no rope, no qk scale
  o = bf16(attention) · a = bf16(EXL3 wo o) · A = rms_norm32(a) · w_post_attention_norm (fp32, kept) · h1 = c_b·A + c_r·h
  x2 = bf16(rms_norm32(h1) · w_ffn_norm)
  MoE (layers 1–63): logits = fp32(x2 · bf16(gate_kernel)); s = σ(logits); top-8 of s + router_bias; w (b. above)
    expert e: u = bf16(EXL3 up x2); a = bf16(relu(u)²); y = bf16(EXL3 down a); routed (e. above)
    shared = bf16(EXL3 shared_down bf16(relu(bf16(EXL3 shared_up x2))²)) → d. above; m = bf16(routed + shared)
  dense (layer 0): m = bf16(EXL3 down bf16(relu(bf16(EXL3 up x2))²)), no output norm
  M = rms_norm32(m) · w_post_ffn_norm (fp32); h2 = c_b'·M + c_r'·h1
  embedding: tok_embeddings F32 rows as stored (no scale) · final: n = rms_norm32(h) · w_norm (fp32); logits = EXL3
  head on bf16(n), fp32.

  python3 ergo_ref.py --model /models/Ergo-EXL3-3.08bpw --prompts /work/ref/prompts.json --out /work/ref
      [--names code,reason,tools,long] [--decode 16] [--routing /work/ref/routing_rows.json] [--compare <dir>]
      [--layers N] [--kv fp8|fp8s (--kv-fp8 = --kv fp8)] [--kv2 <forms>] [--kl [--kvstat]] [--no-dump]
--kv: the 16 full layers' K (bf16 after norm) and V (bf16) stored in a KV form and every key read back from it (the
row's own too); the sliding layers stay bf16; dumps <name>-<form>kv.safetensors. Forms (KV_FORMS): fp8 = the engine's
(e4m3, scale 1.0, RNE saturating at ±448, kernels/attn/attn.cu prep_k fp8x4); fp8s = e4m3 with a scale per token and
KV head (fp32 absmax/448, RNE saturating after scaling, read back bf16(code·scale)); p32 = no KV change, the attention
keeps P in fp32 for P·V (the KL noise floor against the bf16-P form). --kv2: each prompt once more in each
of these forms (prefill + decode, no dumps). --kvstat: the full layers' K / V magnitudes of the bf16 runs (absmax,
values over 448, the largest token-heads, positions 0–3) into the json. --kl: each prompt also with bf16 KV (no dump);
<out>/<kv>kv-kl.json gets, per form, KL(bf16 KV ‖ form) of the fp32 logits at every prompt position (mean / p99 / max,
top-1 agreement) per prompt and overall, and the greedy tokens' agreement with <name>.safetensors; the bf16 run's top-8
ids are checked against <name>.safetensors.
Sequences run one at a time (each its own shapes: a sequence's bits do not depend on what else is in the run); the
layers are streamed (one layer's experts decoded at a time, ≤ 256 × 128 MiB of W'); the non-expert EXL3 tensors stay
resident (trellis) for the greedy decode, the experts are read again per step. --layers N: the first N layers only
(a pilot of every path; the logits are not the model's).

Writes <out>/<name>.safetensors per prompt — rows = pos_sel (T ≤ 64: all; T ≤ 1024: every 16th and the last 32; else
every 64th and the last 32):
  ids [T] int32 · pos_sel [P] int32 · embed [P, H] fp32 (the stream into layer 0) · per layer lNN.:
    attn [P, H] fp32 (after post_attention_layernorm) · ids [T, 8] int16 (top-8 in slot = pick order) · w [T, 8] fp32
    (the routing weights, slot order) · routed [P, H] bf16 · shared [P, H] bf16 (after its norm) — or for layer 0: mlp
    [P, H] bf16 (dense output) · out [P, H] fp32 (the stream after the layer = the input of the next)
  norm [8, H] fp32 · logits [8, V] fp32 (the last 8 positions) · top_ids / top_vals [T, 8] (every position)
  greedy [D+1] int32 (the prompt's argmax, then D decode steps, EOS not special) · dec.h [D, H] fp32 (the stream after
  the last layer at each fed token) · dec.top_ids / dec.top_vals [D, 16] · dec.ids [D, 64, 8] int16 (routes; layer 0 −1)
--routing: the rows run with the prompts (no dumps); <out>/routing.json holds the EP statistics (rank = e // 64) of
windows of 1, 8, 32 consecutive positions and 4 rows × 8 (c4 verify), positions ≥ 64 (past the system prompt).
<out>/timings.json: seconds per layer, per decode step, and the fp16 range of every EXL3 input rotation (max |xh|,
values that would overflow)."""
import argparse
import hashlib
import json
import os
import resource
import sys
import time
import types
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exl3_ref as X  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
torch.set_float32_matmul_precision("highest")
torch.use_deterministic_algorithms(True, warn_only=True)
F32, BF, F16 = torch.float32, torch.bfloat16, torch.float16
DEV = torch.device("cuda")
KINDS = ("wqkv", "wo", "sh_up", "sh_down", "d_up", "d_down", "e_up", "e_down", "head")
TF_COMMIT, TF_BLOB = "29794f6f32e02c53c7ef47e0435fe51e5dd569cb", "bc65667ad25f736cf19145f6bb70e0e42faf0691"


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


class S:
    """What the hooks write to: tap (dict, the current prompt's dump) at rows sel; route (dict L → ids) for routing rows
    and decode steps"""
    tap = None
    sel = None
    route = None
    xh_max = None   # [65, kinds] fp32 on the GPU: max |H(x·suh)·2^-3.5| per layer (64 = head) and linear kind
    xh_inf = None   # [65, kinds] int64: values that overflow fp16
    t_exp = 0.0     # seconds reading + decoding routed experts
    kv = "bf16"     # the KV form of the sequence being run (full layers: KV_FORMS; sliding layers always bf16)
    kvstat = None   # --kvstat: list the full layers' K / V magnitudes are appended to (the bf16 runs' prefill)
    seqname = ""


# ---------------------------------------------------------------------------------------------------- the pack
class Pack:
    """The HBP EXL3 pack (ergoq-1): top.safetensors, layer-NNN.safetensors. Tensors read with pread into fresh memory
    and their file pages dropped (no mmap: on GB10 the GPU takes system memory)."""
    DT = {"BF16": BF, "F16": F16, "F32": F32, "I16": torch.int16, "I32": torch.int32}

    def __init__(self, d):
        self.d, self.hdr = d, {}

    @staticmethod
    def file_of(name):
        return f"layer-{int(name.split('.')[1]):03d}.safetensors" if name.startswith("layers.") else "top.safetensors"

    def _h(self, f):
        if f not in self.hdr:
            fd = os.open(os.path.join(self.d, f), os.O_RDONLY)
            n = int.from_bytes(os.pread(fd, 8, 0), "little")
            h = json.loads(os.pread(fd, n, 8))
            h.pop("__metadata__", None)
            self.hdr[f] = (fd, h, 8 + n)
        return self.hdr[f]

    def has(self, name):
        return name in self._h(self.file_of(name))[1]

    @staticmethod
    def _read(fd, off, size):
        buf = bytearray(size)
        mv, done = memoryview(buf), 0
        while done < size:
            k = os.preadv(fd, [mv[done:]], off + done)
            if k <= 0:
                raise IOError(f"short read at {off + done}")
            done += k
        os.posix_fadvise(fd, off, size, os.POSIX_FADV_DONTNEED)
        return buf

    def get(self, name, dev=DEV):
        fd, h, base = self._h(self.file_of(name))
        m = h[name]
        a, b = m["data_offsets"]
        t = torch.frombuffer(self._read(fd, base + a, b - a), dtype=self.DT[m["dtype"]]).reshape(m["shape"])
        return t.to(dev) if dev != "cpu" else t.clone()

    def rows(self, name, idx):
        """rows idx of a 2-D F32 tensor (the embedding), fp32 on the GPU"""
        fd, h, base = self._h(self.file_of(name))
        m = h[name]
        assert m["dtype"] == "F32"
        width = m["shape"][1]
        out = torch.empty(len(idx), width, dtype=F32)
        for i, r in enumerate(idx):
            out[i] = torch.frombuffer(self._read(fd, base + m["data_offsets"][0] + int(r) * width * 4, width * 4),
                                      dtype=F32)
        return out.to(DEV)

    def quad(self, p, dev=DEV):
        """EXL3 linear p: trellis I16 [in/16, out/16, 16K], suh F16 [in], svh F16 [out]; the codebook must be mul1"""
        assert not self.has(p + ".mcg"), p
        m = int(self.get(p + ".mul1", "cpu")) & 0xFFFFFFFF
        assert m == X.MUL1, f"{p}: codebook {m:#x} is not mul1"
        return {"trellis": self.get(p + ".trellis", dev), "suh": self.get(p + ".suh", dev), "svh": self.get(p + ".svh", dev)}


# ---------------------------------------------------------------------------------------------------- EXL3
EXT = None
POOL = ThreadPoolExecutor(8)  # expert reads (pread releases the GIL)


HALF_EXT = {}  # half-integer K: whether the image's exllamav3 reconstruct takes it (b1adc573 bits_from_K: float K)


def decode_wp(trellis):
    """exllamav3's reconstruct kernel: trellis → W' fp16 [in, out] (mul1 codebook, the rotated basis). Half-integer K
    (the ergoq-2 pack's 2.5 / 3.5 experts): the same kernel when the image's exllamav3 has the half-integer rates
    (quant/bits_k.cuh, float K), else exl3_ref.wprime (bit-exact; check_decoders compares the two where both exist)"""
    kt, nt, w16 = trellis.shape
    K = X.tile_k(w16)
    w = torch.empty(kt * 16, nt * 16, dtype=F16, device=trellis.device)
    if K != int(K):
        if HALF_EXT.get("ok") is None:
            try:
                EXT.reconstruct(w, trellis.contiguous(), K, False, True)
                HALF_EXT["ok"] = True
                return w
            except (RuntimeError, TypeError) as ex:
                HALF_EXT["ok"] = False
                log(f"[exl3] exllamav3 reconstruct has no half-integer K ({type(ex).__name__}): exl3_ref.wprime decodes "
                    f"the K {K} trellises")
        if not HALF_EXT["ok"]:
            if str(trellis.device) not in HALF_EXT:
                HALF_EXT[str(trellis.device)] = X.mul1_lut(trellis.device)
            return X.wprime(trellis, HALF_EXT[str(trellis.device)])
    EXT.reconstruct(w, trellis.contiguous(), K, False, True)
    return w


def rot_in(x, suh, kind, L):
    """xh = fp16(H128(fp32(x) · suh) · 2^-3.5) (exl3_ref.rotate_in), noting the fp16 range"""
    r = X.fwht(x.float() * suh.float()) * X.HAD_SCALE
    k = KINDS.index(kind)
    S.xh_max[L, k] = torch.maximum(S.xh_max[L, k], r.abs().amax())
    xh = r.to(F16)
    S.xh_inf[L, k] += torch.isinf(xh).sum()
    return xh


def rot_out(y, svh):
    """y fp32 [rows, out] (xh @ W') → H128(y) · 2^-3.5 · svh, fp32"""
    return X.fwht(y) * X.HAD_SCALE * svh.float()


def exl3_apply(x, wp, suh, svh, kind, L):
    """x [.., in] → fp32 [.., out] (exl3_ref.linear with W' from exllamav3), rows in chunks of ≤ 2^27 fp32 values"""
    shp = x.shape
    x2 = x.reshape(-1, shp[-1])
    n = x2.shape[0]
    out = torch.empty(n, wp.shape[1], dtype=F32, device=x.device)
    ch = max(1, (1 << 27) // max(wp.shape[0], wp.shape[1]))
    for a in range(0, n, ch):
        b = min(n, a + ch)
        out[a:b] = rot_out(torch.mm(rot_in(x2[a:b], suh, kind, L), wp, out_dtype=F32), svh)
    return out.view(*shp[:-1], wp.shape[1])


class Exl3Linear(nn.Module):
    """A bf16 nn.Linear's place: bf16 x → bf16(EXL3 linear) (one rounding). W' decoded on first use, kept until
    release(); `weight` only carries the branch dtype (modeling_ergo reads o_proj.weight.dtype)."""

    def __init__(self, q, kind, L):
        super().__init__()
        self.q, self.kind, self.L, self.wp = q, kind, L, None
        self.in_features, self.out_features = q["suh"].numel(), q["svh"].numel()
        self.register_buffer("weight", torch.empty(0, dtype=BF, device=DEV), persistent=False)

    def w(self):
        if self.wp is None:
            self.wp = decode_wp(self.q["trellis"])
        return self.wp

    def release(self):
        self.wp = None

    def forward(self, x):
        return exl3_apply(x, self.w(), self.q["suh"], self.q["svh"], self.kind, self.L).to(x.dtype)


class Router(nn.Module):
    """ErgoTopkRouter in vLLM's form (topk_softmax_kernels.cu, sigmoid + bias, renormalize): logits by transformers'
    ErgoLinearWithFP32Output (bf16 x · bf16(weight) → fp32, as vLLM's GateLinear on GB10), s = sigmoid fp32, the 8 picks
    in order of s + bias (descending, ties to the lower id) = the slot order, Σ s an fp32 chain in slot order from 0,
    w_k = s_k · (fp32(scale) / Σ) (Σ ≤ 0 → 1), fp32 — no bf16 rounding, no 1e-20 (transformers' form)."""

    def __init__(self, cfg, ME, L, gate_kernel, bias):
        super().__init__()
        with torch.device("meta"):
            self.linear = ME.ErgoLinearWithFP32Output(cfg.hidden_size, cfg.num_experts, dtype=F32)
        self.linear.weight = nn.Parameter(gate_kernel.t().float().contiguous(), requires_grad=False)
        self.register_buffer("e_score_correction_bias", bias, persistent=False)
        self.top_k, self.scale, self.L = cfg.num_experts_per_tok, cfg.moe_routed_scaling_factor, L

    def forward(self, hidden_states):
        hidden_states = hidden_states.reshape(-1, self.linear.in_features)
        logits = self.linear(hidden_states)
        scores = logits.sigmoid()
        key = scores + self.e_score_correction_bias
        ids = torch.sort(key, dim=-1, descending=True, stable=True).indices[:, :self.top_k]
        w = scores.gather(1, ids)
        tot = w[:, 0:1]
        for j in range(1, self.top_k):
            tot = tot + w[:, j:j + 1]
        tot = torch.where(tot > 0, tot, torch.ones_like(tot))
        w = w * (torch.full_like(tot, self.scale) / tot)
        if S.tap is not None:
            S.tap[f"l{self.L:02d}.ids"] = ids.to(torch.int16).cpu()
            S.tap[f"l{self.L:02d}.w"] = w.cpu()
        if S.route is not None:
            S.route[self.L] = ids.to(torch.int16)
        return logits, w, ids


class RoutedExl3(nn.Module):
    """ErgoExperts with EXL3 experts and vLLM's finalize (post_expert_norm.py, round_routes): per expert u = bf16(up x),
    a = relu2(u) (bf16), o = bf16(down a); z = bf16(rms_norm32(o) · scale[e]) (ErgoExpertNorm: x · rstd, then · w);
    acc = fma(z_k, w_k, acc) over the slots in slot order from 0, → bf16. The EXL3 rotations run over all routes of a
    call at once (row-wise ops: the same bits as per expert); the GEMMs per expert. W' of the experts used stays until
    release()."""

    def __init__(self, cfg, ME, ACT, pk, L, nscale):
        super().__init__()
        with torch.device("meta"):
            self.post_expert_norm = ME.ErgoExpertNorm(cfg)
        self.post_expert_norm.weight = nn.Parameter(nscale, requires_grad=False)
        self.act_fn = ACT["relu2"]
        self.pk, self.L, self.E, self.cache = pk, L, cfg.num_experts, {}

    def _read(self, e):
        """expert e's up and down EXL3 tensors, read on the host (runs in the reader threads)"""
        p = f"layers.{self.L}.feed_forward."
        return [self.pk.quad(f"{p}{part}.{e}", "cpu") for part in ("up_proj", "down_proj")]

    def load(self, es):
        """W' of experts es (those not held yet): read in 8 threads, decoded on the GPU in id order"""
        miss = [e for e in es if e not in self.cache]
        if not miss:
            return
        t0 = time.time()
        for e, qs in zip(miss, POOL.map(self._read, miss)):
            self.cache[e] = [(decode_wp(q["trellis"].to(DEV)), q["suh"].to(DEV), q["svh"].to(DEV)) for q in qs]
        torch.cuda.synchronize()
        S.t_exp += time.time() - t0

    def release(self):
        self.cache.clear()

    def _proj(self, xr, seg, j, kind):
        """routes xr [R, in] (grouped by expert, seg = [(e, start, end)]) through each one's projection j → fp32"""
        suh = torch.cat([self.cache[e][j][1].expand(b - a, -1) for e, a, b in seg])
        svh = torch.cat([self.cache[e][j][2].expand(b - a, -1) for e, a, b in seg])
        xh = rot_in(xr, suh, kind, self.L)
        y = torch.empty(xr.shape[0], self.cache[seg[0][0]][j][0].shape[1], dtype=F32, device=xr.device)
        for e, a, b in seg:
            y[a:b] = torch.mm(xh[a:b], self.cache[e][j][0], out_dtype=F32)
        return rot_out(y, svh)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        N, k = top_k_index.shape
        H = hidden_states.shape[-1]
        flat = top_k_index.reshape(-1)
        order = torch.argsort(flat, stable=True)
        es, counts = torch.unique_consecutive(flat[order], return_counts=True)
        proj = hidden_states.new_zeros(N, k, H)
        es, counts = es.tolist(), counts.tolist()
        self.load(es)
        groups, cur, rows, start = [], [], 0, 0
        for e, c in zip(es, counts):
            cur.append((e, start, start + c))
            start += c
            rows += c
            if rows >= 8192:
                groups.append(cur)
                cur, rows = [], 0
        if cur:
            groups.append(cur)
        for seg in groups:
            a0, b0 = seg[0][1], seg[-1][2]
            o = order[a0:b0]
            tok, slot = o // k, o % k
            loc = [(e, a - a0, b - a0) for e, a, b in seg]
            u = self._proj(hidden_states[tok], loc, 0, "e_up").to(hidden_states.dtype)
            y = self._proj(self.act_fn(u), loc, 1, "e_down").to(hidden_states.dtype)
            proj[tok, slot] = y
        proj = self.post_expert_norm(proj.view(N * k, H), flat.clamp(max=self.E - 1)).view(N, k, H)
        acc = torch.zeros(N, H, dtype=F32, device=proj.device)
        for j in range(k):  # fma(z, w, acc): the fp64 product is exact, the fp64 sum then rounds to fp32
            acc = (proj[:, j].double() * top_k_weights[:, j:j + 1].double() + acc.double()).float()
        out = acc.to(hidden_states.dtype)
        if S.tap is not None:
            S.tap[f"l{self.L:02d}.routed"] = out[S.sel].cpu()
        return out


# ---------------------------------------------------------------------------------------------------- attention
def ref_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, sliding_window=None, **kw):
    """query [1, 64, Tq, 128], key / value [1, 8, Tk, 128] bf16 (keys at positions 0 … Tk−1); position_ids of the
    query rows from the decoder layer's kwargs. → [1, Tq, 64, 128] bf16 (head h reads KV head h // 8)."""
    pos = kw["position_ids"].reshape(-1)
    _, NH, Tq, D = query.shape
    NKV, Tk = key.shape[1], key.shape[2]
    G = NH // NKV
    kpos = torch.arange(Tk, device=query.device)
    kf, vf = key[0].float(), value[0].float()
    out = torch.empty(Tq, NH, D, dtype=query.dtype, device=query.device)
    for a in range(0, Tq, 256):
        b = min(Tq, a + 256)
        t, pq = b - a, pos[a:b]
        hi = int(pq[-1]) + 1
        lo = max(0, int(pq[0]) - sliding_window + 1) if sliding_window else 0
        q = query[0, :, a:b].float().reshape(NKV, G * t, D)
        s = (torch.bmm(q, kf[:, lo:hi].transpose(1, 2)) * scaling).view(NKV, G, t, hi - lo)
        dist = pq[:, None] - kpos[None, lo:hi]
        ok = dist >= 0
        if sliding_window:
            ok = ok & (dist < sliding_window)
        s = s.masked_fill(~ok, float("-inf"))
        m = s.amax(-1, keepdim=True)
        e = torch.exp(s - m)
        l_ = e.sum(-1, keepdim=True)
        p = e if S.kv == "p32" else e.to(BF).float()  # --kv p32: P kept fp32 for P·V (the noise-floor arm)
        o = torch.bmm(p.view(NKV, G * t, hi - lo), vf[:, lo:hi]).view(NKV, G, t, D)
        out[a:b] = (o / l_).to(query.dtype).permute(2, 0, 1, 3).reshape(t, NH, D)
    return out.unsqueeze(0), None


def qk_norm_rope(x, norm, pe):
    """vLLM fused_qknorm_rope_kernel.cu: per head x · (rsqrt(Σx²/128 + eps) · w) in fp32, then (sliding layers) rope on
    pairs (2i, 2i+1) in fp32 with the fp32 cos / sin of transformers' fp64 angles, ONE rounding to x's dtype (bf16).
    x [B, T, heads, 128] bf16; pe (cos, sin) [B, T, 128] (each value twice, repeat_interleave) or None."""
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).sum(-1, keepdim=True) / xf.shape[-1] + norm.eps)
    y = xf * (rstd * norm.weight.float())
    if pe is not None:
        cos, sin = pe
        c, s = cos[:, :, None, 0::2], sin[:, :, None, 0::2]
        a, b = y[..., 0::2], y[..., 1::2]
        y = torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2)
    return y.to(x.dtype)


def e4m3(x):
    """--kv-fp8: a full layer's cached K / V as the engine stores them (kernels/attn/attn.cu prep_k fp8x4): the bf16
    value → e4m3 RNE saturating (±448), scale 1.0, read back exactly (e4m3 ⊂ bf16)"""
    return x.float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(x.dtype)


def fp8s_kv(x):
    """--kv fp8s (a candidate): e4m3 with one scale per (token, KV head) = fp32(absmax / 448); code = e4m3(x / scale)
    RNE saturating; read back bf16(code · scale). x [B, kv heads, T, 128] bf16."""
    xf = x.float()
    s = xf.abs().amax(-1, keepdim=True) / 448.0
    live = s > 0
    y = torch.where(live, xf / torch.where(live, s, torch.ones_like(s)), torch.zeros_like(xf))
    return (y.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * s).to(x.dtype)


KV_FORMS = {"fp8": (e4m3, e4m3), "fp8s": (fp8s_kv, fp8s_kv)}  # (K, V) of the full layers


def attn_forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
    """ErgoAttention.forward line by line, with vLLM's q / k (qk_norm_rope: one rounding) and ref_attention"""
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    qkv_states = self.qkv_proj(hidden_states).view(hidden_shape)
    num_kv_heads = self.config.num_key_value_heads
    query_states, key_states, value_states = qkv_states.split(
        (self.config.num_attention_heads, num_kv_heads, num_kv_heads), dim=-2)
    query_states = qk_norm_rope(query_states, self.q_norm, position_embeddings).transpose(1, 2)
    key_states = qk_norm_rope(key_states, self.k_norm, position_embeddings).transpose(1, 2)
    value_states = value_states.transpose(1, 2)
    assert self.qk_scale is None
    if S.kvstat is not None and self.sliding_window is None:  # the full layer's K / V magnitudes before any KV form
        ka, va = key_states[0].float().abs(), value_states[0].float().abs()
        S.kvstat.append({"L": self.layer_idx, "seq": S.seqname, "k": ka.amax(-1).cpu(), "v": va.amax(-1).cpu(),
                         "k448": int((ka > 448).sum()), "v448": int((va > 448).sum())})
    if S.kv in KV_FORMS and self.sliding_window is None:
        fk, fv = KV_FORMS[S.kv]
        key_states, value_states = fk(key_states), fv(value_states)
    if cache is not None:
        key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)
    attn_output, _ = ref_attention(self, query_states, key_states, value_states, attention_mask, dropout=0.0,
                                   scaling=self.scaling, sliding_window=self.sliding_window, **kwargs)
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    return self.o_proj(attn_output), None


class VResidual(nn.Module):
    """ErgoResidualGate's place, vLLM's coefficients (nvidia/norm.py ErgoResidual, made once in fp32):
    c_b = σ(s), c_r = √(1 − σ²) (s < 1) or σ·√(2e^−s + e^−2s); forward = c_b · branch + c_r · residual"""

    def __init__(self, scale):
        super().__init__()
        s = scale.float()
        sg = torch.sigmoid(s)
        self.register_buffer("cb", sg, persistent=False)
        self.register_buffer("cr", torch.where(s < 1.0, torch.sqrt(1.0 - sg * sg),
                                               sg * torch.sqrt(2.0 * torch.exp(-s) + torch.exp(-2.0 * s))),
                             persistent=False)

    def forward(self, hidden_states, residual):
        return self.cb * hidden_states + self.cr * residual


class VSharedNorm(nn.Module):
    """The shared expert's output norm in vLLM's boundary form (ops/norm.py): bf16(x / √(Σx²/H + eps) · w)"""

    def __init__(self, w, eps):
        super().__init__()
        self.register_buffer("weight", w, persistent=False)
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        rms = torch.sqrt(xf.pow(2).sum(-1, keepdim=True) / xf.shape[-1] + self.eps)
        return (xf / rms * self.weight.float()).to(x.dtype)


class KV:
    """The cache hook ErgoAttention calls: every position kept (no sliding eviction; the mask applies the window)"""

    def __init__(self):
        self.k, self.v = {}, {}

    def update(self, k, v, layer_idx, kwargs=None):
        if layer_idx in self.k:
            self.k[layer_idx] = torch.cat([self.k[layer_idx], k], 2)
            self.v[layer_idx] = torch.cat([self.v[layer_idx], v], 2)
        else:
            self.k[layer_idx], self.v[layer_idx] = k, v
        return self.k[layer_idx], self.v[layer_idx]


# ---------------------------------------------------------------------------------------------------- layers
def build_layer(cfg, ME, ACT, pk, L):
    """ErgoDecoderLayer L with the pack's tensors under transformers' names (conversion_mapping.py "ergo")"""
    p = f"layers.{L}."

    def setp(mod, name, t):
        setattr(mod, name, nn.Parameter(t, requires_grad=False))

    with torch.device("meta"):
        layer = ME.ErgoDecoderLayer(cfg, L)
    setp(layer.input_layernorm, "weight", pk.get(p + "attention_norm.weight"))
    setp(layer.post_attention_layernorm, "weight", pk.get(p + "post_attention_norm.weight"))
    setp(layer.pre_feedforward_layernorm, "weight", pk.get(p + "ffn_norm.weight"))
    setp(layer.post_feedforward_layernorm, "weight", pk.get(p + "post_ffn_norm.weight"))
    layer.attention_residual_gate = VResidual(pk.get(p + "post_attention_residual.scale"))
    layer.feedforward_residual_gate = VResidual(pk.get(p + "post_ffn_residual.scale"))
    att = layer.self_attn
    assert att.qk_scale is None
    att.forward = types.MethodType(attn_forward, att)
    att.qkv_proj = Exl3Linear(pk.quad(p + "attention.wqkv"), "wqkv", L)
    att.o_proj = Exl3Linear(pk.quad(p + "attention.wo"), "wo", L)
    setp(att.q_norm, "weight", pk.get(p + "attention.q_norm.weight"))
    setp(att.k_norm, "weight", pk.get(p + "attention.k_norm.weight"))
    sparse = cfg.mlp_layer_types[L] != "dense"
    mlp = layer.mlp
    if sparse:
        mlp.gate = Router(cfg, ME, L, pk.get(p + "feed_forward.gate_kernel"), pk.get(p + "feed_forward.router_bias"))
        mlp.experts = RoutedExl3(cfg, ME, ACT, pk, L, pk.get(p + "feed_forward.expert_output_norm.scale"))
        sh = mlp.shared_experts
        sh.up_proj = Exl3Linear(pk.quad(p + "feed_forward.shared_up_proj"), "sh_up", L)
        sh.down_proj = Exl3Linear(pk.quad(p + "feed_forward.shared_down_proj"), "sh_down", L)
        sh.norm = VSharedNorm(pk.get(p + "feed_forward.shared_expert_output_norm.scale"), cfg.rms_norm_eps)
    else:
        mlp.up_proj = Exl3Linear(pk.quad(p + "feed_forward.up"), "d_up", L)
        mlp.down_proj = Exl3Linear(pk.quad(p + "feed_forward.down"), "d_down", L)
    for n_, t in list(layer.named_parameters()) + list(layer.named_buffers()):
        assert t.device.type == "cuda", f"layer {L}: {n_} not loaded"
    layer.eval()

    def tap(key):
        def hook(mod, inp, out):
            if S.tap is not None:
                S.tap[f"l{L:02d}.{key}"] = out.reshape(-1, out.shape[-1])[S.sel].cpu()
        return hook

    layer.post_attention_layernorm.register_forward_hook(tap("attn"))
    if sparse:
        mlp.shared_experts.register_forward_hook(tap("shared"))
    else:
        mlp.register_forward_hook(tap("mlp"))
    return layer


def release(layer):
    for m in layer.modules():
        if isinstance(m, (Exl3Linear, RoutedExl3)):
            m.release()


def pos_sel(T):
    if T <= 64:
        return list(range(T))
    step = 16 if T <= 1024 else 64
    return sorted(set(range(0, T, step)) | set(range(max(0, T - 32), T)))


# ---------------------------------------------------------------------------------------------------- checks
def check_decoders(pk):
    """exllamav3's reconstruct against exl3_ref.wprime (mul1 LUT), bit for bit, one tensor of every width"""
    lut = X.mul1_lut(DEV)
    names = X.width_names(json.load(open(os.path.join(pk.d, "config.json"))))  # one of every width the pack has
    bad = 0
    for n_ in names:
        q = pk.quad(n_)
        a, b = decode_wp(q["trellis"]), X.wprime(q["trellis"], lut)
        diff = int((a.view(torch.int16) != b.view(torch.int16)).sum())
        bad += diff
        log(f"[exl3] {n_}: K {X.tile_k(q['trellis'].shape[-1])} [{a.shape[0]} → {a.shape[1]}] exllamav3 reconstruct "
            f"vs exl3_ref.wprime: {diff} of {a.numel()} differ")
    return bad


def routing_stats(routes, n_layers, t0=64, ranks=4, E=256):
    """routes: per row {L: ids [T, 8] int16}. For windows of w consecutive positions (from t0, whole windows only) and
    4 rows × 8 (the same window index in 4 rows): distinct experts D, under EP (rank = e // (E/ranks)) the rank with
    the most distinct experts (max) vs the mean D / ranks; means over every MoE layer and window."""
    per = E // ranks
    out = {"t0": t0, "ranks": ranks, "rows": len(routes), "windows": {}}
    for name, w, k in (("1", 1, 1), ("8", 8, 1), ("32", 32, 1), ("4x8", 8, 4)):
        D, MX, RT, per_layer = [], [], [], {}
        for L in range(1, n_layers):
            dl, rl = [], []
            for g in range(0, len(routes) - k + 1, k):
                arrs = []
                for r in range(g, g + k):
                    ids = routes[r][L].cpu().numpy()
                    nw = (ids.shape[0] - t0) // w
                    arrs.append(ids[t0:t0 + nw * w].reshape(nw, w * 8))
                nw = min(x.shape[0] for x in arrs)
                if nw == 0:
                    continue
                cat = np.concatenate([x[:nw] for x in arrs], 1)
                pres = np.zeros((nw, E), dtype=bool)
                pres[np.arange(nw)[:, None], cat.astype(np.int64)] = True
                d = pres.sum(1)
                mx = pres.reshape(nw, ranks, per).sum(2).max(1)
                D.append(d)
                MX.append(mx)
                RT.append(mx / (d / ranks))
                dl.append(d)
                rl.append(mx / (d / ranks))
            per_layer[L] = {"distinct": float(np.concatenate(dl).mean()), "max_over_mean": float(np.concatenate(rl).mean())}
        D, MX, RT = np.concatenate(D), np.concatenate(MX), np.concatenate(RT)
        out["windows"][name] = {
            "positions": w * k, "windows": int(D.size), "distinct": float(D.mean()), "max_rank": float(MX.mean()),
            "mean_rank": float(D.mean() / ranks), "max_over_mean": float(RT.mean()),
            "max_rank_p90": float(np.percentile(MX, 90)), "max_rank_max": int(MX.max()), "per_layer": per_layer}
    return out


def compare(out_dir, ref_dir, names):
    bad = 0
    for n_ in names:
        a, b = load_file(os.path.join(out_dir, f"{n_}.safetensors")), load_file(os.path.join(ref_dir, f"{n_}.safetensors"))
        if sorted(a) != sorted(b):
            log(f"[repro] {n_}: different keys")
            bad += 1
            continue
        diff = [k for k in a if a[k].dtype != b[k].dtype or a[k].shape != b[k].shape
                or not torch.equal(a[k].contiguous().view(torch.uint8), b[k].contiguous().view(torch.uint8))]
        log(f"[repro] {n_}: {len(a) - len(diff)} of {len(a)} tensors bit-identical" + (f" · differ: {diff[:8]}" if diff else ""))
        bad += len(diff)
    return bad


# ---------------------------------------------------------------------------------------------------- main
def main():
    global EXT
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--names", default="")
    ap.add_argument("--decode", type=int, default=16)
    ap.add_argument("--routing", default="", help="routing_rows.json (prompts.py --rows-out): EP statistics")
    ap.add_argument("--compare", default="", help="a dir of earlier dumps: every tensor must be bit-identical")
    ap.add_argument("--layers", type=int, default=0, help="first N layers only (a pilot)")
    ap.add_argument("--kv", default="bf16", choices=["bf16", "p32"] + list(KV_FORMS),
                    help="the full layers' KV form of the prompts (dumps <name>-<kv>kv.safetensors)")
    ap.add_argument("--kv-fp8", action="store_true", help="= --kv fp8")
    ap.add_argument("--kv2", default="", help="more KV forms (comma list), each prompt run again with each "
                    "(prefill + decode, no dumps)")
    ap.add_argument("--kvstat", action="store_true", help="with --kl: the full layers' K / V magnitudes of the bf16 "
                    "runs (absmax, values over 448, the largest tokens, the first positions) → the kl json")
    ap.add_argument("--kl", action="store_true", help="each prompt also with bf16 KV (no dumps): KL(bf16 KV ‖ --kv / "
                    "--kv2) over every position and greedy agreement → <out>/<kv>kv-kl.json")
    ap.add_argument("--no-dump", action="store_true")
    ap.add_argument("--taps", action="store_true", help="the drafter's inputs (Ergo-dspark): every position's bf16 "
                    "stream after layers 1, 16, 31, 46, 61 (cat) + ids + top-8 ids → <out>/<name>.taps.safetensors")
    ap.add_argument("--head-out", action="store_true", help="the head as a dense bf16 [V, H] (W' through both "
                    "rotations, applied to the identity) → <out>/head.safetensors")
    a = ap.parse_args()
    if a.kv_fp8:
        a.kv = "fp8"
    assert not a.kl or a.kv != "bf16"
    sfx = f"-{a.kv}kv" if a.kv != "bf16" else ""

    import transformers
    from transformers import AutoConfig
    from transformers.activations import ACT2FN
    from transformers.models.ergo import modeling_ergo as ME
    from exllamav3.ext import exllamav3_ext
    from exllamav3.version import __version__ as exl3_version
    from tokenizers import Tokenizer
    EXT = exllamav3_ext
    src = open(ME.__file__, "rb").read()
    blob = hashlib.sha1(b"blob %d\0" % len(src) + src).hexdigest()
    log(f"[ref] transformers {transformers.__version__} · modeling_ergo blob {blob[:8]} "
        f"({'= v5.26.0' if blob == TF_BLOB else 'NOT the v5.26.0 file'}) · exllamav3 {exl3_version} · "
        f"torch {torch.__version__}")
    assert blob == TF_BLOB
    cfg = AutoConfig.from_pretrained(a.model)
    full = [i for i, t in enumerate(cfg.layer_types) if t == "full_attention"]
    log(f"[ref] config: layers {cfg.num_hidden_layers} · hidden {cfg.hidden_size} · heads {cfg.num_attention_heads}/"
        f"{cfg.num_key_value_heads} · window {cfg.sliding_window} · full layers {full} · dense {cfg.mlp_layer_types.count('dense')}"
        f" · rope {cfg.rope_parameters} · qk scale {cfg.global_attention_scale} · routed scale "
        f"{cfg.moe_routed_scaling_factor} · eps {cfg.rms_norm_eps}")
    assert full == list(range(3, 64, 4)) and cfg.sliding_window == 512 and cfg.global_attention_scale is None
    NL = a.layers or cfg.num_hidden_layers
    H, V = cfg.hidden_size, cfg.vocab_size
    pk = Pack(a.model)
    tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
    os.makedirs(a.out, exist_ok=True)

    with torch.inference_mode():
        S.xh_max = torch.zeros(65, len(KINDS), dtype=F32, device=DEV)
        S.xh_inf = torch.zeros(65, len(KINDS), dtype=torch.int64, device=DEV)
        bad = check_decoders(pk)
        if bad:
            log(f"[exl3] STOP: exllamav3's W' differs from exl3_ref's in {bad} values")
            sys.exit(2)
        prompts = json.load(open(a.prompts))
        names = [n_ for n_ in prompts if not a.names or n_ in a.names.split(",")]
        rows = json.load(open(a.routing))["rows"] if a.routing else []
        seqs = [(n_, prompts[n_]) for n_ in names] + [(f"row{i:02d}", r) for i, r in enumerate(rows)]
        kv2 = [m for m in a.kv2.split(",") if m]
        assert all(m in KV_FORMS for m in kv2), kv2
        alt = [f"{n_}@{m}" for m in kv2 for n_ in names]  # the --kv2 copies: cache + decode, no dumps
        seqs += [(s_, prompts[s_.split("@")[0]]) for s_ in alt]
        if a.kl:
            seqs += [(f"{n_}#bf16", prompts[n_]) for n_ in names]

        def kv_of(s_):
            return a.kv if s_ in prompts else s_.split("@")[1] if "@" in s_ else "bf16"
        log(f"[ref] prompts {[(n_, len(prompts[n_])) for n_ in names]} · routing rows {len(rows)} "
            f"({sum(map(len, rows))} tokens) · layers {NL}")
        rot = ME.ErgoRotaryEmbedding(cfg).to(DEV)
        kvstat = []
        dumps, caches, hs, routes, sels = {}, {}, {}, {}, {}
        for n_, ids in seqs:
            hs[n_] = pk.rows("tok_embeddings.weight", ids)[None]
            if n_ in prompts:
                sels[n_] = torch.tensor(pos_sel(len(ids)), device=DEV)
                caches[n_] = KV()
                dumps[n_] = {"ids": torch.tensor(ids, dtype=torch.int32), "pos_sel": sels[n_].int().cpu(),
                             "embed": hs[n_][0, sels[n_]].cpu()}
            elif n_ in alt:
                caches[n_] = KV()
            else:
                routes[n_] = {}

        def run(layer, L, h, pos, cache):
            lt = cfg.layer_types[L]
            pe = rot(h, pos[None], lt) if lt in rot.rope_type else None
            return layer(h, position_embeddings=pe, attention_mask=None, cache=cache, position_ids=pos[None])

        layers, tim = [], {"prefill": [], "decode": []}
        TAPL = (1, 16, 31, 46, 61)  # Ergo-dspark's target layers (the stream after each)
        taps = {n_: [] for n_ in names} if a.taps else {}
        t_all = time.time()
        for L in range(NL):
            t0 = time.time()
            S.t_exp = 0.0
            layer = build_layer(cfg, ME, ACT2FN, pk, L)
            layers.append(layer)
            torch.cuda.synchronize()
            t_load = time.time() - t0
            tp = tr = 0.0
            for n_, ids in seqs:
                ts = time.time()
                pos = torch.arange(len(ids), device=DEV)
                S.kv, S.seqname = kv_of(n_), n_.split("#")[0]
                S.kvstat = kvstat if a.kvstat and n_.endswith("#bf16") else None
                if n_ in prompts:
                    S.tap, S.sel, S.route = dumps[n_], sels[n_], None
                    hs[n_] = run(layer, L, hs[n_], pos, caches[n_])
                    dumps[n_][f"l{L:02d}.out"] = hs[n_][0, sels[n_]].cpu()
                    if a.taps and L in TAPL:
                        taps[n_].append(hs[n_][0].to(torch.bfloat16).cpu())
                elif n_ in alt:
                    S.tap, S.route = None, None
                    hs[n_] = run(layer, L, hs[n_], pos, caches[n_])
                else:
                    S.tap, S.route = None, routes[n_]
                    hs[n_] = run(layer, L, hs[n_], pos, None)
                torch.cuda.synchronize()
                if n_ in prompts:
                    tp += time.time() - ts
                else:
                    tr += time.time() - ts
            S.tap = S.route = None
            S.kv, S.kvstat = "bf16", None
            ne = len(layer.mlp.experts.cache) if hasattr(layer.mlp, "experts") else 0
            release(layer)
            fin = all(bool(torch.isfinite(h).all()) for h in hs.values())
            last = hs[names[-1]][0, -1]
            rec = {"layer": L, "type": cfg.layer_types[L], "mlp": cfg.mlp_layer_types[L], "s": round(time.time() - t0, 2),
                   "load": round(t_load, 2), "experts_read_decode": round(S.t_exp, 2), "experts": ne,
                   "prompts": round(tp, 2), "rows": round(tr, 2)}
            tim["prefill"].append(rec)
            log(f"layer {L:2d} {'full' if cfg.layer_types[L] == 'full_attention' else 'swa '} {rec['mlp']:6s} "
                f"{rec['s']:5.1f}s (load {t_load:.1f} · experts {ne} read+decode {S.t_exp:.1f} · prompts {tp:.1f} · "
                f"rows {tr:.1f}) · |h| last {last.pow(2).mean().sqrt().item():.3f}{'' if fin else ' NON-FINITE'}")
        torch.cuda.empty_cache()
        log(f"[ref] prefill {time.time() - t_all:.0f}s · GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")

        # final norm and head
        with torch.device("meta"):
            fnorm = ME.ErgoRMSNorm(H, eps=cfg.rms_norm_eps)
        fnorm.weight = nn.Parameter(pk.get("norm.weight"), requires_grad=False)
        hq = pk.quad("output")
        head_wp = decode_wp(hq.pop("trellis"))

        def logits_of(n):  # ErgoLinearWithFP32Output(cast_input_to_weight_dtype): bf16(n) → fp32 logits
            return exl3_apply(n.to(BF), head_wp, hq["suh"], hq["svh"], "head", 64)

        if a.head_out:  # W = the head on the identity (exl3_apply is linear): [H, V] in pieces → bf16 [V, H]
            cols = []
            for r0 in range(0, H, 512):
                eye = torch.zeros(512, H, device=DEV, dtype=BF)
                eye[torch.arange(512), torch.arange(r0, r0 + 512)] = 1
                cols.append(logits_of(eye).to(BF).t().cpu())  # [V, 512]
            Wh = torch.cat(cols, 1).contiguous()
            save_file({"head": Wh}, os.path.join(a.out, "head.safetensors"))
            log(f"[ref] head.safetensors {tuple(Wh.shape)}")
            del Wh, cols

        kl, last = {}, {}
        for n_, ids in seqs:
            if n_.endswith("#bf16"):
                continue
            base = n_.split("@")[0]
            n = fnorm(hs[n_][0])
            n2 = fnorm(hs[f"{base}#bf16"][0]) if a.kl and (n_ in prompts or n_ in alt) else None
            T = len(ids)
            nll, hit, tids, tvals, kls, agree, top2 = 0.0, 0, [], [], [], 0, []
            for c in range(0, T, 256):
                lg = logits_of(n[c:c + 256])
                if n2 is not None:  # KL(P_bf16-KV ‖ P_fp8-KV) per position, top-1 agreement
                    lp, lq = torch.log_softmax(logits_of(n2[c:c + 256]), -1), torch.log_softmax(lg, -1)
                    kls.append((lp.exp() * (lp - lq)).sum(-1).cpu())
                    agree += (lp.argmax(-1) == lq.argmax(-1)).sum().item()
                    top2.append(lp.topk(8, -1).indices.int().cpu())
                    del lp, lq
                tv, ti = lg.topk(8, -1)
                tids.append(ti.int().cpu())
                tvals.append(tv.cpu())
                nxt = torch.tensor(ids[c + 1:c + 257], device=DEV)
                k_ = nxt.numel()
                if k_:
                    nll += (-torch.log_softmax(lg[:k_], -1).gather(1, nxt[:, None])[:, 0]).sum().item()
                    hit += (ti[:k_, 0] == nxt).sum().item()
            last[n_] = int(tids[-1][-1, 0])
            if top2 and n_ in prompts and os.path.exists(os.path.join(a.out, f"{n_}.safetensors")):  # = the bf16 dump?
                from safetensors import safe_open
                with safe_open(os.path.join(a.out, f"{n_}.safetensors"), "pt") as fh:
                    same = torch.equal(fh.get_tensor("top_ids"), torch.cat(top2))
                log(f"[kl] {n_}: the bf16-KV run's top-8 ids {'equal' if same else 'DIFFER from'} {n_}.safetensors")
            msg = f"[ref] {n_}: {T} tokens · NLL {nll / max(1, T - 1):.3f} nats/token · next-token top-1 {hit / max(1, T - 1):.3f}"
            if n_ in prompts:
                d = dumps[n_]
                d["top_ids"], d["top_vals"] = torch.cat(tids), torch.cat(tvals)
                d["norm"] = n[-8:].cpu()
                d["logits"] = logits_of(n[-8:]).cpu()
                msg += f" · argmax {tok.decode([int(d['top_ids'][-1, 0])], skip_special_tokens=False)!r}"
            if kls:
                k_ = torch.cat(kls)
                kl[n_] = {"positions": T, "kl": k_, "top1": agree}
                msg += (f" · KL(bf16 KV ‖ {kv_of(n_)} KV) mean {k_.mean():.5f} p99 {torch.quantile(k_, 0.99):.5f} max "
                        f"{k_.max():.5f} · top-1 agree {agree}/{T}")
            log(msg)
            if a.taps and n_ in prompts:
                save_file({"taps": torch.cat(taps[n_], 1).contiguous(), "ids": torch.tensor(ids, dtype=torch.int32),
                           "top_ids": torch.cat(tids).contiguous()}, os.path.join(a.out, f"{n_}.taps.safetensors"))

        # greedy decode, the prompts in lockstep (each its own ops)
        decs = names + alt
        gen = {}
        if a.decode:
            cur = {n_: last[n_] for n_ in decs}
            gen = {n_: [cur[n_]] for n_ in decs}
            dh = {n_: [] for n_ in decs}
            dti, dtv, dids = ({n_: [] for n_ in decs} for _ in range(3))
            for step in range(a.decode):
                t0 = time.time()
                S.t_exp = 0.0
                x = {n_: pk.rows("tok_embeddings.weight", [cur[n_]])[None] for n_ in decs}
                rt = {n_: {} for n_ in decs}
                for L in range(NL):
                    for n_ in decs:
                        S.route, S.kv = rt[n_], kv_of(n_)
                        x[n_] = run(layers[L], L, x[n_],
                                    torch.tensor([len(prompts[n_.split("@")[0]]) + step], device=DEV), caches[n_])
                    S.route, S.kv = None, "bf16"
                    release(layers[L])
                for n_ in decs:
                    dh[n_].append(x[n_][0, 0].cpu())
                    lg = logits_of(fnorm(x[n_][0]))
                    tv, ti = lg.topk(16, -1)
                    dti[n_].append(ti[0].int().cpu())
                    dtv[n_].append(tv[0].cpu())
                    r_ = torch.full((NL, 8), -1, dtype=torch.int16)
                    for L, v in rt[n_].items():
                        r_[L] = v[0].cpu()
                    dids[n_].append(r_)
                    cur[n_] = int(ti[0, 0])
                    gen[n_].append(cur[n_])
                torch.cuda.synchronize()
                tim["decode"].append({"step": step, "s": round(time.time() - t0, 2), "experts_read_decode": round(S.t_exp, 2)})
                log(f"decode step {step:2d} {time.time() - t0:5.1f}s (experts read+decode {S.t_exp:.1f}s)")
            for n_ in names:
                d = dumps[n_]
                d["greedy"] = torch.tensor(gen[n_], dtype=torch.int32)
                d["dec.h"], d["dec.top_ids"] = torch.stack(dh[n_]), torch.stack(dti[n_])
                d["dec.top_vals"], d["dec.ids"] = torch.stack(dtv[n_]), torch.stack(dids[n_])
            for n_ in decs:
                log(f"[ref] {n_} greedy: {tok.decode(gen[n_], skip_special_tokens=False)!r}")

        if kl:  # KL and greedy agreement per KV form, against the bf16 run (and the bf16 dump's greedy tokens)
            from safetensors import safe_open

            def stat(k_, top1):
                return {"positions": k_.numel(), "kl_mean": float(k_.mean()), "kl_p99": float(torch.quantile(k_, 0.99)),
                        "kl_max": float(k_.max()), "top1_agree": top1 / k_.numel()}

            forms = {}
            for n_, v in kl.items():
                base, ent = n_.split("@")[0], forms.setdefault(kv_of(n_), {"prompts": {}, "_k": [], "_t": 0})
                ent["prompts"][base] = stat(v["kl"], v["top1"])
                ent["_k"].append(v["kl"])
                ent["_t"] += v["top1"]
                ref_dump = os.path.join(a.out, f"{base}.safetensors")
                if n_ in gen and os.path.exists(ref_dump):
                    with safe_open(ref_dump, "pt") as fh:
                        g0 = fh.get_tensor("greedy").tolist()
                    g1 = gen[n_]
                    first = next((i for i, (p, q) in enumerate(zip(g0, g1)) if p != q), min(len(g0), len(g1)))
                    ent["prompts"][base]["greedy"] = {"tokens": len(g1), "equal": sum(p == q for p, q in zip(g0, g1)),
                                                      "first_diff": first if first < len(g1) else None}
            res = {"what": "KL(ref bf16 KV ‖ ref <form> KV) of the fp32 logits at every prompt position (prefill); the "
                           "full layers' K / V in <form>, the sliding layers bf16; greedy: the prompt's argmax + "
                           f"{a.decode} decode steps against <name>.safetensors (bf16 KV)",
                   "forms": {"fp8": "e4m3 scale 1.0 RNE satfinite (engine attn.cu prep_k)",
                             "fp8s": "e4m3 per (token, KV head), scale fp32 absmax/448, RNE satfinite after scaling, "
                                     "read back bf16(code·scale)",
                             "p32": "bf16 KV, attention P kept fp32 for P·V (else the same as the bf16-P reference)"}}
            for f_, ent in forms.items():
                allk = torch.cat(ent.pop("_k"))
                ent["overall"] = stat(allk, ent.pop("_t"))
                res[f_] = ent
                log(f"[kl] {f_} overall: {json.dumps(ent['overall'])} · greedy "
                    f"{ {b: g.get('greedy') for b, g in ent['prompts'].items()} }")
            if kvstat:  # per full layer, over the prompts' bf16 runs: K / V absmax, values over 448, largest tokens
                st = {}
                for L in sorted({e["L"] for e in kvstat}):
                    es = [e for e in kvstat if e["L"] == L]
                    tops = []
                    for e in es:  # (|v| max, prompt, position, KV head) of each token-head
                        v = e["v"]
                        for val, i in zip(*v.flatten().topk(min(5, v.numel()))):
                            tops.append((float(val), e["seq"], int(i) % v.shape[1], int(i) // v.shape[1]))
                    tops.sort(reverse=True)
                    st[L] = {"k_absmax": max(float(e["k"].max()) for e in es),
                             "v_absmax": max(float(e["v"].max()) for e in es),
                             "k_over_448": sum(e["k448"] for e in es), "v_over_448": sum(e["v448"] for e in es),
                             "v_tokenheads_over_448": sum(int((e["v"] > 448).sum()) for e in es),
                             "v_tokenheads": sum(e["v"].numel() for e in es),
                             "v_worst": [{"absmax": t[0], "prompt": t[1], "pos": t[2], "kv_head": t[3]} for t in tops[:5]],
                             "v_first_positions": {e["seq"]: [round(float(x), 2) for x in e["v"][:, :4].amax(0)]
                                                   for e in es}}
                    w = st[L]["v_worst"][0]
                    log(f"[kv] layer {L:2d}: |K| max {st[L]['k_absmax']:.1f} (>448: {st[L]['k_over_448']}) · |V| max "
                        f"{st[L]['v_absmax']:.1f} (>448: {st[L]['v_over_448']} values, {st[L]['v_tokenheads_over_448']}/"
                        f"{st[L]['v_tokenheads']} token-heads) · worst {w['prompt']}@{w['pos']} h{w['kv_head']} · V at "
                        f"positions 0–3 (long) {st[L]['v_first_positions'].get('long')}")
                res["kv_absmax"] = st
            json.dump(res, open(os.path.join(a.out, f"{a.kv}kv-kl.json"), "w"), indent=1)

        meta = {"numerics": "vLLM b338d208 (models/ergo/nvidia) where transformers differs: q/k one rounding, fp32 "
                            "router weights, residual coefficients, shared norm, finalize fma",
                "transformers": f"{transformers.__version__} @ {TF_COMMIT[:8]} (modeling_ergo blob {TF_BLOB[:8]})",
                "exllamav3": exl3_version, "model": a.model, "layers": str(NL),
                "kv": ("bf16 every layer" if a.kv == "bf16" else f"full layers {a.kv} (ergo_ref.py KV_FORMS), sliding bf16"),
                "attention": "flash form: fp32 scores and softmax, bf16 P for P·V",
                "routing": "top-8 of sigmoid + bias, ties lower id, slots in pick order, fp32 weights",
                "pos_sel": "T<=64 all; T<=1024 every 16th + last 32; else every 64th + last 32"}
        for n_ in ([] if a.no_dump else names):
            fn = os.path.join(a.out, f"{n_}{sfx}.safetensors")
            save_file({k: v.contiguous() for k, v in dumps[n_].items()}, fn, meta)
            os.chmod(fn, 0o644)
            log(f"[ref] wrote {n_}{sfx}.safetensors ({os.path.getsize(fn) / 2**20:.0f} MiB)")
        xm, xi = S.xh_max.cpu(), S.xh_inf.cpu()
        tim["xh"] = {k: {"max": float(xm[:, i].max()), "layer_of_max": int(xm[:, i].argmax()), "inf": int(xi[:, i].sum())}
                     for i, k in enumerate(KINDS)}
        tim["gpu_peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
        tim["rss_peak_gib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)
        log(f"[ref] EXL3 input rotations (fp16 range): {json.dumps(tim['xh'])}")
        json.dump(tim, open(os.path.join(a.out, f"timings{sfx}.json"), "w"), indent=1)
        if rows:
            st = routing_stats([routes[f"row{i:02d}"] for i in range(len(rows))], NL)
            json.dump(st, open(os.path.join(a.out, "routing.json"), "w"), indent=1)
            for k, v in st["windows"].items():
                log(f"[routing] window {k:>3s} ({v['windows']} windows): distinct {v['distinct']:.1f} · max-rank "
                    f"{v['max_rank']:.1f} (p90 {v['max_rank_p90']:.0f}, max {v['max_rank_max']}) · mean-rank "
                    f"{v['mean_rank']:.2f} · max/mean {v['max_over_mean']:.3f}")
        if a.compare:
            bad = compare(a.out, a.compare, names)
            log(f"[repro] {'bit-identical' if bad == 0 else f'{bad} tensors differ'}")
    log(f"[ref] done · {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    main()
