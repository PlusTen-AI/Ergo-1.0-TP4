#!/usr/bin/env python3
"""test_newpack_cpu.py — the ergoq-2 pack's format on a CPU (no GPU, no weights; Mac .venv or the image): the half-integer
EXL3 tiles and the per-expert widths, before the pack exists.
  python3 engine/tests/test_newpack_cpu.py [--pack-check <conversion's rebuild/pack_check.py>] [--keep DIR]

A. half-integer tiles (K 1.5 / 2.5 / 3.5) against exllamav3 b1adc573's own definitions, ported line by line:
   A1 quant/frac.cu pack_trellis_frac (49–69) ∘ frac_window / frac_s (19–37, 84): random rings → states → packed again
      = the same words (a position's new bits are its window's low D(i) bits, D = KA + bit (i & 15) of 0xAAAA)
   A2 tools/ref/exl3_ref.py tile_states / wprime / slow_tile (the engine's canonical decoder) = those states / values
   A3 quant/exl3_dq.cuh dq8_half (285–316; the inference decode, lane t_offset = 8·lane) = those states
   A4 cpu/moe_mul1.cpp decode_state_scalar (160–165, 209–219) = those states (also integer K 2 / 3 / 4)
   A5 the engine's kernels/expert/fmt_exl3.cuh HalfK<KA>::states (Tile<5> / Tile<7>, lane shuffles emulated) = those
      states at positions 8·lane … 8·lane + 7 — the B-fragment order lane_frag uses at the integer rates
   A6 Grp<K2> groups for K2 4 … 8 (moe.cu k_pack: pos, hold, the 16-byte lane loads, Grp::dec's component and shuffle
      source): every (group, k tile, column tile, lane) decodes the source tile's states — the integer tiles through
      Tile<4/6/8>::dec (lane_frag), the half-integer through HalfK
B. the pack's files (tiny synthetic pack in quant.py / finish.py's layout: layer metadata bits / expert_widths /
   expert_groups, config widths with per-expert lists and 2.5 / 3.5, layer 0 null, top = F32 embedding + norm + EXL3
   head) through the engine's tools:
   B1 tools/tensor_table.py (whole pack, world 4): every tensor classified, trellis widths = config per expert
   B2 the ergoq-1 form (one width a layer) still passes; a wrong per-expert width fails
   B3 tools/split_tp4.py → 4 rank folders; tensor_table.py on each (rank mode) passes; every rank tensor = its rule's
      slice of the source (half-integer expert trellises d1, svh d0, suh / mul1 rep, embedding d0 F32 or bf16)
   B4 split_tp4.py --add-draft: a drafter folder hard-linked into a rank folder, rank.json / SHA256SUMS updated
   B6 merge_tp4.py --offline: the 4 rank folders alone → every pack file byte for byte (the layer files' own
      __metadata__ "source" from rank.json source_metadata); without it the merge differs, and split_tp4.py
      --source-metadata (from the pack, from another rank.json) puts it in
   B5 (--pack-check) the conversion's pack_check.py on the same pack (the writer's own format check) passes
Exit 0 = every check passed."""
import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # models/ergo
sys.path[:0] = [os.path.join(ROOT, "tools"), os.path.join(ROOT, "tools", "ref")]
import exl3_ref as X  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pack-check", default="", help="the conversion's rebuild/pack_check.py (B5)")
ap.add_argument("--keep", default="", help="write the synthetic pack and its split here (kept)")
ap.add_argument("--tiles", type=int, default=64, help="random tiles per rate (A)")
a = ap.parse_args()
fails = []


def ok(cond, what):
    print(f"[cpu] {'ok  ' if cond else 'FAIL'} {what}", flush=True)
    if not cond:
        fails.append(what)


M32 = 0xFFFFFFFF
rng = random.Random(1234)


# ---- exllamav3 b1adc573, ported --------------------------------------------------------------------------------------
def frac_d(i, ka, mask=0xAAAA):  # quant/frac.cu:19
    return ka + ((mask >> (i & 15)) & 1)


def frac_s(i, ka, bpb, mask=0xAAAA):  # quant/frac.cu:22–27
    s = (i >> 4) * bpb
    for j in range((i & 15) + 1):
        s += frac_d(j, ka, mask)
    return s


def frac_window(words, nw, start):  # quant/frac.cu:30–37
    R = nw * 32
    start %= R
    wi, o = start >> 5, start & 31
    v = (words[wi] << 32) | words[(wi + 1) % nw]
    return (v >> (48 - o)) & 0xFFFF


def frac_unpack(words, ka):  # quant/frac.cu:71–86: state i = the window ending at S(i)
    bpb = 16 * ka + 8
    return [frac_window(words, bpb // 2, frac_s(i, ka, bpb) - 16) for i in range(256)]


def frac_pack(idx, ka, mask=0xAAAA):  # quant/frac.cu:49–69: D(i) new bits of each state, MSB-first in uint32 words
    bpb = 16 * ka + bin(mask).count("1")
    nw = bpb // 2
    words, pos = [0] * nw, 0
    for i in range(256):
        d = frac_d(i, ka, mask)
        v = idx[i] & ((1 << d) - 1)
        for b in range(d - 1, -1, -1):
            if (v >> b) & 1:
                words[pos >> 5] |= 1 << (31 - (pos & 31))
            pos += 1
    assert pos == nw * 32
    return words


def fsr(lo, hi, s):  # __funnelshift_r(lo, hi, s): low 32 bits of (hi:lo) >> (s & 31)
    return (((hi << 32) | lo) >> (s & 31)) & M32


def fsl(lo, hi, s):  # __funnelshift_l(lo, hi, s): high 32 bits of (hi:lo) << (s & 31)
    return ((((hi << 32) | lo) << (s & 31)) >> 32) & M32


def dq8_half(words, ka, lane):  # quant/exl3_dq.cuh:285–316 → states of positions 8·lane + 0 … 7
    bits2, nw, gspan = 2 * ka + 1, 4 * (2 * ka + 1), 18 + 3 * ka
    t_offset = lane << 3
    e7 = ((t_offset >> 1) + 4) * bits2 + 128 * bits2
    e3 = e7 - 2 * bits2

    def four(e):
        hi, lo, s = (e - 1) >> 5, (e - gspan) >> 5, (-e) & 31
        t = fsr(words[hi % nw], words[lo % nw], s)  # funnelshift_r(b, a, s): b = ptr[hi] low, a = ptr[lo] high
        return [t & 0xFFFF, (t >> (ka + 1)) & 0xFFFF, (t >> (2 * ka + 1)) & 0xFFFF, (t >> (3 * ka + 2)) & 0xFFFF]

    w7, w6, w5, w4 = four(e7)
    w3, w2, w1, w0 = four(e3)
    return [w0, w1, w2, w3, w4, w5, w6, w7]


def cpu_state(u16, bits, hb, t):  # cpu/moe_mul1.cpp:160–165 state_end, 209–219 decode_state_scalar
    k2 = 2 * bits + hb
    words32 = 4 * k2
    b1 = (((t + 1) * k2) >> 1) + 128 * k2
    b0 = b1 - 16
    shift = ((b1 - 1) // 32 + 1) * 32 - b1
    ld = lambda i: u16[2 * i] | (u16[2 * i + 1] << 16)  # noqa: E731  (load_u32_: memcpy, little-endian)
    merged = (ld((b0 // 32) % words32) << 32) | ld(((b1 - 1) // 32) % words32)
    return (merged >> shift) & 0xFFFF


# ---- the engine's fmt_exl3.cuh, emulated (a warp: per-lane values, __shfl_sync = another lane's value) -----------------
def window16(hi, mid, lo, d):
    if d <= 16:
        return (hi >> (16 - d)) & 0xFFFF
    if d < 32:
        return fsl(mid, hi, d) >> 16
    if d <= 48:
        return (mid >> (48 - d)) & 0xFFFF
    if d < 64:
        return fsl(lo, mid, d - 32) >> 16
    return (lo >> (80 - d)) & 0xFFFF


def halfk_states(lane_w, ka, lane):
    """HalfK<KA>::states(w, lane): lane_w[l] = lane l's w (its word(l) of the tile)"""
    kB2 = 2 * ka + 1
    kW = 4 * kB2
    e = lambda j: (j >> 1) * kB2 + (kB2 if j & 1 else ka)  # noqa: E731
    d = lambda j: e(j) - ka  # noqa: E731
    kNW = (31 + d(7) + 16 + 31) // 32
    assert d(7) + 16 <= 64 and kNW <= 3
    f = 4 * lane * kB2 + ka - 16 + 128 * kB2
    off, i = f & 31, (f >> 5) % kW
    ww = []
    for q in range(3):
        ww.append(lane_w[i] if q < kNW else 0)
        i = 0 if i + 1 == kW else i + 1
    hi, mid = fsl(ww[1], ww[0], off), fsl(ww[2], ww[1], off)
    return [window16(hi, mid, 0, d(j)) for j in range(8)]


def lane_words(K):
    most = 0
    for L in range(32):
        most = max(most, ((8 * L * K + K - 16 + 256 * K) & 31) + 7 * K + 16)
    return (most + 31) // 32


def lane_start(K, lane):
    f = 8 * lane * K + K - 16 + 256 * K
    return (f >> 5) % (8 * K), f & 31


def lane_frag_states(w, K, lane):  # lane_frag<K>'s windows
    LW = lane_words(K)
    _, off = lane_start(K, lane)
    w2 = w[2] if LW > 2 else 0
    hi, mid, lo = fsl(w[1], w[0], off), fsl(w2, w[1], off), (w2 << off) & M32
    return [window16(hi, mid, lo, j * K) for j in range(8)]


def tile_dec_states(lane_w, k2, lane, src0=0):
    """Tile<K2>::dec's states for lane (lane_w[l] = lane l's w)"""
    if k2 in (5, 7):
        return halfk_states(lane_w, k2 // 2, lane)
    if k2 == 8:  # dec4: words lane − 1, lane
        return lane_frag_states([lane_w[(lane + 31) & 31], lane_w[lane]], 4, lane)
    K, kW = k2 // 2, 4 * k2
    wd, _ = lane_start(K, lane)
    return lane_frag_states([lane_w[src0 + wd], lane_w[src0 + (0 if wd + 1 == kW else wd + 1)]], K, lane)


class Grp:  # fmt_exl3.cuh Grp<K2, kMul1>
    def __init__(self, k2):
        self.k2, self.kW = k2, 4 * k2
        self.KT = 4 if k2 == 4 else 2
        self.kGW = self.KT * 2 * self.kW

    def pos(self, kk, m, i):
        return 4 * (16 * m + i) + kk if self.k2 == 4 else 4 * i + 2 * kk + m

    def hold(self, lane):
        if self.k2 in (5, 7):
            return lane if lane < self.kW else lane - self.kW
        return (lane if lane < 24 else lane - 24) if self.k2 == 6 else lane


def k_pack(src, Kt, Nt, G):
    """moe.cu k_pack: stored tiles [Kt][Nt][kW] uint32 → groups [Kt/KT][Nt/2][kGW]"""
    kW, KT, NP = G.kW, G.KT, Nt // 2
    n = Kt * Nt * kW
    q = np.arange(n, dtype=np.int64)
    i, m, kk = q % kW, (q // kW) % 2, (q // (2 * kW)) % KT
    gi = q // (2 * kW * KT)
    kg, npp = gi // NP, gi % NP
    pos = 4 * (16 * m + i) + kk if G.k2 == 4 else 4 * i + 2 * kk + m
    dst = np.zeros(n, dtype=np.uint64)
    dst[gi * G.kGW + pos] = src.reshape(-1)[((kg * KT + kk) * Nt + 2 * npp + m) * kW + i]
    return dst


# ---- A ---------------------------------------------------------------------------------------------------------------
def rand_words(n):
    return [rng.getrandbits(32) for _ in range(n)]


def u16_of(words):  # uint32 words → the stored int16 pairs (little-endian: low half first)
    out = []
    for w in words:
        out += [w & 0xFFFF, w >> 16]
    return out


def ref_states(words, K):
    """exllamav3's states of one tile: frac.cu for half-integer K, else the integer windows (exl3_dq.cuh dq: (p+1)·K)"""
    if K != int(K):
        return frac_unpack(words, int(K))
    nb = 256 * K
    return [frac_window(words, 8 * K, (p + 1) * K - 16) for p in range(256)] if nb else []


lut = X.mul1_lut()
perm = X.tile_perm().tolist()
for K in (1.5, 2.5, 3.5):
    ka = int(K)
    nw = int(8 * K)
    rt = ex = dq = cp = hk = sl = 0
    tiles = []
    for _ in range(a.tiles):
        words = rand_words(nw)
        st = frac_unpack(words, ka)
        rt += frac_pack(st, ka) != words
        u16 = u16_of(words)
        tiles.append(u16)
        u32 = torch.tensor([words], dtype=torch.int64)
        ex += int((X.tile_states(u32, K)[0] != torch.tensor(st)).sum())
        for lane in range(32):
            dq += dq8_half(words, ka, lane) != st[8 * lane:8 * lane + 8]
            lane_w = [words[lane_ % nw] for lane_ in range(32)]  # (dec reads lanes < kW only: lane i = word i)
            hk += halfk_states(lane_w, ka, lane) != st[8 * lane:8 * lane + 8]
        cp += sum(cpu_state(u16, ka, 1, t) != st[t] for t in range(256))
    # wprime of a [4, 3, 16K] trellis = slow_tile of each tile (values, the tile permutation)
    tr = torch.tensor(tiles[:12], dtype=torch.int64).view(4, 3, int(16 * K))
    tr = torch.where(tr >= 32768, tr - 65536, tr).to(torch.int16)
    wp = X.wprime(tr, lut)
    for ki in range(4):
        for ni in range(3):
            ref = torch.tensor(X.slow_tile(tr[ki, ni].tolist(), K, lut), dtype=torch.float32).view(16, 16)
            sl += int((wp[ki * 16:ki * 16 + 16, ni * 16:ni * 16 + 16].float() != ref).sum())
            # and the values by position: tile (r, c) = lut[state p] at perm[p]
            st = frac_unpack([int(tiles[ki * 3 + ni][2 * j]) | (int(tiles[ki * 3 + ni][2 * j + 1]) << 16)
                              for j in range(nw)], ka)
            got = wp[ki * 16:ki * 16 + 16, ni * 16:ni * 16 + 16].reshape(-1)
            sl += sum(int(got[perm[p]].view(torch.int16) != lut[st[p]].view(torch.int16)) for p in range(256))
    ok(X.tile_k(int(16 * K)) == K and rt == 0, f"K {K}: frac.cu pack ∘ unpack = the words ({a.tiles} random rings), "
       f"tile_k({int(16 * K)}) = {K}")
    ok(ex == 0, f"K {K}: exl3_ref.tile_states = frac.cu states ({ex} differ)")
    ok(dq == 0, f"K {K}: exl3_dq.cuh dq8_half lanes = frac.cu states ({dq} lane groups differ)")
    ok(cp == 0, f"K {K}: cpu/moe_mul1.cpp decode_state_scalar = frac.cu states ({cp} differ)")
    ok(hk == 0, f"K {K}: fmt_exl3.cuh HalfK<{ka}>::states lanes = frac.cu states at 8·lane + j ({hk} lane groups differ)")
    ok(sl == 0, f"K {K}: exl3_ref.wprime = slow_tile and lut[state] at tensor_core_perm ({sl} values differ)")
# integer K: the generalized window_end keeps (p+1)·K (exl3_ref) and agrees with cpu/moe_mul1.cpp
for K in (2, 3, 4):
    bad = 0
    for _ in range(8):
        words = rand_words(8 * K)
        st = ref_states(words, K)
        bad += int((X.tile_states(torch.tensor([words], dtype=torch.int64), K)[0] != torch.tensor(st)).sum())
        bad += sum(cpu_state(u16_of(words), K, 0, t) != st[t] for t in range(256))
    ok(bad == 0, f"K {K}: exl3_ref.tile_states = (p+1)·K windows = cpu/moe_mul1.cpp ({bad} differ)")

# A6 groups: a [Kt = 8][Nt = 4] matrix of random tiles at each k2 → k_pack → Grp loads / dec → the tiles' states
for k2 in (4, 5, 6, 7, 8):
    G, K = Grp(k2), k2 / 2
    Kt, Nt = 8, 4
    src = np.array([rand_words(G.kW) for _ in range(Kt * Nt)], dtype=np.uint64).reshape(Kt, Nt, G.kW)
    dst = k_pack(src, Kt, Nt, G)
    bad = n = 0
    for gi in range((Kt // G.KT) * (Nt // 2)):
        kg, npp = gi // (Nt // 2), gi % (Nt // 2)
        grp = dst[gi * G.kGW:(gi + 1) * G.kGW]
        v = [[int(x) for x in grp[4 * G.hold(L):4 * G.hold(L) + 4]] for L in range(32)]  # Grp::load: one uint4 a lane
        for kk in range(G.KT):
            for m in range(2):
                c = kk if k2 == 4 else 2 * kk + m
                lane_w = [v[L][c] for L in range(32)]
                st = ref_states([int(x) for x in src[kg * G.KT + kk, 2 * npp + m]], K if k2 % 2 else int(K))
                for lane in range(32):
                    n += 1
                    bad += tile_dec_states(lane_w, k2, lane, 16 * m if k2 == 4 else 0) != st[8 * lane:8 * lane + 8]
    ok(bad == 0, f"Grp<{k2}> (K {K:g}, KT {G.KT}, {G.kGW} words a group): k_pack + lane loads + dec = the source tiles' "
       f"states ({bad} of {n} lane groups differ)")


# ---- B: the pack files ----------------------------------------------------------------------------------------------
H, HD, NH, NKV, E, I, S, F, V, NL = 512, 128, 4, 4, 8, 512, 512, 512, 1024, 3
WIDTHS = (2, 2.5, 3, 3.5, 4)


def clean(k):
    return int(k) if float(k).is_integer() else float(k)


def rt16(*shape, g):
    return torch.randint(-32768, 32768, shape, generator=g, dtype=torch.int32).to(torch.int16)


def quad(pack, key, n_in, n_out, K, g):
    pack[f"{key}.trellis"] = rt16(n_in // 16, n_out // 16, int(16 * K), g=g)
    pack[f"{key}.suh"] = torch.randn(n_in, generator=g).half()
    pack[f"{key}.svh"] = torch.randn(n_out, generator=g).half()
    pack[f"{key}.mul1"] = torch.tensor(np.int32(np.uint32(0x83DCD12D).view(np.int32)))


def make_pack(d, emb_bf16_exact=False, old_form=False):
    """quant.py's layer files (rank 0 writer: metadata format / layer / bits / source / quantizer / expert_widths /
    expert_groups) and finish.py's top.safetensors + config.json for a tiny Ergo"""
    os.makedirs(d, exist_ok=True)
    g = torch.Generator().manual_seed(7)
    cfg = {"hidden_size": H, "num_hidden_layers": NL, "vocab_size": V, "num_experts": E, "num_experts_per_tok": 2,
           "moe_intermediate_size": I, "shared_intermediate_size": S, "first_dense_intermediate_size": F,
           "num_attention_heads": NH, "num_key_value_heads": NKV, "head_dim": HD, "num_dense_blocks": 1,
           "model_type": "ergo"}
    dense, eu, ed = [], [None], [None]
    for L in range(NL):
        Kd = 6 if L == 0 else 5
        dense.append(Kd)
        p = f"layers.{L}."
        pack = {}
        for n_ in ("attention_norm", "ffn_norm", "post_attention_norm", "post_ffn_norm"):
            pack[p + n_ + ".weight"] = torch.randn(H, generator=g)
        for n_ in ("post_attention_residual", "post_ffn_residual"):
            pack[p + n_ + ".scale"] = torch.randn(H, generator=g)
        pack[p + "attention.q_norm.weight"] = torch.randn(HD, generator=g)
        pack[p + "attention.k_norm.weight"] = torch.randn(HD, generator=g)
        quad(pack, p + "attention.wqkv", H, NH * HD + 2 * NKV * HD, Kd, g)
        quad(pack, p + "attention.wo", NH * HD, H, Kd, g)
        md = {"format": "pt", "layer": str(L), "source": "synthetic", "quantizer": "synthetic (test_newpack_cpu.py)"}
        if L == 0:
            quad(pack, p + "feed_forward.up", H, F, Kd, g)
            quad(pack, p + "feed_forward.down", F, H, Kd, g)
            md["bits"] = json.dumps({"attention.wqkv": Kd, "attention.wo": Kd, "feed_forward": Kd})
        else:
            quad(pack, p + "feed_forward.shared_up_proj", H, S, Kd, g)
            quad(pack, p + "feed_forward.shared_down_proj", S, H, Kd, g)
            pack[p + "feed_forward.shared_expert_output_norm.scale"] = torch.randn(H, generator=g)
            pack[p + "feed_forward.gate_kernel"] = torch.randn(H, E, generator=g).bfloat16()
            pack[p + "feed_forward.router_bias"] = torch.randn(E, generator=g)
            pack[p + "feed_forward.expert_output_norm.scale"] = torch.randn(E, H, generator=g)
            if old_form:  # ergoq-1: one width a layer side
                ku, kd = [3] * E, [4] * E
            else:  # every width on both sides, expert by expert (down at 2 and the half widths too)
                ku = [WIDTHS[(e + L) % 5] for e in range(E)]
                kd = [WIDTHS[(3 * e + 2 * L) % 5] for e in range(E)]
            groups = {}
            for side, ks in (("up", ku), ("down", kd)):
                gr = {}
                for e in range(E):
                    n_in, n_out = (H, I) if side == "up" else (I, H)
                    quad(pack, f"{p}feed_forward.{side}_proj.{e}", n_in, n_out, ks[e], g)
                    gr.setdefault(f"{float(ks[e]):g}", []).append(e)
                groups[side] = dict(sorted(gr.items(), key=lambda x: float(x[0])))
            md["bits"] = json.dumps({"attention.wqkv": Kd, "attention.wo": Kd, "shared": Kd, "up": sum(ku) / E,
                                     "down": sum(kd) / E})
            md["expert_widths"] = json.dumps({"up": [clean(k) for k in ku], "down": [clean(k) for k in kd]})
            md["expert_groups"] = json.dumps(groups)
            eu.append([clean(k) for k in ku])
            ed.append([clean(k) for k in kd])
        save_file(pack, os.path.join(d, f"layer-{L:03d}.safetensors"), metadata=md)
    top = {"tok_embeddings.weight": torch.randn(V, H, generator=g), "norm.weight": torch.randn(H, generator=g)}
    if emb_bf16_exact:
        top["tok_embeddings.weight"] = top["tok_embeddings.weight"].bfloat16().float()
    quad(top, "output", H, V, 6, g)
    save_file(top, os.path.join(d, "top.safetensors"), metadata={"format": "pt", "head_bits": "6"})
    if old_form:
        eu = [3] * NL
        ed = [4] * NL
    cfg["quantization_config"] = {"quant_method": "exl3", "codebook": "mul1",
                                  "layout": "ergoq-1" if old_form else "ergoq-2",
                                  "widths": {"dense": dense, "head": 6, "expert_up": eu, "expert_down": ed}}
    json.dump(cfg, open(os.path.join(d, "config.json"), "w"), indent=2)
    with open(os.path.join(d, "SHA256SUMS"), "w") as f:
        for fn in sorted(os.listdir(d)):
            if fn != "SHA256SUMS":
                f.write(f"{hashlib.sha256(open(os.path.join(d, fn), 'rb').read()).hexdigest()}  {fn}\n")
    return cfg


def run(args, ok_rc=0):
    r = subprocess.run([sys.executable, *args], capture_output=True, text=True, cwd=ROOT)
    return r.returncode == ok_rc, (r.stdout + r.stderr).strip()


tmp = a.keep or tempfile.mkdtemp(prefix="newpack-cpu-")
TT = os.path.join(ROOT, "tools", "tensor_table.py")
try:
    pk = os.path.join(tmp, "pack")
    make_pack(pk)
    good, out = run([TT, pk, os.path.join(tmp, "table.tsv"), "--world", "4"])
    ok(good, "B1 tensor_table.py: synthetic ergoq-2 pack (per-expert widths 2 … 4, 2.5 / 3.5) whole, world 4 — "
       + out.splitlines()[-1][:150])
    rows = [ln.split("\t") for ln in open(os.path.join(tmp, "table.tsv")).read().splitlines()]
    col = {c: i for i, c in enumerate(rows[0])}
    ex = [r for r in rows[1:] if ".up_proj." in r[0] or ".down_proj." in r[0]]
    ok(all(r[col["tp"]] == {"trellis": "d1", "svh": "d0", "suh": "rep", "mul1": "rep"}[r[0].rsplit(".", 1)[1]]
           for r in ex), f"B1 expert rules: trellis d1 · svh d0 · suh / mul1 rep ({len(ex)} rows)")
    pk1 = os.path.join(tmp, "pack-ergoq1")
    make_pack(pk1, old_form=True)
    good, out = run([TT, pk1, os.path.join(tmp, "table1.tsv"), "--world", "4"])
    ok(good, "B2 tensor_table.py: the ergoq-1 form (one width a layer side) still passes")
    cbad = json.load(open(os.path.join(pk, "config.json")))
    w = cbad["quantization_config"]["widths"]["expert_down"][2]
    w[5] = 3.5 if w[5] != 3.5 else 3
    pkb = os.path.join(tmp, "pack-badcfg")
    shutil.copytree(pk, pkb)
    json.dump(cbad, open(os.path.join(pkb, "config.json"), "w"))
    good, out = run([TT, pkb, os.path.join(tmp, "tableb.tsv"), "--world", "4"], ok_rc=1)
    ok(good and "down_proj.5.trellis" in out, "B2 tensor_table.py: a wrong per-expert width in config.json fails — "
       + out.splitlines()[-1][:110])
    shutil.rmtree(pkb)

    # B3 split (Linux calls the tool makes, as no-ops on a Mac) → rank folders → tables + slices
    out_root = os.path.join(tmp, "split")
    shim = ("import multiprocessing, os, runpy, sys\n"
            "multiprocessing.set_start_method('fork', force=True)  # (macOS spawns: the jobs need the module's tt)\n"
            "if not hasattr(os, 'posix_fadvise'):\n"
            "    os.posix_fadvise = lambda *a: None\n    os.POSIX_FADV_DONTNEED = 4\n"
            "if not hasattr(os, 'fdatasync'):\n    os.fdatasync = os.fsync\n"
            "sys.argv = sys.argv[1:]  # the tool, then its arguments\n"
            "runpy.run_path(sys.argv[0], run_name='__main__')\n")
    shim_py = os.path.join(tmp, "tool_shim.py")
    open(shim_py, "w").write(shim)
    SPLIT, MERGE = os.path.join(ROOT, "tools", "split_tp4.py"), os.path.join(ROOT, "tools", "merge_tp4.py")
    good, out = run([shim_py, SPLIT, pk, out_root, "--world", "4", "--jobs", "2", "--source", "synthetic@test"])
    ok(good, "B3 split_tp4.py: 4 rank folders — " + (out.splitlines()[-1][:140] if out else ""))
    if not good:
        raise SystemExit(f"[cpu] split failed, B3–B5 not run ({len(fails)} failed):\n{out[-2000:]}")
    src = {}
    for f in os.listdir(pk):
        if f.endswith(".safetensors"):
            with safe_open(os.path.join(pk, f), "pt") as h:
                for k in h.keys():
                    src[k] = h.get_tensor(k)
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import tensor_table as tt  # noqa: E402
    tt.CFG["c"] = json.load(open(os.path.join(pk, "config.json")))
    tt.WORLD = 4
    nbad = nt = 0
    for r in range(4):
        d = os.path.join(out_root, f"rank{r}")
        good, out = run([TT, d, os.path.join(tmp, f"table-r{r}.tsv")])
        ok(good, f"B3 tensor_table.py on rank{r} (rank mode, per-expert widths) — " + out.splitlines()[-1][:120])
        for f in os.listdir(d):
            if not f.endswith(".safetensors"):
                continue
            with safe_open(os.path.join(d, f), "pt") as h:
                for k in h.keys():
                    t, s_ = h.get_tensor(k), src[k]
                    _, _, _, rule = tt.classify(k)
                    tp = rule[3:] if rule.startswith("tp:") else \
                        tt.format_tp(k, rule, {n: list(src[n].shape) for n in src if n.startswith(k.rsplit(".", 1)[0])})
                    if tp == "rep":
                        want = s_
                    elif tp.startswith("d"):
                        dim = int(tp[1:])
                        n = s_.shape[dim] // 4
                        want = s_.narrow(dim, r * n, n)
                    else:  # seg / seg1: each segment's r-th quarter
                        dim = 1 if tp.startswith("seg1") else 0
                        parts, base = [], 0
                        for x in (int(v) for v in tp.split(":")[1].split(",")):
                            parts.append(s_.narrow(dim, base + r * (x // 4), x // 4))
                            base += x
                        want = torch.cat(parts, dim)
                    if t.dtype == torch.bfloat16 and want.dtype == torch.float32:
                        same = torch.equal(t.float(), want)
                    else:
                        same = t.dtype == want.dtype and torch.equal(t.reshape(-1).view(torch.uint8),
                                                                    want.contiguous().reshape(-1).view(torch.uint8))
                    nbad += not same
                    nt += 1
    ok(nbad == 0, f"B3 every rank tensor = its rule's slice of the source ({nt} tensors, {nbad} differ; half-integer "
       f"expert trellises by output tiles)")
    rj = json.load(open(os.path.join(out_root, "rank0", "rank.json")))
    ok(rj["rules"] == "ergo-split 2" and rj["embedding"] == "f32" and rj["source"] == "synthetic@test",
       f"B3 rank.json: rules {rj['rules']}, embedding {rj['embedding']} (random F32: not bf16-exact), source")
    # B4 the drafter step: hard links into rank0/draft
    dr = os.path.join(tmp, "draft-src")
    os.makedirs(dr, exist_ok=True)
    for fn, n in (("config.json", 64), ("model.safetensors", 4096)):
        open(os.path.join(dr, fn), "wb").write(os.urandom(n))
    good, out = run([os.path.join(ROOT, "tools", "split_tp4.py"), "--add-draft", dr, os.path.join(out_root, "rank0")])
    rj = json.load(open(os.path.join(out_root, "rank0", "rank.json")))
    sums = open(os.path.join(out_root, "rank0", "SHA256SUMS")).read()
    ok(good and os.path.samefile(os.path.join(dr, "model.safetensors"),
                                 os.path.join(out_root, "rank0", "draft", "model.safetensors"))
       and "draft/model.safetensors" in rj["files"] and "draft/model.safetensors" in sums,
       "B4 split_tp4.py --add-draft: the drafter hard-linked into rank0/draft, listed in rank.json and SHA256SUMS")
    # B6 the four rank folders alone → the whole pack, byte for byte (merge_tp4.py --offline): the layer files'
    # own __metadata__ "source" (the split's "source" is written over it in the rank files) comes back from rank.json
    ranks = [os.path.join(out_root, f"rank{r}") for r in range(4)]
    want = dict(reversed(ln.split(None, 1)) for ln in open(os.path.join(pk, "SHA256SUMS")).read().splitlines())

    def merged(tag):
        mo = os.path.join(tmp, "merged-" + tag)
        os.makedirs(mo, exist_ok=True)
        shutil.copyfile(os.path.join(pk, "SHA256SUMS"), os.path.join(mo, "SHA256SUMS"))
        good, out = run([shim_py, MERGE, *ranks, mo, "--offline", "--jobs", "2"], ok_rc=None)
        same = [f for f, h in want.items()
                if os.path.exists(os.path.join(mo, f)) and hashlib.sha256(open(os.path.join(mo, f), "rb").read()).hexdigest() == h]
        shutil.rmtree(mo)
        return len(same), out
    n, out = merged("a")
    ok(n == len(want) and rj.get("source_metadata", {}).get("layer-001.safetensors", {}).get("source") == "synthetic",
       f"B6 merge_tp4.py --offline: {n} of {len(want)} files = the pack's SHA256SUMS (source_metadata in rank.json)")
    for d in ranks:  # a split from before source_metadata …
        j = json.load(open(os.path.join(d, "rank.json")))
        del j["source_metadata"]
        json.dump(j, open(os.path.join(d, "rank.json"), "w"), indent=1)
    n0, _ = merged("b")
    good1, o1 = run([SPLIT, "--source-metadata", pk, ranks[0]])  # … given it from the pack, then from rank 0's rank.json
    good2, o2 = run([SPLIT, "--source-metadata", os.path.join(ranks[0], "rank.json"), *ranks[1:]])
    good3, o3 = run([SPLIT, "--source-metadata", pk, ranks[0]])
    n1, out = merged("c")
    sums_ok = all(hashlib.sha256(open(os.path.join(d, "rank.json"), "rb").read()).hexdigest() in
                  open(os.path.join(d, "SHA256SUMS")).read() for d in ranks)
    ok(n0 < len(want) and good1 and good2 and good3 and "there already" in o3 and n1 == len(want) and sums_ok,
       f"B6 a split without source_metadata: {n0} of {len(want)} by merge; split_tp4.py --source-metadata (pack → rank0, "
       f"rank0's rank.json → ranks 1–3, again = no change) → {n1} of {len(want)}, SHA256SUMS rewritten")
    # B5 the conversion's own check
    if a.pack_check:
        good, out = run([a.pack_check, pk, "--world", "4"])
        ok(good, "B5 conversion pack_check.py on the synthetic pack — " + out.splitlines()[0][:150])
finally:
    if not a.keep:
        shutil.rmtree(tmp, ignore_errors=True)

print(f"[cpu] {'ALL OK' if not fails else f'{len(fails)} FAILED'}", flush=True)
sys.exit(1 if fails else 0)
