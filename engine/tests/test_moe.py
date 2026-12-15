#!/usr/bin/env python3
"""test_moe.py — kernels/moe (moe.h, quarter split) on one real layer of the HBP EXL3 pack, the four ranks simulated on
one GPU (each rank's quarters packed from the stored trellises; the all-gathers as torch copies into moe.h's layouts; the
fp32 all-reduce of the sums of squares as ((r0 + r1) + r2) + r3):
1. W': the kernel's decode of a packed quarter == the torch mul1 decoder of the whole matrix, columns of the quarter
2. routing: ids exact, w to 1e-6 vs torch on the kernel's logits (vLLM's rule); logits vs fp64; prefill kind == dec kind;
   the four ranks route the same bits; moe_plan_ids == moe_route's plan
3. the MoE output (all four quarters) vs a torch reference of moe.h's formula (fp64 GEMMs, the same rounding points):
   dec M 32 (real rows: layer L's FFN input of the reference dumps) and prefill 4096 (random rows, 48 checked); the
   summed Σ y² vs the reference's
4. batch invariance: rows alone == inside M 32 (dec); prefill 2 × 2048 == 4096; prefill rows' xq / yq == dec (bitwise)
5. ms (CUDA graph replay, L2 flushed before each) on rank 0: dec M 1 / 8 / 9 / 32 / 36 (real rows) and prefill 2048 —
   route (router 8 / 4 warps a CTA), up, down, ss + combine, the shared quarter, all; vs the byte floor of a quarter of
   each distinct expert (273 GB/s) and a plain read of the same bytes
  tools/agent.sh moek python3 engine/tests/test_moe.py --build      (compile, no GPU lock)
  tools/agent.sh moek --gpu python3 engine/tests/test_moe.py
  --part G: only P4500's member-range up / down (G ranges) bitwise vs moe_up / moe_down, and their ms
  --pf2: only P2950's prefill up / down (plain and 4 ranges) == patch off, bitwise (4 ranks, random and real-mix
  routing), their ms and the probes (no rotation, no weight loads) vs the FLOP and weight-byte floors
  --xh DIR: only the scratch's xh per member range vs the kernels as before (DIR/kernels/moe/{moe.h, moe.cu,
  p2950_pf.cuh}, e.g. from git show 8ae82bd, built as a second module): every output bitwise (prefill 2048: P2950 off /
  on × plain and 1 / 3 / 4 ranges; decode M 1, 36), moe_scratch_bytes and the routed prefill layer's ms, old / new
  --q8: only prefill_8bit's up / down (moe.h; int8 and fp8): the kernels' y before the output transform (raw probe) vs
  an fp64 reference of the 8-bit formula (exact products and block sums; the down on the kernels' own gathered operand),
  the up's 8-bit epilogue and the down's dn_finish bitwise vs torch on that raw y, rows alone == inside 4096 and P4500's
  ranges == plain (bitwise), rel rms of yq vs A16; ms (up, down; A16 vs the two forms, two CTA shapes) at 4096 and 2048
  rows vs the floors (--no-time: correctness only)
Mixed widths (moe.h; the ergoq-2 pack: one width an expert, K 2 / 2.5 / 3 / 3.5 / 4): a layer whose experts differ is
packed back to back with widths.h's offsets and runs the mixed kernels through set_mix's tables — every check above
then runs on it as on a one-width layer (1. checks one expert of every (side, width) present; the reference decodes
each expert at its own width; the floors count each distinct expert's bytes at its width).
  --one KU,KD: the layer replaced by a one-width layer made of its experts of width KU (ups) / KD (downs), the 256 slots
  filled cyclically (each slot's trellis with its own suh / svh) — e.g. the checks above, or --xh, on one width
  --mixeq: on a one-width layer (--one, or a one-width pack): the mixed kernels with an all-equal table == the one-width
  kernels, the four ranks, bitwise — ids, xq, yq, Σ y² and out of decode M 1 / 32 and prefill 2048 (P2950 off / on,
  plain and 4 ranges), prefill_8bit int8 (plain and 4 ranges); ms of both on rank 0 (dec M 1 / 32 up + down, prefill
  2048 up + down, A16 and prefill_8bit int8) — the dispatch's cost (--no-time: bits only)"""
import argparse
import os
import statistics
import sys
import time

import torch
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--log", default="/tmp/build-moe.log")
ap.add_argument("--pack", default="/models/Ergo-EXL3-3.08bpw")
ap.add_argument("--ref", default="/work/ref", help="the reference dumps (<prompt>.safetensors: lNN.out, lNN.attn)")
ap.add_argument("--layer", type=int, default=10)
ap.add_argument("--no-time", action="store_true")
ap.add_argument("--build", action="store_true", help="build the extensions only (no GPU work)")
ap.add_argument("--part", type=int, default=0, help="P4500 only: the member-range up / down in this many ranges vs "
                "moe_up / moe_down (prefill 2048 rows, the four ranks: bitwise) and their ms on rank 0, then stop")
ap.add_argument("--pf2", action="store_true", help="P2950 / P2951 only: the prefill up / down (plain and P4500 ranges) "
                "patch on == off (2048 rows, random and real-mix routing, the four ranks: bitwise) and their ms on rank "
                "0 vs the FLOP and byte floors, then stop")
ap.add_argument("--q8", action="store_true", help="prefill_8bit only (int8 and fp8): correctness vs the 8-bit "
                "reference, batch invariance, P4500 ranges, rel rms vs A16, then (unless --no-time) ms vs the floors")
ap.add_argument("--q8-time", action="store_true", help="--q8's ms only (the checks passed before: not repeated)")
ap.add_argument("--xh", default="", metavar="DIR", help="xh per member range only: every output bitwise vs the kernels "
                "built from DIR/kernels/moe (as before the change), the scratch bytes and the routed prefill layer's ms "
                "old / new (2112-row scratches, the engine's max_rows + kRowSlack), then stop")
ap.add_argument("--one", default="", metavar="KU,KD", help="a one-width layer made of the layer's experts of these widths "
                "(ups KU, downs KD; e.g. 3,4 or 2,3)")
ap.add_argument("--mixeq", action="store_true", help="the mixed kernels with an all-equal table == the one-width kernels "
                "(a one-width layer: --one or a one-width pack), bitwise, and their ms, then stop")
a = ap.parse_args()
m = ext.load("moe", ["src/kernels/moe/moe.cu", "src/model/patches.cc"], log=a.log)


def load_ref(d):
    """the reference module (--xh): tests/bind/moe.cpp + DIR/kernels/moe/moe.cu + src/model/patches.cc, DIR first on the
    include path (its moe.h and p2950_pf.cuh) — its own symbols, patch switches and scratches"""
    import contextlib
    import io
    from torch.utils import cpp_extension
    d = os.path.abspath(d)
    bdir = os.path.join(ext.CACHE, "moe_ref")
    os.makedirs(bdir, exist_ok=True)
    srcs = [os.path.join(ext.ROOT, "tests", "bind", "moe.cpp"), os.path.join(d, "kernels", "moe", "moe.cu"),
            os.path.join(ext.ROOT, "src", "model", "patches.cc")]
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            return cpp_extension.load(name=f"{ext.nm.SHORT}_moe_ref", sources=srcs,
                                      extra_include_paths=[d, os.path.join(ext.ROOT, "src")],
                                      extra_cflags=["-O3", "-std=c++17"] + ext.NAMES, extra_cuda_cflags=ext.FLAGS,
                                      build_directory=bdir, with_cuda=True, verbose=True)
    finally:
        with open(a.log, "a") as f:
            f.write(buf.getvalue())


mref = load_ref(a.xh) if a.xh else None
try:
    msh = ext.load("moe_sh", ["src/kernels/moe/shared.cu", "tests/bind/exl3d_k.cu"], log=a.log)
except Exception as ex:  # the dense library not ready: the shared quarter from torch (fp32 GEMMs)
    msh = None
    print(f"[moe] shared quarter: dense library does not build ({type(ex).__name__}); see {a.log}", flush=True)
if a.build:
    print("[moe] built", flush=True)
    sys.exit(0)

dev = torch.device("cuda")
H, E, TOPK, I, IQ, HQ, W4 = 8192, 256, 8, 4096, 1024, 2048, 4
HAD = 0.088388347648
GBS = 273e9
SCALE = 2.8284271247461903
EPS = 1e-12
fails = []
t0 = time.time()


def ok(cond, what):
    print(f"[moe] {'ok  ' if cond else 'FAIL'} {what}", flush=True)
    if not cond:
        fails.append(what)


def bf(x):
    return x.bfloat16().float()


# ---- EXL3 mul1 reference -------------------------------------------------------------------------------------------
def f16_of(u16):  # int64 tensor of 16-bit patterns → fp16
    return (((u16 + 32768) % 65536) - 32768).to(torch.int16).view(torch.float16)


def mul1_lut(device):  # fp16(h · k_inv + k_bias), h = fp16 bits 0x6400 + bytesum(s · 0x83DCD12D): one rounding
    s = torch.arange(65536, dtype=torch.int64, device=device)
    x = (s * 0x83DCD12D) & 0xFFFFFFFF
    bs = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + ((x >> 24) & 0xFF)
    h = f16_of(0x6400 + bs).double()
    kinv = f16_of(torch.tensor([0x1EEE], device=device)).double()
    kb = f16_of(torch.tensor([0xC931], device=device)).double()
    return (h * kinv + kb).half()


def tile_perm(device):  # ring position → row-major element (tensor_core_perm)
    perm = []
    for t in range(32):
        r0, c0 = (t % 4) * 2, t // 4
        rows = (r0, r0 + 1, r0 + 8, r0 + 9)
        perm += [rows[j % 4] * 16 + (c0 if j < 4 else c0 + 8) for j in range(8)]
    return torch.tensor(perm, dtype=torch.int64, device=device)


def states(tr):
    """trellis int16 [kt, nt, 16K] → the tiles' 16-bit states [kt·nt, 256]: state p = the 16 bits ending at bit
    ⌊(p+1)·2K / 2⌋ — (p+1)K, or at half-integer K the prefix sum of KA / KA + 1 new bits (tools/ref/exl3_ref.py
    window_end; exllamav3 b1adc573 quant/frac.cu) — MSB-first, mod 256K"""
    kt, nt, w16 = tr.shape
    k2, nw = w16 // 8, w16 // 2
    u = tr.reshape(-1, w16).to(torch.int64) & 0xFFFF
    u32 = u[:, 0::2] | (u[:, 1::2] << 16)
    p = torch.arange(256, device=tr.device)
    b0 = ((p + 1) * k2 // 2 - 16) % (128 * k2)
    i0, off = b0 // 32, b0 % 32
    cat = (u32[:, i0] << 32) | u32[:, (i0 + 1) % nw]
    return (cat >> (48 - off)) & 0xFFFF


def wprime(tr):
    """trellis int16 [kt, nt, 16K] → W' fp16 [16 kt, 16 nt] (states() through the mul1 LUT, tensor_core_perm)."""
    tr = tr.to(dev)
    kt, nt, w16 = tr.shape
    u = tr.reshape(-1, w16)
    st = states(tr)
    tile = torch.empty(u.shape[0], 256, dtype=torch.float16, device=dev)
    tile[:, PERM] = LUT[st]
    return tile.view(kt, nt, 16, 16).permute(0, 2, 1, 3).reshape(kt * 16, nt * 16)


def fwht(x, n=128):
    shape = x.shape
    x = x.float().reshape(-1, shape[-1] // n, n)
    s = 1
    while s < n:
        x = x.view(*x.shape[:-1], n // (2 * s), 2, s)
        a_, b_ = x[..., 0, :], x[..., 1, :]
        x = torch.stack((a_ + b_, a_ - b_), dim=-2).reshape(*x.shape[:-3], n)
        s *= 2
    return x.reshape(shape)


LUT, PERM = mul1_lut(dev), tile_perm(dev)


def lin_ref(x, tr, suh, svh, f64=True):
    """EXL3 linear: H128(fp16(H128(x · suh) · 2^-3.5) @ W') · 2^-3.5 · svh in fp32 (GEMM fp64 or fp32)"""
    xh = (fwht(x.float() * suh.float()) * HAD).half()
    wp = wprime(tr)
    g = (xh.double() @ wp.double()).float() if f64 else xh.float() @ wp.float()
    return fwht(g) * HAD * svh.float()


# ---- the layer -----------------------------------------------------------------------------------------------------
L = a.layer
pre = f"layers.{L}."
ff = pre + "feed_forward."
fh = safe_open(os.path.join(a.pack, f"layer-{L:03d}.safetensors"), "pt", device="cpu")
g_ = lambda n: fh.get_tensor(n)  # noqa: E731
router = g_(ff + "gate_kernel").t().contiguous().to(dev)
bias = g_(ff + "router_bias").float().contiguous().to(dev)
enorm = g_(ff + "expert_output_norm.scale").float().to(dev)
snorm = g_(ff + "shared_expert_output_norm.scale").float().to(dev)
UP = [g_(f"{ff}up_proj.{e}.trellis") for e in range(E)]          # CPU int16 [512, 256, 16 Ku]
DN = [g_(f"{ff}down_proj.{e}.trellis") for e in range(E)]        # CPU int16 [256, 512, 16 Kd]
suh_u = torch.stack([g_(f"{ff}up_proj.{e}.suh") for e in range(E)]).to(dev)
svh_u = torch.stack([g_(f"{ff}up_proj.{e}.svh") for e in range(E)]).to(dev)
suh_d = torch.stack([g_(f"{ff}down_proj.{e}.suh") for e in range(E)]).to(dev)
svh_d = torch.stack([g_(f"{ff}down_proj.{e}.svh") for e in range(E)]).to(dev)
SH = {k: g_(ff + f"shared_{k}") for k in ("up_proj.trellis", "up_proj.suh", "up_proj.svh", "down_proj.trellis",
                                          "down_proj.suh", "down_proj.svh")}
SH = {k: v.to(dev) for k, v in SH.items()}
if a.one:  # a one-width layer of this layer's experts at KU / KD (slot e = the e-th of them, cyclically)
    want = [float(x) for x in a.one.split(",")]
    su_ = [e for e in range(E) if UP[e].shape[2] / 16 == want[0]]
    sd_ = [e for e in range(E) if DN[e].shape[2] / 16 == want[1]]
    if not su_ or not sd_:
        raise SystemExit(f"--one {a.one}: layer {L} has {len(su_)} ups / {len(sd_)} downs at those widths")
    pu, pd = [su_[e % len(su_)] for e in range(E)], [sd_[e % len(sd_)] for e in range(E)]
    UP, DN = [UP[i] for i in pu], [DN[i] for i in pd]
    suh_u, svh_u, suh_d, svh_d = suh_u[pu], svh_u[pu], suh_d[pd], svh_d[pd]
    print(f"[moe] --one {a.one}: slots from {len(su_)} ups / {len(sd_)} downs of layer {L}", flush=True)
K2U = [UP[e].shape[2] // 8 for e in range(E)]  # k2 = 2K an expert (16·K int16 a tile)
K2D = [DN[e].shape[2] // 8 for e in range(E)]
one_u, OU, WU = m.side_plan(K2U, True)        # widths.h: one width (its k2) or 0 = mixed, offsets, words
one_d, OD, WD = m.side_plan(K2D, False)
MIXED = one_u == 0 or one_d == 0
QW = lambda k2: 131072 * k2  # noqa: E731  (moe_q_words: uint32 of a packed quarter, up and down alike)
# pack every rank's quarters, back to back by expert (a one-width side: offsets e · words, the engine's layout)
TU = [torch.empty(WU, dtype=torch.int32, device=dev) for _ in range(W4)]
TD = [torch.empty(WD, dtype=torch.int32, device=dev) for _ in range(W4)]
for e in range(E):
    up_e, dn_e = UP[e].to(dev), DN[e].to(dev)
    for r in range(W4):
        tu, td = m.pack_q(up_e[:, 64 * r:64 * r + 64].contiguous(), dn_e[:, 128 * r:128 * r + 128].contiguous())
        TU[r][OU[e]:OU[e] + QW(K2U[e])].copy_(tu), TD[r][OD[e]:OD[e] + QW(K2D[e])].copy_(td)


def qu(r, e):  # rank r's packed up / down quarter of expert e
    return TU[r][OU[e]:OU[e] + QW(K2U[e])]


def qd(r, e):
    return TD[r][OD[e]:OD[e] + QW(K2D[e])]


def table(off, k2):  # set_mix's [256, 2] int32 (word offset, k2)
    return torch.tensor([[o, k] for o, k in zip(off, k2)], dtype=torch.int32, device=dev)


EU = table(OU, K2U) if one_u == 0 else torch.empty(0, dtype=torch.int32, device=dev)
ED = table(OD, K2D) if one_d == 0 else torch.empty(0, dtype=torch.int32, device=dev)
SETR = [(router, bias, TU[r], TD[r], suh_u, svh_u[:, IQ * r:IQ * (r + 1)].contiguous(),
         suh_d[:, IQ * r:IQ * (r + 1)].contiguous(), svh_d[:, HQ * r:HQ * (r + 1)].contiguous(),
         enorm[:, HQ * r:HQ * (r + 1)].contiguous(), one_u or 6, one_d or 6) for r in range(W4)]
for r in range(W4):
    m.set_rank(r, *SETR[r])
    m.set_mix(r, EU, ED)
    m.scratch(r, 4096)
ku, kd = sum(K2U) / (2 * E), sum(K2D) / (2 * E)  # mean widths (one width: that K)
SCB = (H + IQ + IQ + HQ) * 2 + HQ * 4  # a quarter's scales and norm (suh_u, svh_u, suh_d, svh_d fp16; enorm fp32)


def qbytes(ex):  # bytes a rank reads for the experts ex (a quarter of each: trellises at their widths, scales, norm)
    return sum((QW(K2U[e]) + QW(K2D[e])) * 4 + SCB for e in ex)


SNQ = [snorm[HQ * r:HQ * (r + 1)].contiguous() for r in range(W4)]
if msh is not None:
    for r in range(W4):
        msh.set_shared(r, SH["up_proj.trellis"][:, 128 * r:128 * r + 128].contiguous(), SH["up_proj.suh"],
                       SH["up_proj.svh"][HQ * r:HQ * (r + 1)].contiguous(),
                       SH["down_proj.trellis"][:, 128 * r:128 * r + 128].contiguous(), SH["down_proj.suh"],
                       SH["down_proj.svh"][HQ * r:HQ * (r + 1)].contiguous(), SNQ[r], 4096)
QB = qbytes(range(E)) / E  # a quarter's mean bytes (trellis, scales, norm)
hist = lambda ks: " ".join(f"{k / 2:g}:{ks.count(k)}" for k in sorted(set(ks)))  # noqa: E731
print(f"[moe] layer {L}: up K {ku:g} ({hist(K2U)}), down K {kd:g} ({hist(K2D)}) — "
      f"{'mixed: tables (up ' + str(one_u) + ', down ' + str(one_d) + ')' if MIXED else 'one width'}, shared K "
      f"{SH['up_proj.trellis'].shape[2] // 16} · a quarter {QB / 2**20:.2f} MiB (mean) · scratch 128 rows "
      f"{m.scratch_bytes(128) / 2**20:.1f} MiB, 4096 rows {m.scratch_bytes(4096) / 2**20:.0f} MiB · "
      f"{time.time() - t0:.0f} s", flush=True)

# 1. W' of packed quarters == the torch decoder's whole matrices, the quarter's columns (every rank): expert 7, and the
# first expert of every (side, width) of the layer
wex = sorted({7} | {K2U.index(k) for k in set(K2U)} | {K2D.index(k) for k in set(K2D)})
bad = 0
for e in wex:
    wue, wde = wprime(UP[e]), wprime(DN[e])
    for r in range(W4):
        pu_, pd_ = m.wprime(qu(r, e), qd(r, e), K2U[e], K2D[e])
        bad += int((pu_.view(torch.int16) != wue[:, IQ * r:IQ * (r + 1)].view(torch.int16)).sum())
        bad += int((pd_.view(torch.int16) != wde[:, HQ * r:HQ * (r + 1)].view(torch.int16)).sum())
    del wue, wde
ok(bad == 0, f"W' of the packed quarters (4 ranks, experts {wex}: up K {sorted({K2U[e] / 2 for e in wex})}, down K "
   f"{sorted({K2D[e] / 2 for e in wex})}) == torch decoder of the whole matrices, quarter columns: {bad} values differ")


# ---- inputs --------------------------------------------------------------------------------------------------------
def real_rows():
    """layer L's FFN input of the reference dumps: x2 = bf16(rms_norm32(c_b·A + c_r·h) · w_ffn_norm), h = l(L-1).out,
    A = lL.attn (ergo_ref.py: residual gate c.) — 4 prompts × their dumped rows"""
    s = fh.get_tensor(pre + "post_attention_residual.scale").float().to(dev)
    w_ffn = fh.get_tensor(pre + "ffn_norm.weight").float().to(dev)
    sg = torch.sigmoid(s)
    cr = torch.where(s < 1, torch.sqrt(1 - sg * sg), sg * torch.sqrt(2 * torch.exp(-s) + torch.exp(-2 * s)))
    out, refids = [], []
    for n in ("code", "reason", "tools", "long"):
        p = os.path.join(a.ref, f"{n}.safetensors")
        if not os.path.exists(p):
            continue
        with safe_open(p, "pt", device="cpu") as d:
            h = d.get_tensor(f"l{L - 1:02d}.out").float().to(dev)
            A = d.get_tensor(f"l{L:02d}.attn").float().to(dev)
            refids.append(d.get_tensor(f"l{L:02d}.ids").int())
        h1 = sg * A + cr * h
        out.append(bf(h1 * torch.rsqrt(h1.pow(2).mean(1, keepdim=True) + EPS) * w_ffn).bfloat16().contiguous())
        RN.append(h1 * torch.rsqrt(h1.pow(2).mean(1, keepdim=True) + EPS))
    return out, refids


RN = []  # the real rows before ffn_norm's weight (--pf2's real-mix rows)


def rand_rows(n, seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn(n, H, generator=g, device=dev)
    w_ffn = fh.get_tensor(pre + "ffn_norm.weight").float().to(dev)
    return bf(x * torch.rsqrt(x.pow(2).mean(1, keepdim=True) + EPS) * w_ffn).bfloat16().contiguous()


RR, RIDS = real_rows()
if len(RR) < 4:
    print(f"[moe] reference dumps: {len(RR)} of 4 prompts in {a.ref}: random rows stand in", flush=True)
    RR = [rand_rows(37, 100 + i) for i in range(4)]
X32 = torch.cat([x[:8] for x in RR]).contiguous()     # c4 verify: 4 sequences × 8 rows
X36 = torch.cat([x[:9] for x in RR]).contiguous()     # 4 × 9
XP = rand_rows(4096, 11)


def part_check(G, T=2048):
    """P4500: up_rot + up_part × G (xq by member into one xgm: every rank's piece, the all-gather implicit) and
    down_part × G vs moe_up → xg → moe_down, the four ranks: xq, yq and the block squares (via ss) bitwise; ms rank 0"""
    x = XP[:T].contiguous()
    ids, _ = m.route(0, x, False)
    P_ = T * TOPK
    bd = [P_ * g // G for g in range(G + 1)]
    sd0 = torch.zeros(T, HQ, dtype=torch.bfloat16, device=dev)  # (ss: the routed block squares, + 0)
    xq, yb, sb = [], [], []
    for r in range(W4):
        m.plan_ids(r, ids, False)
        xq.append(m.up(r, x, ids, False))
    xg = torch.stack([q.view(T, TOPK, IQ) for q in xq], 1).reshape(T, 4 * TOPK * IQ).contiguous()
    for r in range(W4):
        m.poison(r)
        m.down(r, xg, False)
        yb.append(m.yq(r, T))
        sb.append(m.ss(r, sd0))
    xgm = torch.full((P_, I), float("nan"), dtype=torch.float16, device=dev)
    for r in range(W4):
        m.poison(r)
        m.up_rot(r, x, ids)
        for g in range(G):
            m.up_part(r, T, bd[g], bd[g + 1], xgm, r * IQ, I)
    mem = m.plan_state(0)[2].long()  # member m's pair index
    bx = sum(int((xgm[:, IQ * r:IQ * (r + 1)].view(torch.int16) != xq[r].view(P_, IQ)[mem].view(torch.int16)).sum())
             for r in range(W4))
    by = bs = 0
    for r in range(W4):
        for g in range(G):
            m.down_part(r, T, bd[g], bd[g + 1], xgm)
        by += int((m.yq(r, T).view(torch.int16) != yb[r].view(torch.int16)).sum())
        bs += int((m.ss(r, sd0).view(torch.int32) != sb[r].view(torch.int32)).sum())
    ok(bx == 0 and by == 0 and bs == 0, f"P4500 prefill {T}, {G} member ranges vs moe_up / moe_down (4 ranks): xq "
       f"{bx}, yq {by}, Σ y² {bs} values differ")

    def ms(fn, n=7):
        fn()
        ts = []
        for _ in range(n):
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            torch.cuda.synchronize()
            e0.record()
            fn()
            e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1))
        return statistics.median(ts)
    m.plan_ids(0, ids, False)
    b_up = ms(lambda: m.up_into(0, x, ids, False, xq[0], 8192))
    b_dn = ms(lambda: m.down(0, xg, False))

    def p_up():
        m.up_rot(0, x, ids)
        for g in range(G):
            m.up_part(0, T, bd[g], bd[g + 1], xgm, 0, I)

    def p_dn():
        for g in range(G):
            m.down_part(0, T, bd[g], bd[g + 1], xgm)
    q_up, q_dn = ms(p_up), ms(p_dn)
    print(f"[moe] P4500 prefill {T} rank 0 ms: base up {b_up:.2f} + down {b_dn:.2f} = {b_up + b_dn:.2f} · {G} ranges up "
          f"{q_up:.2f} + down {q_dn:.2f} = {q_up + q_dn:.2f} ({q_up + q_dn - b_up - b_dn:+.2f})", flush=True)


if a.part:
    part_check(a.part)
    print(f"[moe] {'all ok' if not fails else 'FAILED: ' + '; '.join(fails)} ({time.time() - t0:.0f} s)")
    sys.exit(1 if fails else 0)


def pf2_check(T=2048, G=4):
    """P2950 / P2951: the prefill up / down, plain (moe_up → xg → moe_down) and P4500's ranges (up_rot + up_part × G,
    down_part × G), patch on (64- and 128-row items) == off, the four ranks: xq, yq, Σ y² bitwise — random rows and
    real-mix rows (the dumps' rows + noise: a skewed routing). ms on rank 0 (graph replay, L2 flushed) vs the FLOP floor
    (101 TFLOP/s) and the byte floor (the distinct experts' quarters at 237.6 GB/s, GB10's measured read)"""
    gg = torch.Generator(device=dev).manual_seed(12)
    rn = torch.cat(RN)
    n0 = min(rn.shape[0], T)
    w_ffn = fh.get_tensor(pre + "ffn_norm.weight").float().to(dev)
    xr = rn[torch.randint(0, rn.shape[0], (T,), generator=gg, device=dev)] + 0.35 * torch.randn(T, H, generator=gg,
                                                                                               device=dev)
    xr[:n0] = rn[:n0]
    XR = bf(xr * torch.rsqrt(xr.pow(2).mean(1, keepdim=True) + EPS) * w_ffn).bfloat16().contiguous()
    sd0 = torch.zeros(T, HQ, dtype=torch.bfloat16, device=dev)
    P_ = T * TOPK
    bd = [P_ * g // G for g in range(G + 1)]
    # (name, P2950 warps of the up / the down — (0, 0) = off, probe flags: 2 no rotation, 4 no weight loads, timed only);
    # the default (16 / 8) first among the forms
    forms = (("off", (0, 0), 0), ("P2950 16/8", (16, 8), 0), ("P2950 8/8", (8, 8), 0))
    probes = (("16/8 no-rot", (16, 8), 2), ("16/8 no-W", (16, 8), 4))
    print(f"[moe] pf2: resident CTAs an SM: 8 warps {m.pf_occ(8)}, 16 warps {m.pf_occ(16)}", flush=True)

    def setp(nw, fl):
        m.patch("moe_pf_swap", nw[0] > 0)
        if nw[0]:
            m.pf_form(nw[0], nw[1], fl)

    def plain(x, ids):
        xq, yb, sb = [], [], []
        for r in range(W4):
            m.plan_ids(r, ids, False)
            m.poison(r)
            xq.append(m.up(r, x, ids, False))
        xg = torch.stack([q.view(T, TOPK, IQ) for q in xq], 1).reshape(T, 4 * TOPK * IQ).contiguous()
        for r in range(W4):
            m.poison(r)
            m.down(r, xg, False)
            yb.append(m.yq(r, T))
            sb.append(m.ss(r, sd0))
        return xq, xg, yb, sb

    def ranged(x, ids):
        xgm = torch.full((P_, I), float("nan"), dtype=torch.float16, device=dev)
        yb, sb = [], []
        for r in range(W4):
            m.plan_ids(r, ids, False)
            m.poison(r)
            m.up_rot(r, x, ids)
            for g in range(G):
                m.up_part(r, T, bd[g], bd[g + 1], xgm, r * IQ, I)
        for r in range(W4):
            for g in range(G):
                m.down_part(r, T, bd[g], bd[g + 1], xgm)
            yb.append(m.yq(r, T))
            sb.append(m.ss(r, sd0))
        return xgm, yb, sb

    def nd(u, v):
        return sum(int((p.view(torch.int16) != q.view(torch.int16)).sum()) if p.dtype != torch.float32 else
                   int((p.view(torch.int32) != q.view(torch.int32)).sum()) for p, q in zip(u, v))

    flush = torch.ones(64 << 20, dtype=torch.int32, device=dev)
    fsink = torch.empty((), dtype=torch.int32, device=dev)

    def tm(fn, n=5):
        torch.cuda.synchronize()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fn()
        torch.cuda.current_stream().wait_stream(s)
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            fn()
        ts = []
        for _ in range(n):
            torch.amax(flush, dim=0, out=fsink)
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record()
            gr.replay()
            e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1))
        return statistics.median(ts)

    ub = lambda e: QW(K2U[e]) * 4 + (H + 2 * IQ) * 2  # noqa: E731  (an up quarter's bytes: trellis, suh, svh, suh_d)
    db = lambda e: QW(K2D[e]) * 4 + HQ * 2  # noqa: E731
    fl_f = 2 * T * TOPK * H * IQ / 101e12 * 1e3  # up and down alike (8192 × 1024 = 4096 × 2048)
    for tag, x in (("random", XP[:T].contiguous()), ("real-mix", XR)):
        ids, _ = m.route(0, x, False)
        cnt = torch.bincount(ids.flatten().long(), minlength=E)
        nz = cnt[cnt > 0]
        D = int(nz.numel())
        hit = cnt.nonzero().flatten().tolist()
        setp((0, 0), 0)
        xq0, xg0, yb0, sb0 = plain(x, ids)
        mem = m.plan_state(0)[2].long()
        for name, nw, fl in forms[1:]:
            setp(nw, fl)
            xq1, _, yb1, sb1 = plain(x, ids)
            xgm, yb2, sb2 = ranged(x, ids)
            bx2 = sum(int((xgm[:, IQ * r:IQ * (r + 1)].view(torch.int16) != xq0[r].view(P_, IQ)[mem].view(torch.int16))
                          .sum()) for r in range(W4))
            ok(nd(xq1, xq0) == 0 and nd(yb1, yb0) == 0 and nd(sb1, sb0) == 0 and bx2 == 0 and nd(yb2, yb0) == 0 and
               nd(sb2, sb0) == 0,
               f"{name} == off, prefill {T} {tag} (4 ranks): plain xq {nd(xq1, xq0)}, yq {nd(yb1, yb0)}, Σ y² "
               f"{nd(sb1, sb0)} · {G} ranges xq {bx2}, yq {nd(yb2, yb0)}, Σ y² {nd(sb2, sb0)} values differ")
        xq = torch.empty(T, 8192, dtype=torch.float16, device=dev)
        xgm = torch.zeros(P_, I, dtype=torch.float16, device=dev)
        m.plan_ids(0, ids, False)
        res = {}
        for name, nw, fl in probes:
            setp(nw, fl)
            res[name] = (tm(lambda: m.up_into(0, x, ids, False, xq, 8192)),
                         tm(lambda: m.down(0, xg0, False)) if fl & 4 else 0.0, 0.0, 0.0)
        for name, nw, fl in forms:
            setp(nw, fl)
            u = tm(lambda: m.up_into(0, x, ids, False, xq, 8192))
            d = tm(lambda: m.down(0, xg0, False))

            def p_up():
                m.up_rot(0, x, ids)
                for g in range(G):
                    m.up_part(0, T, bd[g], bd[g + 1], xgm, 0, I)

            def p_dn(on=nw[0] > 0):
                if on:  # P2950: a chain's first down_part waits before its operand (moe_up_rot starts the chain)
                    m.up_rot(0, x, ids)
                for g in range(G):
                    m.down_part(0, T, bd[g], bd[g + 1], xgm)
            res[name] = (u, d, tm(p_up), tm(p_dn))
        fl_b = sum(ub(e) for e in hit) / 237.6e9 * 1e3, sum(db(e) for e in hit) / 237.6e9 * 1e3
        print(f"[moe] pf2 {tag}: {D} experts, pairs/expert p50 {int(nz.median())} max {int(nz.max())} · floors a "
              f"kernel: FLOP {fl_f:.2f} ms (101 TF) · bytes up {fl_b[0]:.2f} / down {fl_b[1]:.2f} ms (237.6 GB/s)",
              flush=True)
        for name, (u, d, pu, pd) in res.items():
            if not pu:
                print(f"[moe] pf2 {tag} {name:18s}: up {u:.2f}" + (f" · down {d:.2f}" if d else "") + " ms (probe)",
                      flush=True)
                continue
            print(f"[moe] pf2 {tag} {name:18s}: up {u:.2f} + down {d:.2f} = {u + d:.2f} ms ({(u + d) / (2 * fl_f):.2f}× "
                  f"FLOP, {(u + d) / sum(fl_b):.2f}× bytes) · {G} ranges up {pu:.2f} + down {pd:.2f} = {pu + pd:.2f}",
                  flush=True)
    setp((16, 8), 0)


if a.pf2:
    pf2_check()
    print(f"[moe] {'all ok' if not fails else 'FAILED: ' + '; '.join(fails)} ({time.time() - t0:.0f} s)")
    sys.exit(1 if fails else 0)


def xh_check(R, T=2048, MR=2112):
    """xh per member range: the new kernels (m) == the kernels before (R), the four ranks, each module its own MR-row
    scratches and patch switches: ids, w, xq (plain) / xgm (ranges), yq, Σ y² partials and the combined out, bitwise —
    prefill T rows (P2950 off / on × plain and 1 / 3 / 4 member ranges: a range larger than xh runs in pieces) and decode
    M 1 / 36 (real rows); the scratch poisoned before the up and before the down. Then moe_scratch_bytes(MR) and the
    routed prefill layer's ms on rank 0 (route, up_rot + up_part × 4, down_part × 4, ss, combine — P4500's form; graph
    replay, L2 flushed) for P2950 on (the default) and off, old / new."""
    for r in range(W4):
        R.set_rank(r, *SETR[r])
        R.scratch(r, MR), m.scratch(r, MR)
    b0, b1 = R.scratch_bytes(MR), m.scratch_bytes(MR)
    print(f"[moe] xh: moe_scratch_bytes({MR}) {b0} → {b1} B ({b0 / 2**20:.1f} → {b1 / 2**20:.1f} MiB, "
          f"{(b0 - b1) / 2**30:.3f} GiB freed a rank)", flush=True)
    gs = torch.Generator(device=dev).manual_seed(5)
    SD = [torch.randn(T, HQ, generator=gs, device=dev).bfloat16().contiguous() for _ in range(W4)]

    def chain(mod, x, dec, G):
        n = x.shape[0]
        P_ = n * TOPK
        ids, w = mod.route(0, x, dec)
        xs, ys, ss = [], [], []
        if G == 0:
            for r in range(W4):
                mod.plan_ids(r, ids, dec)
                mod.poison(r)
                xs.append(mod.up(r, x, ids, dec))
            xg = torch.stack([q.view(n, TOPK, IQ) for q in xs], 1).reshape(n, 4 * TOPK * IQ).contiguous()
            for r in range(W4):
                mod.poison(r)
                mod.down(r, xg, dec)
                ys.append(mod.yq(r, n)), ss.append(mod.ss(r, SD[r][:n]))
        else:
            bd = [P_ * g // G for g in range(G + 1)]
            xgm = torch.full((P_, I), float("nan"), dtype=torch.float16, device=dev)
            for r in range(W4):
                mod.plan_ids(r, ids, False)
                mod.poison(r)
                mod.up_rot(r, x, ids)
                for g in range(G):
                    mod.up_part(r, n, bd[g], bd[g + 1], xgm, r * IQ, I)
            xs = [xgm]
            for r in range(W4):
                mod.poison(r)
                for g in range(G):
                    mod.down_part(r, n, bd[g], bd[g + 1], xgm)
                ys.append(mod.yq(r, n)), ss.append(mod.ss(r, SD[r][:n]))
        st = ((ss[0] + ss[1]) + ss[2]) + ss[3]
        out = torch.cat([mod.combine(r, SNQ[r], st, SD[r][:n], ids, w) for r in range(W4)], 1)
        return [ids, w] + xs + ys + ss + [out]

    def nd(u, v):
        return sum(int((p.view(torch.int16) != q.view(torch.int16)).sum()) if p.element_size() == 2 else
                   int((p.view(torch.int32) != q.view(torch.int32)).sum()) for p, q in zip(u, v))

    def run(x, dec, G, tag):
        o0, o1 = chain(R, x, dec, G), chain(m, x, dec, G)
        d = nd(o0, o1)
        ok(d == 0 and bool(torch.isfinite(o1[-1].float()).all()),
           f"xh {tag}: new == old (4 ranks: ids, w, xq, yq, Σ y², out): {d} values differ, out finite")

    x = XP[:T].contiguous()
    for on in (False, True):
        for mod in (R, m):
            mod.patch("moe_pf_swap", on)
        for G in (0, 1, 3, 4):
            run(x, False, G, f"prefill {T} P2950 {'on ' if on else 'off'} " + (f"{G} ranges" if G else "plain"))
    run(RR[0][:1].contiguous(), True, 0, "decode M 1")
    run(X36, True, 0, "decode M 36")

    flush = torch.ones(64 << 20, dtype=torch.int32, device=dev)
    fsink = torch.empty((), dtype=torch.int32, device=dev)

    def tm(fn, n=7):
        torch.cuda.synchronize()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fn()
        torch.cuda.current_stream().wait_stream(s)
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            fn()
        ts = []
        for _ in range(n):
            torch.amax(flush, dim=0, out=fsink)
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record()
            gr.replay()
            e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1))
        return statistics.median(ts)

    G = 4
    P_ = T * TOPK
    bd = [P_ * g // G for g in range(G + 1)]
    rid = torch.empty(T, TOPK, dtype=torch.int32, device=dev)
    rwt = torch.empty(T, TOPK, device=dev)
    xgm = torch.zeros(P_, I, dtype=torch.float16, device=dev)
    ssb = torch.zeros(T, 12, device=dev)
    outb = torch.empty(T, HQ, dtype=torch.bfloat16, device=dev)

    def layer(mod):
        mod.route_into(0, x, False, rid, rwt)
        mod.up_rot(0, x, rid)
        for g in range(G):
            mod.up_part(0, T, bd[g], bd[g + 1], xgm, 0, I)
        for g in range(G):
            mod.down_part(0, T, bd[g], bd[g + 1], xgm)
        mod.ss_into(0, SD[0], ssb)
        mod.combine_into(0, SNQ[0], ssb, SD[0], rid, rwt, outb, HQ)
    for on in (True, False):
        res = []
        for mod in (R, m):
            mod.patch("moe_pf_swap", on)
            res.append(tm(lambda: layer(mod)))
        print(f"[moe] xh: routed MoE prefill layer {T} rows, {G} ranges, P2950 {'on (default)' if on else 'off'}, rank 0: "
              f"{res[0]:.2f} → {res[1]:.2f} ms ({res[1] - res[0]:+.2f})", flush=True)
    for mod in (R, m):
        mod.patch("moe_pf_swap", True)
    # the decode kind's up + down, old / new (a one-width layer: the kernels' refactor into bodies, nothing else)
    for n, xT in ((1, RR[0][:1]), (32, X32)):
        xT = xT.contiguous()
        ids, _ = m.route(0, xT, True)
        xq = torch.empty(n, 8192, dtype=torch.float16, device=dev)
        xg = torch.zeros(n, 32768, dtype=torch.float16, device=dev)
        res = []
        for mod in (R, m):
            mod.plan_ids(0, ids, True)
            res.append(tm(lambda: (mod.up_into(0, xT, ids, True, xq, 8192), mod.down(0, xg, True)), 15) * 1e3)
        print(f"[moe] xh: decode M {n} up + down, rank 0: {res[0]:.1f} → {res[1]:.1f} µs ({res[1] - res[0]:+.1f})",
              flush=True)


def q8_check():
    """prefill_8bit (moe.h; fmt_exl3.cuh "8-bit forms"), both forms, the four ranks (rank 0's down for the checks)."""
    Q8A, Q8B = 0.027069091796875, 0.008335472
    st = torch.arange(65536, dtype=torch.int64, device=dev)
    xx = (st * 0x83DCD12D) & 0xFFFFFFFF
    bs = (xx & 0xFF) + ((xx >> 8) & 0xFF) + ((xx >> 16) & 0xFF) + ((xx >> 24) & 0xFF)
    LUTS = [(((bs + 2) >> 2) - 128).double(), LUT.float().to(torch.float8_e4m3fn).double()]  # int8 q / e4m3 of v
    kk = torch.arange(128, device=dev)
    SLOT = (kk & ~15) | (((kk & 7) >> 1) << 2) | (kk & 1) | (((kk & 15) >> 3) << 1)  # q8_slot: storage place of k

    def wdec(tr, fm):  # trellis [kt, nt, 16K] → the form's weight values fp64 [16 kt, 16 nt] (wprime's decode)
        tr = tr.to(dev)
        kt, nt, w16 = tr.shape
        stt = states(tr)  # (any width: half-integer K too)
        tile = torch.empty(kt * nt, 256, dtype=torch.float64, device=dev)
        tile[:, PERM] = LUTS[fm][stt]
        return tile.view(kt, nt, 16, 16).permute(0, 2, 1, 3).reshape(kt * 16, nt * 16)

    def fdiv(a_, b_):  # IEEE fp32 division of tensors (a scalar operand may become a reciprocal multiply)
        return torch.div(a_, b_)

    def quant(x, fm):  # x fp32 [n, k] → (q fp64 [n, k], s fp32 [n, k/128], Σq fp32) per 128-block, the kernels' rule
        xb = x.view(x.shape[0], -1, 128)
        am = xb.abs().amax(-1, keepdim=True)
        top = torch.full_like(am, 127.0 if fm == 0 else 448.0)
        inv = torch.where(am > 0, fdiv(top, am), torch.zeros_like(am))
        sc = fdiv(am, top)
        if fm == 0:
            q = torch.round(xb * inv)
            return q.reshape(x.shape).double(), sc[..., 0], q.sum(-1)
        q = (xb * inv).to(torch.float8_e4m3fn)
        return q.float().reshape(x.shape).double(), sc[..., 0], None

    def rot(x, suh):  # fp32 H128(x · suh) · 2^-3.5 (the kernels' operations and order)
        return fwht(x.float() * suh.float()) * HAD

    def piece_parts(pc, fm):  # [n, PC] uint8 pieces → (k-ordered values fp64 [n, 1024], s fp32 [n, 8], zs fp32 [n, 8])
        b = pc[:, :1024].reshape(-1, 8, 128)[:, :, SLOT].reshape(-1, 1024)
        v = b.view(torch.int8).double() if fm == 0 else b.view(torch.float8_e4m3fn).float().double()
        sv_ = pc[:, 1024:1056].contiguous().view(torch.float32)
        zs = pc[:, 1056:1088].contiguous().view(torch.float32) if fm == 0 else None
        return v, sv_, zs

    def q8_bytes(x, fm):  # x fp32 [n, 1024] → (pieces' 1024 bytes in q8_slot order, s, zs) as the up epilogue
        xb = x.view(x.shape[0], 8, 128)
        am = xb.abs().amax(-1, keepdim=True)
        top = torch.full_like(am, 127.0 if fm == 0 else 448.0)
        inv = torch.where(am > 0, fdiv(top, am), torch.zeros_like(am))
        sc = fdiv(am, top)
        if fm == 0:
            q = torch.round(xb * inv).to(torch.int8)
            zs = sc[..., 0] * q.float().sum(-1)
        else:
            q = (xb * inv).to(torch.float8_e4m3fn)
            zs = None
        by = torch.empty(x.shape[0], 8, 128, dtype=torch.uint8, device=dev)
        by[:, :, SLOT] = q.view(torch.uint8)
        return by.reshape(-1, 1024), sc[..., 0], zs

    def run_plain(x, ids, fm, rk=(0,)):  # 4 ranks' up8 → gathered xg [T, 32 PC] → down8 on ranks rk → (xq, xg, yq, Σy²)
        T = x.shape[0]
        PC = m.q8_piece(fm)
        xq = []
        for r in range(W4):
            m.plan_ids(r, ids, False)
            m.poison(r)
            o = torch.empty(T, 8 * PC, dtype=torch.uint8, device=dev)
            m.up8_into(r, x, ids, fm, o, 0, 8 * PC)
            xq.append(o)
        xg = torch.stack(xq, 1).reshape(T, 32 * PC).contiguous()
        yb, sb = [], []
        sd0 = torch.zeros(T, HQ, dtype=torch.bfloat16, device=dev)
        for r in rk:
            m.poison(r)
            m.down8(r, xg, fm)
            yb.append(m.yq(r, T).clone())
            sb.append(m.ss(r, sd0))
        return xq, xg, yb, sb

    def nd(u, v):
        return sum(int((p.contiguous().view(torch.uint8) != q.contiguous().view(torch.uint8)).sum()) for p, q in zip(u, v))

    xs = XP[:256].contiguous()
    T0 = xs.shape[0]
    ids0, _ = m.route(0, xs, False)
    ids_ = {}
    if a.q8_time:
        ids_[0] = m.route(0, XP.contiguous(), False)[0]
    for fm, nm_ in (() if a.q8_time else ((0, "int8"), (1, "fp8"))):
        PC = m.q8_piece(fm)
        # 1. raw y of the up (4 ranks) and its epilogue, the down's raw y (rank 0) and dn_finish — T 256
        rawu = [torch.zeros(T0 * TOPK, IQ, device=dev) for _ in range(W4)]
        xq = []
        bad_ep = 0
        for r in range(W4):
            m.plan_ids(r, ids0, False)
            m.q8_form(16, 8, rawu[r])
            o = torch.zeros(T0, 8 * PC, dtype=torch.uint8, device=dev)
            m.up8_into(r, xs, ids0, fm, o, 0, 8 * PC)
            m.q8_form(16, 8, torch.empty(0, device=dev))
            m.up8_into(r, xs, ids0, fm, o, 0, 8 * PC)
            xq.append(o)
            # the epilogue in torch on the raw y: every pair of the rank
            e_ = ids0.flatten().long()
            v = fwht(rawu[r]) * HAD
            u = bf(v * svh_u[e_, IQ * r:IQ * (r + 1)].float())
            u = torch.relu(u)
            xa = fwht(bf(u * u) * suh_d[e_, IQ * r:IQ * (r + 1)].float()) * HAD
            by, sc, zs = q8_bytes(xa, fm)
            got = o.view(T0 * TOPK, PC)
            bad_ep += int((got[:, :1024] != by).sum()) + int((got[:, 1024:1056].contiguous().view(torch.float32) !=
                                                               sc).sum())
            if fm == 0:
                bad_ep += int((got[:, 1056:1088].contiguous().view(torch.float32) != zs).sum())
        xg = torch.stack(xq, 1).reshape(T0, 32 * PC).contiguous()
        rawd = torch.zeros(T0 * TOPK, HQ, device=dev)
        m.plan_ids(0, ids0, False)
        m.q8_form(16, 8, rawd)
        m.down8(0, xg, fm)
        m.q8_form(16, 8, torch.empty(0, device=dev))
        m.down8(0, xg, fm)
        yq0 = m.yq(0, T0)
        e_ = ids0.flatten().long()
        ydn = bf(fwht(rawd) * HAD * svh_d[e_, :HQ].float()).bfloat16()
        bad_dn = int((ydn.view(torch.int16) != yq0.view(torch.int16)).sum())
        ok(bad_ep == 0 and bad_dn == 0, f"{nm_}: up epilogue (4 ranks, {T0 * TOPK} pairs: bytes, s"
           f"{', zs' if fm == 0 else ''}) and down dn_finish (rank 0) == torch on the kernels' raw y: {bad_ep}, {bad_dn} "
           f"values differ")
        # the GEMMs vs the fp64 reference: pairs of tokens 0 … 5 (48 pairs), rank 0's up and down
        pairs = list(range(48))
        eu, ru, rd = [], [], []
        for p in pairs:
            t_, k_ = divmod(p, TOPK)
            e = int(ids0[t_, k_])
            xr = rot(xs[t_:t_ + 1], suh_u[e])
            q, sc, sq = quant(xr, fm)
            W = wdec(UP[e][:, :64].contiguous(), fm)
            acc = (q.view(64, 128).unsqueeze(-1) * W.view(64, 128, IQ)).sum(1)  # [64 blocks, 1024] exact
            F = (sc.double().view(64, 1) * acc).sum(0)
            ref = Q8A * F + Q8B * (sc.double() * sq.double()).sum() if fm == 0 else F
            ru.append(((rawu[0][p].double() - ref).abs().max() / ref.pow(2).mean().sqrt()).item())
            eu.append(((rawu[0][p].double() - ref).norm() / ref.norm()).item())
            vals, sv_, zs = piece_parts(xg[t_].view(32, PC)[torch.arange(4, device=dev) * 8 + k_], fm)
            Wd = wdec(DN[e][:, :128].contiguous(), fm)
            acc = (vals.reshape(32, 128).unsqueeze(-1) * Wd.view(32, 128, HQ)).sum(1)
            F = (sv_.double().reshape(32, 1) * acc).sum(0)
            ref = Q8A * F + Q8B * zs.double().sum() if fm == 0 else F
            rd.append(((rawd[p].double() - ref).abs().max() / ref.pow(2).mean().sqrt()).item())
            eu.append(((rawd[p].double() - ref).norm() / ref.norm()).item())
        ok(max(ru) < 1e-4 and max(rd) < 1e-4, f"{nm_}: y before the output transform vs the fp64 8-bit reference "
           f"({len(pairs)} pairs, rank 0): up max |Δ|/rms {max(ru):.1e}, down {max(rd):.1e} · ‖Δ‖/‖ref‖ max "
           f"{max(eu):.1e}")
        # 2. batch invariance: rows 0, 2047, 4095 alone == inside 4096 (the 4 ranks' pieces of the row, yq rank 0)
        x4 = XP.contiguous()
        i4, _ = m.route(0, x4, False)
        ids_[fm] = i4
        xq4, xg4, yb4, _ = run_plain(x4, i4, fm)
        bad = 0
        for i in (0, 2047, 4095):
            _, xg1, yb1, _ = run_plain(x4[i:i + 1].contiguous(), i4[i:i + 1].contiguous(), fm)
            bad += nd([xg1[0]], [xg4[i]]) + nd([yb1[0]], [yb4[0][TOPK * i:TOPK * (i + 1)]])
        ok(bad == 0, f"{nm_}: rows 0, 2047, 4095 alone == inside 4096 (gathered 8-bit row, yq rank 0): {bad} bytes differ")
        del xq4, xg4, yb4
        # 3. P4500's ranges == plain (2048 rows, 4 ranges): pieces by member, yq and Σ y² (rank 0)
        T2, G = 2048, 4
        x2 = XP[:T2].contiguous()
        i2 = i4[:T2].contiguous()
        xq2, xg2, yb2, sb2 = run_plain(x2, i2, fm)
        P_ = T2 * TOPK
        bd = [P_ * g // G for g in range(G + 1)]
        xgm = torch.zeros(P_, 4 * PC, dtype=torch.uint8, device=dev)
        for r in range(W4):
            m.plan_ids(r, i2, False)
            m.poison(r)
            m.up_rot(r, x2, i2)
            for g in range(G):
                m.up_part8(r, T2, bd[g], bd[g + 1], fm, xgm, r * PC, 4 * PC)
        mem = m.plan_state(0)[2].long()
        bx = sum(int((xgm[:, PC * r:PC * (r + 1)] != xq2[r].view(P_, PC)[mem]).sum()) for r in range(W4))
        m.poison(0)
        for g in range(G):
            m.down_part8(0, T2, bd[g], bd[g + 1], fm, xgm)
        sd0 = torch.zeros(T2, HQ, dtype=torch.bfloat16, device=dev)
        by_, bs_ = nd([m.yq(0, T2)], yb2), nd([m.ss(0, sd0)], sb2)
        ok(bx == 0 and by_ == 0 and bs_ == 0, f"{nm_}: P4500 {G} ranges == plain, prefill {T2} (pieces by member, 4 ranks: "
           f"{bx}; yq {by_}, Σ y² {bs_} bytes differ, rank 0)")
        # 4. vs A16 (for information): yq of 2048 rows, rank 0
        xq16 = []
        for r in range(W4):
            m.plan_ids(r, i2, False)
            xq16.append(m.up(r, x2, i2, False))
        xg16 = torch.stack([q.view(T2, TOPK, IQ) for q in xq16], 1).reshape(T2, 4 * TOPK * IQ).contiguous()
        m.down(0, xg16, False)
        y16 = m.yq(0, T2).double()
        rr = float((yb2[0].double() - y16).norm() / y16.norm())
        dq = []
        for r in range(W4):  # the down operand: dequantized 8-bit (value · s) vs A16's fp16 xq
            v_, s_, _ = piece_parts(xq2[r].view(P_, PC), fm)
            dq.append(float((v_.view(P_, 8, 128) * s_.double().view(P_, 8, 1) - xq16[r].view(P_, 8, 128).double()).norm()
                            / xq16[r].double().norm()))
        print(f"[moe] q8 {nm_}: vs A16, prefill {T2} rank 0: yq rel rms {rr:.2e} · the down operand (8-bit · s vs fp16) "
              f"rel rms {max(dq):.2e} (max of 4 ranks)", flush=True)
        del xq2, xg2, yb2, xgm, xq16, xg16
        torch.cuda.empty_cache()
    if a.no_time or fails:
        return
    # 5. ms on rank 0 (graph replay, L2 flushed): up / down, A16 (P2950, default) vs the two forms × CTA shapes
    flush = torch.ones(64 << 20, dtype=torch.int32, device=dev)
    fsink = torch.empty((), dtype=torch.int32, device=dev)

    def tm(fn, n=5):
        torch.cuda.synchronize()
        s_ = torch.cuda.Stream()
        s_.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_):
            fn()
        torch.cuda.current_stream().wait_stream(s_)
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            fn()
        ts = []
        for _ in range(n):
            torch.amax(flush, dim=0, out=fsink)
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record()
            gr.replay()
            e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1))
        return statistics.median(ts)
    for T in (4096, 2048):
        x = XP[:T].contiguous()
        ids = ids_[0][:T].contiguous()
        m.plan_ids(0, ids, False)
        D = m.info(0)[1]
        f8 = 2 * T * TOPK * H * IQ / 206e12 * 1e3  # up and down alike (8192 × 1024 = 4096 × 2048)
        xq = torch.empty(T, 8192, dtype=torch.float16, device=dev)
        xg = torch.zeros(T, 32768, dtype=torch.float16, device=dev)
        u16, d16 = tm(lambda: m.up_into(0, x, ids, False, xq, 8192)), tm(lambda: m.down(0, xg, False))
        line = f"[moe] q8 ms prefill {T} rank 0 ({D} experts): A16 up {u16:.2f} down {d16:.2f}"
        for fm, nm_ in ((0, "int8"), (1, "fp8")):
            PC = m.q8_piece(fm)
            o = torch.zeros(T, 8 * PC, dtype=torch.uint8, device=dev)
            xg8 = torch.zeros(T, 32 * PC, dtype=torch.uint8, device=dev)
            m.up8_into(0, x, ids, fm, xg8, 0, 32 * PC)  # (rank 0's piece; the others' bytes do not change the work)
            for nu, nd_ in ((16, 8), (8, 16)):
                m.q8_form(nu, nd_, torch.empty(0, device=dev))
                u = tm(lambda: m.up8_into(0, x, ids, fm, o, 0, 8 * PC))
                d = tm(lambda: m.down8(0, xg8, fm))
                line += f" · {nm_} {nu}/{nd_} up {u:.2f} down {d:.2f}"
        m.q8_form(16, 8, torch.empty(0, device=dev))
        print(line + f" · floors a kernel: 8-bit {f8:.2f} ms (206 T), A16 {2 * f8:.2f} ms (103 T)", flush=True)


if a.q8 or a.q8_time:
    q8_check()
    print(f"[moe] {'all ok' if not fails else 'FAILED: ' + '; '.join(fails)} ({time.time() - t0:.0f} s)")
    sys.exit(1 if fails else 0)

def mixeq_check(T=2048, G=4):
    """--mixeq: a one-width layer through the one-width kernels (no tables) and through the mixed kernels (set_mix with
    all-equal tables): ids, xq, yq, Σ y² and out bitwise, the four ranks — decode M 1 / 32, prefill T (P2950 off / on,
    plain and G ranges), prefill_8bit int8 (plain and G ranges: pieces, yq, Σ y²); then up + down ms of both on rank 0
    (decode M 1 / 32, prefill T; graph replay, L2 flushed)"""
    if MIXED:
        raise SystemExit("--mixeq needs a one-width layer (--one KU,KD, or a one-width pack)")
    TEU, TED = table(OU, K2U), table(OD, K2D)
    none = torch.empty(0, dtype=torch.int32, device=dev)
    gs = torch.Generator(device=dev).manual_seed(5)
    SD = [torch.randn(T, HQ, generator=gs, device=dev).bfloat16().contiguous() for _ in range(W4)]

    def use(mix):
        for r in range(W4):
            m.set_rank(r, *SETR[r])
            m.set_mix(r, TEU if mix else none, TED if mix else none)

    def chain(x, dec, G_):
        n = x.shape[0]
        P_ = n * TOPK
        ids, w = m.route(0, x, dec)
        xs, ys, ss = [], [], []
        if G_ == 0:
            for r in range(W4):
                m.plan_ids(r, ids, dec)
                m.poison(r)
                xs.append(m.up(r, x, ids, dec))
            xg = torch.stack([q.view(n, TOPK, IQ) for q in xs], 1).reshape(n, 4 * TOPK * IQ).contiguous()
            for r in range(W4):
                m.poison(r)
                m.down(r, xg, dec)
                ys.append(m.yq(r, n)), ss.append(m.ss(r, SD[r][:n]))
        else:
            bd = [P_ * g // G_ for g in range(G_ + 1)]
            xgm = torch.full((P_, I), float("nan"), dtype=torch.float16, device=dev)
            for r in range(W4):
                m.plan_ids(r, ids, False)
                m.poison(r)
                m.up_rot(r, x, ids)
                for g in range(G_):
                    m.up_part(r, n, bd[g], bd[g + 1], xgm, r * IQ, I)
            xs = [xgm]
            for r in range(W4):
                m.poison(r)
                for g in range(G_):
                    m.down_part(r, n, bd[g], bd[g + 1], xgm)
                ys.append(m.yq(r, n)), ss.append(m.ss(r, SD[r][:n]))
        st = ((ss[0] + ss[1]) + ss[2]) + ss[3]
        out = torch.cat([m.combine(r, SNQ[r], st, SD[r][:n], ids, w) for r in range(W4)], 1)
        return [ids, w] + xs + ys + ss + [out]

    def chain8(x, G_, fm=0):
        n = x.shape[0]
        P_, PC = n * TOPK, m.q8_piece(fm)
        ids, _ = m.route(0, x, False)
        sd0 = torch.zeros(n, HQ, dtype=torch.bfloat16, device=dev)
        outs = []
        if G_ == 0:
            xq = []
            for r in range(W4):
                m.plan_ids(r, ids, False)
                m.poison(r)
                o = torch.zeros(n, 8 * PC, dtype=torch.uint8, device=dev)
                m.up8_into(r, x, ids, fm, o, 0, 8 * PC)
                xq.append(o)
            xg = torch.stack(xq, 1).reshape(n, 32 * PC).contiguous()
            outs += xq
            for r in range(W4):
                m.poison(r)
                m.down8(r, xg, fm)
                outs += [m.yq(r, n).clone(), m.ss(r, sd0)]
        else:
            bd = [P_ * g // G_ for g in range(G_ + 1)]
            xgm = torch.zeros(P_, 4 * PC, dtype=torch.uint8, device=dev)
            for r in range(W4):
                m.plan_ids(r, ids, False)
                m.poison(r)
                m.up_rot(r, x, ids)
                for g in range(G_):
                    m.up_part8(r, n, bd[g], bd[g + 1], fm, xgm, r * PC, 4 * PC)
            outs.append(xgm)
            for r in range(W4):
                m.poison(r)
                for g in range(G_):
                    m.down_part8(r, n, bd[g], bd[g + 1], fm, xgm)
                outs += [m.yq(r, n).clone(), m.ss(r, sd0)]
        return outs

    def nd(u, v):
        return sum(int((p.contiguous().view(torch.uint8) != q.contiguous().view(torch.uint8)).sum()) for p, q in zip(u, v))

    def both(fn, tag):
        use(False)
        o0 = fn()
        use(True)
        o1 = fn()
        d = nd(o0, o1)
        ok(d == 0, f"mixeq {tag}: mixed kernels (all-K table) == one-width kernels (4 ranks): {d} bytes differ")

    x = XP[:T].contiguous()
    both(lambda: chain(RR[0][:1].contiguous(), True, 0), "decode M 1")
    both(lambda: chain(X32, True, 0), "decode M 32")
    for on in (False, True):
        m.patch("moe_pf_swap", on)
        for G_ in (0, G):
            both(lambda: chain(x, False, G_), f"prefill {T} P2950 {'on ' if on else 'off'} " +
                 (f"{G_} ranges" if G_ else "plain"))
    for G_ in (0, G):
        both(lambda: chain8(x, G_), f"prefill_8bit int8 {T} " + (f"{G_} ranges" if G_ else "plain"))
    use(False)
    if a.no_time or fails:
        return
    flush = torch.ones(64 << 20, dtype=torch.int32, device=dev)
    fsink = torch.empty((), dtype=torch.int32, device=dev)

    def tm(fn, n=9):
        torch.cuda.synchronize()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fn()
        torch.cuda.current_stream().wait_stream(s)
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            fn()
        ts = []
        for _ in range(n):
            torch.amax(flush, dim=0, out=fsink)
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record()
            gr.replay()
            e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1))
        return statistics.median(ts) * 1e3  # µs
    for n, dec, xT in ((1, True, RR[0][:1]), (32, True, X32), (T, False, x)):
        xT = xT.contiguous()
        ids, _ = m.route(0, xT, dec)
        xq = torch.empty(n, 8192, dtype=torch.float16, device=dev)
        xg = torch.zeros(n, 32768, dtype=torch.float16, device=dev)
        res = []
        for mix in (False, True):
            use(mix)
            m.plan_ids(0, ids, dec)
            res.append((tm(lambda: m.up_into(0, xT, ids, dec, xq, 8192)), tm(lambda: m.down(0, xg, dec))))
        use(False)
        (u0, d0), (u1, d1) = res
        print(f"[moe] mixeq {'dec M ' + str(n) if dec else 'prefill ' + str(n)} rank 0: one-width up {u0:.1f} + down "
              f"{d0:.1f} = {u0 + d0:.1f} µs · mixed {u1:.1f} + {d1:.1f} = {u1 + d1:.1f} µs "
              f"({(u1 + d1) / (u0 + d0) - 1:+.1%})", flush=True)
    # the served prompt chunks' form (prefill_8bit int8): up8 + down8 of T rows, plain
    PC = m.q8_piece(0)
    ids, _ = m.route(0, x, False)
    o8 = torch.zeros(T, 8 * PC, dtype=torch.uint8, device=dev)
    xg8 = torch.zeros(T, 32 * PC, dtype=torch.uint8, device=dev)
    res = []
    for mix in (False, True):
        use(mix)
        m.plan_ids(0, ids, False)
        res.append((tm(lambda: m.up8_into(0, x, ids, 0, o8, 0, 8 * PC)), tm(lambda: m.down8(0, xg8, 0))))
    use(False)
    (u0, d0), (u1, d1) = res
    print(f"[moe] mixeq prefill_8bit int8 {T} rank 0: one-width up {u0:.1f} + down {d0:.1f} = {u0 + d0:.1f} µs · mixed "
          f"{u1:.1f} + {d1:.1f} = {u1 + d1:.1f} µs ({(u1 + d1) / (u0 + d0) - 1:+.1%})", flush=True)


if a.xh or a.mixeq:  # (both in one run: --one KU,KD --xh DIR --mixeq)
    if a.xh:
        if MIXED:
            raise SystemExit("--xh: the kernels before mixed widths take one width a side — give --one KU,KD")
        xh_check(mref)
    if a.mixeq:
        mixeq_check()
    print(f"[moe] {'all ok' if not fails else 'FAILED: ' + '; '.join(fails)} ({time.time() - t0:.0f} s)")
    sys.exit(1 if fails else 0)


# ---- the four ranks ------------------------------------------------------------------------------------------------
def shared_torch(x, f64=False):
    """the whole shared expert: (sa, its output before the bf16 rounding) — fp32 GEMMs: the fallback's sd; fp64: the
    reference"""
    su = bf(lin_ref(x, SH["up_proj.trellis"], SH["up_proj.suh"], SH["up_proj.svh"], f64=f64))
    sa = bf(torch.relu(su) ** 2)
    return sa, lin_ref(sa, SH["down_proj.trellis"], SH["down_proj.suh"], SH["down_proj.svh"], f64=f64)


def moe(x, dec, ids=None, w=None, keep=None):
    """all four ranks: route (or plan the given ids), up, AG, down + shared, ss, AR, combine, AG → out [T, 8192] bf16;
    keep: a dict that receives ids, w, ss, xq0, yq0"""
    T = x.shape[0]
    if ids is None:
        rt = [m.route(r, x, dec) for r in range(W4)]
        ids, w = rt[0]
        same = all(bool(torch.equal(rt[r][0], ids)) and bool(torch.equal(rt[r][1].view(torch.int32), w.view(torch.int32)))
                   for r in range(1, W4))
        if not same:
            ok(False, f"T {T}: the four ranks route the same bits")
    else:
        for r in range(W4):
            m.plan_ids(r, ids, dec)
    xq = [m.up(r, x, ids, dec) for r in range(W4)]
    xg = torch.stack([q.view(T, TOPK, IQ) for q in xq], 1).reshape(T, 4 * TOPK * IQ).contiguous()
    if msh is not None:
        saq = [torch.empty(T, HQ, dtype=torch.bfloat16, device=dev) for _ in range(W4)]
        for r in range(W4):
            msh.up_into(r, x, dec, saq[r], HQ)
        sa = torch.cat(saq, 1).contiguous()
    else:
        sa_f, sd_f = shared_torch(x)
    sd = []
    for r in range(W4):
        m.down(r, xg, dec)
        if msh is not None:
            sd.append(torch.empty(T, HQ, dtype=torch.bfloat16, device=dev))
            msh.down_into(r, sa, dec, sd[r])
        else:
            sd.append(sd_f[:, HQ * r:HQ * (r + 1)].bfloat16().contiguous())  # (rounded once here)
    if keep is not None:
        keep["xq0"], keep["yq0"] = xq[0], m.yq(0, T)
    ssr = [m.ss(r, sd[r]) for r in range(W4)]
    ss = ((ssr[0] + ssr[1]) + ssr[2]) + ssr[3]
    out = torch.cat([m.combine(r, SNQ[r], ss, sd[r], ids, w) for r in range(W4)], 1)
    if keep is not None:
        keep.update(ids=ids, w=w, ss=ss, sd=torch.cat(sd, 1))
    return out


def ref(x, ids, w, sd_full):
    """moe.h's formula in torch: per pair y (fp64 GEMMs, the kernels' rounding points), ss in fp64, v = bf16(norm ·
    enorm), R = Σ_k v·w (fp64), S from the given shared output sd_full [n, 8192] (bf16) → (R + S fp64, ss [n, 8])"""
    n = x.shape[0]
    V = torch.zeros(n, TOPK, H, dtype=torch.float64, device=dev)
    ssr = torch.zeros(n, TOPK, dtype=torch.float64, device=dev)
    for e in sorted(set(ids.flatten().tolist())):
        r, k = (ids == e).nonzero(as_tuple=True)
        u = bf(lin_ref(x[r], UP[e], suh_u[e], svh_u[e]))
        y = bf(lin_ref(bf(torch.relu(u) ** 2), DN[e], suh_d[e], svh_d[e])).double()
        s2 = (y * y).sum(1)
        ssr[r, k] = s2
        V[r, k] = bf((y * torch.rsqrt(s2[:, None] / H + EPS) * enorm[e].double()).float()).double()
    R = (V * w.double()[:, :, None]).sum(1)
    S = sd_full.double()
    S = bf((S * torch.rsqrt((S * S).sum(1, keepdim=True) / H + EPS) * snorm.double()).float()).double()
    return R + S, ssr


def cmp(out, refv):  # out bf16 vs ref fp64: rel, max |Δ|, values > 1 bf16 ulp off
    o, r = out.double(), refv.double()
    ulp = (bf(refv).double() - o).abs() > (bf(refv).double().abs() * 2**-7 + 1e-30)
    return float((o - r).norm() / max(float(r.norm()), 1e-30)), float((o - r).abs().max()), int(ulp.sum()), ulp.numel()


def route_ref(lp, bias_):
    """vLLM's selection and weights from the logit halves [T, 2, 256] (torch fp32; torch.exp where the kernel has
    __expf: the weights agree to a few fp32 ulp)"""
    lg = lp[:, 0] + lp[:, 1]
    s = torch.div(torch.ones_like(lg), 1.0 + torch.exp(-lg))
    c = s + bias_[None, :]
    kb = c.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    kb = torch.where(kb & 0x80000000 != 0, kb ^ 0xFFFFFFFF, kb | 0x80000000)
    e = torch.arange(E, device=lg.device)
    ids_ = E - (torch.topk((kb << 16) | (E - e)[None, :], TOPK, dim=1).values & 0xFFFF)
    sel = torch.gather(s, 1, ids_)
    tot = torch.zeros_like(sel[:, 0])
    for k in range(TOPK):
        tot = tot + sel[:, k]
    sc = torch.full_like(tot, SCALE) / torch.where(tot > 0, tot, torch.ones_like(tot))
    return ids_.int(), sel * sc[:, None], lg


# 2. routing
ids, w = m.route(0, X32, True)
lp = m.logits(0, 32)
ri, rw, lg = route_ref(lp, bias)
dw = float(((w - rw).abs() / rw.abs()).max())
ok(bool((ids == ri).all()) and dw < 1e-6 and float((w.sum(1) - SCALE).abs().max()) < 1e-5,
   f"routing (32 real rows) vs torch (vLLM's rule) on the kernel's logits: ids {int((ids != ri).sum())} differ, w max "
   f"rel {dw:.1e}")
l64 = X32.double() @ router.double().t()
ok(float((lg.double() - l64).abs().max()) < 1e-4, f"logits vs fp64: max |Δ| {float((lg.double() - l64).abs().max()):.2e}")
if RIDS:
    refset = {tuple(sorted(t)) for d in RIDS for t in d.tolist()}
    hit = sum(tuple(sorted(t)) in refset for t in ids.tolist())
    print(f"[moe] info: {hit}/32 rows' 8 experts are a reference row's (lL.ids of the dumps)", flush=True)
ps_dec = m.plan_state(0)
ids_p, w_p = m.route(0, X32, False)
lp_p = m.logits(0, 32)
ps_pf = m.plan_state(0)
ok(bool(torch.equal(ids_p, ids)) and bool(torch.equal(w_p.view(torch.int32), w.view(torch.int32))) and
   bool(torch.equal(lp_p.view(torch.int32), lp.view(torch.int32))) and bool(torch.equal(ps_dec[2], ps_pf[2])),
   "routing prefill kind == dec kind (logits, ids, w, members bitwise)")
mem = ps_dec[2].long()
key = ids.flatten().long()[mem] * 4096 + mem
ok(bool((key[1:] > key[:-1]).all()) and mem.numel() == 256 and int(ps_dec[0][1]) == len(set(ids.flatten().tolist())),
   f"plan: members grouped by expert, pairs ascending ({int(ps_dec[0][1])} experts, {int(ps_dec[0][0])} items)")
plan_same = True
for T_, dec_, X_ in ((32, True, X32), (4096, False, XP)):
    i_, _ = m.route(0, X_, dec_)
    s1 = m.plan_state(0)
    m.plan_ids(0, i_, dec_)
    s2 = m.plan_state(0)
    plan_same &= all(bool(torch.equal(u_, v_)) for u_, v_ in zip(s1, s2))
ok(plan_same, "moe_plan_ids == moe_route's plan (dec M 32, prefill M 4096: info, items, members bitwise)")

# 3. + 4. correctness and batch invariance
for r in range(W4):
    m.poison(r)
K32 = {}
o32 = moe(X32, True, keep=K32)
t1 = time.time()
rv, rss = ref(X32, K32["ids"], K32["w"], K32["sd"])
r_ = cmp(o32, rv)
dss = float(((K32["ss"][:, :TOPK].double() - rss).abs() / rss).max())
ok(r_[0] < 3e-3 and dss < 5e-3, f"dec M 32 (real rows, {m.info(0)[1]} experts): out vs reference rel {r_[0]:.2e}, max "
   f"|Δ| {r_[1]:.2e}, > 1 bf16 ulp {r_[2]}/{r_[3]} · Σ y² max rel {dss:.1e} ({time.time() - t1:.0f} s)")
if msh is not None:
    r_ = cmp(K32["sd"], shared_torch(X32, f64=True)[1])
    ok(r_[0] < 3e-3, f"shared quarters (dense library: up quarter, gathered sa, down quarter) vs fp64: rel {r_[0]:.2e}, "
       f"> 1 bf16 ulp {r_[2]}/{r_[3]}")
alone = all(bool(torch.equal(moe(X32[i:i + 1].contiguous(), True), o32[i:i + 1])) for i in (0, 7, 31))
ok(alone, "rows 0, 7, 31 alone == inside M 32 (dec, all four ranks, bitwise)")
o8 = moe(X32[:8].contiguous(), True)
ok(bool(torch.equal(o8, o32[:8])), "M 8 == rows 0 … 7 of M 32 (dec, bitwise)")
KP = {}
o4k = moe(XP, False, keep=KP)
oa = moe(XP[:2048].contiguous(), False)
ob = moe(XP[2048:].contiguous(), False)
ok(bool(torch.equal(torch.cat([oa, ob]), o4k)) and bool(torch.isfinite(o4k.float()).all()),
   "prefill 2 × 2048 == 4096 (bitwise), finite")
KD = {}
moe(XP[:32].contiguous(), True, keep=KD)
ok(bool(torch.equal(KP["xq0"][:32], KD["xq0"])) and bool(torch.equal(KP["yq0"][:256], KD["yq0"])),
   "prefill rows 0 … 31: up xq and down yq == dec M 32 (rank 0, bitwise)")
sel = list(range(16)) + list(range(2040, 2056)) + list(range(4080, 4096))
t1 = time.time()
rv, rss = ref(XP[sel].contiguous(), KP["ids"][sel], KP["w"][sel], KP["sd"][sel])
r_ = cmp(o4k[sel], rv)
dss = float(((KP["ss"][sel, :TOPK].double() - rss).abs() / rss).max())
ok(r_[0] < 3e-3 and dss < 5e-3, f"prefill 4096 ({m.info(0)[1]} experts, {m.info(0)[0]} items): 48 rows vs reference "
   f"rel {r_[0]:.2e}, max |Δ| {r_[1]:.2e}, > 1 bf16 ulp {r_[2]}/{r_[3]} · Σ y² max rel {dss:.1e} "
   f"({time.time() - t1:.0f} s)")
del KP, KD, oa, ob, o4k
torch.cuda.empty_cache()

if a.no_time or fails:
    print(f"[moe] {'all ok' if not fails else 'FAILED: ' + '; '.join(fails)} ({time.time() - t0:.0f} s)")
    sys.exit(1 if fails else 0)

# 5. ms (rank 0; every rank does the same work)
flush = torch.ones(64 << 20, dtype=torch.int32, device=dev)  # 256 MiB, written once: the flush itself only reads
fsink = torch.empty((), dtype=torch.int32, device=dev)


def timed(fn, n=15):
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()  # warm
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    ts = []
    for _ in range(n):
        torch.amax(flush, dim=0, out=fsink)  # read-only: L2 left clean (a write flush's dirty lines would be written
        # back inside the timed replay)
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        g.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    return statistics.median(ts) * 1e3  # µs


RB = E * H * 2
SQ = (SH["up_proj.trellis"].numel() + SH["down_proj.trellis"].numel()) // 4 * 2 + (H + HQ + H + HQ) * 2
cases = [(1, True, RR[0][:1]), (8, True, RR[0][:8]), (9, True, RR[0][:9]), (32, True, X32), (36, True, X36),
         (2048, False, XP[:2048])]
for T, dec, xT in cases:
    xT = xT.contiguous()
    rid = torch.empty(T, TOPK, dtype=torch.int32, device=dev)
    rwt = torch.empty(T, TOPK, device=dev)
    xq = torch.empty(T, 8192, dtype=torch.float16, device=dev)
    xg = torch.zeros(T, 32768, dtype=torch.float16, device=dev)
    sd = torch.zeros(T, HQ, dtype=torch.bfloat16, device=dev)
    sa = torch.zeros(T, H, dtype=torch.bfloat16, device=dev)
    ss = torch.zeros(T, 12, device=dev)
    out = torch.empty(T, HQ, dtype=torch.bfloat16, device=dev)
    m.route_into(0, xT, dec, rid, rwt)
    torch.cuda.synchronize()
    D = m.info(0)[1]
    nrep = 5 if T > 128 else 15
    if dec:
        rt = {}
        for wpc in (8, 4):
            m.router_warps(wpc)
            rt[wpc] = timed(lambda: m.route_into(0, xT, dec, rid, rwt), nrep)
        lp4 = m.logits(0, T).clone()
        m.router_warps(8)
        m.route_into(0, xT, dec, rid, rwt)
        same_rt = bool(torch.equal(m.logits(0, T).view(torch.int32), lp4.view(torch.int32)))
        m.router_warps(4)  # the default
        if not same_rt:
            ok(False, f"M {T}: router 4 warps a CTA == 8 (logits bitwise)")
    else:
        rt = {8: timed(lambda: m.route_into(0, xT, dec, rid, rwt), nrep)}
    m.up_into(0, xT, rid, dec, xq, 8192)
    xg[:, :8192].copy_(xq)  # rank 0's piece; the other pieces' values do not change the work
    us_up = timed(lambda: m.up_into(0, xT, rid, dec, xq, 8192), nrep)
    us_dn = timed(lambda: m.down(0, xg, dec), nrep)
    us_cb = timed(lambda: (m.ss_into(0, sd, ss), m.combine_into(0, SNQ[0], ss, sd, rid, rwt, out, HQ)), nrep)
    us_sh = None
    if msh is not None:
        saq = torch.empty(T, HQ, dtype=torch.bfloat16, device=dev)
        us_sh = timed(lambda: (msh.up_into(0, xT, dec, saq, HQ), msh.down_into(0, sa, dec, sd)), nrep)

    def all_():
        m.route_into(0, xT, dec, rid, rwt)
        if msh is not None:
            msh.up_into(0, xT, dec, saq, HQ)
        m.up_into(0, xT, rid, dec, xq, 8192)
        m.down(0, xg, dec)
        if msh is not None:
            msh.down_into(0, sa, dec, sd)
        m.ss_into(0, sd, ss)
        m.combine_into(0, SNQ[0], ss, sd, rid, rwt, out, HQ)
    us_all = timed(all_, nrep)
    ex = torch.unique(rid.flatten()).to(torch.int32).contiguous()
    us_rd = timed(lambda: m.read_experts(0, ex), nrep)
    fl = qbytes(ex.tolist()) / GBS * 1e6  # the distinct experts' quarters at their widths
    sh = f" · shared quarter {us_sh:7.1f} µs (floor {SQ / GBS * 1e6:.1f})" if us_sh is not None else ""
    rtx = f"route {rt[8]:6.1f} µs" + (f" (4 warps {rt[4]:6.1f})" if 4 in rt else "") + f" (floor {RB / GBS * 1e6:.1f})"
    if dec:
        print(f"[moe] dec M {T:2d}: {D:3d} experts · up+down {us_up + us_dn:7.1f} µs (up {us_up:6.1f}, down {us_dn:6.1f}) "
              f"· floor {fl:6.1f} µs ({(us_up + us_dn) / fl:.2f}×) · plain read {us_rd:6.1f} µs · {rtx} · ss+combine "
              f"{us_cb:5.1f} µs{sh} · all {us_all:7.1f} µs", flush=True)
    else:
        tf = 2 * T * TOPK * 2 * H * IQ / 1e12
        print(f"[moe] prefill {T}: {D} experts, {m.info(0)[0]} items · up+down {(us_up + us_dn) / 1e3:.2f} ms (up "
              f"{us_up / 1e3:.2f}, down {us_dn / 1e3:.2f}) · {tf:.2f} TFLOP → {tf / ((us_up + us_dn) * 1e-6):.1f} TFLOPS "
              f"· byte floor {fl / 1e3:.2f} ms · {rtx} · ss+combine {us_cb / 1e3:.2f} ms{sh} · all {us_all / 1e3:.2f} ms",
              flush=True)
print(f"[moe] {'all ok' if not fails else 'FAILED: ' + '; '.join(fails)} ({time.time() - t0:.0f} s)")
sys.exit(1 if fails else 0)
