#!/usr/bin/env python3
"""test_op8.py — P4510 pf_opx / P4511 pf_opsa at unit level (one GPU, synthetic weights, no checkpoint): the producers
that write their consumer's 8-bit operand rows (a row = [8192 operand bytes in q8_slot order][64 {s, zs}], 8,704 B;
kernels/exl3 exl3_dense.h "rows layout") against the path of today, bitwise, for int8 and fp8:
  x    kernels/glue ffn_gate_q8 / embed_out_q8 (the row kernel writing the next wqkv's operand): rows == exl3_rotate8 of
       the bf16 form's x (M 4096; rows [1000, 1200) and one row alone == the same rows), h and tap == the bf16 form's;
       wqkv (K 5 / 6, 8192 → 2560) on the rows (exl3_linear_q8) == wqkv on x (exl3_linear, its own operand pass), whole
       and in the row ranges an own_first lane runs (own quarter, then the rest)
  sa   kernels/moe moe_shared_up_q8 (four ranks' up quarters → each its part of the shared down's operand rows) ==
       exl3_rotate8(down, the gathered bf16 sa of moe_shared_up), a rank's call touching only its part;
       moe_shared_down_q8 on the rows == moe_shared_down on the gathered sa, every rank
  ms   (unless --no-time) the producers with / without the operand, the consumers with / without their operand pass,
       at 4096 rows (a chunk) and 1024 (a lane of four; the row kernel: a rank's own rows of a chunk)
node (dev container):  python3 engine/tests/test_op8.py [--no-time] [--build]"""
import argparse
import os
import statistics
import sys
import zlib

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--no-time", action="store_true")
ap.add_argument("--build", action="store_true", help="compile only")
ap.add_argument("--log", default=os.path.join(ext.CACHE, "op8-build.log"))
a = ap.parse_args()
try:
    O = ext.load("op8", ["src/kernels/glue/glue.cu", "src/kernels/moe/shared.cu", "tests/bind/exl3d_k.cu",
                         "src/model/patches.cc"], log=a.log)
except Exception:
    print(open(a.log).read()[-8000:])
    raise
print("[op8] built", flush=True)
if a.build:
    sys.exit(0)

dev = "cuda"
H, ROW, SQ, W4 = 8192, 8704, 2048, 4
I8, F8 = 2, 3
FORMS = (("int8", I8, 0), ("fp8", F8, 1))  # name, the library's kind, the form (fmt_exl3.cuh Q8Form)
FAIL = []


def gen(tag, k, n, bits):
    g = torch.Generator(device=dev).manual_seed(zlib.crc32(tag.encode()))
    tr = torch.randint(-32768, 32768, (k // 16, n // 16, 16 * bits), dtype=torch.int32, generator=g, device=dev)
    suh = (torch.randn(k, generator=g, device=dev) * 0.5).half()
    svh = (torch.randn(n, generator=g, device=dev) * 0.05).half()
    return tr.to(torch.int16).contiguous(), suh, svh


def same(t1, t2):
    return t1.shape == t2.shape and t1.dtype == t2.dtype and torch.equal(t1.view(torch.uint8), t2.view(torch.uint8))


def check(ok, what):
    if not ok:
        FAIL.append(what)
    return "ok" if ok else "DIFF"


def ms(f, n=20):
    """median ms a call of 5 timings of n back-to-back calls"""
    f()
    torch.cuda.synchronize()
    ts = []
    for _ in range(5):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(n):
            f()
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1) / n)
    return statistics.median(ts)


g = torch.Generator(device=dev).manual_seed(11)
M = 4096
rnd = lambda *s: torch.randn(*s, generator=g, device=dev)  # noqa: E731
m_in = rnd(M, H).bfloat16()
h_in = rnd(M, H) * 3.0
e_in = rnd(M, H) * 0.05
w_post, w_next = 1.0 + 0.2 * rnd(H), 1.0 + 0.2 * rnd(H)
bg, rg = O.gate_coef(rnd(H))
bf = lambda r, c: torch.full((r, c), -1e30, dtype=torch.bfloat16, device=dev)  # noqa: E731
u8 = lambda r, c=ROW: torch.full((r, c), 0xA5, dtype=torch.uint8, device=dev)  # noqa: E731
none = torch.empty(0, dtype=torch.bfloat16, device=dev)

# ---- x: the row kernel's operand forms ------------------------------------------------------------------------------
h0, x0, t0 = h_in.clone(), bf(M, H), bf(M, H)
O.ffn(m_in, h0, w_post, bg, rg, w_next, x0, t0)
he0, xe0 = torch.empty_like(h_in), bf(M, H)
O.embed(e_in, w_next, he0, xe0)
WQ = {b: gen(f"op8 wqkv K{b}", H, 2560, b) for b in (5, 6)}
ROWS = {}
for form, kind, fm in FORMS:
    for b in (5, 6):  # (the operand depends on wqkv's suh only: two suh vectors)
        W = WQ[b]
        ref = O.rotate8_rows(*W, x0, kind)
        h1, r1, t1 = h_in.clone(), u8(M), bf(M, H)
        O.ffn_q8(m_in, h1, w_post, bg, rg, w_next, W[1], fm, r1, t1)
        h2, r2 = h_in[1000:1200].clone(), u8(200)
        O.ffn_q8(m_in[1000:1200].contiguous(), h2, w_post, bg, rg, w_next, W[1], fm, r2, none)
        h3, r3 = h_in[77:78].clone(), u8(1)
        O.ffn_q8(m_in[77:78].contiguous(), h3, w_post, bg, rg, w_next, W[1], fm, r3, none)
        ok = [same(r1, ref), same(h1, h0), same(t1, t0), same(r2, ref[1000:1200]), same(h2, h0[1000:1200]),
              same(r3, ref[77:78])]
        he1, re1 = torch.empty_like(h_in), u8(M)
        O.embed_q8(e_in, w_next, W[1], fm, he1, re1)
        oke = [same(re1, O.rotate8_rows(*W, xe0, kind)), same(he1, he0)]
        y0, y1 = bf(M, 2560), bf(M, 2560)
        O.linear(*W, x0, kind, y0)
        O.linear_q8(*W, r1, kind, y1)
        parts = []
        for r0, r1_ in ((1024, 2048), (0, 1024), (2048, 4096)):  # an own_first lane: rank 1's quarter, then the others
            yp = bf(r1_ - r0, 2560)
            O.linear_q8(*W, r1[r0:r1_].contiguous(), kind, yp)
            parts.append(same(yp, y0[r0:r1_]))
        okg = [same(y1, y0)] + parts
        print(f"[op8] x {form} wqkv K{b}: ffn_gate_q8 rows == rotate8(bf16 x), h, tap, rows [1000, 1200), one row "
              f"{check(all(ok), f'x {form} K{b} ffn operand')} · embed_out_q8 rows, h {check(all(oke), f'x {form} K{b} embed')}"
              f" · wqkv on the rows == wqkv on x (whole, own-first ranges) {check(all(okg), f'x {form} K{b} wqkv')}",
              flush=True)
        ROWS[(form, b)] = r1

# ---- sa: the shared quarter's operand forms -------------------------------------------------------------------------
y_in = rnd(M, H).bfloat16()
for b in (5, 6):
    dsuh = None
    for r in range(W4):
        ut, us, uv = gen(f"op8 sup K{b} r{r}", H, SQ, b)
        dt, ds, dv = gen(f"op8 sdown K{b} r{r}", H, SQ, b)
        if r == 0:
            usuh, dsuh = us, ds  # suh whole and the same on every rank
        O.set_shared(r, ut, usuh, uv, dt, dsuh, dv, M)
        if r == 0:
            DW0 = (dt, dsuh, dv)
    for form, kind, fm in FORMS:
        sa = bf(M, H)
        for r in range(W4):
            q = bf(M, SQ)
            O.sup(r, y_in, kind, q)
            sa[:, r * SQ:(r + 1) * SQ] = q
        ref = O.rotate8_rows(*DW0, sa, kind)
        rows, su = u8(M), bf(M, SQ)
        own = []
        for r in (2, 0, 3, 1):
            before = rows.clone()
            O.sup_q8(r, y_in, kind, su, rows)
            mine = torch.zeros(ROW, dtype=torch.bool, device=dev)
            mine[r * SQ:(r + 1) * SQ] = True
            mine[H + r * 128:H + (r + 1) * 128] = True
            own.append(same(rows[:, ~mine].contiguous(), before[:, ~mine].contiguous()))
        rw, s2 = u8(300), bf(300, SQ)
        for r in range(W4):
            O.sup_q8(r, y_in[500:800].contiguous(), kind, s2, rw)
        oks = [same(rows, ref), all(own), same(rw, ref[500:800])]
        okd = []
        for r in range(W4):
            d0, d1 = bf(M, SQ), bf(M, SQ)
            O.sdown(r, sa, kind, d0)
            O.sdown_q8(r, rows, kind, d1)
            okd.append(same(d1, d0))
        print(f"[op8] sa {form} K{b}: four ranks' moe_shared_up_q8 rows == rotate8(down, gathered sa), each rank its part "
              f"only, rows [500, 800) {check(all(oks), f'sa {form} K{b} operand')} · moe_shared_down_q8 == "
              f"moe_shared_down on sa, 4 ranks {check(all(okd), f'sa {form} K{b} sdown')}", flush=True)
        if form == "int8" and b == 5:
            SA, SROWS = sa, rows

# ---- ms (K 5: the shared weights set again — the loop above left K 6) ------------------------------------------------
if not a.no_time:
    b = 5
    for r in range(W4):
        ut, us, uv = gen(f"op8 sup K{b} r{r}", H, SQ, b)
        dt, ds, dv = gen(f"op8 sdown K{b} r{r}", H, SQ, b)
        if r == 0:
            usuh, dsuh = us, ds
        O.set_shared(r, ut, usuh, uv, dt, dsuh, dv, M)
    W = WQ[5]
    for Mr in (4096, 1024):
        mi, hi = m_in[:Mr].contiguous(), h_in[:Mr].clone()
        xo, ro, to = bf(Mr, H), u8(Mr), bf(Mr, H)
        t_b = ms(lambda: O.ffn(mi, hi, w_post, bg, rg, w_next, xo, none))
        t_q = ms(lambda: O.ffn_q8(mi, hi, w_post, bg, rg, w_next, W[1], 0, ro, none))
        t_bt = ms(lambda: O.ffn(mi, hi, w_post, bg, rg, w_next, xo, to))
        t_qt = ms(lambda: O.ffn_q8(mi, hi, w_post, bg, rg, w_next, W[1], 0, ro, to))
        xs, rs = x0[:Mr].contiguous(), ROWS[("int8", 5)][:Mr].contiguous()
        yq = bf(Mr, 2560)
        t_l = ms(lambda: O.linear(*W, xs, I8, yq))
        t_r = ms(lambda: O.linear_q8(*W, rs, I8, yq))
        ys, sq, su, rw, sd = y_in[:Mr].contiguous(), bf(Mr, SQ), bf(Mr, SQ), u8(Mr), bf(Mr, SQ)
        sas, srs = SA[:Mr].contiguous(), SROWS[:Mr].contiguous()
        t_u = ms(lambda: O.sup(1, ys, I8, sq))
        t_uq = ms(lambda: O.sup_q8(1, ys, I8, su, rw))
        t_d = ms(lambda: O.sdown(1, sas, I8, sd))
        t_dq = ms(lambda: O.sdown_q8(1, srs, I8, sd))
        print(f"[op8] ms a call at {Mr} rows (int8, K 5; with → without the bf16 form / the operand pass): "
              f"ffn.out row kernel {t_b:.3f} → {t_q:.3f} (with a tap {t_bt:.3f} → {t_qt:.3f}) · wqkv {t_l:.3f} → {t_r:.3f} · "
              f"shared up + relu² {t_u:.3f} → up + operand {t_uq:.3f} · shared down {t_d:.3f} → {t_dq:.3f}", flush=True)

print(f"[op8] {'FAIL: ' + '; '.join(FAIL) if FAIL else 'OK: all checks passed'}")
sys.exit(1 if FAIL else 0)
