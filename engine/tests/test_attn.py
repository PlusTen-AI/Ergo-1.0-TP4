#!/usr/bin/env python3
"""test_attn.py — the attention family (engine/src/kernels/attn), one GPU run:
1. rope table (inv_freq vs torch's, cos/sin vs fp64 → fp32) and prep (q / k norms, RoPE, KV rows) vs vLLM's rounding
   points (fp32 F.rms_norm, interleaved RoPE in fp32, one bf16 rounding), both layer kinds, decode- / prefill-kind, the
   prefill ring store
2. core vs an fp64 reference on the stored rows (full e4m3, sliding bf16; decode-kind 4 × 8 and 32 × 1, prefill-kind
   4096 @1000, decode 1M × 8)
3. bitwise: a sequence alone == inside 4 × 8 / 4 × 9 (and a row alone == inside 32 × 1); prefill 4096 == 2 × 2048; each
   speed patch off == on (P2900 / P2902 decode; P2910 at 9 / 12–16 / 24 rows a sequence, its 4 / 5 / 8 warps forced;
   prefill base == P2911 == P2912)
4. ms (L2 flushed, CUDA events, median of 7; decode-kind layers prep + core + fold as one CUDA graph) vs the floors (KV
   bytes at 237.6 GB/s, the bf16 mma.sync rate): decode 1 × 8 / 1 × 9 / 4 × 9 at 8K and 128K (P2910 off / on;
   --dec-vars: its warps forced), prefill 2048 rows at 128K (each prefill form); the step = 16 full + 48 sliding layers
5. --probe: clock, bf16 mma.sync rate (1 / 2 warps an SP, operands in registers / by ldmatrix), e4m3 → bf16 conversion
   rate; --probe-mix: the MMA rate beside converting / softmax-like warps (P2911's reason)
6. --fp8 (only this): server.prefill_attn_fp8's full-layer prefill core (attn_pf_fp8.cuh) vs a torch reference of its
   formula (q8 / p' quantized as the kernel does, the online tile maxima, sums in fp64) on random rows and on exact
   scores (integer-grid q, K ∈ {0, ±¼}: the kernel's q8 · k8 sums equal the reference's), 4096 == 2 × 2048 bitwise, rel
   rms vs the bf16 core; the e4m3 MMA's own sums vs exact (probe); ms of a 4096-row chunk @8K / @128K bf16 vs fp8 vs the
   e4m3 FLOP floor (206 TFLOPS)
  tools/agent.sh attn --gpu python3 engine/tests/test_attn.py      (--build: compile only; --dec / --pf: one kind)"""
import argparse
import math
import os
import statistics
import sys

import torch
import torch.nn.functional as Fn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--log", default="/tmp/build-attn.log")
ap.add_argument("--build", action="store_true", help="compile only")
ap.add_argument("--no-time", action="store_true")
ap.add_argument("--dec", action="store_true", help="decode-kind parts only (core checks, 1M, decode ms)")
ap.add_argument("--pf", action="store_true", help="prefill-kind parts only (core checks, prefill ms)")
ap.add_argument("--probe", action="store_true", help="also the GPU's rates: clock, bf16 mma.sync (1 / 2 warps an SP, "
                "registers / ldmatrix operands), e4m3 → bf16 conversion")
ap.add_argument("--probe-mix", action="store_true", help="the probe's MMA rate beside conversion / softmax-like warps")
ap.add_argument("--dec-vars", action="store_true", help="decode ms also with P2910's warps forced (4 / 5 / 8)")
ap.add_argument("--fp8", action="store_true", help="only server.prefill_attn_fp8's full-layer prefill core: its formula, "
                "4096 == 2 × 2048, rel rms vs bf16, ms 4096 rows @8K / @128K")
a = ap.parse_args()
a.probe = a.probe or a.probe_mix
m = ext.load("attn", ["src/kernels/attn/attn.cu", "src/model/patches.cc"], log=a.log)

PROBE_SRC = r"""
#include <torch/extension.h>
#include <cuda_fp16.h>
__device__ __forceinline__ void mma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// mode 0: operands in registers (8 accumulators, distinct B); 1: B by ldmatrix.x4 a 2 MMAs (the QK loop's form);
// 2: e4m3x4 → bf16x4 conversions (attn.cu fp8x4_bf16), 8 independent words a thread; 3 / 4: warps 0–3 mode 1 while
// warps 4–7 convert (3) or run a softmax-like stream (4: fmul, fmax, ex2.approx, fadd) until the MMA warps are done
__device__ __forceinline__ float ex2p(float x) { float y; asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__global__ void k_probe(float* out, long long* cyc, int iters, int mode) {
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ volatile int done;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  for (int i = tid; i < 2048; i += blockDim.x) reinterpret_cast<uint32_t*>(sm)[i] = (i * 2654435761u) & 0x3f003f00u;
  if (tid == 0) done = 0;
  __syncthreads();
  const int mix = mode >= 3 && warp >= 4 ? mode : 0;  // a stream warp of a mixed mode
  if (mode >= 3) mode = 1;
  const uint32_t a0 = (tid * 7) & 0x3f003f00u, a1 = a0 ^ 0x100, a2 = a0 ^ 0x200, a3 = a0 ^ 0x300;
  float d[8][4] = {};
  uint32_t acc = 0;
  if (mix == 3) {
    uint32_t w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) w[j] = (tid * 2654435761u + j) & 0x7e7e7e7eu;
    while (!done) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        uint32_t h0, h1;
        asm volatile("{.reg .b16 lo, hi;\n mov.b32 {lo, hi}, %2;\n cvt.rn.f16x2.e4m3x2 %0, lo;\n cvt.rn.f16x2.e4m3x2 %1, hi;}\n"
                     : "=r"(h0), "=r"(h1) : "r"(w[j]));
        const float2 x = __half22float2(*reinterpret_cast<__half2*>(&h0));
        const float2 y = __half22float2(*reinterpret_cast<__half2*>(&h1));
        uint32_t p0, p1;
        asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p0) : "f"(x.y), "f"(x.x));
        asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p1) : "f"(y.y), "f"(y.x));
        acc ^= p0 ^ p1;
        w[j] += 0x01010101u;
      }
    }
    if (acc == 12345u) out[0] = 1.f;
    return;
  }
  if (mix == 4) {
    float s[32], mx = -1e30f, sum = 0.f;
#pragma unroll
    for (int j = 0; j < 32; ++j) s[j] = float(tid + j) * 1e-3f;
    while (!done) {
#pragma unroll
      for (int j = 0; j < 32; ++j) s[j] = __fmul_rn(s[j], 0.1275f), mx = fmaxf(mx, s[j]);
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        const float e = ex2p(s[j] - mx);
        sum += e;
        s[j] = e + 0.5f;
      }
    }
    if (sum == 1234.5f) out[0] = sum;
    return;
  }
  const long long t0 = clock64();
  if (mode == 0) {
    uint32_t b[8][2];
#pragma unroll
    for (int j = 0; j < 8; ++j) b[j][0] = (tid * (j + 1)) & 0x3f003f00u, b[j][1] = (tid * (j + 3)) & 0x3f003f00u;
    for (int it = 0; it < iters; ++it) {
#pragma unroll
      for (int j = 0; j < 8; ++j) mma(d[j], a0, a1, a2, a3, b[j][0], b[j][1]);
    }
  } else if (mode == 1) {
    const uint32_t base = static_cast<uint32_t>(__cvta_generic_to_shared(sm)) + lane * 16;
    for (int it = 0; it < iters; ++it) {
#pragma unroll
      for (int jp = 0; jp < 4; ++jp) {
        uint32_t b0, b1, b2, b3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(base + ((((it & 3) << 2) + jp) << 9)));
        mma(d[2 * jp], a0, a1, a2, a3, b0, b1);
        mma(d[2 * jp + 1], a0, a1, a2, a3, b2, b3);
      }
    }
  } else {
    uint32_t w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) w[j] = (tid * 2654435761u + j) & 0x7e7e7e7eu;
    for (int it = 0; it < iters; ++it) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        uint32_t h0, h1;
        asm volatile("{.reg .b16 lo, hi;\n mov.b32 {lo, hi}, %2;\n cvt.rn.f16x2.e4m3x2 %0, lo;\n cvt.rn.f16x2.e4m3x2 %1, hi;}\n"
                     : "=r"(h0), "=r"(h1) : "r"(w[j]));
        const float2 x = __half22float2(*reinterpret_cast<__half2*>(&h0));
        const float2 y = __half22float2(*reinterpret_cast<__half2*>(&h1));
        uint32_t p0, p1;
        asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p0) : "f"(x.y), "f"(x.x));
        asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p1) : "f"(y.y), "f"(y.x));
        acc ^= p0 ^ p1;
        w[j] += 0x01010101u;
      }
    }
  }
  const long long t1 = clock64();
  if (tid == 0) cyc[blockIdx.x] = t1 - t0, done = 1;  // the stream warps of a mixed mode stop
  float s = float(acc);
#pragma unroll
  for (int j = 0; j < 8; ++j) s += d[j][0] + d[j][1] + d[j][2] + d[j][3];
  if (s == 1234.5f) out[0] = s;
}
void probe(torch::Tensor out, torch::Tensor cyc, int ctas, int warps, int iters, int mode) {
  const int smem = 60 << 10;  // one CTA an SM
  cudaFuncSetAttribute(k_probe, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  k_probe<<<ctas, warps * 32, smem>>>(out.data_ptr<float>(), reinterpret_cast<long long*>(cyc.data_ptr<int64_t>()),
                                      iters, mode);
}
"""
F8PROBE_SRC = r"""
#include <torch/extension.h>
// one warp a tile: D = A · B + C by one mma.sync m16n8k32 e4m3 × e4m3 → f32 (A [16][32] row-major, B [8][32] = column
// n's 32 k, C / D [16][8]) — the MMA's own sums vs the exact ones (test_attn --fp8)
__global__ void k_f8mma(const uint8_t* A, const uint8_t* B, const float* C, float* D) {
  const int t = blockIdx.x, lane = threadIdx.x, g = lane >> 2, q = lane & 3;
  const uint8_t *a = A + t * 512, *b = B + t * 256;
  const float* c = C + t * 128;
  float* d = D + t * 128;
  const uint32_t a0 = *(const uint32_t*)(a + g * 32 + 4 * q), a1 = *(const uint32_t*)(a + (g + 8) * 32 + 4 * q);
  const uint32_t a2 = *(const uint32_t*)(a + g * 32 + 16 + 4 * q), a3 = *(const uint32_t*)(a + (g + 8) * 32 + 16 + 4 * q);
  const uint32_t b0 = *(const uint32_t*)(b + g * 32 + 4 * q), b1 = *(const uint32_t*)(b + g * 32 + 16 + 4 * q);
  float d0 = c[g * 8 + 2 * q], d1 = c[g * 8 + 2 * q + 1], d2 = c[(g + 8) * 8 + 2 * q], d3 = c[(g + 8) * 8 + 2 * q + 1];
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  d[g * 8 + 2 * q] = d0, d[g * 8 + 2 * q + 1] = d1, d[(g + 8) * 8 + 2 * q] = d2, d[(g + 8) * 8 + 2 * q + 1] = d3;
}
void f8mma(torch::Tensor A, torch::Tensor B, torch::Tensor C, torch::Tensor D) {
  k_f8mma<<<A.size(0), 32>>>(A.data_ptr<uint8_t>(), B.data_ptr<uint8_t>(), C.data_ptr<float>(), D.data_ptr<float>());
}
"""


pk = pm = None
if a.fp8 or a.build:  # the e4m3 MMA probe (--fp8)
    from torch.utils import cpp_extension
    os.makedirs(os.path.join(ext.CACHE, "attn_f8probe"), exist_ok=True)
    pm = cpp_extension.load_inline("ergo_attn_f8probe", cpp_sources="void f8mma(torch::Tensor A, torch::Tensor B, "
                                   "torch::Tensor C, torch::Tensor D);", cuda_sources=F8PROBE_SRC, functions=["f8mma"],
                                   extra_cuda_cflags=ext.FLAGS, build_directory=os.path.join(ext.CACHE, "attn_f8probe"))
if a.probe or a.build:
    from torch.utils import cpp_extension
    os.makedirs(os.path.join(ext.CACHE, "attn_probe"), exist_ok=True)
    pk = cpp_extension.load_inline("ergo_attn_probe", cpp_sources="void probe(torch::Tensor out, torch::Tensor cyc, "
                                   "int ctas, int warps, int iters, int mode);", cuda_sources=PROBE_SRC,
                                   functions=["probe"], extra_cuda_cflags=ext.FLAGS,
                                   build_directory=os.path.join(ext.CACHE, "attn_probe"))
if a.build:
    print("[attn] built", flush=True)
    sys.exit(0)
torch.backends.cuda.matmul.allow_tf32 = False
dev = "cuda"
BF, F8, U8, I32 = torch.bfloat16, torch.float8_e4m3fn, torch.uint8, torch.int32
E = torch.empty(0, device=dev)
RING, PR = m.RING, 2048  # ring rows a slot, page rows (test)
BW = 237.6e9
fails = []
prep, core = m.prep, m.core


def say(tag, msg):
    print(f"[{tag}] {msg}", flush=True)


def check(tag, ok, msg):
    say(tag, ("ok   " if ok else "FAIL ") + msg)
    if not ok:
        fails.append(tag)


def rows_of(seqs):  # [(slot, p0, n)] → pos, slot, seq (int32 device)
    pos, slot, seq = [], [], [0]
    for s, p0, n in seqs:
        pos += list(range(p0, p0 + n))
        slot += [s] * n
        seq.append(seq[-1] + n)
    t = lambda v: torch.tensor(v, dtype=I32, device=dev)  # noqa: E731
    return t(pos), t(slot), t(seq)


_kv = {}


def gen_kv(slot, n, sl=False):
    """one slot's K/V rows for positions 0 … n−1: (K, V as stored, float [n, 2, 128]; rows) — full: e4m3 rows [n, 512],
    sl (sliding): bf16 rows [n, 1024]"""
    key = (slot, n, sl)
    if key not in _kv:
        g = torch.Generator(device=dev).manual_seed(1000 + slot)
        K = torch.randn(n, 2, 128, device=dev, generator=g) * (0.7 + 0.6 * torch.rand(n, 2, 1, device=dev, generator=g))
        V = torch.randn(n, 2, 128, device=dev, generator=g)
        Kq, Vq = (K.to(BF), V.to(BF)) if sl else (K.to(BF).to(F8), V.to(BF).to(F8))
        w = 512 if sl else 256
        rows = torch.cat([Kq.reshape(n, 256).view(U8).reshape(n, w), Vq.reshape(n, 256).view(U8).reshape(n, w)], 1)
        _kv[key] = (Kq.float(), Vq.float(), rows)
    return _kv[key]


def rand_rows(*shape):  # random finite e4m3 bytes (exponent ≤ 7: |x| < 2)
    return torch.randint(0, 256, shape, dtype=U8, device=dev) & 0xBF


def rand_ring(*shape):  # random bf16 rows (as bytes), [.., 1024]
    return (torch.randn(*shape[:-1], shape[-1] // 2, device=dev)).to(BF).view(U8)


class Full:  # paged positional rows (512 B e4m3), the pages of a slot shuffled in a pool
    def __init__(self, slots, ctx):
        self.np, w = -(-ctx // PR), 512
        self.pool = torch.zeros(slots * self.np, PR, w, dtype=U8, device=dev)
        self.perm = torch.randperm(slots * self.np, device=dev)
        self.table = (self.pool.data_ptr() + self.perm.to(torch.int64) * PR * w).view(slots, self.np)

    def fill_rand(self):  # random finite codes
        self.pool.copy_(rand_rows(*self.pool.shape))

    def idx(self, slot, pos):
        return self.perm[slot * self.np + pos // PR], pos % PR

    def write(self, slot, rows, p0=0):
        pos = torch.arange(p0, p0 + rows.shape[0], device=dev)
        self.pool[self.idx(slot, pos)] = rows

    def read(self, slot, pos):
        return self.pool[self.idx(slot, torch.as_tensor(pos, device=dev))]

    def rows(self, slot, n):  # positions 0 … n − 1
        return self.read(slot, torch.arange(n, device=dev))


def ring_fill(ring, slot, rows, p_lo, p_hi):  # ring rows of positions p_lo … p_hi − 1 (rows indexed by position)
    pos = torch.arange(p_lo, p_hi, device=dev)
    ring[slot, pos % RING] = rows[p_lo:p_hi]


def kv_float(rows):  # full rows [n, 512] → K, V float [n, 2, 128]
    n = rows.shape[0]
    return (rows[:, :256].contiguous().view(F8).float().view(n, 2, 128),
            rows[:, 256:].contiguous().view(F8).float().view(n, 2, 128))


# ---------------------------------------------------------------------------------------------------- 1. rope + prep
INVF_T = 1.0 / (1e6 ** (torch.arange(0, 128, 2, dtype=torch.float) / 128))  # modeling_ergo (CPU, fp32)
INVF = m.inv_freq()
check("inv_freq", torch.equal(INVF.view(torch.int32), INVF_T.view(torch.int32)),
      f"host table == torch's ({(INVF != INVF_T).sum().item()} of 64 differ)")
INVF_D = INVF_T.to(dev)


def ref_cs(pos):  # modeling_ergo ErgoRotaryEmbedding: fp64 angles, cos / sin cast to fp32
    fr = pos.double()[:, None] * INVF_D.double()[None]
    return fr.cos().float(), fr.sin().float()


def rope_ref(xf, c, s):  # interleaved RoPE on fp32 x [M, H, 128] in fp32 (no rounding), cos / sin fp32 [M, 64]
    c2 = c.repeat_interleave(2, -1)[:, None]
    s2 = s.repeat_interleave(2, -1)[:, None]
    rot = torch.stack([-xf[..., 1::2], xf[..., ::2]], -1).flatten(-2)
    return xf * c2 + rot * s2


def cmp_bits(tag, got, ref, dt):
    gv, rv = got.contiguous().view(dt).float(), ref.contiguous().view(dt).float()
    bad = gv != rv
    rel = ((gv - rv).abs() / rv.abs().clamp(min=1e-3)).max().item()
    check(tag, bad.float().mean().item() < 2e-3 and rel <= (0.13 if dt == F8 else 0.008),
          f"{bad.sum().item()} / {bad.numel()} values differ, max rel {rel:.3f}")


def test_prep():
    seqs = [(0, 0, 5), (1, 700, 3), (2, 123456, 1), (3, 1000000, 2)]
    pos, slot, seq = rows_of(seqs)
    M = pos.numel()
    cs = torch.empty(M, 64, 2, device=dev)
    m.rope(pos, slot, seq, INVF_D, cs, 0)
    c, s = ref_cs(pos.long())
    check("rope", torch.equal(cs[..., 0], c) and torch.equal(cs[..., 1], s), "cos / sin == fp32(fp64 cos / sin)")
    fc = Full(4, 1000064)
    ring = torch.zeros(4, RING, 1024, dtype=U8, device=dev)
    for full in (False, True):
        for kind in (0, 1):
            qkv = (2 * torch.randn(M, 2560, device=dev)).to(BF)
            qkv0 = qkv.clone()
            qn, kn = 1 + 0.2 * torch.randn(128, device=dev), 1 + 0.2 * torch.randn(128, device=dev)
            kvw = torch.zeros(M, 1024, dtype=U8, device=dev)
            q, k, v = qkv[:, :2048], qkv[:, 2048:2304], qkv[:, 2304:]
            qo = q if kind == 0 else torch.empty(M, 2048, dtype=BF, device=dev)  # in place / apart
            prep(pos, slot, seq, q, k, v, full, qn, kn, fc.table if full else E, PR, E if full else ring,
                   E if full else cs, qo, kvw, kind)
            if kind == 1 and not full:
                m.ring_store(pos, slot, seq, ring, kvw)
            torch.cuda.synchronize()
            q0, k0, v0 = qkv0[:, :2048].view(M, 16, 128), qkv0[:, 2048:2304].view(M, 2, 128), qkv0[:, 2304:]
            rq = Fn.rms_norm(q0.float(), (128,), qn, 1e-12)  # fp32, then (RoPE and) one bf16 rounding (vLLM)
            rk = Fn.rms_norm(k0.float(), (128,), kn, 1e-12)
            if not full:
                rq, rk = rope_ref(rq, c, s), rope_ref(rk, c, s)
            rq, rk = rq.to(BF), rk.to(BF)
            tag = f"prep {'full' if full else 'sliding'} {'prefill' if kind else 'dec'}"
            if full:
                got = fc.read(slot.long(), pos.long())
            elif kind == 0:
                got = ring[slot.long(), pos.long() % RING]
            else:
                got = kvw
                check(tag + " ring", torch.equal(ring[slot.long(), pos.long() % RING], kvw),
                      "ring_store: ring rows == kvw rows (every row within its window)")
            if full:
                cmp_bits(tag + " K", got[:, :256], rk.reshape(M, 256).to(F8).view(U8), F8)
                check(tag + " V", torch.equal(got[:, 256:], v0.to(F8).view(U8)), "V rows == e4m3(v)")
            else:
                cmp_bits(tag + " K", got[:, :512].contiguous().view(BF), rk.reshape(M, 256), BF)
                check(tag + " V", torch.equal(got[:, 512:].contiguous().view(BF), v0), "V rows == bf16 v")
            cmp_bits(tag + " q", qo, rq.reshape(M, 2048), BF)


# ---------------------------------------------------------------------------------------------------- 2–3. core
WS = torch.full((m.ws_bytes(64) // 4,), float("nan"), device=dev)  # poisoned: every read must have been written


def ref_core(seqs, q, kvf, local, sel=None):
    """fp64 reference: kvf(slot) → (K, V) float [ctx, 2, 128]; y [len(sel), 2048] float64"""
    info = []
    for sl, p0, n in seqs:
        info += [(sl, p0 + i) for i in range(n)]
    sel = range(len(info)) if sel is None else sel
    out = []
    for i in sel:
        sl, t = info[i]
        K, V = kvf(sl)
        lo = max(0, t - 511) if local else 0
        qh = q[i].view(16, 128).double()
        y = torch.empty(16, 128, dtype=torch.float64, device=dev)
        for g in range(2):
            Kg, Vg = K[lo:t + 1, g].double(), V[lo:t + 1, g].double()
            sc = qh[8 * g:8 * g + 8] @ Kg.t() / math.sqrt(128)
            y[8 * g:8 * g + 8] = torch.softmax(sc, -1) @ Vg
        out.append(y.reshape(2048))
    return torch.stack(out)


def cmp(tag, y, yr):
    err = (y.double() - yr).abs().max().item() / yr.abs().max().item()
    mean = (y.double() - yr).abs().mean().item() / yr.abs().mean().item()
    check(tag, err < 1.5e-2 and mean < 4e-3 and not torch.isnan(y.float()).any().item(),
          f"max err {err:.2e} (of max |y|), mean {mean:.2e}")


def core_fn(seqs, q, full, table=E, ring=E, kvw=E, kind=0):
    """→ a call of the core with the rows and y allocated beforehand (timings: no host copies inside)"""
    pos, slot, seq = rows_of(seqs)
    y = torch.full((pos.numel(), 2048), float("nan"), dtype=BF, device=dev)

    def f():
        core(pos, slot, seq, q, full, table, PR, ring, kvw, WS if kind == 0 else E, y, kind)
        return y
    return f


def run_core(*args, **kw):
    return core_fn(*args, **kw)()


# the prefill-kind core's forms: (name, patches turned off); the default (every prefill patch on) last
# (P2905 attn_pf_turns retired 12-14: shadowed by P2911 — its form is gone)
PF_FORMS = [("base", ("attn_pf_pvqk",)), ("P2911", ("attn_pf_lean",)), ("P2912", ())]


def same_bits(a_, b_):
    return torch.equal(a_.view(torch.int16), b_.view(torch.int16))


def patch_bits(name, f):  # f() → y: off == on (on = the default)
    m.patch(name, False)
    y0 = f().clone()
    m.patch(name, True)
    return same_bits(y0, f())


def test_core():
    CTX = 10240
    fullc = Full(32, CTX)
    ring = torch.zeros(32, RING, 1024, dtype=U8, device=dev)
    for sl in range(32):
        fullc.write(sl, gen_kv(sl, CTX)[2])
    kvfs = {True: lambda sl: gen_kv(sl, CTX)[:2], False: lambda sl: gen_kv(sl, CTX, True)[:2]}  # by `full`

    def sliding_ring(seqs):  # each sequence's ring: the positions up to its last row (as its prep left them)
        for sl, p0, n in seqs:
            ring_fill(ring, sl, gen_kv(sl, CTX, True)[2], max(0, p0 + n - RING), p0 + n)

    if not a.pf:
        test_core_dec(fullc, ring, kvfs, sliding_ring)
    if not a.dec:
        test_core_pf(fullc, ring, kvfs, CTX)


def test_core_dec(fullc, ring, kvfs, sliding_ring):
    seqs = [(0, 37, 8), (1, 1500, 8), (2, 5003, 8), (3, 10100, 8)]  # 10107: 40 chunks (two a fold lane)
    q = (2 * torch.randn(32, 2048, device=dev)).to(BF)
    sliding_ring(seqs)
    for full in (False, True):
        tag = "full" if full else "sliding"
        kw = dict(table=fullc.table if full else E, ring=E if full else ring)
        y = run_core(seqs, q, full, **kw)
        cmp(f"core dec {tag} 4×8", y, ref_core(seqs, q, kvfs[full], not full))
        same = all(same_bits(run_core([sq], q[8 * i:8 * i + 8], full, **kw), y[8 * i:8 * i + 8])
                   for i, sq in enumerate(seqs))
        check(f"core dec {tag} bits", same, "each sequence alone (M = 8) == inside 4 × 8 (M = 32)")
        bad = [p for p in ("attn_dec_pre", "attn_kv_addr") if not patch_bits(p, lambda: run_core(seqs, q, full, **kw))]
        check(f"core dec {tag} patches", not bad, "P2900 / P2902 off == on" if not bad else "differ: " + ", ".join(bad))
    seqs1 = [(sl, 300 * sl + 17, 1) for sl in range(32)]
    q1 = (2 * torch.randn(32, 2048, device=dev)).to(BF)
    sliding_ring(seqs1)
    for full in (False, True):
        tag = "full" if full else "sliding"
        kw = dict(table=fullc.table if full else E, ring=E if full else ring)
        y = run_core(seqs1, q1, full, **kw)
        cmp(f"core dec {tag} 32×1", y[:8], ref_core(seqs1, q1, kvfs[full], not full, range(8)))
        same = all(same_bits(run_core([seqs1[i]], q1[i:i + 1], full, **kw), y[i:i + 1]) for i in (0, 5, 31))
        check(f"core dec {tag} bits M=1", same, "a row alone (M = 1) == inside 32 × 1")

    # P2910 attn_dec_tile: 9 / 12–16 / 24 rows a sequence (5 warps; 8 warps, one and two tiles) == the base's 64-row
    # tiles; every variant forced at every shape (4 / 5 / 8 warps); a sequence alone == inside 4 × 9
    cases = (("4×9", [(0, 37, 9), (1, 1500, 9), (2, 5003, 9), (3, 10100, 9)]),
             ("16+12", [(4, 2000, 16), (5, 9000, 12)]), ("1×24", [(6, 4000, 24)]))
    for name, sq in cases:
        M = sum(n for _, _, n in sq)
        qq = (2 * torch.randn(M, 2048, device=dev)).to(BF)
        sliding_ring(sq)
        for full in (False, True):
            tag = "full" if full else "sliding"
            kw = dict(table=fullc.table if full else E, ring=E if full else ring)
            m.patch("attn_dec_tile", False)
            y0 = run_core(sq, qq, full, **kw).clone()
            m.patch("attn_dec_tile", True)
            ys = [run_core(sq, qq, full, **kw).clone()]
            for nw in (4, 5, 8):
                m.dec_nw(nw)
                ys.append(run_core(sq, qq, full, **kw).clone())
            m.dec_nw(0)
            check(f"core dec {tag} P2910 {name}", all(same_bits(y0, y_) for y_ in ys),
                  "base (4 warps, 64-row tiles) == the rule == 4 / 5 / 8 warps forced")
            if name == "4×9":
                cmp(f"core dec {tag} 4×9", ys[0], ref_core(sq, qq, kvfs[full], not full))
                same = all(same_bits(run_core([s_], qq[9 * i:9 * i + 9], full, **kw), ys[0][9 * i:9 * i + 9])
                           for i, s_ in enumerate(sq))
                check(f"core dec {tag} bits 9", same, "each 9-row sequence alone == inside 4 × 9")


def test_core_pf(fullc, ring, kvfs, CTX):
    # prefill: one 4096 chunk at 1000 vs 2 × 2048; sliding reads the ring (< p0) + kvw (the chunk's own rows)
    p0, n = 1000, 4096
    qp = (2 * torch.randn(n, 2048, device=dev)).to(BF)
    sel = list(range(0, n, 97)) + [n - 1]
    rows0 = gen_kv(0, CTX, True)[2]  # sliding rows (bf16)
    for full in (False, True):
        tag = "full" if full else "sliding"
        if full:
            f = core_fn([(0, p0, n)], qp, True, table=fullc.table, kind=1)
            y = f()
            ya = run_core([(0, p0, 2048)], qp[:2048], True, table=fullc.table, kind=1)
            yb = run_core([(0, p0 + 2048, 2048)], qp[2048:], True, table=fullc.table, kind=1)
        else:
            ring.zero_()
            ring_fill(ring, 0, rows0, p0 - RING, p0)
            ring_init = ring.clone()
            kvw = rows0[p0:p0 + n].contiguous()
            f = core_fn([(0, p0, n)], qp, False, ring=ring, kvw=kvw, kind=1)
            y = f()
            ka = kvw[:2048].contiguous()
            ya = run_core([(0, p0, 2048)], qp[:2048], False, ring=ring, kvw=ka, kind=1)
            m.ring_store(*rows_of([(0, p0, 2048)]), ring, ka)
            yb = run_core([(0, p0 + 2048, 2048)], qp[2048:], False, ring=ring, kvw=kvw[2048:].contiguous(), kind=1)
            ring.copy_(ring_init)
        cmp(f"core prefill {tag} 4096 @1000", y[sel], ref_core([(0, p0, n)], qp, kvfs[full], not full, sel))
        check(f"core prefill {tag} bits", same_bits(torch.cat([ya, yb]), y), "4096 chunk == 2 × 2048")
        ys = {}
        for name, offs in PF_FORMS:
            for p in offs:
                m.patch(p, False)
            ys[name] = f().clone()
            for p in offs:
                m.patch(p, True)
        check(f"core prefill {tag} patches", all(same_bits(ys["base"], y_) for y_ in ys.values()),
              " == ".join(ys) + " (the default last)")


def test_1m():  # decode-kind 1 × 8 rows at 1M − 8: correctness, bits vs patches, ms (full layer)
    CTX = 1 << 20
    fc = Full(1, CTX)
    fc.fill_rand()
    seqs = [(0, CTX - 8, 8)]
    q = (2 * torch.randn(8, 2048, device=dev)).to(BF)
    f = core_fn(seqs, q, True, table=fc.table)
    y = f()
    rows = fc.rows(0, CTX)
    K, V = kv_float(rows)
    del rows
    cmp("core dec full 1M 1×8", y[[0, 7]], ref_core(seqs, q, lambda sl: (K, V), False, [0, 7]))
    del K, V
    torch.cuda.empty_cache()
    bad = [p for p in ("attn_dec_pre", "attn_kv_addr") if not patch_bits(p, f)]
    check("core dec full 1M patches", not bad, "P2900 / P2902 off == on" if not bad else "differ: " + ", ".join(bad))
    del fc
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------------------------------- 4. ms
def timeit(fn, n=7):
    ts = []
    for _ in range(n):
        m.flush()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    return statistics.median(ts)


def graphed(f):
    """f captured in a CUDA graph (decode steps run as graphs: no host launch cost in the time)"""
    f()
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        f()
    return gr.replay


PEAK = 101e12  # bf16 mma.sync m16n8k16, GB10 (GLM test_moe probe); --probe measures it again


def test_probe():
    """the GPU's rates on one CTA an SM: bf16 mma.sync by warps an SM (registers / B by ldmatrix.x4 a 2 MMAs, as the
    cores' QK loop), the clock (clock64 over the elapsed time), e4m3x4 → bf16x4 conversions (fp8x4_bf16)"""
    global PEAK
    nsm = torch.cuda.get_device_properties(0).multi_processor_count
    out = torch.zeros(1, device=dev)
    cyc = torch.zeros(nsm, dtype=torch.int64, device=dev)
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    best = 0.0
    modes = ((0, 4, 20000), (0, 8, 20000), (0, 16, 10000), (1, 4, 20000), (1, 8, 20000), (2, 8, 4000))
    if a.probe_mix:  # MMA warps 0–3 beside converting (3) / softmax-like (4) warps 4–7
        modes = ((3, 8, 20000), (4, 8, 20000))
    for mode, w, iters in modes:
        pk.probe(out, cyc, nsm, w, 10, mode)
        torch.cuda.synchronize()
        e0.record()
        pk.probe(out, cyc, nsm, w, iters, mode)
        e1.record()
        torch.cuda.synchronize()
        ms, c = e0.elapsed_time(e1), cyc.double().mean().item()
        ghz = c / ms / 1e6
        if mode >= 3:
            say("probe", f"mma.sync bf16 (B by ldmatrix), warps 0–3 beside {'converting' if mode == 3 else 'softmax-like'}"
                f" warps 4–7: {c / (iters * 8):5.1f} cycles a MMA an SP · clock {ghz:.2f} GHz")
        elif mode < 2:
            tf = nsm * w * iters * 8 * 4096 / (ms * 1e-3) / 1e12
            best = max(best, tf) if mode == 0 else best
            say("probe", f"mma.sync bf16 ({'registers' if mode == 0 else 'B by ldmatrix'}) {w:>2} warps an SM: "
                f"{tf:6.1f} TFLOPS · {c / (iters * 8 * w / 4):5.1f} cycles a MMA an SP · clock {ghz:.2f} GHz")
        else:
            say("probe", f"e4m3 → bf16 (cvt e4m3x2 → f16x2 → f32 → bf16x2), {w} warps an SM: "
                f"{w * 32 * iters * 32 / c:.1f} values a cycle an SM · clock {ghz:.2f} GHz")
    if best:
        PEAK = best * 1e12
    say("probe", f"floors below at {PEAK / 1e12:.1f} TFLOPS")


def dec_layer(fc, ring, ctx, B, n, full):
    """one decode-kind layer (prep + core + fold) at the last n positions below ctx of B slots, as a graph → ms fn"""
    seqs = [(b, ctx - n, n) for b in range(B)]
    pos, slot, seq = rows_of(seqs)
    M = B * n
    qkv = (2 * torch.randn(M, 2560, device=dev)).to(BF)
    cs = torch.empty(M, 64, 2, device=dev)
    y = torch.empty(M, 2048, dtype=BF, device=dev)
    qn = torch.ones(128, device=dev)
    m.rope(pos, slot, seq, INVF_D, cs, 0)
    tab, rng = (fc.table, E) if full else (E, ring)

    def layer():
        prep(pos, slot, seq, qkv[:, :2048], qkv[:, 2048:2304], qkv[:, 2304:], full, qn, qn, tab, PR, rng,
             E if full else cs, qkv[:, :2048], E, 0)
        core(pos, slot, seq, qkv[:, :2048], full, tab, PR, rng, E, WS, y, 0)
    return graphed(layer)


def test_time():
    CTX = 131072 + 4096 + 64
    fc = Full(4, CTX)
    fc.fill_rand()
    ring = rand_ring(4, RING, 1024)
    if not a.pf:
        # decode-kind: one layer's ms (graph: prep + core + fold) per variant; the step = 16 full + 48 sliding layers
        for ctx in (8192, 131072):
            for B, n in ((1, 8), (1, 9), (4, 9)):
                vars_ = [("base", False, 0), ("P2910", True, 0)] if n > 8 else [("base", False, 0)]
                if a.dec_vars:  # the variants forced (the rule's choice)
                    vars_ += [("5 warps", True, 5), ("8 warps", True, 8)]
                res = {}
                for name, on, nw in vars_:
                    m.patch("attn_dec_tile", on)
                    m.dec_nw(nw)
                    t = {full: timeit(dec_layer(fc, ring, ctx, B, n, full)) for full in (True, False)}
                    res[name] = 16 * t[True] + 48 * t[False]
                    fl = 16 * B * ctx * 512 / BW * 1e3 + 48 * B * (512 + n - 1) * 1024 / BW * 1e3
                    say("ms", f"dec ctx {ctx:>6} {B} × {n} {name:>8}: full {t[True]:.4f} · sliding {t[False]:.4f} ms a "
                        f"layer → step attention {res[name]:.3f} ms · floor {fl:.3f} ({res[name] / fl:.2f}×)")
                m.patch("attn_dec_tile", True)
                m.dec_nw(0)
    if a.dec:
        return
    # prefill-kind: one 2048-row chunk at 128K, each prefill patch's form; the step = 16 full + 48 sliding layers
    n, p0 = 2048, 131072
    q = (2 * torch.randn(n, 2048, device=dev)).to(BF)
    kvw = rand_ring(n, 1024)
    forms = PF_FORMS
    t = {}
    for name, offs in forms:
        for p in offs:
            m.patch(p, False)
        for full in (True, False):
            kw = dict(table=fc.table) if full else dict(ring=ring, kvw=kvw)
            t[(name, full)] = timeit(core_fn([(1, p0, n)], q, full, kind=1, **kw))
        for p in offs:
            m.patch(p, True)
    keys = {full: sum((p0 + i + 1) if full else min(p0 + i + 1, 512) for i in range(n)) for full in (True, False)}
    fl = {full: keys[full] * 16 * 128 * 4 / PEAK * 1e3 for full in (True, False)}
    for name, _ in forms:
        st = 16 * t[(name, True)] + 48 * t[(name, False)]
        fs = 16 * fl[True] + 48 * fl[False]
        say("ms", f"prefill {n} @ {p0} {name:>6}: full {t[(name, True)]:.3f} ({keys[True] * 8192 / t[(name, True)] / 1e9:.1f}"
            f" TFLOPS) · sliding {t[(name, False)]:.3f} ms a layer → step attention {st:.1f} ms · floor {fs:.1f} "
            f"({st / fs:.2f}×)")


# ---------------------------------------------------------------------------------------------------- 6. --fp8
KC1_F = torch.tensor(0.08838834764831845 * 1.4426950408889634, dtype=torch.float32, device=dev)  # fp32(128^-½ · log2 e)
L448_F = torch.tensor(8.8073549220576, dtype=torch.float32, device=dev)  # attn_pf_fp8.cuh kL448
PEAK8 = 206e12  # e4m3 m16n8k32 → f32 on GB10 (fmt_exl3.cuh "8-bit forms", measured 12-09)


def ref_fp8(t_of, q, K, V, sel):
    """attn_pf_fp8.cuh's formula in torch on the stored e4m3 K / V (float [ctx, 2, 128]): q8 and c per (row, head) as the
    kernel (fp32), a = q8 · k8 exact (fp64) → fp32, the 64-key tiles' running maxima m_u = max(m_{u−1}, fl(c · max a)),
    p' = e4m3(fp32(2^fl(a·c − fl(m_u − log2 448)))), y = Σ p'·2^(m_u − m_last)·v / Σ p'·2^(m_u − m_last) in fp64 (the
    kernel: ex2.approx, fp32 MMA sums, the α products). t_of(i) = row i's position; → y [len(sel), 2048] float64"""
    out = []
    for i in sel:
        t = t_of(i)
        nk, ntl = t + 1, t // 64 + 1
        x = q[i].view(16, 128).float()
        am = x.abs().amax(-1, keepdim=True)
        inv = torch.where(am > 0, 448.0 / am, torch.zeros_like(am))
        c = torch.where(am > 0, (am / 448.0) * KC1_F, torch.ones_like(am))
        q8 = (x * inv).clamp(-448, 448).to(F8).float()
        y = torch.empty(16, 128, dtype=torch.float64, device=dev)
        for g in range(2):
            Kg, Vg = K[:nk, g].double(), V[:nk, g].double()
            a32 = (q8[8 * g:8 * g + 8].double() @ Kg.t()).float()  # [8, nk]
            ap = torch.full((8, ntl * 64), float("-inf"), device=dev)
            ap[:, :nk] = a32
            cg = c[8 * g:8 * g + 8]
            mu = torch.cummax(ap.view(8, ntl, 64).amax(-1) * cg, 1).values  # [8, ntl] fp32
            msub = (mu - L448_F).repeat_interleave(64, 1)[:, :nk]
            e = (a32.double() * cg.double() - msub.double()).float()
            p8 = torch.exp2(e.double()).float().clamp(max=448).to(F8).double()
            pw = p8 * torch.exp2((mu - mu[:, -1:]).double()).repeat_interleave(64, 1)[:, :nk]
            y[8 * g:8 * g + 8] = (pw @ Vg) / pw.sum(-1, keepdim=True)
        out.append(y.reshape(2048))
    return torch.stack(out)


def probe_f8():
    """the e4m3 MMA's sums (fp32 out) vs the exact ones: random finite e4m3 A, B (|x| < 2), C = 0 and C = ±256"""
    nt = 4096
    A8, B8 = rand_rows(nt, 16, 32), rand_rows(nt, 8, 32)
    Af, Bf = A8.view(F8).double(), B8.view(F8).double()
    ex, mag = Af @ Bf.transpose(1, 2), Af.abs() @ Bf.abs().transpose(1, 2)
    out = []
    for cv in (0.0, 256.0):
        C = cv * (torch.randint(0, 2, (nt, 16, 8), device=dev).float() * 2 - 1)
        D = torch.empty(nt, 16, 8, device=dev)
        pm.f8mma(A8, B8, C, D)
        torch.cuda.synchronize()
        e = (D.double() - (ex + C.double())).abs()
        rel = (e / (mag + C.double().abs())).max().item()
        same = (D == (ex + C.double()).float()).float().mean().item()
        out.append(f"C = {'±256' if cv else '0'}: max err {rel:.1e} of Σ|terms| ({100 * same:.1f} % == fp32(exact))")
    say("probe", "e4m3 mma.sync m16n8k32 sums vs exact (fp32 ulp 6e-8): " + " · ".join(out))


def test_pf8():
    CTX = 10240
    fc = Full(1, CTX)
    K, V, rows = gen_kv(0, CTX)
    fc.write(0, rows)
    p0, n = 1000, 4096
    qp = (2 * torch.randn(n, 2048, device=dev)).to(BF)
    sel = list(range(0, n, 97)) + [n - 1]
    run = lambda s0, nn, qq: run_core([(0, s0, nn)], qq, True, table=fc.table, kind=1).clone()  # noqa: E731

    def vs_ref(tag, y, yr, lim):  # max err of max |y| (≈ the bf16 rounding of y when the formula holds), mean, == bf16(ref)
        ys = y[sel].double()
        mx = yr.abs().max().item()
        err = (ys - yr).abs().max().item() / mx
        flo = (yr.to(BF).double() - yr).abs().max().item() / mx
        mean = (ys - yr).abs().mean().item() / yr.abs().mean().item()
        eq = (y[sel] == yr.to(BF)).float().mean().item()
        check(tag, err < lim and not torch.isnan(y.float()).any().item(),
              f"{len(sel)} rows @{p0}+ vs the torch formula: max err {err:.2e} of max |y| (bf16 rounding of the ref "
              f"alone {flo:.2e}), mean {mean:.2e}, {100 * eq:.2f} % == bf16(ref)")

    m.fp8(False)
    y16 = run(p0, n, qp)
    m.fp8(True)
    y = run(p0, n, qp)
    ya, yb = run(p0, 2048, qp[:2048]), run(p0 + 2048, 2048, qp[2048:])
    # exact scores: q integers −7 … 7 with |q| 7 in every head (inv 64: q8 = 64q) and K ∈ {0, ±0.25}: every partial sum
    # of q8 · k8 is a multiple of 16 below 2^14 (exact in any accumulator of ≥ 10 bits), so the kernel's a equals the
    # reference's — what is left is ex2.approx and the P'·V sums (V: the random rows)
    qi = torch.randint(-7, 8, (n, 16, 128), device=dev).float()
    qi[:, :, 5] = 7.0
    qi = qi.to(BF).view(n, 2048)
    Ki = (torch.randint(-1, 2, (CTX, 2, 128), device=dev) * 0.25).to(F8)
    rows_i = torch.cat([Ki.view(U8).reshape(CTX, 256), rows[:, 256:]], 1)
    fc.write(0, rows_i)
    yi = run(p0, n, qi)
    fc.write(0, rows)
    m.fp8(False)
    vs_ref("pf8 formula exact-a", yi, ref_fp8(lambda i: p0 + i, qi, Ki.float(), V, sel), 4e-3)
    vs_ref("pf8 formula", y, ref_fp8(lambda i: p0 + i, qp, K, V, sel), 3e-2)
    check("pf8 bits", same_bits(torch.cat([ya, yb]), y), "4096 chunk == 2 × 2048 (bitwise)")
    ye = ref_core([(0, p0, n)], qp, lambda sl: (K, V), False, sel)  # exact softmax (fp64) on the stored rows

    def rrms(u, v):
        return ((u.double() - v.double()).norm() / v.double().norm()).item()
    say("pf8", f"rel rms: fp8 vs the bf16 core {rrms(y, y16):.3e} (4096 × 2048); vs exact fp64 on the stored rows "
        f"({len(sel)} rows): fp8 {rrms(y[sel], ye):.3e}, bf16 core {rrms(y16[sel], ye):.3e}")


def test_time_pf8():
    n = 4096
    for p0 in (8192, 131072):
        fc = Full(1, p0 + n + 64)
        fc.fill_rand()
        q = (2 * torch.randn(n, 2048, device=dev)).to(BF)
        f = core_fn([(0, p0, n)], q, True, table=fc.table, kind=1)
        m.fp8(False)
        t16 = timeit(f)
        m.fp8(True)
        t8 = timeit(f)
        m.fp8(False)
        keys = n * p0 + n * (n + 1) // 2
        fl8, fl16 = keys * 8192 / PEAK8 * 1e3, keys * 8192 / PEAK * 1e3
        say("ms", f"prefill full layer {n} rows @{p0}: bf16 {t16:.3f} ms ({keys * 8192 / t16 / 1e9:.1f} TFLOPS, floor "
            f"{fl16:.3f} at {PEAK / 1e12:.0f}) · fp8 {t8:.3f} ({keys * 8192 / t8 / 1e9:.1f} TFLOPS) → {t16 / t8:.2f}× · "
            f"fp8 floor {fl8:.3f} at {PEAK8 / 1e12:.0f} ({t8 / fl8:.2f}×) · 16 full layers {16 * (t16 - t8):.1f} ms less")
        del fc, f
        torch.cuda.empty_cache()


if a.fp8:
    test_pf8()
    probe_f8()
    if not a.no_time:
        test_time_pf8()
    say("attn", "all ok" if not fails else f"FAILED: {', '.join(fails)}")
    sys.exit(1 if fails else 0)
if not a.dec and not a.pf:
    test_prep()
test_core()
if not a.pf:
    test_1m()
if a.probe:
    test_probe()
if not a.no_time:
    test_time()
say("attn", "all ok" if not fails else f"FAILED: {', '.join(fails)}")
sys.exit(1 if fails else 0)
