// glue.cu — kernels/glue/glue.h.
#include "kernels/glue/glue.h"

#include <algorithm>
#include <cmath>

#include "core/log.h"
#include "kernels/expert/fmt_exl3.cuh"  // the 8-bit operand's policy (Q8I / Q8F), kHad
#include "kernels/misc/p380_pdl.cuh"

namespace PLUS_NS {

namespace {
constexpr int kT = 256;                  // threads a row
constexpr int kPer = kHidden / kT;       // 32 columns a thread: c = 2048 p + 8 t + j
constexpr int kStride = kT * 8;          // 2048
static_assert(kHidden == 4 * kStride, "row kernels: 8192 = 4 passes of 256 threads × 8 columns");

__device__ __forceinline__ void ld8(const bf16* p, float* v) {
  const uint4 u = *reinterpret_cast<const uint4*>(p);
  const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const float2 f = __bfloat1622float2(b[i]);
    v[2 * i] = f.x, v[2 * i + 1] = f.y;
  }
}
__device__ __forceinline__ void st8(bf16* p, const float* v) {
  uint4 u;
  __nv_bfloat162* b = reinterpret_cast<__nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; i++) b[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
  *reinterpret_cast<uint4*>(p) = u;
}
__device__ __forceinline__ void ld8f(const float* p, float* v) {
  const float4 a = *reinterpret_cast<const float4*>(p), b = *reinterpret_cast<const float4*>(p + 4);
  v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
}
__device__ __forceinline__ void st8f(float* p, const float* v) {
  *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
  *reinterpret_cast<float4*>(p + 4) = make_float4(v[4], v[5], v[6], v[7]);
}
__device__ __forceinline__ float round_bf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// Σ v² of the row (the fixed order of glue.h) → r = rsqrtf(ss · 2^-13 + eps); sh: 8 floats of shared memory
__device__ __forceinline__ float rms_r(const float* v, float* sh) {
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < kPer; i++) s = fmaf(v[i], v[i], s);
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const int w = threadIdx.x >> 5;
  if ((threadIdx.x & 31) == 0) sh[w] = s;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int k = 0; k < kT / 32; k++) t += sh[k];
  __syncthreads();  // sh reused by the next reduction
  return rsqrtf(__fadd_rn(__fmul_rn(t, 1.f / kHidden), kEps));  // (the mean: × 2^-13, exact)
}
// out_c = (v_c · r) · w_c
__device__ __forceinline__ void apply(float* v, float r, const float* w) {
  const int t = threadIdx.x;
#pragma unroll
  for (int p = 0; p < 4; p++) {
    float wv[8];
    ld8f(w + p * kStride + 8 * t, wv);
#pragma unroll
    for (int j = 0; j < 8; j++) v[8 * p + j] = __fmul_rn(__fmul_rn(v[8 * p + j], r), wv[j]);
  }
}

enum Form : int { kAttn = 0, kFfnMoe = 1, kFfnDense = 2, kRms = 3, kEmbed = 4 };

// P4510 (glue.h "x as the next projection's 8-bit operand"): this row's x = bf16(v) (thread t: columns 2048 p + 8 t + j)
// → the operand of the EXL3 linear with input signs suh, by kernels/exl3 q8_pf.cuh's rule (rot_kernel) in this kernel's
// thread layout. A 128-block of pass p is held by the 16 threads u = t & 15 of a half warp (k = 8 u + j): x_k · suh_k,
// H128 by fwht128's butterflies (strides 1, 2, 4 inside the thread, 8 … 64 across the 16 threads by xor 1 … 8; stride
// bit clear lo + hi, set lo − hi: the same pairs at every stride in the same stride order, so the same fp32 values),
// · kHad, the block's amax (|x| bits), Q::scale, Q::pack4 in k order; q8_slot order: storage word i of a 16-group holds
// k = 2 i, 2 i + 1 of its even thread, then of its odd thread — the even thread stores words 0, 1 and the odd one
// words 2, 3 (each the 8 bytes at its own k offset) after one exchange with its neighbour; {s, zs = s · Σq} by u = 0.
// o: the row [8192 bytes][64 float2].
template <class Q>
__device__ __forceinline__ void q8_row(const float* v32, const half* suh, unsigned char* o) {
  const int t = threadIdx.x, u = t & 15;
#pragma unroll
  for (int p = 0; p < 4; p++) {
    float v[8];
    {
      const uint4 sw = *reinterpret_cast<const uint4*>(suh + p * kStride + 8 * t);
      const half2* sh2 = reinterpret_cast<const half2*>(&sw);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float2 f = __half22float2(sh2[i]);
        v[2 * i] = __fmul_rn(round_bf16(v32[8 * p + 2 * i]), f.x);
        v[2 * i + 1] = __fmul_rn(round_bf16(v32[8 * p + 2 * i + 1]), f.y);
      }
    }
#pragma unroll
    for (int s = 1; s < 8; s <<= 1)
#pragma unroll
      for (int i = 0; i < 8; i++)
        if (!(i & s)) {
          const float lo = v[i], hi = v[i + s];
          v[i] = __fadd_rn(lo, hi), v[i + s] = __fsub_rn(lo, hi);
        }
#pragma unroll
    for (int m = 1; m < 16; m <<= 1)
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const float w = __shfl_xor_sync(0xffffffffu, v[j], m);
        v[j] = (u & m) ? __fsub_rn(w, v[j]) : __fadd_rn(v[j], w);
      }
    uint32_t am = 0u;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      v[j] = __fmul_rn(v[j], exl3::kHad);
      am = max(am, __float_as_uint(fabsf(v[j])));
    }
#pragma unroll
    for (int m = 1; m < 16; m <<= 1) am = max(am, __shfl_xor_sync(0xffffffffu, am, m));
    float inv, s;
    Q::scale(__uint_as_float(am), inv, s);
    int sum = 0;
    const float a4[4] = {v[0], v[1], v[2], v[3]}, b4[4] = {v[4], v[5], v[6], v[7]};
    const uint32_t wa = Q::pack4(a4, inv, sum), wb = Q::pack4(b4, inv, sum);  // bytes of k = 8 u + 0 … 3, + 4 … 7
    const uint32_t got = __shfl_xor_sync(0xffffffffu, (u & 1) ? wa : wb, 1);  // even: the odd one's wa; odd: the even's wb
    const uint32_t lo = (u & 1) ? got : wa, hi = (u & 1) ? wb : got;
    *reinterpret_cast<uint2*>(o + p * kStride + 8 * t) =
        make_uint2(__byte_perm(lo, hi, 0x5410), __byte_perm(lo, hi, 0x7632));
    float zs = 0.f;
    if constexpr (Q::kZ) {
#pragma unroll
      for (int m = 1; m < 16; m <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, m);
      zs = __fmul_rn(s, float(sum));
    }
    if (u == 0) *reinterpret_cast<float2*>(o + kHidden + 8 * (16 * p + (t >> 4))) = make_float2(s, zs);
  }
}

// one row a CTA (glue.h): FORM picks the branch input; then the gate (kAttn, kFfn*), the next norm → x
// OP (P4510): 0 x = bf16 rows; 1 / 2: x's 8-bit operand (Q8I / Q8F) for the linear with input signs suh instead — x is
// then the operand rows' base and ldx their stride, both in bytes
template <int FORM, bool PDL, int OP = 0>
__global__ void __launch_bounds__(kT) k_row(const void* in, long ldi, GateArgs g, float* h, long ldh, bf16* x, long ldx,
                                             bf16* tap, long ldt, const half* suh) {
  if constexpr (PDL) p380::enter();
  __shared__ float sh[kT / 32];
  const int t = threadIdx.x;
  const long m = blockIdx.x;
  float hv[kPer];
  float* hr = h + m * ldh;
  if constexpr (FORM == kAttn || FORM == kFfnMoe || FORM == kFfnDense) {
    float v[kPer];
    const bf16* a = static_cast<const bf16*>(in) + m * ldi;
    if constexpr (FORM == kFfnMoe) {
      // s = bf16(rms(fp32 shared) · w_sh), m = bf16(routed + s)
      float sv[kPer];
#pragma unroll
      for (int p = 0; p < 4; p++) ld8(a + kHidden + p * kStride + 8 * t, sv + 8 * p);
      const float rs = rms_r(sv, sh);
      apply(sv, rs, g.w_sh);
#pragma unroll
      for (int p = 0; p < 4; p++) ld8(a + p * kStride + 8 * t, v + 8 * p);
#pragma unroll
      for (int i = 0; i < kPer; i++) v[i] = round_bf16(__fadd_rn(v[i], round_bf16(sv[i])));
    } else {
#pragma unroll
      for (int p = 0; p < 4; p++) ld8(a + p * kStride + 8 * t, v + 8 * p);
    }
    const float r = rms_r(v, sh);
    apply(v, r, g.w_post);
#pragma unroll
    for (int p = 0; p < 4; p++) {
      float bg[8], rg[8];
      ld8f(hr + p * kStride + 8 * t, hv + 8 * p);
      ld8f(g.bg + p * kStride + 8 * t, bg);
      ld8f(g.rg + p * kStride + 8 * t, rg);
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int i = 8 * p + j;
        hv[i] = __fadd_rn(__fmul_rn(bg[j], v[i]), __fmul_rn(rg[j], hv[i]));
      }
      st8f(hr + p * kStride + 8 * t, hv + 8 * p);
    }
    if (tap) {
#pragma unroll
      for (int p = 0; p < 4; p++) st8(tap + m * ldt + p * kStride + 8 * t, hv + 8 * p);
    }
  } else if constexpr (FORM == kRms) {
#pragma unroll
    for (int p = 0; p < 4; p++) ld8f(hr + p * kStride + 8 * t, hv + 8 * p);
  } else {  // embedding rows after their all-reduce (fp32) → h
#pragma unroll
    for (int p = 0; p < 4; p++) {
      ld8f(static_cast<const float*>(in) + m * ldi + p * kStride + 8 * t, hv + 8 * p);
      st8f(hr + p * kStride + 8 * t, hv + 8 * p);
    }
  }
  const float r = rms_r(hv, sh);
  apply(hv, r, g.w_next);
  if constexpr (OP == 0) {
#pragma unroll
    for (int p = 0; p < 4; p++) st8(x + m * ldx + p * kStride + 8 * t, hv + 8 * p);
  } else {
    q8_row<exl3::Q8<OP - 1>>(hv, suh, reinterpret_cast<unsigned char*>(x) + m * ldx);
  }
}

template <int FORM>
void row_launch(const void* in, long ldi, const GateArgs& g, float* h, long ldh, bf16* x, long ldx, bf16* tap, long ldt,
                int M, bool dec, cudaStream_t s) {
  if (M <= 0) return;
  const half* no = nullptr;
  if (dec && p380::on(M))
    p380::launch(k_row<FORM, true>, dim3(M), dim3(kT), 0, s, in, ldi, g, h, ldh, x, ldx, tap, ldt, no);
  else k_row<FORM, false><<<M, kT, 0, s>>>(in, ldi, g, h, ldh, x, ldx, tap, ldt, no);
  CUDA_CHECK(cudaGetLastError());
}
// P4510: the row kernel with x as an 8-bit operand (form 0 int8 / 1 fp8; prefill-kind steps: never a PDL launch)
template <int FORM>
void row_launch8(const void* in, long ldi, const GateArgs& g, float* h, long ldh, const half* suh, int form,
                 uint8_t* xq, long ldq, bf16* tap, long ldt, int M, cudaStream_t s) {
  if (M <= 0) return;
  if ((form != exl3::kQ8Int && form != exl3::kQ8Fp8) || !suh || ldq < kGlueQ8Row || ldq % 16 ||
      reinterpret_cast<uintptr_t>(xq) % 16)
    qlog::fail("glue", "operand rows: form %d, ldq %ld (16-byte aligned rows of ≥ %d B)", form, ldq, kGlueQ8Row);
  bf16* x = reinterpret_cast<bf16*>(xq);
  if (form == exl3::kQ8Int) k_row<FORM, false, 1><<<M, kT, 0, s>>>(in, ldi, g, h, ldh, x, ldq, tap, ldt, suh);
  else k_row<FORM, false, 2><<<M, kT, 0, s>>>(in, ldi, g, h, ldh, x, ldq, tap, ldt, suh);
  CUDA_CHECK(cudaGetLastError());
}

__global__ void k_coef(const float* w, int n, float* bg, float* rg) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float x = w[i];
  const float b = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-x)));  // σ(s)
  bg[i] = b;
  if (x < 1.f) {
    rg[i] = sqrtf(__fsub_rn(1.f, __fmul_rn(b, b)));          // √(1 − σ²)
  } else {                                                    // σ·√(2e^{−s} + e^{−2s}): no cancellation
    const float e = expf(-x);
    rg[i] = __fmul_rn(b, sqrtf(__fadd_rn(__fmul_rn(2.f, e), __fmul_rn(e, e))));
  }
}

template <bool PDL>
__global__ void k_embed(const int* tok, const void* table, bool f32, int v0, int nv, float* out, long ld) {
  if constexpr (PDL) p380::enter();
  const long m = blockIdx.x;
  const int tk = tok[m] - v0;
  const bool mine = tk >= 0 && tk < nv;
  float* dst = out + m * ld;
  for (int i = threadIdx.x; i < kHidden / 8; i += blockDim.x) {
    float v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (mine) {
      if (f32) ld8f(static_cast<const float*>(table) + long(tk) * kHidden + 8 * i, v);
      else ld8(static_cast<const bf16*>(table) + long(tk) * kHidden + 8 * i, v);
    }
    st8f(dst + 8 * i, v);
  }
}

template <bool PDL>
__global__ void k_relu2(bf16* x, long ld, int n8) {
  if constexpr (PDL) p380::enter();
  const long m = blockIdx.y;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += gridDim.x * blockDim.x) {
    float v[8];
    bf16* p = x + m * ld + 8 * i;
    ld8(p, v);
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const float r = fmaxf(v[j], 0.f);
      v[j] = __fmul_rn(r, r);
    }
    st8(p, v);
  }
}

__global__ void k_sum_ranks(const bf16* p, int W, size_t n, bf16* out) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    float a = __bfloat162float(p[i]);
    for (int r = 1; r < W; r++) a = __fadd_rn(a, __bfloat162float(p[r * n + i]));
    out[i] = __float2bfloat16_rn(a);
  }
}
__global__ void k_sum_ranks_f32(const float* p, int W, size_t n, float* out) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    float a = p[i];
    for (int r = 1; r < W; r++) a = __fadd_rn(a, p[r * n + i]);
    out[i] = a;
  }
}
}  // namespace

void gate_coef(const float* w, int n, float* bg, float* rg, cudaStream_t s) {
  k_coef<<<cdiv(n, 256), 256, 0, s>>>(w, n, bg, rg);
  CUDA_CHECK(cudaGetLastError());
}

void attn_gate(const bf16* a, long lda, const GateArgs& g, float* h, long ldh, bf16* x, long ldx, int M, bool dec,
               cudaStream_t s) {
  row_launch<kAttn>(a, lda, g, h, ldh, x, ldx, nullptr, 0, M, dec, s);
}

void ffn_gate(const bf16* mo, long ldm, const GateArgs& g, float* h, long ldh, bf16* x, long ldx, bf16* tap, long ldt,
              int M, bool dec, cudaStream_t s) {
  if (g.w_sh) row_launch<kFfnMoe>(mo, ldm, g, h, ldh, x, ldx, tap, ldt, M, dec, s);
  else row_launch<kFfnDense>(mo, ldm, g, h, ldh, x, ldx, tap, ldt, M, dec, s);
}

void ffn_gate_q8(const bf16* mo, long ldm, const GateArgs& g, float* h, long ldh, const half* suh, int form, uint8_t* xq,
                 long ldq, bf16* tap, long ldt, int M, cudaStream_t s) {
  if (g.w_sh) qlog::fail("glue", "ffn_gate_q8: the dense form only (m as it is)");
  row_launch8<kFfnDense>(mo, ldm, g, h, ldh, suh, form, xq, ldq, tap, ldt, M, s);
}

void rms_bf16(const float* h, long ldh, const float* w, bf16* x, long ldx, int M, bool dec, cudaStream_t s) {
  GateArgs g;
  g.w_next = w;
  row_launch<kRms>(nullptr, 0, g, const_cast<float*>(h), ldh, x, ldx, nullptr, 0, M, dec, s);
}

void embed_part(const int* tok, int M, const void* table, bool f32, int v0, int nv, float* out, long ld, bool dec,
                cudaStream_t s) {
  if (M <= 0) return;
  if (dec && p380::on(M)) p380::launch(k_embed<true>, dim3(M), dim3(256), 0, s, tok, table, f32, v0, nv, out, ld);
  else k_embed<false><<<M, 256, 0, s>>>(tok, table, f32, v0, nv, out, ld);
  CUDA_CHECK(cudaGetLastError());
}

void embed_out(const float* e, long ld, float* h, const float* w, bf16* x, int M, bool dec, cudaStream_t s) {
  GateArgs g;
  g.w_next = w;
  row_launch<kEmbed>(e, ld, g, h, kHidden, x, kHidden, nullptr, 0, M, dec, s);
}

void embed_out_q8(const float* e, long ld, float* h, const float* w, const half* suh, int form, uint8_t* xq, long ldq,
                  int M, cudaStream_t s) {
  GateArgs g;
  g.w_next = w;
  row_launch8<kEmbed>(e, ld, g, h, kHidden, suh, form, xq, ldq, nullptr, 0, M, s);
}

void relu2(bf16* x, long ld, int M, int n, bool dec, cudaStream_t s) {
  if (M <= 0) return;
  if (n % 8 || ld % 8) qlog::fail("relu2", "n %d / ld %ld not multiples of 8", n, ld);
  const int n8 = n / 8;
  const dim3 grid(std::max(1, std::min(cdiv(n8, 256), 64)), M);
  if (dec && p380::on(M)) p380::launch(k_relu2<true>, grid, dim3(256), 0, s, x, ld, n8);
  else k_relu2<false><<<grid, 256, 0, s>>>(x, ld, n8);
  CUDA_CHECK(cudaGetLastError());
}

void sum_ranks(const bf16* p, int W, size_t n, bf16* out, cudaStream_t s) {
  const int blocks = int(std::min<size_t>((n + 255) / 256, 4096));
  k_sum_ranks<<<std::max(blocks, 1), 256, 0, s>>>(p, W, n, out);
  CUDA_CHECK(cudaGetLastError());
}
void sum_ranks_f32(const float* p, int W, size_t n, float* out, cudaStream_t s) {
  const int blocks = int(std::min<size_t>((n + 255) / 256, 4096));
  k_sum_ranks_f32<<<std::max(blocks, 1), 256, 0, s>>>(p, W, n, out);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace PLUS_NS
