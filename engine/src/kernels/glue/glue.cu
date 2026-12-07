// glue.cu — kernels/glue/glue.h.
#include "kernels/glue/glue.h"

#include <algorithm>
#include <cmath>

#include "core/log.h"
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

// one row a CTA (glue.h): FORM picks the branch input; then the gate (kAttn, kFfn*), the next norm → x
template <int FORM, bool PDL>
__global__ void __launch_bounds__(kT) k_row(const void* in, long ldi, GateArgs g, float* h, long ldh, bf16* x, long ldx,
                                             bf16* tap, long ldt) {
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
#pragma unroll
  for (int p = 0; p < 4; p++) st8(x + m * ldx + p * kStride + 8 * t, hv + 8 * p);
}

template <int FORM>
void row_launch(const void* in, long ldi, const GateArgs& g, float* h, long ldh, bf16* x, long ldx, bf16* tap, long ldt,
                int M, bool dec, cudaStream_t s) {
  if (M <= 0) return;
  if (dec && p380::on(M)) p380::launch(k_row<FORM, true>, dim3(M), dim3(kT), 0, s, in, ldi, g, h, ldh, x, ldx, tap, ldt);
  else k_row<FORM, false><<<M, kT, 0, s>>>(in, ldi, g, h, ldh, x, ldx, tap, ldt);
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
