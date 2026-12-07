// shared.cu — moe.h moe_shared_up / moe_shared_down: the shared expert's output quarter on this rank on the dense EXL3
// library (kernels/exl3/exl3_dense.h): up su = bf16(y @ up), sa = bf16(relu(su)²) in place (this rank's 2048 of the
// 8192 intermediate — the model's AG gathers the four); down sd = bf16(sa @ down) with the whole gathered sa (this
// rank's 2048 output columns, pre-norm: moe_ss / moe_combine apply the shared output norm).
#include <algorithm>

#include "core/log.h"
#include "kernels/moe/moe.h"
#include "kernels/moe_common/sync.cuh"

namespace PLUS_NS {

namespace {
// x[t][c] = bf16(relu(x)²), c < 2048, rows at x + t·ld; 8 values a thread
__global__ void __launch_bounds__(256) k_relu2(bf16* __restrict__ x, long ld, int T) {
  moe_common::pdl_wait();
  moe_common::pdl_trigger();
  const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
  constexpr int kPer = kMoeSIQ / 8;
  if (i >= size_t(T) * kPer) return;
  uint4* p = reinterpret_cast<uint4*>(x + size_t(i / kPer) * ld + (i % kPer) * 8);
  uint4 u = *p;
  uint32_t* w = reinterpret_cast<uint32_t*>(&u);
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[q]));
    v.x = v.x > 0.f ? v.x : 0.f, v.y = v.y > 0.f ? v.y : 0.f;
    const __nv_bfloat162 r = __floats2bfloat162_rn(__fmul_rn(v.x, v.x), __fmul_rn(v.y, v.y));
    w[q] = *reinterpret_cast<const uint32_t*>(&r);
  }
  *p = u;
}
void shapes(const MoeSharedW& SW) {
  if (SW.up.in != kMoeH || SW.up.out != kMoeSIQ || SW.down.in != kMoeSI || SW.down.out != kMoeHQ)
    qlog::fail("moe", "shared quarter: up %d → %d, down %d → %d (want 8192 → 2048, 8192 → 2048)", SW.up.in, SW.up.out,
               SW.down.in, SW.down.out);
}
}  // namespace

size_t moe_shared_ws_bytes(const MoeSharedW& SW, int max_rows) {
  return std::max(exl3_ws_bytes(SW.up, max_rows), exl3_ws_bytes(SW.down, max_rows));
}

void moe_shared_up(const MoeSharedW& SW, const bf16* y, int T, bool dec, bf16* sa, long lsa, void* ws, cudaStream_t s) {
  if (T <= 0) return;
  shapes(SW);
  if (lsa < kMoeSIQ || lsa % 8) qlog::fail("moe", "shared up: lsa %ld", lsa);
  exl3_linear(SW.up, dec ? kExl3Dec : kExl3Prefill, y, T, kMoeH, sa, s, ws, int(lsa));
  const size_t n8 = size_t(T) * kMoeSIQ / 8;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{dim3(unsigned((n8 + 255) / 256)), dim3(256), 0, s, at, 1};
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, k_relu2, sa, lsa, T));
}

void moe_shared_down(const MoeSharedW& SW, const bf16* sa, long lsa, int T, bool dec, bf16* sd, long lsd, void* ws,
                     cudaStream_t s) {
  if (T <= 0) return;
  shapes(SW);
  if (lsa < kMoeSI || lsa % 4 || lsd < kMoeHQ || lsd % 4) qlog::fail("moe", "shared down: lsa %ld, lsd %ld", lsa, lsd);
  exl3_linear(SW.down, dec ? kExl3Dec : kExl3Prefill, sa, T, int(lsa), sd, s, ws, int(lsd));
}

}  // namespace PLUS_NS
