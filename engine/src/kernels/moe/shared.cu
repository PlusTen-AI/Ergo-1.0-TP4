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

void moe_shared_up(const MoeSharedW& SW, const bf16* y, int T, Exl3Kind kind, bf16* sa, long lsa, void* ws,
                   cudaStream_t s) {
  if (T <= 0) return;
  shapes(SW);
  if (lsa < kMoeSIQ || lsa % 8) qlog::fail("moe", "shared up: lsa %ld", lsa);
  exl3_linear(SW.up, kind, y, T, kMoeH, sa, s, ws, int(lsa));
  const size_t n8 = size_t(T) * kMoeSIQ / 8;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{dim3(unsigned((n8 + 255) / 256)), dim3(256), 0, s, at, 1};
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, k_relu2, sa, lsa, T));
}

void moe_shared_down(const MoeSharedW& SW, const bf16* sa, long lsa, int T, Exl3Kind kind, bf16* sd, long lsd, void* ws,
                     cudaStream_t s) {
  if (T <= 0) return;
  shapes(SW);
  if (lsa < kMoeSI || lsa % 4 || lsd < kMoeHQ || lsd % 4) qlog::fail("moe", "shared down: lsa %ld, lsd %ld", lsa, lsd);
  exl3_linear(SW.down, kind, sa, T, int(lsa), sd, s, ws, int(lsd));
}

// P4511 (moe.h): the up quarter into scratch, then the down's operand of this rank's columns from bf16(relu(su)²) —
// the library's operand kernel with the relu² in front (one pass over su, as k_relu2's)
void moe_shared_up_q8(const MoeSharedW& SW, const bf16* y, int T, Exl3Kind kind, int rank, bf16* su, long lsu, uint8_t* oq,
                      long ldq, void* ws, cudaStream_t s) {
  if (T <= 0) return;
  shapes(SW);
  if (lsu < kMoeSIQ || lsu % 8 || rank < 0 || rank >= kMoeWorld || ldq < kMoeSaQ8Row)
    qlog::fail("moe", "shared up (operand rows): lsu %ld, rank %d, ldq %ld", lsu, rank, ldq);
  exl3_linear(SW.up, kind, y, T, kMoeH, su, s, ws, int(lsu));
  exl3_operand8(SW.down, kind, su, T, int(lsu), rank * kMoeSIQ, kMoeSIQ, oq, ldq, reinterpret_cast<float*>(oq + kMoeSI),
                ldq, s, kExl3PreRelu2);
}

void moe_shared_down_q8(const MoeSharedW& SW, const uint8_t* oq, long ldq, int T, Exl3Kind kind, bf16* sd, long lsd,
                        cudaStream_t s) {
  if (T <= 0) return;
  shapes(SW);
  if (ldq < kMoeSaQ8Row || lsd < kMoeHQ || lsd % 4) qlog::fail("moe", "shared down (operand rows): ldq %ld, lsd %ld", ldq, lsd);
  exl3_linear_q8(SW.down, kind, oq, ldq, reinterpret_cast<const float*>(oq + kMoeSI), ldq, T, sd, s, int(lsd));
}

}  // namespace PLUS_NS
