// lp.cc — the optional iface call prompt_lp (docs/iface.md §1.2): Ergo's hook on the common pass (kernels/lp/lp.h).
// The head is head()'s (model.cc): the EXL3 output matrix through kernels/exl3 (exl3_linear, dec kind — a row's bits
// do not depend on the rows beside it — fp32) over x_, layer 63's final-norm rows of every row of the step, on the
// steps' EXL3 workspace (sized for logit_rows head rows: calls of at most that many); this rank's vocabulary quarter
// (world 4: the records' row gather goes over the ring).
#include <algorithm>

#include "core/log.h"
#include "model/model.h"

namespace PLUS_NS {

LpOut Engine::prompt_lp(int row0, const std::vector<int>& targets, int top) {
  if (row0 < 0 || row0 + int(targets.size()) > M_)
    qlog::fail("lp", "rows %d … %zu of the last step's %d", row0, row0 + targets.size(), M_);
  if (!lp_) lp_ = std::make_unique<Lp>(*comm_, kVocab, kVocabR, c_.rank * kVocabR);
  return lp_->run([this](int r0, int n, float* y, cudaStream_t s) {
    const int cap = std::max(1, c_.logit_rows);
    for (int o = 0; o < n; o += cap)
      exl3_linear(head_, kExl3Dec, x_ + size_t(r0 + o) * kHidden, std::min(cap, n - o), kHidden,
                  y + size_t(o) * kVocabR, s, cache_->ws(ws_x3_));
  }, row0, targets, top, s_);
}

}  // namespace PLUS_NS
