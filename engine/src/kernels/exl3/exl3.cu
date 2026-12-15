// exl3.cu — Ergo's instance of the common EXL3 dense library (kernels/exl3/exl3_dense.h): its switches from the
// model's patches (patches.def 1300–1314, HY4's numbers and defaults: every one keeps the dec bits; P1308 the prefill
// rule of the wide shapes; 1313 / 1314, the library's off-by-default paths, measured at Ergo's shapes: the same bits).
// The pair / epilogue switches (the library's P1305 / P1306 / P1311) only act in exl3_linear2 / _silu / _round /
// _acc_bf16, which Ergo never calls: off, not patches here.
#include "kernels/exl3/exl3_impl.cuh"
#include "model/patches.h"

namespace PLUS_NS {
Exl3Model exl3_model() {
  Exl3Model m;
  m.pdl = patch::on(patch::exl3_pdl), m.nocl = patch::on(patch::exl3_nocl), m.deep = patch::on(patch::exl3_deep);
  m.fin = patch::on(patch::exl3_fin), m.pf = patch::on(patch::exl3_pf), m.pair = false;
  m.epi = false, m.w2 = patch::on(patch::exl3_w2), m.pf2 = patch::on(patch::exl3_pf2);
  m.mid = patch::on(patch::exl3_mid), m.mid_fr = patch::on(patch::exl3_mid_fr);
  m.mid_pair = false, m.mid_tk = patch::on(patch::exl3_mid_tk);
  m.dk = patch::on(patch::exl3_dk), m.pf3 = patch::on(patch::exl3_pf3);
  return m;
}
}  // namespace PLUS_NS
