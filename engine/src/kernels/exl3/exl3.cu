// exl3.cu — Ergo's instance of the common EXL3 dense library (kernels/exl3/exl3_dense.h): its switches from the
// model's patches (patches.def 1300–1312, HY4's numbers and defaults: every one keeps the dec bits; P1308 the prefill
// rule of the wide shapes; 1313 / 1314, the library's off-by-default paths, measured at Ergo's shapes: the same bits).
#include "kernels/exl3/exl3_impl.cuh"
#include "model/patches.h"

namespace PLUS_NS {
Exl3Model exl3_model() {
  Exl3Model m;
  m.pdl = patch::on(patch::exl3_pdl), m.nocl = patch::on(patch::exl3_nocl), m.deep = patch::on(patch::exl3_deep);
  m.fin = patch::on(patch::exl3_fin), m.pf = patch::on(patch::exl3_pf), m.pair = patch::on(patch::exl3_pair);
  m.epi = patch::on(patch::exl3_epi), m.w2 = patch::on(patch::exl3_w2), m.pf2 = patch::on(patch::exl3_pf2);
  m.mid = patch::on(patch::exl3_mid), m.mid_fr = patch::on(patch::exl3_mid_fr);
  m.mid_pair = patch::on(patch::exl3_mid_pair), m.mid_tk = patch::on(patch::exl3_mid_tk);
  m.dk = patch::on(patch::exl3_dk), m.pf3 = patch::on(patch::exl3_pf3);
  return m;
}
}  // namespace PLUS_NS
