// test_widths.cpp — kernels/moe/widths.h on the host (no CUDA, any machine): moe_side_plan's one-width / mixed choice
// and the packed offsets moe_load uses.
//   c++ -std=c++17 -O2 -DPLUS_NS=ergo -I engine/src engine/tests/test_widths.cpp -o /tmp/tw && /tmp/tw
// Exit 0 = every case as expected:
//   - every one-width side the one-width kernels take (up 4 / 6 / 8, down 6 / 8: the HBP 2.90 pack's layers) keeps its
//     k2 and the offsets e · moe_q_words(k2) — the layout moe_load had before mixed widths (tu + e · words)
//   - one width the one-width kernels lack (up 5 / 7, down 4 / 5 / 7) and every mixed side → kMoeMix, offsets back to
//     back in id order, words = Σ
//   - a width outside 4 … 8 → false
#include <cstdio>
#include <vector>

#include "kernels/moe/widths.h"

using namespace PLUS_NS;

static int bad = 0;
static void expect(bool c, const char* what) {
  if (!c) std::printf("FAIL %s\n", what), ++bad;
}

int main() {
  constexpr int E = 256;
  std::vector<uint32_t> off;
  size_t words = 0;
  int one = -1;
  for (int up = 0; up < 2; ++up)
    for (int k2 = 4; k2 <= 8; ++k2) {
      std::vector<int> k(E, k2);
      expect(moe_side_plan(k.data(), E, up, one, off, words), "one width: plan");
      const bool kernels = up ? moe_k2u_one(k2) : moe_k2d_one(k2);
      expect(one == (kernels ? k2 : kMoeMix), "one width: the one-width kernels where they exist, else mixed");
      bool lay = words == size_t(E) * moe_q_words(k2);
      for (int e = 0; e < E; ++e) lay = lay && off[e] == uint32_t(size_t(e) * moe_q_words(k2));
      expect(lay, "one width: offsets e · words (the old layout)");
    }
  // the ergoq-2 pack's kind of layer: every width, interleaved
  std::vector<int> k(E);
  const int pat[5] = {4, 5, 6, 7, 8};
  for (int e = 0; e < E; ++e) k[e] = pat[(e * 7 + e / 3) % 5];
  for (int up = 0; up < 2; ++up) {
    expect(moe_side_plan(k.data(), E, up, one, off, words) && one == kMoeMix, "mixed: kMoeMix");
    size_t s = 0;
    bool lay = true;
    for (int e = 0; e < E; ++e) lay = lay && off[e] == s, s += moe_q_words(k[e]);
    expect(lay && words == s, "mixed: offsets back to back, words = Σ");
  }
  // the widest layer still fits 32-bit offsets
  std::vector<int> k8(E, 8);
  k8[0] = 7;
  expect(moe_side_plan(k8.data(), E, true, one, off, words) && off[E - 1] == uint32_t(7 * moe_q_words(1) +
         size_t(E - 2) * moe_q_words(8)), "mixed: the widest layer's offsets");
  for (int badk : {0, 3, 9}) {
    std::vector<int> kb(E, 6);
    kb[E / 2] = badk;
    expect(!moe_side_plan(kb.data(), E, true, one, off, words), "a width outside 4 … 8 fails");
  }
  expect(moe_q_words(5) == size_t(8192 / 16) * (1024 / 16) * 20 && moe_q_words(7) == size_t(4096 / 16) * (2048 / 16) * 28,
         "moe_q_words = tiles × 4·k2 (up and down)");
  std::printf("[widths] %s\n", bad ? "FAIL" : "one-width sides keep the old layout; mixed sides back to back; bad widths fail");
  return bad ? 1 : 0;
}
