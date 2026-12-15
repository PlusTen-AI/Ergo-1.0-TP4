// widths.h — the host side of an MoE layer side's expert widths (moe.h "Mixed widths"; moe_load). No CUDA: the host
// test engine/tests/test_widths.cpp compiles it on any machine.
//   k2 = 2·K of an expert's trellis (16·K int16 a 16×16 tile): K 2 / 2.5 / 3 / 3.5 / 4 → 4 … 8.
//   A layer side (its 256 ups, or downs) runs the one-width kernels when every expert has the same k2 and those kernels
//   exist for it (up 4 / 6 / 8, down 6 / 8 — the HBP 2.90 pack's every layer); otherwise kMoeMix: the mixed kernels with
//   a per-expert (offset, k2) table. The packed quarters lie back to back in expert id order either way, so a one-width
//   side's offsets are e · words(k2) — the layout moe_load always had.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

// (tests/bind/moe.cpp is also built against older kernels/moe sources — test_moe.py --xh: their moe.h has none of this)
#define PLUS_MOE_MIXED 1

namespace PLUS_NS {

constexpr int kMoeMix = 0;                                                     // MoeW::k2u / k2d: read eu / ed
constexpr bool moe_k2u_one(int k2) { return k2 == 4 || k2 == 6 || k2 == 8; }  // the one-width up kernels
constexpr bool moe_k2d_one(int k2) { return k2 == 6 || k2 == 8; }              // the one-width down kernels
constexpr bool moe_k2_any(int k2) { return k2 >= 4 && k2 <= 8; }               // an expert's width (mixed kernels)
constexpr bool moe_k2_ok(int k2u, int k2d) { return moe_k2u_one(k2u) && moe_k2d_one(k2d); }
// uint32 of one packed expert quarter at k2: up [8192 → 1024] = 512 × 64 tiles, down [4096 → 2048] = 256 × 128 tiles,
// 4·k2 uint32 a tile — the same count (moe.h moe_tu_words / moe_td_words)
constexpr size_t moe_q_words(int k2) { return size_t(131072) * size_t(k2); }

// k2[0 … n) of one side → one: the k2 when the one-width kernels take the side, else kMoeMix; off[e]: expert e's uint32
// offset in the side's packed buffer (back to back, id order); words: the buffer's uint32. false: a width outside
// moe_k2_any (or offsets past 32 bits — never at 256 experts: 256 · 131,072 · 8 < 2^32).
inline bool moe_side_plan(const int* k2, int n, bool up, int& one, std::vector<uint32_t>& off, size_t& words) {
  off.assign(size_t(n), 0u);
  words = 0;
  bool same = n > 0;
  for (int e = 0; e < n; ++e) {
    if (!moe_k2_any(k2[e]) || words > size_t(UINT32_MAX)) return false;
    same = same && k2[e] == k2[0];
    off[size_t(e)] = uint32_t(words);
    words += moe_q_words(k2[e]);
  }
  one = same && (up ? moe_k2u_one(k2[0]) : moe_k2d_one(k2[0])) ? k2[0] : kMoeMix;
  return true;
}

}  // namespace PLUS_NS
