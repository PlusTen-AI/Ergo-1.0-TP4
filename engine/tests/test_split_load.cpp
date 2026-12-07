// test_split_load.cpp — the loader (core/weights.cc) cutting a rank's part out of the whole pack == the same rank's
// folder written by tools/split_tp4.py, byte for byte, on the host CPU (no GPU):
//   c++ -std=c++17 -O2 -DPLUS_NS=ergo -DPLUS_ENVP=ERGO -I engine/src engine/tests/test_split_load.cpp \
//       engine/src/core/weights.cc -lpthread -o /tmp/tsl
//   /tmp/tsl <pack> <pack table> <rank dir> <rank table> <rank> <world> [name prefix …]
// For every tensor of the rank folder's table whose name starts with a prefix (none: all): Weights(pack, rank,
// world).slice() — the rules of the pack's table (seg1 / seg / d0 / d1 / own / rep) — against Weights(rank dir).slice()
// (its rows are rep), local shapes equal; the embedding stored bf16 compares as the high halves of the F32 slice.
// Exit 0 = every byte the same.
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "core/weights.h"

using namespace PLUS_NS;

int main(int argc, char** argv) {
  if (argc < 7) {
    std::fprintf(stderr, "usage: %s <pack> <pack table> <rank dir> <rank table> <rank> <world> [prefix …]\n", argv[0]);
    return 2;
  }
  const int rank = std::atoi(argv[5]), world = std::atoi(argv[6]);
  Weights full(argv[1], argv[2], rank, world), part(argv[3], argv[4], 0, 1);
  std::vector<std::string> pre(argv + 7, argv + argc);
  size_t n = 0, bad = 0;
  uint64_t bytes = 0;
  for (auto& name : part.names()) {
    bool want = pre.empty();
    for (auto& p : pre) want = want || name.rfind(p, 0) == 0;
    if (!want) continue;
    std::vector<int64_t> sf, sp;
    auto a = full.slice(name, &sf);
    auto b = part.slice(name, &sp);
    bool ok = sf == sp;
    if (ok && full.info(name).dtype == "F32" && part.info(name).dtype == "BF16") {  // high halves of each F32
      ok = a.size() == 2 * b.size();
      for (size_t i = 0; ok && i < b.size(); i += 2) ok = a[2 * i + 2] == b[i] && a[2 * i + 3] == b[i + 1];
    } else {
      ok = ok && full.info(name).dtype == part.info(name).dtype && a == b;
    }
    if (!ok && bad++ < 8) std::printf("DIFF %s\n", name.c_str());
    n++;
    bytes += b.size();
  }
  std::printf("[split_load] rank %d of %d · %zu tensors · %.2f GiB · %s\n", rank, world, n, bytes / 1073741824.0,
              bad ? "FAIL" : "the loader's cut == the rank folder, byte for byte");
  return bad || !n ? 1 : 0;
}
