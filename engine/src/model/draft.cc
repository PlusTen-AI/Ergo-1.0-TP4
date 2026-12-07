// draft.cc — Ergo's drafter on the common library (contract: draft.h, core/drafter.h).
#include "model/draft.h"

#include <fstream>
#include <sstream>

#include "core/log.h"

namespace PLUS_NS {

dsk::Config ErgoDraft::config() {
  dsk::Config c;
  c.kind = dsk::Backbone::kQwen3, c.markov = dsk::Markov::kVanilla;
  c.hidden = 8192, c.layers = kDrLayers, c.qheads = 64, c.kvheads = 8, c.inter = 16384;
  c.block = 8, c.anchor_first = true;  // vLLM DSparkSpeculatorConfig.sample_from_anchor (default True)
  c.causal = true, c.window = 32768;   // layer_types all "sliding_attention" (qwen3_dflash.py _dflash_layer_causal)
  c.ntaps = kDrTaps, c.vocab = 262144, c.vocab_real = 262144, c.mrank = 256, c.mask_token = 4;
  c.confidence = true, c.eps = 1e-12f, c.theta = 1e6f;
  return c;
}

namespace {
// "key": <number> of a flat JSON text (the first occurrence; −1 when missing)
double num(const std::string& j, const std::string& key) {
  const size_t a = j.find("\"" + key + "\"");
  if (a == std::string::npos) return -1;
  const size_t c = j.find(':', a);
  return std::strtod(j.c_str() + c + 1, nullptr);
}
}  // namespace

void ErgoDraft::load(const Init& in, const dsk::Hooks& hooks, cudaStream_t s) {
  const dsk::Config c = config();
  {  // the checkpoint's config.json against the built-in shape
    std::ifstream f(in.dir + "/config.json");
    if (!f) qlog::fail("draft", "%s/config.json: not found", in.dir.c_str());
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string j = ss.str();
    const struct {
      const char* k;
      double v;
    } want[] = {{"hidden_size", double(c.hidden)},     {"num_hidden_layers", double(c.layers)},
                {"num_attention_heads", double(c.qheads)}, {"num_key_value_heads", double(c.kvheads)},
                {"intermediate_size", double(c.inter)},  {"block_size", double(c.block)},
                {"sliding_window", double(c.window)},    {"vocab_size", double(c.vocab)},
                {"markov_rank", double(c.mrank)},        {"mask_token_id", double(c.mask_token)},
                {"head_dim", 128.0},                     {"rope_theta", double(c.theta)}};
    for (const auto& w : want)
      if (num(j, w.k) != w.v) qlog::fail("draft", "%s/config.json: %s %g, built for %g", in.dir.c_str(), w.k, num(j, w.k), w.v);
    if (j.find("\"vanilla\"") == std::string::npos || j.find("sliding_attention") == std::string::npos)
      qlog::fail("draft", "%s/config.json: not a vanilla-Markov sliding-attention DSpark draft", in.dir.c_str());
  }
  dsk::Drafter::Init di;
  di.cfg = c, di.rank = in.rank, di.world = in.world, di.comm = in.comm, di.slots = in.slots;
  di.ctx_rows = in.ctx_rows, di.k_fp8 = true, di.v_fp8 = false;  // V past e4m3's range (draft.h)
  d.load(di, dsk::st_source(in.dir + "/model.safetensors"), hooks, s);
}

}  // namespace PLUS_NS
