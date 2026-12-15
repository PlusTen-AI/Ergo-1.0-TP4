#!/usr/bin/env python3
"""tensor_table.py — loader tensor table (TSV) for Ergo: the HBP EXL3 pack (HawkBearPig/Ergo-EXL3-3.08bpw, layout
"ergoq-1": one routed width a layer side) or the ergoq-2 pack (one width an expert, half-integer K among them: bits_of)
whole, or one rank's part of it (a folder tools/split_tp4.py wrote: rank.json beside the files). Stdlib only.
  python3 tools/tensor_table.py <checkpoint dir> <out.tsv> [--world W]   (W ranks, default 4: server/model.py WORLDS)

Reads every *.safetensors header in the directory and writes one row per tensor, sorted by (file, offset):
  name file offset nbytes dtype shape layer block part tp lin
  offset  absolute byte offset of the data in `file` (8 + header_len + data_offsets[0])
  shape   dims joined by 'x', scalar '-'
  layer   decoder layer, -1 = model-global
  block   embed head norm attn dense shared expert expert_norm router
  tp      TP = W placement, read by engine/src/core/weights.cc (rules in weights.h): rep · own:k · d<k> · seg:… · seg1:…
          — the whole pack: each rank's slice is cut at load; a rank folder: every row rep (its files hold that rank's
          part already, cut by the same rules — tools/split_tp4.py writes exactly the bytes the loader would read)
  lin     the EXL3 linear's split (its trellis / suh / svh / mul1 rows): out | in | qkv | rep; '-' for plain tensors

EXL3 linear <key> ("every matrix is (in, out)"): trellis int16 [in/16, out/16, 16·bits], suh fp16 [in] (input signs),
svh fp16 [out] (output signs), mul1 int32 [] (codebook); the 128-point Hadamard on input and output is block-diagonal and
a tile decodes alone, so a slice at 128-feature boundaries is the same linear's part, bit for bit:
  out  output features in W parts: trellis d1 + svh d0 (suh, mul1 rep)
  in   input features in W parts:  trellis d0 + suh d0 (svh, mul1 rep) → a partial, summed by the all-reduce
  qkv  wqkv's output [q 8192 | k 1024 | v 1024]: trellis seg1 + svh seg over the three ranges (rank r: q heads
       [16r, 16r + 16), KV heads [2r, 2r + 2) at W 4; 2560 columns a rank), suh / mul1 rep
Each split part is checked to be a multiple of 128 here.

TP = 4 plan, rules "ergo-split 2" (the quarter split: docs/model.md, docs/design.md):
- Attention: heads split (above); wo input rows [2048r, +2048) (in) → partial → all-reduce. q_norm / k_norm per head
  ([128]) replicated.
- Routed experts: every rank a quarter of EVERY expert by output features (out): up_proj.<e> output columns
  [1024r, +1024) of 4096 (suh whole, svh its quarter), down_proj.<e> output columns [2048r, +2048) of 8192 over the full
  4096 input (suh whole, svh its quarter) — the expert output RMSNorm's sum of squares is all-reduced (fp32, small).
  expert_output_norm.scale [256, 8192]: every expert's columns [2048r, +2048) (d1). Router gate_kernel [8192, 256] bf16
  and router_bias [256] replicated (every rank routes every token).
- Shared expert: up output columns [2048r, +2048) (out), down output columns [2048r, +2048) over the full 8192 input
  (out); its output norm scale replicated (each rank reads its columns' quarter).
- Layer 0 dense: inter split (up out, down in: 8192 a rank).
- Head `output`: vocab split (out: 65,536 columns a rank). tok_embeddings [262144, 8192] F32: vocab rows (d0, 65,536 a
  rank; a rank folder stores them bf16 when every value of the tensor is bf16-exact — rank.json "embedding").
- Every norm, residual-gate scale and the final norm replicated.
"""
import glob
import json
import math
import os
import re
import struct
import sys
from collections import defaultdict

WORLD = 4  # ranks (--world)

COLS = "name file offset nbytes dtype shape layer block part tp lin".split()
ISZ = {"BF16": 2, "F16": 2, "I16": 2, "F32": 4, "I32": 4, "U32": 4, "F64": 8, "I64": 8, "U64": 8, "U8": 1, "I8": 1,
       "F8_E4M3": 1, "F8_E5M2": 1}
FORMAT_PARTS = ("trellis", "suh", "svh", "mul1")
CFG = {}  # config.json (main)
RANK = {}  # rank.json of a rank folder ({} = the whole pack)


def cfg():
    """the dims the rules and checks use, from config.json"""
    c = CFG["c"]
    return dict(H=c["hidden_size"], L=c["num_hidden_layers"], V=c["vocab_size"], E=c["num_experts"],
                I=c["moe_intermediate_size"], S=c["shared_intermediate_size"], F=c["first_dense_intermediate_size"],
                Q=c["num_attention_heads"] * c["head_dim"], KV=c["num_key_value_heads"] * c["head_dim"],
                HD=c["head_dim"], D=c["num_dense_blocks"], W=c["quantization_config"]["widths"])


def classify(name):
    """→ (layer, block, part, rule): rule out | in | qkv | rep for an EXL3 linear's parts, or 'tp:<rule>' for a
    plain tensor. Unknown names fail."""
    if name == "tok_embeddings.weight":
        return "-1", "embed", name, "tp:d0"
    if name == "norm.weight":
        return "-1", "norm", name, "tp:rep"
    if re.fullmatch(r"output\.(trellis|suh|svh|mul1)", name):
        return "-1", "head", name, "out"
    m = re.fullmatch(r"layers\.(\d+)\.(.+)", name)
    if not m:
        raise SystemExit(f"unclassified tensor {name}")
    L, p = m.group(1), m.group(2)
    if re.fullmatch(r"(attention|ffn|post_attention|post_ffn)_norm\.weight|post_(attention|ffn)_residual\.scale|"
                    r"attention\.[qk]_norm\.weight|feed_forward\.shared_expert_output_norm\.scale", p):
        return L, "norm", p, "tp:rep"
    m = re.fullmatch(r"attention\.(wqkv|wo)\.(trellis|suh|svh|mul1)", p)
    if m:
        return L, "attn", p, "qkv" if m.group(1) == "wqkv" else "in"
    m = re.fullmatch(r"feed_forward\.(up|down)\.(trellis|suh|svh|mul1)", p)
    if m:
        return L, "dense", p, "out" if m.group(1) == "up" else "in"
    m = re.fullmatch(r"feed_forward\.shared_(up|down)_proj\.(trellis|suh|svh|mul1)", p)
    if m:
        return L, "shared", p, "out"  # (quarter split: down by output columns too, full input)
    m = re.fullmatch(r"feed_forward\.(up|down)_proj\.(\d+)\.(trellis|suh|svh|mul1)", p)
    if m:
        return L, "expert", p, "out"  # (quarter split: every expert, its output features)
    if p in ("feed_forward.gate_kernel", "feed_forward.router_bias"):
        return L, "router", p, "tp:rep"
    if p == "feed_forward.expert_output_norm.scale":
        return L, "expert_norm", p, "tp:d1"
    raise SystemExit(f"unclassified tensor {name}")


def format_tp(name, lin, shapes):
    """tp of one EXL3 part for the linear's split, with the 128-feature check of every part"""
    key, part = name.rsplit(".", 1)
    if lin == "rep" or part == "mul1":
        return "rep"
    n_in, n_out = shapes[key + ".suh"][0], shapes[key + ".svh"][0]
    if lin == "qkv":
        c = cfg()
        segs = (c["Q"], c["KV"], c["KV"])
        if sum(segs) != n_out or any(s % (128 * WORLD) for s in segs):
            raise SystemExit(f"{key}: q | k | v {segs} of {n_out} are not {WORLD} multiples of 128 each")
        if part == "suh":
            return "rep"
        return ("seg1:" + ",".join(str(s // 16) for s in segs)) if part == "trellis" else \
            "seg:" + ",".join(map(str, segs))
    n = n_out if lin == "out" else n_in
    if n % (128 * WORLD):
        raise SystemExit(f"{key}: {lin} split of {n} is not {WORLD} multiples of 128")
    if lin == "out":
        return {"trellis": "d1", "svh": "d0", "suh": "rep"}[part]
    return {"trellis": "d0", "suh": "d0", "svh": "rep"}[part]


# ---- the placement rules (as engine/src/core/weights.cc reads them) -----------------------------------------------
def _seg(tp):
    """seg:… → (0, n), seg<k>:… → (k, n), else None"""
    m = re.fullmatch(r"seg(\d*):([\d,]+)", tp)
    return (int(m.group(1) or 0), [int(x) for x in m.group(2).split(",")]) if m else None


def local_dims(tp, dims, r, W):
    """rank r's shape of a tensor of `dims` under rule tp (weights.cc rule_shape)"""
    d = list(dims)
    if tp in ("rep", "skip"):
        return d if tp == "rep" else [0]
    if tp.startswith("own:"):
        return d if int(tp[4:]) == r else [0]
    if re.fullmatch(r"d\d", tp):
        k = int(tp[1:])
        if k >= len(d) or d[k] % W:
            raise SystemExit(f"{tp} of {dims}")
        d[k] //= W
        return d
    s = _seg(tp)
    if s:
        k, n = s
        if k >= len(d) or sum(n) != d[k] or any(x % W for x in n):
            raise SystemExit(f"{tp} of {dims}")
        d[k] = sum(x // W for x in n)
        return d
    raise SystemExit(f"rule {tp}")


def extents(tp, dims, isz, r, W):
    """rank r's slice of a tensor under rule tp → [(src, len, dst)] in bytes, dst ascending and contiguous
    (weights.cc rule_extents for the rules this model uses)"""
    nb = isz * math.prod(dims)
    if tp == "rep":
        return [(0, nb, 0)]
    if tp == "skip":
        return []
    if tp.startswith("own:"):
        return [(0, nb, 0)] if int(tp[4:]) == r else []
    m = re.fullmatch(r"d(\d)", tp)
    s = _seg(tp)
    if m or s:
        k, n = (int(m.group(1)), [dims[int(m.group(1))]]) if m else s
        local_dims(tp, dims, r, W)  # (the checks)
        outer, inner = math.prod(dims[:k]), isz * math.prod(dims[k + 1:])
        e, dst = [], 0
        for o in range(outer):
            base = 0
            for x in n:
                h = x // W
                e.append(((o * dims[k] + base + r * h) * inner, h * inner, dst))
                dst += h * inner
                base += x
        return e
    raise SystemExit(f"rule {tp}")


# ---- the table ----------------------------------------------------------------------------------------------------
def headers(ckpt):
    """[(file, header dict, data base)] of every *.safetensors in the folder"""
    out = []
    for path in sorted(glob.glob(os.path.join(ckpt, "*.safetensors"))):
        with open(path, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            out.append((os.path.basename(path), json.loads(fh.read(n)), 8 + n))
    return out


def build(ckpt):
    """rows of the folder's tensors with their rules (the whole pack's rules for a rank folder too: 'full_tp')"""
    rows = []
    for f, hdr, base in headers(ckpt):
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            a, b = v["data_offsets"]
            rows.append(dict(name=k, file=f, offset=base + a, nbytes=b - a, dtype=v["dtype"], dims=v["shape"],
                             shape="x".join(map(str, v["shape"])) or "-"))
    if not rows:
        raise SystemExit(f"no *.safetensors in {ckpt}")
    names = [r["name"] for r in rows]
    if len(set(names)) != len(names):
        raise SystemExit("a tensor name appears in two files")
    shapes = {r["name"]: full_dims(r["name"], r["dims"]) for r in rows}
    for r in rows:
        layer, block, part, rule = classify(r["name"])
        r.update(layer=layer, block=block, part=part)
        is_part = r["name"].rsplit(".", 1)[-1] in FORMAT_PARTS
        if rule.startswith("tp:"):
            r["tp"], r["lin"] = rule[3:], "-"
            if is_part:
                raise SystemExit(f"{r['name']}: an EXL3 part with a plain rule")
        elif is_part:
            r["tp"], r["lin"] = format_tp(r["name"], rule, shapes), rule.split(":")[0]
        else:
            raise SystemExit(f"{r['name']}: linear rule {rule} on a plain tensor")
        r["full_tp"] = r["tp"]
        if RANK:
            r["tp"] = "rep"  # (the files hold this rank's part)
    return rows


def full_dims(name, dims):
    """the whole pack's shape of a tensor (a rank folder: from its rank part and the rule; else as stored)"""
    if not RANK:
        return list(dims)
    want = expect(name)
    if want is None:
        raise SystemExit(f"{name}: not a tensor of this model")
    return [x if x is not None else dims[i] for i, x in enumerate(want[0])]


def expect(name):
    """(full dims with None for the trellis width, dtypes) of a tensor of this model from config.json, or None"""
    c = cfg()
    H, I, S, F, V, Q, KV, HD = c["H"], c["I"], c["S"], c["F"], c["V"], c["Q"], c["KV"], c["HD"]

    def lin(n_in, n_out, part):
        return {"trellis": ([n_in // 16, n_out // 16, None], ("I16",)), "suh": ([n_in], ("F16",)),
                "svh": ([n_out], ("F16",)), "mul1": ([], ("I32",))}[part]
    if name == "tok_embeddings.weight":
        return [V, H], ("F32", "BF16") if RANK else ("F32",)
    if name == "norm.weight":
        return [H], ("F32",)
    m = re.fullmatch(r"output\.(\w+)", name)
    if m:
        return lin(H, V, m.group(1))
    m = re.fullmatch(r"layers\.\d+\.(.+)", name)
    p = m.group(1) if m else ""
    if re.fullmatch(r"attention\.[qk]_norm\.weight", p):
        return [HD], ("F32",)
    if re.fullmatch(r"(attention|ffn|post_attention|post_ffn)_norm\.weight|post_(attention|ffn)_residual\.scale|"
                    r"feed_forward\.shared_expert_output_norm\.scale", p):
        return [H], ("F32",)
    for pat, n_in, n_out in ((r"attention\.wqkv", H, Q + 2 * KV), (r"attention\.wo", Q, H), (r"feed_forward\.up", H, F),
                             (r"feed_forward\.down", F, H), (r"feed_forward\.shared_up_proj", H, S),
                             (r"feed_forward\.shared_down_proj", S, H), (r"feed_forward\.up_proj\.\d+", H, I),
                             (r"feed_forward\.down_proj\.\d+", I, H)):
        m = re.fullmatch(pat + r"\.(trellis|suh|svh|mul1)", p)
        if m:
            return lin(n_in, n_out, m.group(1))
    if p == "feed_forward.gate_kernel":
        return [H, c["E"]], ("BF16",)
    if p == "feed_forward.router_bias":
        return [c["E"]], ("F32",)
    if p == "feed_forward.expert_output_norm.scale":
        return [c["E"], H], ("F32",)
    return None


def bits_of(r):
    """the trellis's bits the config's widths give it: widths.head, dense[L], and a routed expert's
    expert_up / expert_down[L] — one number a layer (the HBP packs, "ergoq-1") or a list of one width an expert (the
    "ergoq-2" pack: each up / down at K 2 / 2.5 / 3 / 3.5 / 4, half-integer K as 2.5 / 3.5 = 40 / 56 int16 a tile)"""
    c = cfg()
    w = c["W"]
    if r["block"] == "head":
        return w["head"]
    L = int(r["layer"])
    if r["block"] == "expert":
        x = w["expert_up" if ".up_proj." in r["part"] else "expert_down"][L]
        if isinstance(x, list):
            m = re.match(r"feed_forward\.(?:up|down)_proj\.(\d+)\.", r["part"])
            x = x[int(m.group(1))]
        return x
    return w["dense"][L]


def check(rows):
    """gate 1: every tensor has one rule; its shape and dtype are the model's (config.json; a rank folder: the rules'
    slice of them for its rank); the trellis widths are config.json's bits; the parts of a linear agree; layer kinds
    (0 … D − 1 dense, the rest MoE with every expert — a rank folder too: a quarter of each). → per-rank bytes by block"""
    c = cfg()
    W, E = WORLD, c["E"]
    ranks = [RANK["rank"]] if RANK else list(range(W))
    G = defaultdict(lambda: [0] * W)
    lin = defaultdict(set)
    have = defaultdict(set)
    experts = defaultdict(lambda: defaultdict(set))  # layer → proj → expert ids
    for r in rows:
        name, d = r["name"], r["dims"]
        want = expect(name)
        if want is None:
            raise SystemExit(f"{name}: not a tensor of this model")
        full = [x if x is not None else (d[i] if i < len(d) else -1) for i, x in enumerate(want[0])]
        shp = local_dims(r["full_tp"], full, RANK["rank"], W) if RANK else full
        if r["dtype"] not in want[1] or list(d) != shp:
            raise SystemExit(f"{name}: {r['dtype']} {d}, expected {'/'.join(want[1])} {shp}" +
                             (f" (rank {RANK['rank']} of {full} by {r['full_tp']})" if RANK else ""))
        if name.endswith(".trellis") and d[2] != 16 * bits_of(r):
            raise SystemExit(f"{name}: trellis width {d[2]}, config.json bits {bits_of(r)}")
        if r["nbytes"] != ISZ[r["dtype"]] * math.prod(d):
            raise SystemExit(f"{name}: nbytes ≠ shape × dtype")
        if r["lin"] != "-":
            lin[name.rsplit(".", 1)[0]].add(r["lin"])
        if r["layer"] != "-1":
            have[int(r["layer"])].add(r["block"])
        m = re.search(r"\.(up|down)_proj\.(\d+)\.trellis$", name)
        if m:
            experts[int(r["layer"])][m.group(1)].add(int(m.group(2)))
        for rk in ranks:
            G[r["block"]][rk] += r["nbytes"] if RANK else \
                sum(x[1] for x in extents(r["tp"], d, ISZ[r["dtype"]], rk, W))
    for k, s in lin.items():
        if len(s) != 1:
            raise SystemExit(f"{k}: the parts of one linear disagree {s}")
    own = set(range(E))  # (quarter split: every rank a part of every expert)
    for i in range(c["L"]):
        dense = i < c["D"]
        kind = {"attn", "norm", "dense"} if dense else {"attn", "norm", "shared", "expert", "expert_norm", "router"}
        if have[i] != kind:
            raise SystemExit(f"layer {i}: blocks {sorted(have[i])}, a {'dense' if dense else 'MoE'} layer has {sorted(kind)}")
        if not dense and any(experts[i][p] != own for p in ("up", "down")):
            raise SystemExit(f"layer {i}: up / down experts {[len(experts[i][p]) for p in ('up', 'down')]}, "
                             f"not all {E}" + (f" (rank {RANK['rank']})" if RANK else ""))
    if set(have) != set(range(c["L"])):
        raise SystemExit(f"layers {sorted(set(have) - set(range(c['L'])))} beyond config.json's {c['L']}")
    return G


def main():
    global WORLD
    args = sys.argv[1:]
    world = None
    if "--world" in args:
        i = args.index("--world")
        world = int(args[i + 1])
        del args[i:i + 2]
    ckpt, out = args[0], args[1]
    CFG["c"] = json.load(open(os.path.join(ckpt, "config.json")))
    rj = os.path.join(ckpt, "rank.json")
    if os.path.exists(rj):
        RANK.update(json.load(open(rj)))
        if world is not None and world != RANK["world"]:
            raise SystemExit(f"{ckpt}: rank {RANK['rank']} of a world {RANK['world']} split, not {world}")
        world = RANK["world"]
    WORLD = world or WORLD
    c = cfg()
    if c["E"] % WORLD or (c["Q"] // c["HD"]) % WORLD or (c["KV"] // c["HD"]) % WORLD:
        raise SystemExit(f"world {WORLD}: experts {c['E']} / heads / KV heads do not split")
    rows = build(ckpt)
    G = check(rows)
    rows.sort(key=lambda r: (r["file"], r["offset"]))
    with open(out, "w") as fo:
        fo.write("\t".join(COLS) + "\n")
        for r in rows:
            fo.write("\t".join(str(r[c_]) for c_ in COLS) + "\n")
    ranks = [RANK["rank"]] if RANK else list(range(WORLD))
    tot = [sum(v[k] for v in G.values()) for k in ranks]
    what = (f"rank {RANK['rank']} of {WORLD} (split folder, {RANK.get('rules', '?')}, embedding "
            f"{RANK.get('embedding', '?')})" if RANK else "whole pack, cut at load")
    print(f"[table] TP{WORLD} {what} · {len(rows)} tensors → {out} · per rank "
          f"{' / '.join(f'{t / 2**30:.2f}' for t in tot)} GiB: " +
          " · ".join(f"{k} " + "/".join(f"{v[x] / 2**30:.3f}" for x in ranks) if len({v[x] for x in ranks}) > 1 else
                     f"{k} {v[ranks[0]] / 2**30:.3f}"
                     for k, v in sorted(G.items(), key=lambda x: -x[1][ranks[0]]) if any(v)))


if __name__ == "__main__":
    main()
