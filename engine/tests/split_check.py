"""split_check.py — tools/split_tp4.py's rank folders against the whole pack, decoded (CPU, torch; in the image):
  python3 engine/tests/split_check.py <pack> <rank0 dir> … <rank W-1 dir> [--layer 1] [--exl3 <exl3_ref.py>]
For one MoE layer — wqkv's q / k / v ranges, wo's rows, shared up's columns / down's rows, one expert a rank — and the
head's columns: the EXL3 W' (exl3_ref.wprime, mul1 codebook) of each rank's slice == the same slice of the whole tensor's
W', bit for bit, with suh / svh the matching slices and mul1 the same. Also: each rank holds exactly its experts
[64r, 64r + 64) in every layer file it has, expert_output_norm.scale its 64 rows, replicated tensors equal, the
embedding's rank rows (bf16 or F32) == the pack's F32 rows exactly. Exit 0 = all equal."""
import json
import os
import re
import struct
import sys

import torch

DT = {"I16": torch.int16, "F16": torch.float16, "F32": torch.float32, "I32": torch.int32, "BF16": torch.bfloat16}
SZ = {"I16": 2, "F16": 2, "F32": 4, "I32": 4, "BF16": 2}
bad = []


def hdr(path):
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        h = json.loads(fh.read(n))
    h.pop("__metadata__", None)
    return h, 8 + n


def load(d, f, name, r0=None, r1=None):
    """a tensor (or its dim0 rows [r0, r1)) of file f in folder d"""
    h, base = hdr(os.path.join(d, f))
    t = h[name]
    a, b = t["data_offsets"]
    shp = list(t["shape"])
    if r0 is not None:
        row = (b - a) // shp[0]
        a, b, shp[0] = a + r0 * row, a + r1 * row, r1 - r0
    with open(os.path.join(d, f), "rb") as fh:
        fh.seek(base + a)
        buf = bytearray(fh.read(b - a))
    return torch.frombuffer(buf, dtype=DT[t["dtype"]]).reshape(shp) if shp else \
        torch.frombuffer(buf, dtype=DT[t["dtype"]])[0]


def same(what, a, b):
    """bitwise equality (fp16 / bf16 / f32 as their integer bits)"""
    iv = {torch.float16: torch.int16, torch.bfloat16: torch.int16, torch.float32: torch.int32}
    a2 = a.contiguous().view(iv.get(a.dtype, a.dtype))
    b2 = b.contiguous().view(iv.get(b.dtype, b.dtype))
    ok = a.dtype == b.dtype and a.shape == b.shape and torch.equal(a2, b2)
    if not ok:
        bad.append(what)
    return ok


def main():
    args = sys.argv[1:]
    layer, exl3 = 1, os.path.join(os.path.dirname(__file__), "..", "..", "tools", "ref", "exl3_ref.py")
    for k in ("--layer", "--exl3"):
        if k in args:
            i = args.index(k)
            layer, exl3 = (int(args[i + 1]), exl3) if k == "--layer" else (layer, args[i + 1])
            del args[i:i + 2]
    pack, rd = args[0], args[1:]
    W = len(rd)
    sys.path.insert(0, os.path.dirname(os.path.abspath(exl3)))
    import exl3_ref  # noqa: E402  (wprime: the bit-exact W' decoder)
    torch.set_num_threads(8)
    lut = exl3_ref.mul1_lut()
    cfg = json.load(open(os.path.join(pack, "config.json")))
    E, Q = cfg["num_experts"], cfg["num_attention_heads"] * cfg["head_dim"]
    KV = cfg["num_key_value_heads"] * cfg["head_dim"]
    for r in range(W):
        rj = json.load(open(os.path.join(rd[r], "rank.json"))) if os.path.exists(os.path.join(rd[r], "rank.json")) else {}
        if rj and (rj["rank"], rj["world"]) != (r, W):
            bad.append(f"rank{r}: rank.json says rank {rj['rank']} of {rj['world']}")
    f = f"layer-{layer:03d}.safetensors"
    P = f"layers.{layer}."

    def wp(d, name):
        return exl3_ref.wprime(load(d, f, name), lut)

    def lin(key, cols=None, rows=None):
        """one linear: W' of each rank's part vs the whole's W' at cols(r) / rows(r); suh / svh / mul1 to match"""
        full = wp(pack, key + ".trellis")
        fs, fv, fm = (load(pack, f, key + x) for x in (".suh", ".svh", ".mul1"))
        for r in range(W):
            part = wp(rd[r], key + ".trellis")
            c = cols(r) if cols else slice(None)
            w_ = rows(r) if rows else slice(None)
            same(f"{key} r{r} W'", part, full[w_][:, c])
            same(f"{key} r{r} suh", load(rd[r], f, key + ".suh"), fs[w_])
            same(f"{key} r{r} svh", load(rd[r], f, key + ".svh"), fv[c])
            same(f"{key} r{r} mul1", load(rd[r], f, key + ".mul1"), fm)
        return list(full.shape)

    def ar(lo, n):
        return torch.arange(lo, lo + n)
    qn, kn = Q // W, KV // W
    out = []
    s = lin(P + "attention.wqkv",
            cols=lambda r: torch.cat((ar(qn * r, qn), ar(Q + kn * r, kn), ar(Q + KV + kn * r, kn))))
    out.append(f"wqkv {s} q|k|v cols {qn}+{kn}+{kn}")
    s = lin(P + "attention.wo", rows=lambda r: slice(r * Q // W, (r + 1) * Q // W))
    out.append(f"wo {s} rows {Q // W}")
    S = cfg["shared_intermediate_size"]
    s = lin(P + "feed_forward.shared_up_proj", cols=lambda r: slice(r * S // W, (r + 1) * S // W))
    out.append(f"shared up {s} cols {S // W}")
    s = lin(P + "feed_forward.shared_down_proj", rows=lambda r: slice(r * S // W, (r + 1) * S // W))
    out.append(f"shared down {s} rows {S // W}")
    for r in range(W):  # one expert a rank: whole; the rank's experts exactly its own
        e = r * E // W + 7
        for pj in ("up_proj", "down_proj"):
            key = f"{P}feed_forward.{pj}.{e}"
            same(f"{key} r{r} W'", wp(rd[r], key + ".trellis"), wp(pack, key + ".trellis"))
            for x in (".suh", ".svh", ".mul1"):
                same(f"{key}{x} r{r}", load(rd[r], f, key + x), load(pack, f, key + x))
        have = {int(m.group(1)) for k in hdr(os.path.join(rd[r], f))[0]
                for m in [re.search(r"\.(?:up|down)_proj\.(\d+)\.trellis$", k)] if m}
        if have != set(range(r * E // W, (r + 1) * E // W)):
            bad.append(f"rank{r}: experts {min(have)} … {max(have)} ({len(have)})")
        same(f"expert_output_norm r{r}", load(rd[r], f, P + "feed_forward.expert_output_norm.scale"),
             load(pack, f, P + "feed_forward.expert_output_norm.scale")[r * E // W:(r + 1) * E // W])
        for k in ("feed_forward.gate_kernel", "feed_forward.router_bias", "attention.q_norm.weight",
                  "post_ffn_residual.scale", "feed_forward.shared_expert_output_norm.scale"):
            same(f"{k} r{r}", load(rd[r], f, P + k), load(pack, f, P + k))
    out.append(f"experts {E // W} a rank (one each decoded), their norm rows, replicated tensors")
    # the head: output columns [V/W · r, …), decoded 32 k-tile rows at a time
    V = cfg["vocab_size"]
    kt = hdr(os.path.join(pack, "top.safetensors"))[0]["output.trellis"]["shape"][0]
    for k0 in range(0, kt, 32):
        full = exl3_ref.wprime(load(pack, "top.safetensors", "output.trellis", k0, k0 + 32), lut)
        for r in range(W):
            part = exl3_ref.wprime(load(rd[r], "top.safetensors", "output.trellis", k0, k0 + 32), lut)
            same(f"output r{r} W' k-tiles {k0}", part, full[:, r * V // W:(r + 1) * V // W])
    for r in range(W):
        for x, sl in ((".suh", slice(None)), (".svh", slice(r * V // W, (r + 1) * V // W)), (".mul1", None)):
            a, b = load(rd[r], "top.safetensors", "output" + x), load(pack, "top.safetensors", "output" + x)
            same(f"output{x} r{r}", a, b[sl] if sl is not None else b)
        same(f"norm r{r}", load(rd[r], "top.safetensors", "norm.weight"), load(pack, "top.safetensors", "norm.weight"))
    out.append(f"head [{kt * 16}, {V}] cols {V // W}")
    # the embedding rows: rank r = rows [V/W · r, …) of the pack's F32, exactly (a bf16 copy widens back to them)
    dts = set()
    for r in range(W):
        t = hdr(os.path.join(rd[r], "top.safetensors"))[0]["tok_embeddings.weight"]
        dts.add(t["dtype"])
        n = t["shape"][0]
        for a in range(0, n, 8192):
            part = load(rd[r], "top.safetensors", "tok_embeddings.weight", a, a + 8192)
            whole = load(pack, "top.safetensors", "tok_embeddings.weight", r * n + a, r * n + a + 8192)
            same(f"embedding r{r} rows {a}", part.float(), whole)
    out.append(f"embedding {'/'.join(sorted(dts))} rows {V // W} == the F32")
    print(f"[split_check] layer {layer} + head + embedding, W {W}: " + " · ".join(out))
    if bad:
        print(f"[split_check] FAIL · {len(bad)} differ: {bad[:8]}")
        sys.exit(1)
    print("[split_check] PASS · every rank slice == the same slice of the whole, bit for bit")


if __name__ == "__main__":
    main()
