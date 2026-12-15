#!/usr/bin/env python3
"""split_tp4.py — the HBP EXL3 pack → one folder per rank holding only that rank's part (TP = W, default 4), so every node
keeps and reads only its own files (cluster.weights_on "rank"). Stdlib only.
  python3 tools/split_tp4.py <pack dir> <out root> [--world W] [--ranks 0,1,…] [--jobs N] [--files a,b,…]
                             [--source repo@commit]
writes <out root>/rank<r>/ for each rank r:
  layer-NNN.safetensors, top.safetensors   the same tensor names, each cut by tools/tensor_table.py's rules for rank r —
                                           exactly the bytes engine/src/core/weights.cc reads for that rank from the
                                           whole pack (a split linear's parts — every routed expert's output quarter,
                                           rules "ergo-split 2" — the rank's vocab rows of the embedding and columns of
                                           the head, replicated tensors whole); tok_embeddings stored bf16 when every F32
                                           value of it is bf16-exact
                                           (one pass over it first; else F32), lossless either way
  config.json, generation_config.json, tokenizer*, chat_template.jinja, LICENSE.md, README.md   copied
  rank.json     rank, world, source (repo@commit + the pack's SHA256SUMS digest), rules (this version), embedding
                (bf16 | f32), experts [0, 256) (every expert's quarter), files {name: [bytes, sha256]},
                source_metadata {source file: its header's __metadata__ as stored (null: none)} — the rank files'
                __metadata__ is the source's with the split's keys (world, rules, source, rank) over it, so a source key
                of the same name (e.g. the pack's own "source") lives only here; tools/merge_tp4.py puts it back
  SHA256SUMS    every file (rank.json too): sha256sum -c on the node
Streams tensor by tensor in pieces of ≤ 64 MiB (never a whole file in memory; a tensor's many small extents — a
quarter of each trellis row — from one read of their span), one job a source file (--jobs at once),
the source's and the written pages dropped from the page cache as it goes. --files: only these source files (and no
small files, rank.json or SHA256SUMS — a partial run to check the rules on one layer).

  python3 tools/split_tp4.py --add-draft <drafter dir> <rank dir> [<rank dir> …]
adds the drafter (the 4-bit Ergo-dspark folder: the engine reads <checkpoint>/draft, the serving mount is the checkpoint
folder only) to existing rank folders: its files hard-linked into <rank dir>/draft/ (the same file system: no space),
sha256'd (and checked against the drafter's own SHA256SUMS when it has one), listed in rank.json "files" as draft/<name>
(+ "draft": the folder it came from) and SHA256SUMS rewritten. Runs again harmlessly (a link to the same file is kept).
Stdlib only, no tensor_table.py needed (e.g. python3 - --add-draft … < tools/split_tp4.py on each node).

  python3 tools/split_tp4.py --source-metadata <pack dir | a rank.json that has it> <rank dir> [<rank dir> …]
adds rank.json "source_metadata" to rank folders split before it was written (nothing else changes; SHA256SUMS
rewritten): from the whole pack's headers, or copied from another rank folder's rank.json of the same split (the same
source_sha256sums; e.g. rank 0's, on a node without the pack). Stdlib only.

  python3 tools/split_tp4.py --variant <parent rank dir> <stage dir> <out rank dir> --source <name>
a rank folder of a variant pack (some layer files quantized again, every other file the parent pack's bytes, e.g. the
2.90 pack = the 3.08 pack + 23 expert matrices one bit narrower) without splitting the whole pack again: <stage> holds
this rank's part of the changed files (a --files run of the variant pack, its rank<r>/), the variant's config.json and
its SHA256SUMS. Those files are hard-linked into <out> (each changed layer file's tensor names and shapes checked
against the parent's: only trellis widths may differ), every other file hard-linked from <parent>; rank.json = the
parent's with source <name>, source_sha256sums (the variant's SHA256SUMS digest), variant_of (the parent's source) and
the files (source_metadata without the changed files); SHA256SUMS written; the parent's drafter (rank.json "draft")
added again as --add-draft does. Stdlib only.
"""
import hashlib
import json
import math
import os
import shutil
import struct
import sys
import time
from multiprocessing import Pool

tt = None  # tools/tensor_table.py (imported by main for a split)

RULES = "ergo-split 2"  # the cut (tools/tensor_table.py's TP rules); a change of them is a new version
SOURCE = "Plus-Ten/Ergo-EXL3-2.79bpw@bc6d1dfe"  # the served pack (serve.model.toml [paths]); --source for another
SMALL = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer.model", "tokenizer_config.json",
         "chat_template.jinja", "LICENSE.md", "README.md")
PIECE = 64 << 20  # bytes read at once
SYNC = 1 << 30    # written bytes between fdatasync + page drop
EMB = "tok_embeddings.weight"


def drop(fd):
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass


def emb_exact(path, off, nbytes):
    """every F32 of the embedding bf16-exact (the low 16 bits zero)? one pass, PIECE at a time"""
    fd = os.open(path, os.O_RDONLY)
    try:
        for a in range(0, nbytes, PIECE):
            b = os.pread(fd, min(PIECE, nbytes - a), off + a)
            if memoryview(b).cast("H")[0::2].tobytes().lstrip(b"\0"):
                return False
            os.posix_fadvise(fd, off + a, len(b), os.POSIX_FADV_DONTNEED)
        return True
    finally:
        drop(fd)
        os.close(fd)


def plan(rows, f, r, W, bf16):
    """rank r's tensors of source file f in source order: (name, dtype, local shape, [(abs src, len)], to bf16)"""
    out = []
    for x in sorted((x for x in rows if x["file"] == f), key=lambda x: x["offset"]):
        isz = tt.ISZ[x["dtype"]]
        ex = tt.extents(x["tp"], x["dims"], isz, r, W)
        if not ex:
            continue
        dst = 0
        for s, n, d in ex:
            if d != dst:
                raise SystemExit(f"{x['name']}: extents not in order")
            dst += n
        conv = bf16 and x["name"] == EMB
        out.append((x["name"], "BF16" if conv else x["dtype"], tt.local_dims(x["tp"], x["dims"], r, W),
                    [(x["offset"] + s, n) for s, n, _ in ex], conv))
    return out


def write(src, items, dst, meta):
    """one rank file: header + the items' bytes → dst (via dst.part); → (bytes, sha256)"""
    hdr, at = {}, 0
    for name, dt, shp, ex, conv in items:
        n = sum(x[1] for x in ex) // (2 if conv else 1)
        if n != tt.ISZ[dt] * math.prod(shp):
            raise SystemExit(f"{name}: {n} bytes ≠ {dt} {shp}")
        hdr[name] = {"dtype": dt, "shape": shp, "data_offsets": [at, at + n]}
        at += n
    hdr["__metadata__"] = meta
    hb = json.dumps(hdr, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 8)
    h = hashlib.sha256()
    sfd = os.open(src, os.O_RDONLY)
    tmp = dst + ".part"
    with open(tmp, "wb", buffering=0) as fo:
        head = struct.pack("<Q", len(hb)) + hb
        fo.write(head)
        h.update(head)
        st = {"since": 0, "n": 0}
        out = []

        def flush():
            if not out:
                return
            b = b"".join(out)
            out.clear()
            st["n"] = 0
            mv = memoryview(b)
            while mv:
                k = fo.write(mv)
                mv = mv[k:]
            h.update(b)
            st["since"] += len(b)
            if st["since"] >= SYNC:
                os.fdatasync(fo.fileno())
                drop(fo.fileno())
                st["since"] = 0

        def put(b):
            out.append(b)
            st["n"] += len(b)
            if st["n"] >= PIECE:
                flush()

        for name, dt, shp, ex, conv in items:
            end = ex[-1][0] + ex[-1][1]
            buf, b0 = memoryview(b""), 0  # source bytes [b0, b0 + len(buf))
            for off, n in ex:
                if n >= PIECE:  # a large extent: in pieces
                    for a in range(0, n, PIECE):
                        b = os.pread(sfd, min(PIECE, n - a), off + a)
                        if len(b) != min(PIECE, n - a):
                            raise SystemExit(f"{src}: short read at {off + a}")
                        put(memoryview(b).cast("H")[1::2].tobytes() if conv else b)
                    continue
                if off < b0 or off + n > b0 + len(buf):  # small extents: one read of the span ahead (≤ PIECE)
                    want = min(max(PIECE, n), end - off)
                    buf, b0 = memoryview(os.pread(sfd, want, off)), off
                    if len(buf) != want:
                        raise SystemExit(f"{src}: short read at {off}")
                piece = buf[off - b0:off - b0 + n]
                put(piece.cast("H")[1::2].tobytes() if conv else piece)  # (F32 → bf16: the high halves, exact)
            os.posix_fadvise(sfd, ex[0][0], end - ex[0][0], os.POSIX_FADV_DONTNEED)
        flush()
        os.fdatasync(fo.fileno())
        drop(fo.fileno())
        size = fo.tell()
    os.close(sfd)
    if size != len(head) + at:
        raise SystemExit(f"{dst}: wrote {size}, expected {len(head) + at}")
    os.replace(tmp, dst)
    return size, h.hexdigest()


def job(a):
    """one source file → each rank's file; → (file, {rank: (bytes, sha256)}, source bytes, source __metadata__ | None)"""
    pack, out, f, ranks, W, rows, bf16, meta = a
    path = os.path.join(pack, f)
    src_meta = source_meta(path)
    res = {}
    for r in ranks:
        m = dict(src_meta or {}, **meta, rank=str(r))
        res[r] = write(path, plan(rows, f, r, W, bf16), os.path.join(out, f"rank{r}", f), m)
    return f, res, os.path.getsize(path), src_meta


def source_meta(path):
    """a safetensors file's __metadata__ as stored (key order kept), None when it has none"""
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return json.loads(fh.read(n)).get("__metadata__")


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(PIECE), b""):
            h.update(b)
    return h.hexdigest()


def write_sums(d, rj):
    """rank.json (rj) and SHA256SUMS (its files + rank.json) into rank folder d"""
    with open(os.path.join(d, "rank.json"), "w") as fo:
        json.dump(rj, fo, indent=1)
        fo.write("\n")
    sums = {k: v[1] for k, v in rj["files"].items()}
    sums["rank.json"] = sha_file(os.path.join(d, "rank.json"))
    with open(os.path.join(d, "SHA256SUMS"), "w") as fo:
        for k in sorted(sums):
            fo.write(f"{sums[k]}  {k}\n")


def add_draft(src, dirs):
    """--add-draft: the drafter's files hard-linked into each rank folder's draft/, listed in rank.json and SHA256SUMS"""
    src = os.path.abspath(src)
    names = sorted(f for f in os.listdir(src) if os.path.isfile(os.path.join(src, f)))
    if not names:
        raise SystemExit(f"{src}: no files")
    want = {}
    if os.path.exists(os.path.join(src, "SHA256SUMS")):
        for line in open(os.path.join(src, "SHA256SUMS")):
            if line.strip():
                h, f = line.split(None, 1)
                want[f.strip().lstrip("*")] = h
    sha = {}
    for d in dirs:
        rj = json.load(open(os.path.join(d, "rank.json")))
        dd = os.path.join(d, "draft")
        os.makedirs(dd, exist_ok=True)
        for f in names:
            a, b = os.path.join(src, f), os.path.join(dd, f)
            if os.path.exists(b) and not os.path.samefile(a, b):
                raise SystemExit(f"{b} exists and is not {a}")
            if not os.path.exists(b):
                os.link(a, b)  # (the same file system: EXDEV otherwise)
            if f not in sha:
                sha[f] = sha_file(a)
                if f in want and want[f] != sha[f]:
                    raise SystemExit(f"{a}: sha256 differs from its SHA256SUMS")
            rj["files"][f"draft/{f}"] = [os.path.getsize(b), sha[f]]
        rj["files"] = dict(sorted(rj["files"].items()))
        rj["draft"] = src
        write_sums(d, rj)
        print(f"[split] {d}: draft/ = {src} ({len(names)} files, hard links, "
              f"{sum(os.path.getsize(os.path.join(src, f)) for f in names) / 2**30:.2f} GiB"
              f"{', sha256 = its SHA256SUMS' if want else ''}) · rank.json {rj['rank']} of {rj['world']} · "
              f"SHA256SUMS {len(rj['files']) + 1} files", flush=True)


def add_source_meta(src, dirs):
    """--source-metadata: rank.json "source_metadata" from the whole pack's headers or another rank.json of the split"""
    if os.path.isdir(src):
        sums = os.path.join(src, "SHA256SUMS")
        digest = sha_file(sums) if os.path.exists(sums) else ""
        sm = {f: source_meta(os.path.join(src, f)) for f in sorted(os.listdir(src)) if f.endswith(".safetensors")}
        if os.path.exists(os.path.join(src, "rank.json")):
            raise SystemExit(f"{src} is a rank folder, not the whole pack")
    else:
        j = json.load(open(src))
        if "source_metadata" not in j:
            raise SystemExit(f"{src}: no source_metadata")
        digest, sm = j["source_sha256sums"], j["source_metadata"]
    for d in dirs:
        rj = json.load(open(os.path.join(d, "rank.json")))
        if rj["source_sha256sums"] != digest:
            raise SystemExit(f"{d}: rank.json source_sha256sums {rj['source_sha256sums']} ≠ {src}'s {digest}")
        want = {f for f in rj["files"] if "/" not in f and f.endswith(".safetensors")}
        if want != set(sm):
            raise SystemExit(f"{d}: its *.safetensors ≠ {src}'s ({sorted(want ^ set(sm))[:3]} …)")
        if rj.get("source_metadata") == sm:
            print(f"[split] {d}: source_metadata there already ({len(sm)} files)", flush=True)
            continue
        rj["source_metadata"] = sm
        write_sums(d, rj)
        print(f"[split] {d}: rank.json {rj['rank']} of {rj['world']} · source_metadata of {len(sm)} files · "
              f"SHA256SUMS {len(rj['files']) + 1} files", flush=True)


def st_header(p):
    with open(p, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return {k: (v["dtype"], v["shape"]) for k, v in json.loads(fh.read(n)).items() if k != "__metadata__"}


def variant(parent, stage, out, source):
    """--variant: a variant pack's rank folder from the parent's rank folder + the staged changed files"""
    rj = json.load(open(os.path.join(parent, "rank.json")))
    if os.path.exists(os.path.join(out, "rank.json")):
        raise SystemExit(f"{out} already has a rank.json")
    sums = os.path.join(stage, "SHA256SUMS")
    staged = sorted(f for f in os.listdir(stage) if os.path.isfile(os.path.join(stage, f)) and f != "SHA256SUMS")
    if not os.path.exists(sums) or "config.json" not in staged:
        raise SystemExit(f"{stage}: needs the variant's config.json and SHA256SUMS")
    bad = [f for f in staged if f not in rj["files"]]
    if bad:
        raise SystemExit(f"not files of the parent's rank folder: {bad}")
    for f in staged:
        if f.endswith(".safetensors"):
            a, b = st_header(os.path.join(parent, f)), st_header(os.path.join(stage, f))
            diff = [k for k in set(a) | set(b) if a.get(k) != b.get(k) and not (
                k.endswith(".trellis") and k in a and k in b and a[k][0] == b[k][0] and a[k][1][:-1] == b[k][1][:-1])]
            if diff:
                raise SystemExit(f"{f}: tensors differ from the parent's beyond trellis widths, e.g. {sorted(diff)[:3]}")
    os.makedirs(out, exist_ok=True)
    files = {}
    for f, (n, h) in rj["files"].items():
        if f.startswith("draft/"):
            continue
        src, dst = os.path.join(stage if f in staged else parent, f), os.path.join(out, f)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not os.path.exists(dst):
            os.link(src, dst)  # (the same file system)
        if not os.path.samefile(src, dst):
            raise SystemExit(f"{dst} exists and is not {src}")
        files[f] = [os.path.getsize(dst), sha_file(dst)] if f in staged else [n, h]
    new = {k: v for k, v in rj.items() if k != "draft"}
    if "source_metadata" in new:  # the changed files' own __metadata__ is not the parent's (merge_tp4: from their headers)
        new["source_metadata"] = {k: v for k, v in new["source_metadata"].items() if k not in staged}
    new.update(source=source, source_sha256sums=sha_file(sums), variant_of=rj["source"], files=dict(sorted(files.items())))
    write_sums(out, new)
    print(f"[split] {out}: rank {new['rank']} of {new['world']} · {len(staged)} files of {stage} (changed: "
          f"{sum(1 for f in staged if f.endswith('.safetensors'))} layer files) · {len(files) - len(staged)} linked from "
          f"{parent} · {sum(v[0] for v in files.values()) / 2**30:.2f} GiB", flush=True)
    if rj.get("draft"):
        add_draft(rj["draft"], [out])


def main():
    global tt
    args = sys.argv[1:]
    if args and args[0] == "--add-draft":
        if len(args) < 3:
            raise SystemExit(__doc__)
        return add_draft(args[1], args[2:])
    if args and args[0] == "--source-metadata":
        if len(args) < 3:
            raise SystemExit(__doc__)
        return add_source_meta(args[1], args[2:])
    if args and args[0] == "--variant":
        if len(args) != 6 or args[4] != "--source":
            raise SystemExit(__doc__)
        return variant(*(os.path.abspath(x) for x in args[1:4]), args[5])
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import tensor_table as tt  # noqa: E402
    opt = {"--world": "4", "--ranks": "", "--jobs": "6", "--files": "", "--source": SOURCE}
    for k in list(opt):
        if k in args:
            i = args.index(k)
            opt[k] = args[i + 1]
            del args[i:i + 2]
    if len(args) != 2:
        raise SystemExit(__doc__)
    pack, out = (os.path.abspath(x) for x in args)
    W = int(opt["--world"])
    ranks = [int(x) for x in opt["--ranks"].split(",")] if opt["--ranks"] else list(range(W))
    tt.WORLD = W
    tt.CFG["c"] = json.load(open(os.path.join(pack, "config.json")))
    if os.path.exists(os.path.join(pack, "rank.json")):
        raise SystemExit(f"{pack} is a rank folder, not the whole pack")
    rows = tt.build(pack)
    G = tt.check(rows)
    files = sorted({x["file"] for x in rows}, key=lambda f: -os.path.getsize(os.path.join(pack, f)))
    if opt["--files"]:
        want = opt["--files"].split(",")
        if set(want) - set(files):
            raise SystemExit(f"no such source file: {sorted(set(want) - set(files))}")
        files = [f for f in files if f in want]
    e = next(x for x in rows if x["name"] == EMB)
    bf16 = emb_exact(os.path.join(pack, e["file"]), e["offset"], e["nbytes"])
    print(f"[split] {EMB} F32 [{e['shape']}]: " + ("every value bf16-exact → stored bf16 (lossless, half the bytes)"
                                                  if bf16 else "not bf16-exact → stored F32"), flush=True)
    meta = {"world": str(W), "rules": RULES, "source": opt["--source"]}
    for r in ranks:
        os.makedirs(os.path.join(out, f"rank{r}"), exist_ok=True)
    done = {r: {} for r in ranks}
    smeta = {}
    t0, nsrc = time.time(), 0
    with Pool(int(opt["--jobs"])) as pool:
        by = {f: [x for x in rows if x["file"] == f] for f in files}  # (each job gets its file's rows only)
        for f, res, sb, sm in pool.imap_unordered(job, [(pack, out, f, ranks, W, by[f], bf16, meta) for f in files]):
            nsrc += sb
            smeta[f] = sm
            for r, v in res.items():
                done[r][f] = v
            print(f"[split] {f} · {sb / 2**30:.1f} GiB → " + " · ".join(f"r{r} {v[0] / 2**30:.2f}" for r, v in sorted(res.items())),
                  flush=True)
    dt = time.time() - t0
    print(f"[split] {len(files)} source files · {nsrc / 2**30:.1f} GiB read · {sum(v[0] for d in done.values() for v in d.values()) / 2**30:.1f} "
          f"GiB written · {dt:.0f} s", flush=True)
    if opt["--files"]:
        return
    sums_src = os.path.join(pack, "SHA256SUMS")
    src_digest = sha_file(sums_src) if os.path.exists(sums_src) else ""
    E = tt.cfg()["E"]
    for r in ranks:
        d = os.path.join(out, f"rank{r}")
        for s in SMALL:
            if os.path.exists(os.path.join(pack, s)):
                shutil.copyfile(os.path.join(pack, s), os.path.join(d, s))
                done[r][s] = (os.path.getsize(os.path.join(d, s)), sha_file(os.path.join(d, s)))
        rj = {"rank": r, "world": W, "source": opt["--source"], "source_sha256sums": src_digest, "rules": RULES,
              "embedding": "bf16" if bf16 else "f32", "experts": [0, E],
              "files": {k: list(v) for k, v in sorted(done[r].items())},
              "source_metadata": dict(sorted(smeta.items()))}
        write_sums(d, rj)
        tot = sum(v[0] for v in done[r].values())
        print(f"[split] rank{r}: {len(done[r]) + 2} files · {tot / 2**30:.2f} GiB · a quarter of experts 0 … {E - 1} · "
              f"embedding {rj['embedding']}", flush=True)
    print("[split] per rank by block (GiB, as the table cuts them; embedding F32): " +
          " · ".join(f"{k} {v[0] / 2**30:.3f}" for k, v in sorted(G.items(), key=lambda x: -x[1][0])))


if __name__ == "__main__":
    main()
