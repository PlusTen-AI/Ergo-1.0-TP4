#!/usr/bin/env python3
"""merge_tp4.py — the inverse of tools/split_tp4.py: the W rank folders (rules "ergo-split 2") → the whole HBP EXL3 pack,
byte for byte, every file checked against the pack's SHA256SUMS (and the repo's file list). Stdlib only.
  python3 tools/merge_tp4.py <rank 0 dir> … <rank W−1 dir> <out dir> [--jobs N] [--files a,b,…] [--offline]
(rank folders in rank order; each needs its *.safetensors and rank.json, rank 0 also config.json and the small files)
writes <out dir>/:
  layer-NNN.safetensors, top.safetensors   every tensor put back together from its W parts by tools/tensor_table.py's
                                           rules — the extents split_tp4.py cut (all ranks' extents of a tensor tile it
                                           in source order) — replicated tensors from rank 0, a bf16-stored embedding
                                           widened back to F32 (exact: its low halves are zero). Header = the source's:
                                           the source's __metadata__ first (rank.json source_metadata; a split from
                                           before it: rank 0's without the split's world / rules / source / rank keys,
                                           wrong when the source had a key of those names), then the tensors in rank
                                           0's order (= the source's data
                                           order) with full shapes, compact JSON padded with spaces to 8 bytes
  config.json, generation_config.json, tokenizer*, chat_template.jinja, LICENSE.md, README.md   copied from rank 0
  SHA256SUMS and the repo files no rank folder holds (quantization_report.json, tools/, .gitattributes)   from the
                                           source repo at its commit (rank.json "source"), anonymous
Checks: the W rank.json agree (rank = position, world W, rules, source, source_sha256sums, embedding) and their file
sizes; sha256(SHA256SUMS) = rank.json source_sha256sums; every merged file's sha256 (hashed as it is written) =
SHA256SUMS before it takes its name; every repo file = the repo listing (LFS sha256, else git blob sha1), the file count
and bytes too. A file already in <out dir> is hashed and kept when it matches. A merged file that does not match: once
more with the source's own header (a ranged read of the repo file), then the whole file from the repo.
  --files   only these source files (a check of the rules on one file: no small files, no repo listing)
  --offline no repo access (SHA256SUMS must be in <out dir>; files nothing else gives are reported missing)
Streams: one job a source file (--jobs at once); each rank file is read once front to back (its tensors and each
tensor's extents come in source order) and the output written front to back, in pieces of ≤ 64 MiB, pages dropped
from the page cache as it goes.
"""
import hashlib
import json
import math
import os
import shutil
import struct
import sys
import time
import urllib.request
from multiprocessing import get_context

tt = None  # tools/tensor_table.py (imported by main)

RULES = "ergo-split 2"  # the split this undoes (split_tp4.py RULES)
SPLIT_META = ("world", "rules", "source", "rank")  # keys split_tp4.py adds to each file's __metadata__
SMALL = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer.model", "tokenizer_config.json",
         "chat_template.jinja", "LICENSE.md", "README.md")
PIECE = 64 << 20  # bytes read / written at once
SYNC = 1 << 30    # written bytes between fdatasync + page drop
EMB = "tok_embeddings.weight"
HF = "https://huggingface.co"
UA = {"User-Agent": "hf-client"}


def drop(fd, off=0, n=0):
    try:
        os.posix_fadvise(fd, off, n, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass


def sha_file(p, algo="sha256", git=False):
    h = hashlib.new(algo)
    if git:
        h.update(b"blob %d\0" % os.path.getsize(p))
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(PIECE), b""):
            h.update(b)
        drop(fh.fileno())
    return h.hexdigest()


def get(url, rng=None):
    h = dict(UA)
    if rng:
        h["Range"] = "bytes=%d-%d" % rng
    return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120)


def fetch(src, path, dst):
    """one repo file (src = repo@rev) → dst (via dst.part); → its sha256"""
    repo, rev = src.split("@")
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    h = hashlib.sha256()
    with get(f"{HF}/{repo}/resolve/{rev}/{path}") as r, open(dst + ".part", "wb") as fo:
        for b in iter(lambda: r.read(PIECE), b""):
            fo.write(b)
            h.update(b)
    os.replace(dst + ".part", dst)
    return h.hexdigest()


def source_header(src, f):
    """the repo file's own header bytes (8-byte length + JSON), two ranged reads"""
    repo, rev = src.split("@")
    url = f"{HF}/{repo}/resolve/{rev}/{f}"
    with get(url, (0, 7)) as r:
        n = struct.unpack("<Q", r.read(8))[0]
    with get(url, (8, 8 + n - 1)) as r:
        b = r.read()
    if len(b) != n:
        raise SystemExit(f"{f}: short header from the repo")
    return struct.pack("<Q", n) + b


def header(path):
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return json.loads(fh.read(n)), 8 + n


class Seq:
    """a rank file's data, read front to back: buf[i:] is the file's [pos − len(buf) + i, pos)"""

    def __init__(self, path, pos):
        self.path, self.fd, self.pos, self.buf, self.i = path, os.open(path, os.O_RDONLY), pos, memoryview(b""), 0

    def take(self, n):
        """the next n (< PIECE) bytes, one view"""
        if len(self.buf) - self.i < n:
            rest = self.buf[self.i:]
            b = os.pread(self.fd, PIECE, self.pos)
            drop(self.fd, self.pos - len(self.buf), len(self.buf))
            self.pos += len(b)
            self.buf, self.i = memoryview(rest.tobytes() + b if len(rest) else b), 0
            if len(self.buf) < n:
                raise SystemExit(f"{self.path}: short read at {self.pos}")
        self.i += n
        return self.buf[self.i - n:self.i]

    def pieces(self, n):
        """the next n bytes in pieces of ≤ PIECE"""
        r = min(len(self.buf) - self.i, n)
        if r:
            yield self.buf[self.i:self.i + r]
            self.i += r
            n -= r
        while n:
            k = min(PIECE, n)
            b = os.pread(self.fd, k, self.pos)
            if len(b) != k:
                raise SystemExit(f"{self.path}: short read at {self.pos}")
            drop(self.fd, self.pos, k)
            self.pos += k
            n -= k
            yield b

    def skip(self, n):
        r = len(self.buf) - self.i
        if n <= r:
            self.i += n
        else:
            self.i = len(self.buf)
            self.pos += n - r

    def at(self):
        return self.pos - len(self.buf) + self.i

    def close(self):
        drop(self.fd)
        os.close(self.fd)


def widen(b):
    """bf16 → F32 (the high halves; the low halves zero)"""
    out = bytearray(2 * len(b))
    memoryview(out).cast("H")[1::2] = memoryview(b).cast("H")
    return out


def plan(dirs, f, rows, bf16):
    """source file f: → (header dict, [(name, [(rank, stored bytes, op)])] in source order, rank data starts) with
    op take | skip | wide (bf16 → F32); checks every rank's header and that its extents tile each tensor"""
    W = len(dirs)
    hs = [header(os.path.join(d, f)) for d in dirs]
    h0 = hs[0][0]
    names = [k for k in h0 if k != "__metadata__"]
    for q, (h, base) in enumerate(hs):
        at = 0
        if [k for k in h if k != "__metadata__"] != names:
            raise SystemExit(f"{dirs[q]}/{f}: other tensors / order than rank 0")
        for k in names:
            if (h[k]["dtype"], h[k]["shape"]) != (h0[k]["dtype"], h0[k]["shape"]) or h[k]["data_offsets"][0] != at:
                raise SystemExit(f"{dirs[q]}/{f}: {k} differs from rank 0 or is not next in the data")
            at = h[k]["data_offsets"][1]
        if base + at != os.path.getsize(os.path.join(dirs[q], f)):
            raise SystemExit(f"{dirs[q]}/{f}: size ≠ header")
    by = {x["name"]: x for x in rows if x["file"] == f}
    if set(by) != set(names):
        raise SystemExit(f"{f}: the table's tensors ≠ the file's")
    sm = tt.RANK.get("source_metadata")
    if sm is not None and f in sm:  # the source's own, as stored (null: it had none)
        hdr = {} if sm[f] is None else {"__metadata__": sm[f]}
    else:  # a split from before source_metadata: rank 0's without the split's keys
        meta = {k: v for k, v in h0.get("__metadata__", {}).items() if k not in SPLIT_META}
        hdr = {"__metadata__": meta} if meta else {}
    items, at = [], 0
    for k in names:
        x = by[k]
        conv = bf16 and k == EMB
        dt = "F32" if conv else x["dtype"]
        full, isz = tt.full_dims(k, x["dims"]), tt.ISZ[dt]
        nb = isz * math.prod(full)
        local = h0[k]["data_offsets"][1] - h0[k]["data_offsets"][0]
        if x["full_tp"] == "rep":
            if local != nb:
                raise SystemExit(f"{f}: {k} replicated but {local} ≠ {nb} bytes")
            ops = [(0, nb, "take")] + [(q, nb, "skip") for q in range(1, W)]
        else:
            ex = []
            for q in range(W):
                e = tt.extents(x["full_tp"], full, isz, q, W)
                dst = 0
                for s, n, d in e:
                    if d != dst:
                        raise SystemExit(f"{f}: {k} rank {q} extents not in order")
                    dst += n
                if dst // (2 if conv else 1) != local:
                    raise SystemExit(f"{f}: {k} rank {q}: extents {dst} bytes, stored {local}")
                ex += [(s, n, q) for s, n, _ in e]
            ex.sort()
            s0 = 0
            for s, n, q in ex:
                if s != s0:
                    raise SystemExit(f"{f}: {k} parts do not tile it at {s0}")
                s0 += n
            if s0 != nb:
                raise SystemExit(f"{f}: {k} parts cover {s0} of {nb} bytes")
            ops = [(q, n // 2, "wide") if conv else (q, n, "take") for _, n, q in ex]
        hdr[k] = {"dtype": dt, "shape": full, "data_offsets": [at, at + nb]}
        items.append((k, ops))
        at += nb
    return hdr, items, [b for _, b in hs], at


def merge(dirs, f, rows, bf16, dst, head=None):
    """one source file → dst.part; → (bytes, sha256). head: the source's own header bytes (must give the same layout)"""
    hdr, items, starts, nbytes = plan(dirs, f, rows, bf16)
    if head is None:
        hb = json.dumps(hdr, separators=(",", ":"), ensure_ascii=False).encode()
        head = struct.pack("<Q", len(hb) + (-len(hb) % 8)) + hb + b" " * (-len(hb) % 8)
    else:
        src = json.loads(head[8:])
        if {k: v for k, v in src.items() if k != "__metadata__"} != {k: v for k, v in hdr.items() if k != "__metadata__"}:
            raise SystemExit(f"{f}: the repo's header has another layout")
    seq = [Seq(os.path.join(d, f), b) for d, b in zip(dirs, starts)]
    h = hashlib.sha256()
    tmp = dst + ".part"
    with open(tmp, "wb", buffering=0) as fo:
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
                mv = mv[fo.write(mv):]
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

        put(head)
        for name, ops in items:
            for q, n, op in ops:
                if op == "skip":
                    seq[q].skip(n)
                    continue
                for b in (seq[q].pieces(n) if n >= PIECE else (seq[q].take(n),)):
                    put(widen(b) if op == "wide" else b)
        flush()
        os.fdatasync(fo.fileno())
        drop(fo.fileno())
        size = fo.tell()
    for s in seq:
        if s.at() != os.path.getsize(s.path):
            raise SystemExit(f"{s.path}: read {s.at()} of {os.path.getsize(s.path)} bytes")
        s.close()
    if size != len(head) + nbytes:
        raise SystemExit(f"{dst}: wrote {size}, expected {len(head) + nbytes}")
    return size, h.hexdigest()


def job(a):
    """one source file: kept (already there and matching) or merged; → (file, how, bytes, sha256, seconds)"""
    dirs, out, f, rows, bf16, want, head = a
    t0, dst = time.time(), os.path.join(out, f)
    if head is None and os.path.exists(dst) and sha_file(dst) == want:
        return f, "kept", os.path.getsize(dst), want, time.time() - t0
    size, sha = merge(dirs, f, rows, bf16, dst, head)
    if sha == want:
        os.replace(dst + ".part", dst)
    else:
        os.unlink(dst + ".part")
    return f, "merged" if head is None else "merged (repo header)", size, sha, time.time() - t0


def listing(src):
    """the repo's files at the commit: {path: (bytes, 'sha256' | 'sha1', digest)}"""
    repo, rev = src.split("@")
    url, out = f"{HF}/api/models/{repo}/tree/{rev}?recursive=true", {}
    while url:
        with get(url) as r:
            for x in json.load(r):
                if x["type"] == "file":
                    lfs = x.get("lfs")
                    out[x["path"]] = (x["size"], "sha256", lfs["oid"]) if lfs else (x["size"], "sha1", x["oid"])
            link = r.headers.get("Link", "")
        url = link.split(";")[0].strip("<> ") if 'rel="next"' in link else None
    return out


def main():
    global tt
    args = sys.argv[1:]
    opt = {"--jobs": "6", "--files": ""}
    for k in list(opt):
        if k in args:
            i = args.index(k)
            opt[k] = args[i + 1]
            del args[i:i + 2]
    offline = "--offline" in args
    args = [a for a in args if a != "--offline"]
    if len(args) < 3:
        raise SystemExit(__doc__)
    dirs, out = [os.path.abspath(x) for x in args[:-1]], os.path.abspath(args[-1])
    W = len(dirs)
    rj = [json.load(open(os.path.join(d, "rank.json"))) for d in dirs]
    for q, r in enumerate(rj):
        for k in ("world", "rules", "source", "source_sha256sums", "embedding", "source_metadata"):
            if r.get(k) != rj[0].get(k):
                raise SystemExit(f"{dirs[q]}: rank.json {k} {r[k]!r} ≠ rank 0's {rj[0][k]!r}")
        if r["rank"] != q or r["world"] != W or r["rules"] != RULES:
            raise SystemExit(f"{dirs[q]}: rank {r['rank']} of {r['world']} ({r['rules']}), not rank {q} of {W} ({RULES})")
        for k, (n, _) in r["files"].items():
            p = os.path.join(dirs[q], k)
            if "/" not in k and k.endswith(".safetensors") and os.path.getsize(p) != n:  # (not draft/: not the pack)
                raise SystemExit(f"{p}: {os.path.getsize(p)} bytes, rank.json {n}")
    src, digest, bf16 = rj[0]["source"], rj[0]["source_sha256sums"], rj[0]["embedding"] == "bf16"
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import tensor_table as tt  # noqa: E402
    tt.WORLD = W
    tt.CFG["c"] = json.load(open(os.path.join(dirs[0], "config.json")))
    tt.RANK.update(rj[0])
    rows = tt.build(dirs[0])
    tt.check(rows)
    os.makedirs(out, exist_ok=True)
    sums_p = os.path.join(out, "SHA256SUMS")
    if not (os.path.exists(sums_p) and sha_file(sums_p) == digest):
        if offline:
            raise SystemExit(f"{sums_p}: missing or not the source's (sha256 ≠ rank.json {digest})")
        if fetch(src, "SHA256SUMS", sums_p) != digest:
            raise SystemExit(f"the repo's SHA256SUMS ≠ rank.json source_sha256sums {digest}")
    sums = {}
    for line in open(sums_p):
        if line.strip():
            d, p = line.split(None, 1)
            sums[p.strip().lstrip("*")] = d
    files = sorted({x["file"] for x in rows}, key=lambda f: -os.path.getsize(os.path.join(dirs[0], f)))
    if {f for f in sums if f.endswith(".safetensors")} != set(files):
        raise SystemExit("the rank folders' *.safetensors ≠ SHA256SUMS's")
    if opt["--files"]:
        want = opt["--files"].split(",")
        if set(want) - set(files):
            raise SystemExit(f"no such source file: {sorted(set(want) - set(files))}")
        files = [f for f in files if f in want]
    print(f"[merge] {W} rank folders ({src}, {RULES}, embedding {rj[0]['embedding']}) → {out} · {len(files)} files · "
          f"SHA256SUMS = rank.json source_sha256sums", flush=True)
    by = {f: [x for x in rows if x["file"] == f] for f in files}
    t0, have, bad = time.time(), {}, []
    with get_context("fork").Pool(int(opt["--jobs"])) as pool:
        for f, how, n, sha, dt in pool.imap_unordered(job, [(dirs, out, f, by[f], bf16, sums[f], None) for f in files]):
            ok = sha == sums[f]
            print(f"[merge] {f} · {n / 2**30:.2f} GiB · {how} · {dt:.0f} s · sha256 {'OK' if ok else 'MISMATCH'}",
                  flush=True)
            if ok:
                have[f] = sha
            else:
                bad.append(f)
    for f in sorted(bad):  # once more with the repo's own header, then the whole file
        if offline:
            continue
        _, how, n, sha, dt = job((dirs, out, f, by[f], bf16, sums[f], source_header(src, f)))
        if sha != sums[f]:
            print(f"[merge] {f}: still {sha[:12]} with the repo's header → the whole file from {src}", flush=True)
            sha = fetch(src, f, os.path.join(out, f))
            how = "fetched"
        print(f"[merge] {f} · {how} · sha256 {'OK' if sha == sums[f] else 'MISMATCH'}", flush=True)
        if sha == sums[f]:
            have[f] = sha
    bad = [f for f in files if f not in have]
    gib = sum(os.path.getsize(os.path.join(out, f)) for f in have) / 2**30
    print(f"[merge] {len(have)} of {len(files)} source files OK ({gib:.1f} GiB) · {time.time() - t0:.0f} s", flush=True)
    if opt["--files"]:
        raise SystemExit(1 if bad else 0)
    for s in SMALL:  # the small files from rank 0
        p, d = os.path.join(dirs[0], s), os.path.join(out, s)
        if os.path.exists(p) and not (os.path.exists(d) and sha_file(d) == sha_file(p)):
            shutil.copyfile(p, d)
    repo = {} if offline else listing(src)
    for p, (n, algo, dg) in sorted(repo.items()):  # what no rank folder holds
        d = os.path.join(out, p)
        if not os.path.exists(d) or os.path.getsize(d) != n or (algo == "sha1" and sha_file(d, "sha1", git=True) != dg) \
                or (p in sums and p not in have and sha_file(d) != sums[p]):
            fetch(src, p, d)
            print(f"[merge] {p} · {n} B · from {src}", flush=True)
    for p, d in sums.items():  # every SHA256SUMS file
        if p not in have and os.path.exists(os.path.join(out, p)) and sha_file(os.path.join(out, p)) == d:
            have[p] = d
    bad += [p for p in sums if p not in have and p not in bad]
    for p, (n, algo, dg) in repo.items():  # every repo file
        d = os.path.join(out, p)
        if not os.path.exists(d) or os.path.getsize(d) != n:
            bad.append(p)
        elif (have[p] if algo == "sha256" and p in have else sha_file(d, algo, git=algo == "sha1")) != dg:
            bad.append(p)
    bad = sorted(set(bad))
    tot = sum(n for n, _, _ in repo.values())
    print(f"[merge] SHA256SUMS {len(sums) - len([p for p in bad if p in sums])} of {len(sums)} OK" +
          (f" · repo listing {len(repo)} files, {tot:,} B: {len(repo) - len([p for p in bad if p in repo])} OK"
           if repo else " · (offline: no repo listing)") +
          (f" · BAD {bad}" if bad else ""), flush=True)
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
