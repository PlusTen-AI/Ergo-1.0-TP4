#!/usr/bin/env python3
"""tp4_q8kl.py — what the lossy prompt settings change (server.prefill_8bit, server.prefill_attn_fp8): KL(A16 prompt ‖
setting) of the next-token distributions on the four-node ring. Modes: "int8", "fp8" (prefill_8bit), "attn8"
(prefill_attn_fp8), and "+" joins ("int8+attn8").
  rows  each token row (2,048 tokens) prefilled as one prompt chunk once A16, then once per mode (slot reset
        between); the logits of up to --npos of its positions (evenly spaced over the positions the row counts: all, or
        the assistant's for chat / tool rows)
  long  (--long) all rows back to back as one prompt (≤ --long-max tokens) in --chunk-row chunks; the logits of --npos
        positions evenly spaced in the last chunk (each attends over the whole text before it)
Compared on rank 0: KL, top-1 agreement, the true next token's NLL. Through tools/tpn.sh (appends --rank), inside
tools/pair.sh ABCD:
  tools/pair.sh ABCD tools/tpn.sh q8kl python3 engine/tests/tp4_q8kl.py --model /models/Ergo-1.0-EXL3-2.90bpw-TP4 \
      --tokens scratch/tokens.json,scratch/tools-tokens.json --long
Token files: {"rows": [{"kind", "ids", "count": n | [0/1 a position]}]} (results/runs/2026-12-08-ergo-rq/kl)."""
import argparse
import json
import math
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TESTS = os.path.join(ROOT, "engine", "tests")
sys.path[:0] = [TESTS, os.path.join(ROOT, "server"), os.path.join(ROOT, "tools")]
import ext  # noqa: E402
import iface  # noqa: E402
import model as M  # noqa: E402
import names  # noqa: E402
import torch  # noqa: E402

FORMS = {"int8": 1, "fp8": 2}
ap = argparse.ArgumentParser()
ap.add_argument("--model", default=f"/models/{names.CKPT}")
ap.add_argument("--tokens", required=True, help="comma-separated token files")
ap.add_argument("--modes", default="int8,fp8,attn8,int8+attn8,fp8+attn8")
ap.add_argument("--npos", type=int, default=256)
ap.add_argument("--long", action="store_true", help="also the rows back to back as one long prompt")
ap.add_argument("--long-max", type=int, default=56000)
ap.add_argument("--chunk-row", type=int, default=4096, help="--long: prompt rows a chunk (the serving chunk)")
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--port", type=int, default=29611)
a = ap.parse_args()
R0 = a.rank == 0


def parse(m):
    lin, att = 0, False
    for p in m.split("+"):
        if p in FORMS:
            lin = FORMS[p]
        elif p == "attn8":
            att = True
        else:
            raise SystemExit(f"--modes: {m} (int8, fp8, attn8, joined by +)")
    return lin, att


MODES = [(m, parse(m)) for m in a.modes.split(",") if m]


def say(*x):
    if R0:
        print(*x, flush=True)


rows = []
for f in a.tokens.split(","):
    d = json.load(open(f))
    for r in d["rows"]:
        name = "evalpack" if "evalpack_row" in r else r.get("source", "?")
        rows.append((f"{name}:{r['kind']}", r["ids"], r["count"]))
N = max(len(ids) for _, ids, _ in rows)
LONG = [t for _, ids, _ in rows for t in ids][:a.long_max] if a.long else []
CTX = max(N, len(LONG)) + 64
MAXR = max(N, a.chunk_row)

table = f"/tmp/ergo-table-{a.rank}.tsv"
subprocess.run([sys.executable, os.path.join(ROOT, "tools", "tensor_table.py"), a.model, table, "--world", "4"],
               check=True, stdout=subprocess.DEVNULL)
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
E.init(ext.init_cfg(M, a.model, table, a.rank, os.environ[names.env("HEAD_IP")], a.port, 1, CTX, MAXR, a.npos,
                    draft=False, pool=False, world=4, links=os.environ.get(names.env("LINKS"), "")))
for fn in M.INIT_CALLS:
    getattr(E, fn)()
say(f"[q8kl] {len(rows)} rows × ≤ {N} tokens · ≤ {a.npos} positions a row · modes {', '.join(m for m, _ in MODES)} vs A16"
    + (f" · long prompt {len(LONG):,} tokens in {a.chunk_row}-row chunks" if LONG else ""))


def setm(mode):
    E.set_prefill8(mode[0])
    E.set_prefill_attn8(mode[1])


def logp(ids, sel, mode, chunk=None):
    E.reset(0)
    setm(mode)
    n = len(ids)
    c0 = 0
    if chunk:  # all but the last chunk as prompt chunks, the last one with the logits
        while n - c0 > chunk:
            E.fill(iface.PROMPT, ids[c0:c0 + chunk], list(range(c0, c0 + chunk)), [0], [0, chunk], [])
            c0 += chunk
    out = E.step(iface.LAST, ids[c0:], list(range(c0, n)), [0], [0, n - c0], False, [p - c0 for p in sel])
    return torch.log_softmax(out.float(), dim=-1)


acc = {}  # (mode, row name) → [KL, top-1, NLL A16, NLL mode, positions]


def compare(name, ids, sel, chunk=None):
    lo = logp(ids, sel, (0, False), chunk)
    for m, mode in MODES:
        l8 = logp(ids, sel, mode, chunk)
        if R0:
            tgt = torch.tensor([ids[p + 1] for p in sel], device=lo.device)
            v = ((lo.exp() * (lo - l8)).sum().item(), (lo.argmax(-1) == l8.argmax(-1)).float().sum().item(),
                 -lo.gather(1, tgt[:, None]).sum().item(), -l8.gather(1, tgt[:, None]).sum().item(), len(sel))
            s = acc.setdefault((m, name), [0.0, 0.0, 0.0, 0.0, 0])
            for i, x in enumerate(v):
                s[i] += x
        del l8


for name, ids, cnt in rows:
    n = len(ids) - 1  # positions p = 0 … n − 1 predict ids[p + 1]
    ok = list(range(n)) if isinstance(cnt, int) else [p for p in range(n) if cnt[p]]
    sel = ok if len(ok) <= a.npos else [ok[(i * len(ok)) // a.npos] for i in range(a.npos)]
    compare(name, ids, sel)
if LONG:
    n = len(LONG)
    last0 = ((n - 1) // a.chunk_row) * a.chunk_row  # the last chunk's first position
    span = n - 1 - last0
    sel = [last0 + (i * span) // a.npos for i in range(min(a.npos, span))]
    compare(f"long:{n // 1000}K", LONG, sel, a.chunk_row)
setm((0, False))
if R0:
    js = {}
    for m, _ in MODES:
        tot = [0.0, 0.0, 0.0, 0.0, 0]
        for (mm, name), s in sorted(acc.items()):
            if mm != m:
                continue
            say(f"[q8kl] {m:10s} {name:22s} {s[4]:5d} pos · KL {s[0] / s[4]:.5f} · top-1 {100 * s[1] / s[4]:.2f} % · "
                f"ppl A16 {math.exp(s[2] / s[4]):.4f} → {math.exp(s[3] / s[4]):.4f}")
            if not name.startswith("long:"):
                tot = [x + y for x, y in zip(tot, s)]
            js[f"{m}:{name}"] = {"pos": s[4], "kl": s[0] / s[4], "top1": s[1] / s[4]}
        say(f"[q8kl] {m:10s} {'all rows':22s} {tot[4]:5d} pos · KL {tot[0] / tot[4]:.5f} · top-1 "
            f"{100 * tot[1] / tot[4]:.2f} % · ppl A16 {math.exp(tot[2] / tot[4]):.4f} → {math.exp(tot[3] / tot[4]):.4f}")
        js[f"{m}:all"] = {"pos": tot[4], "kl": tot[0] / tot[4], "top1": tot[1] / tot[4]}
    say("[q8kl] json " + json.dumps(js))
E.close()
