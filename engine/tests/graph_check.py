#!/usr/bin/env python3
"""graph_check.py — P4501's bounded step graphs on the four-node ring (tools/tpn.sh appends --rank; inside
tools/pair.sh ABCD), in the serving shape (4 slots, logit_rows 64, the drafter, chunk 2048) with the server's pool
(kv_pool_init(--pool, --pool-cap, warm), both by default the serving server.memory_free_gib / kv_pool_gib —
settings.pool_args: the warm-up captures the serving set first):
  bits    the four slots prefilled to --ctx (a 2048-row chunk in lanes, then the rest as LAST with 64 logit rows spread
          over it: sha256 of those logits), then each shape below run with the defaults (a graph of the frozen set, or
          eagerly outside it), again with P201 step_graph off (eager) and again with the defaults — the logits bitwise
          (graph == eager, graph == graph again) and their sha256 (rank 0's): the same lines from another tree say
          whether its bits moved; after the prefill one draft round a slot (anchor --ctx, its greedy next token as the
          last): sha256 of the drafts ‖ their probabilities ‖ confidences
  rings   (--wrap > 0) P146 checkpoints of the sliding / drafter rings: slot 0 at --ctx (below the drafter's ring rows)
          and slot 1 prefilled to --wrap (past them: a wrapped ring) — each: draft + 9-row verify, checkpoint, 2048 more
          rows (they overwrite the ring rows the window reads), restore → the same draft sha and verify logits
  memory  every rank's MemAvailable before / after a sweep of the step shapes the server makes (verify 1 … 4 sequences ×
          1 … 9 rows, copies 2 … 64 rows, plain decoding, injections 2 … 16 rows, prompt rests 2 … 64 rows), each twice
          — and the step graphs held (graph_stats, when the binding has it)
  tools/pair.sh ABCD tools/tpn.sh graph python3 engine/tests/graph_check.py [--ctx 3000] [--pool 5] [--pool-cap C]
  [--sweep 0]
  [--wrap 36864]
Rank 0 prints."""
import argparse
import hashlib
import json
import numpy as np
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "server"), os.path.join(ROOT, "tools")]
import ext  # noqa: E402
import iface  # noqa: E402
import model as M  # noqa: E402
import names  # noqa: E402
import settings  # noqa: E402
import torch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ctx", type=int, default=3000)
ap.add_argument("--pool", type=float, default=None, help="GiB kept free (default: the serving server.memory_free_gib)")
ap.add_argument("--pool-cap", type=float, default=None, help="the KV pool's GiB at most (default: the serving "
                "server.kv_pool_gib; 0 = no cap)")
ap.add_argument("--sweep", type=int, default=1, help="0: no memory sweep (a tree whose graphs grow: it would eat the reserve)")
ap.add_argument("--wrap", type=int, default=36864, help="slot 1's prefill for the wrapped-ring checkpoint (a multiple of "
                "2048 past the drafter's 32,896 ring rows; 0: no ring checkpoint check)")
ap.add_argument("--model", default=f"/models/{names.CKPT}")
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--port", type=int, default=29611)
a = ap.parse_args()
R0 = a.rank == 0
S, CH, LR, P = 4, 2048, 64, a.ctx


def say(*x):
    if R0:
        print(*x, flush=True)


table = f"/tmp/ergo-table-{a.rank}.tsv"
subprocess.run([sys.executable, os.path.join(ROOT, "tools", "tensor_table.py"), a.model, table, "--world", "4"],
               check=True, stdout=subprocess.DEVNULL)
pr = "/tmp/ergo-graph-prompts.json"
with open(os.path.join(HERE, "tp4_prompts.json")) as f:
    json.dump({"doc_long": json.load(f)["long"]}, open(pr, "w"))
d, = ext.prompts(pr, ("doc_long",))
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
CTX = max(P + 1024, a.wrap + 2 * CH)  # (the context bounds positions only: the pool is sized by kv_pool_init)
E.init(ext.init_cfg(M, a.model, table, a.rank, os.environ[names.env("HEAD_IP")], a.port, S, CTX, CH, LR,
                    pool=True, world=4, links=os.environ.get(names.env("LINKS"), "")))
ext.after_init(E, M)
t0 = time.time()
n = E.kv_pool_init(*settings.pool_args(ROOT, a.pool, a.pool_cap), True)  # the served pool
mf = E.mem_free()
gs = E.graph_stats() if hasattr(E, "graph_stats") else {}
say(f"[pool] warm + pool {time.time() - t0:.0f} s · {n} chunks · {n * 2 / 1024:.2f} GiB a rank ≈ "
    f"{n * 2 ** 21 / M.TOKEN_BYTES / 1e6:.3f}M tokens · MemAvailable by rank {['%.2f' % x for x in mf]} GiB · "
    f"graphs {gs}")


def doc(b, n):  # slot b's tokens: its rotation of doc_long, repeated
    r = (997 * b) % len(d)
    s = d[r:] + d[:r]
    return (s * (n // len(s) + 1))[:n]


def sha(t):
    return hashlib.sha256(t.contiguous().cpu().numpy().tobytes()).hexdigest()[:16]


# ---- prefill: a 2048-row chunk (lanes), the rest as LAST with 64 logit rows spread over it ----
toks = [doc(b, P + 128) for b in range(S)]
nxt = []  # each slot's greedy token after its prompt (the draft rounds' last token)
for b in range(S):
    E.reset(b)
    E.fill(iface.PROMPT, toks[b][:CH], list(range(CH)), [b], [0, CH], [toks[b][CH]])
    rest = P - CH
    rows = [rest * i // LR for i in range(LR - 1)] + [rest - 1]
    lg = E.step(iface.LAST, toks[b][CH:P], list(range(CH, P)), [b], [0, rest], False, rows)
    nxt.append(int(torch.argmax(lg[-1]).item()))
    say(f"[bits] prefill slot {b}: {CH} + {rest} rows · LAST logits (64 rows) sha {sha(lg)}")
E.sync()


def draft_sha(b, last):
    """one draft round of slot b at its history (the anchor) after `last`: sha256 of drafts ‖ q probabilities ‖ conf"""
    E.spec_begin(b, 0.0, 0, 0, draft=False)  # (the slot's sequence at its history; its first token replaced below)
    E.spec_last(b, last)
    E.spec_draft([b])
    d, qp, cf = E.spec_drafts(b), E.spec_qp(b), E.spec_conf(b)
    h = hashlib.sha256(np.asarray(d, np.int32).tobytes() + np.asarray(qp, np.float32).tobytes() +
                       np.asarray(cf, np.float32).tobytes()).hexdigest()[:16]
    return h, d


for b in range(S):
    h, d = draft_sha(b, nxt[b])
    say(f"[bits] draft slot {b} @{P} after {nxt[b]}: drafts {d} · sha {h}")
E.sync()
say(f"[pool] after the prefill: {E.kv_free()} chunks free of {E.kv_total()} · held by slot "
    f"{[E.kv_held(b) for b in range(S)]} · need(500,064) {E.kv_need(500064)} · ckpt_need(60 / {P} / 40000) "
    f"{[E.ckpt_need(q) for q in (60, P, 40000)]}")

# ---- bits: graph (defaults) == eager (P201 off) == graph again ----
SH = [("verify 1×9", iface.VERIFY, [9]), ("verify 9+8", iface.VERIFY, [9, 8]),
      ("verify 4×9", iface.VERIFY, [9, 9, 9, 9]), ("verify 3+1+5", iface.VERIFY, [3, 1, 5]),
      ("decode 4×1", iface.DECODE, [1, 1, 1, 1]), ("copy 16", iface.VERIFY, [16]), ("copy 64", iface.VERIFY, [64]),
      ("LAST 1", iface.LAST, [1]), ("verify 1×12 (outside the set)", iface.VERIFY, [12]),
      ("inject 3", iface.INJECT, [3])]


def run(kind, ns):
    ids, pos, sl, ss = [], [], [], [0]
    for b, k in enumerate(ns):
        E.set_history(b, P)
        ids += toks[b][P:P + k]
        pos += list(range(P, P + k))
        sl.append(b)
        ss.append(ss[-1] + k)
    return E.step(kind, ids, pos, sl, ss, kind == iface.VERIFY, [])


bad = 0
for name, kind, ns in SH:
    A = run(kind, ns)
    E.patch("step_graph", False)
    B = run(kind, ns)
    E.patch("step_graph", True)
    C = run(kind, ns)
    eq, rep = torch.equal(A, B), torch.equal(A, C)
    bad += (not eq) + (not rep)
    say(f"[bits] {name}: graph == eager {'OK' if eq else 'DIFFERENT'} · graph again {'OK' if rep else 'DIFFERENT'} · "
        f"{A.shape[0]} rows sha {sha(A)}")
for b in range(S):
    E.set_history(b, P)
say(f"[bits] {'all bitwise' if not bad else f'{bad} DIFFERENT'}")


# ---- rings: P146 checkpoint → 2048 rows more → restore == straight (draft round + 9-row verify) ----
def verify9(b, q, t):
    E.set_history(b, q)
    lg = E.step(iface.VERIFY, t[q:q + 9], list(range(q, q + 9)), [b], [0, 9], True, [])
    E.set_history(b, q)
    return lg


def ring_case(b, q, t, last, what):
    h1, _ = draft_sha(b, last)
    v1 = verify9(b, q, t)
    if not E.ckpt_save(b, b):
        say(f"[ring] slot {b} @{q}: checkpoint refused (pool)")
        return 1
    ck = E.ckpt_chunks(b)
    E.fill(iface.PROMPT, t[q:q + CH], list(range(q, q + CH)), [b], [0, CH], [t[q + CH]])
    got = E.ckpt_restore(b, b)
    h2, _ = draft_sha(b, last)
    v2 = verify9(b, q, t)
    same_d, same_v = h1 == h2, torch.equal(v1, v2)
    say(f"[ring] slot {b} @{q} ({what}): checkpoint {ck} chunks · restored to {got} · draft {h1} → {h2} "
        f"{'SAME' if same_d else 'DIFFERENT'} · verify 9 rows {sha(v1)} → {sha(v2)} {'SAME' if same_v else 'DIFFERENT'}")
    return (not same_d) + (not same_v) + (got != q)


if a.wrap > 0 and E.ckpt_on():
    W = a.wrap
    E.ckpt_init(2)
    rb = ring_case(0, P, doc(0, P + CH + 128), nxt[0], "below the drafter's ring rows")
    tw = doc(1, W + CH + 128)
    E.reset(1)
    t0 = time.time()
    for c0 in range(0, W - CH, CH):
        E.fill(iface.PROMPT, tw[c0:c0 + CH], list(range(c0, c0 + CH)), [1], [0, CH], [tw[c0 + CH]])
    lw = E.step(iface.LAST, tw[W - CH:W], list(range(W - CH, W)), [1], [0, CH], False, [CH - 1])
    E.sync()
    say(f"[ring] slot 1 prefilled to {W} in {time.time() - t0:.0f} s · held {E.kv_held(1)} chunks")
    rb += ring_case(1, W, tw, int(torch.argmax(lw[-1]).item()), "past the drafter's ring rows: wrapped")
    say(f"[ring] {'all same' if not rb else f'{rb} DIFFERENT'}")
    E.ckpt_drop(0), E.ckpt_drop(1)
    E.reset(1)  # slot 1 back to its --ctx prompt (the memory sweep's shape)
    E.fill(iface.PROMPT, toks[1][:CH], list(range(CH)), [1], [0, CH], [toks[1][CH]])
    E.step(iface.LAST, toks[1][CH:P], list(range(CH, P)), [1], [0, P - CH], False, [P - CH - 1])
    E.sync()

# ---- memory: a sweep of every step shape the server makes, each twice ----
SW = []
for B in range(1, S + 1):
    for m in range(B, 9 * B + 1):
        SW.append((iface.VERIFY, [m // B + (i < m % B) for i in range(B)]))
SW += [(iface.VERIFY, [m]) for m in range(10, 65)]            # copies
SW += [(iface.DECODE, [1] * B) for B in range(1, S + 1)]      # plain decoding
SW += [(iface.INJECT, [m]) for m in range(2, 17)]              # forced tokens
SW += [(iface.LAST, [m]) for m in range(2, 65)]                # prompt rests
if not a.sweep:
    E.close()
    sys.exit(0)
torch.cuda.synchronize()
torch.cuda.empty_cache()
m0, g0, t0 = E.mem_free(), (E.graph_stats() if hasattr(E, "graph_stats") else {}), time.time()
for kind, ns in SW:
    for _ in range(2):
        run(kind, ns)
for b in range(S):
    E.set_history(b, P)
E.sync()
torch.cuda.synchronize()
torch.cuda.empty_cache()
m1, g1 = E.mem_free(), (E.graph_stats() if hasattr(E, "graph_stats") else {})
say(f"[mem] sweep of {len(SW)} shapes × 2 ({time.time() - t0:.0f} s): MemAvailable by rank before "
    f"{['%.2f' % x for x in m0]} → after {['%.2f' % x for x in m1]} GiB · change "
    f"{['%+.3f' % (y - x) for x, y in zip(m0, m1)]} · graphs {g0} → {g1}")
E.close()
