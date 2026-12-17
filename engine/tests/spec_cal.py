#!/usr/bin/env python3
"""spec_cal.py — Ergo's verify-length rules on DSpark rounds (TP4: tools/tpn.sh, which appends --rank, inside
tools/pair.sh ABCD): the rules interleaved round by round on the same sequences (a seeded draw a round — a paired
comparison: the content's acceptance is the same for every rule), ms per emitted token by rule, and per round each
sequence's drafts' σ(conf) with what it verified and emitted (the drafter's acceptance by position, the confidence
head's calibration at the serving sampling).
  tools/pair.sh ABCD tools/tpn.sh spec python3 engine/tests/spec_cal.py [--ctx 8192] [--rules 'all=0;g3=0.3;cost=-1']
      [--c1 150] [--c4 300] [--warm 40] [--pool [G]] [--pool-cap C]
A rule is draft_init's gate (model/model.cc spec_lengths): 0 every draft (Fixed K), > 0 P803 (a sequence's drafts while
Π σ(conf) ≥ gate), −1 P805 (the round's rows together by server/model.py ROUND_VERIFY_MS / ROUND_REST_MS). The drafter
drafts 8 every round whatever the rule (only the verified count changes; lossless either way).
Slots as engine/tests/conc_prof.py: doc_long (tp4_prompts.json "long") rotated per slot + the thinking + code request,
the serving sampling (generation_config), seeds 1000 + slot. c1: --c1 rounds on each of 4 sequences in turn (a
sequence ends at an end token); c4: --c4 rounds of all 4. Each phase: --warm rounds first (the step graphs of every
shape the rules make), then the sequences prefilled afresh.
  [rnd] phase rule slot verified emitted wall_ms σ(conf) of the drafted 8
  [var] phase rule: rounds · ms per emitted token (round walls / emitted) · trimmed (rounds over 2× the rule's median
        wall left out: a late graph capture) · tokens a round a sequence · drafts verified a round a sequence
Rank 0 prints."""
import argparse
import json
import math
import os
import random
import statistics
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
import torch  # noqa: E402,F401  (the extension needs torch loaded)
from conc_prof import request  # noqa: E402

SV = settings.defaults(ROOT)[0]["server"]
ap = argparse.ArgumentParser()
ap.add_argument("--ctx", type=int, default=8192)
ap.add_argument("--rules", default="all=0;g2=0.2;g3=0.3;g5=0.5;cost=-1")
ap.add_argument("--c1", type=int, default=150, help="rounds a sequence, 4 sequences in turn (0: no c1 phase)")
ap.add_argument("--c4", type=int, default=300, help="rounds of all 4 (0: no c4 phase)")
ap.add_argument("--warm", type=int, default=40, help="untimed rounds a phase first (graphs)")
ap.add_argument("--pool", type=float, nargs="?", default=-1.0, const=None, help="the server's KV pool right after "
                "draft_init (GiB kept free; bare --pool: the serving server.memory_free_gib — settings.pool_args)")
ap.add_argument("--pool-cap", type=float, default=None, help="the KV pool's GiB at most (default: the serving "
                "server.kv_pool_gib; 0 = no cap)")
ap.add_argument("--model", default=f"/models/{names.CKPT}")
ap.add_argument("--chunk", type=int, default=SV["chunk"])
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--port", type=int, default=29611)
a = ap.parse_args()
POOL = a.pool is None or a.pool >= 0
R0 = a.rank == 0
S, CH, NR = 4, a.chunk, 1 + M.DRAFTS


def say(*x):
    if R0:
        print(*x, flush=True)


rules = []
for v in a.rules.split(";"):
    if v.strip():
        k, _, g = v.partition("=")
        rules.append((k.strip(), float(g)))
table = f"/tmp/ergo-table-{a.rank}.tsv"
subprocess.run([sys.executable, os.path.join(ROOT, "tools", "tensor_table.py"), a.model, table, "--world", "4"],
               check=True, stdout=subprocess.DEVNULL)
pr = "/tmp/ergo-spec-prompts.json"
with open(os.path.join(HERE, "tp4_prompts.json")) as f:
    json.dump({"doc_long": json.load(f)["long"]}, open(pr, "w"))

E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
E.init(ext.init_cfg(M, a.model, table, a.rank, os.environ[names.env("HEAD_IP")], a.port, S,
                    a.ctx + (a.warm + max(a.c1, a.c4)) * NR + CH, CH,
                    max(NR * S, 64), pool=POOL, world=4, links=os.environ.get(names.env("LINKS"), "")))
f = ext.after_init(E, M)  # draft_init with every draft (gate 0)
if POOL:  # the serving shape: the pool after draft_init (a collective: every rank calls)
    n = E.kv_pool_init(*settings.pool_args(ROOT, a.pool, a.pool_cap), True)  # the served pool
    mf = E.mem_free()
    say(f"[pool] {n} chunks · {n * 2 / 1024:.2f} GiB a rank ≈ {n * 2 ** 21 / M.TOKEN_BYTES / 1e6:.2f}M tokens · "
        f"MemAvailable by rank {['%.1f' % x for x in mf]} GiB")
rmax = S * NR
if M.ROUND_VERIFY_MS:  # P805's table (a collective: every rank); without it a "cost" rule (−1) verifies every draft
    E.spec_round_cost(M.round_cost(S, rmax), rmax)
code, dflt = request(a.model)
T = float(dflt.get("temperature", 1.0))
tk = int(dflt.get("top_k", -1) or 0)
tk = tk if tk > 0 else 0
tp = float(dflt.get("top_p", 1.0))
from chat import Chat  # noqa: E402
EOS = Chat(a.model).eos
d, = ext.prompts(pr, ("doc_long",))
say(f"[cfg] {S} slots · ctx {a.ctx} · T {T} top_k {tk} top_p {tp} · request {len(code)} tokens · draft_init {dict(f)} "
    f"· rules {rules}")


def prefill(b):
    r = (997 * b) % len(d)
    ids = ((d[r:] + d[:r]) * (a.ctx // len(d) + 2))[:max(0, a.ctx - len(code))] + code
    E.reset(b)
    for c0 in range(0, len(ids), CH):
        n = min(CH, len(ids) - c0)
        if c0 + n < len(ids):
            E.fill(iface.PROMPT, ids[c0:c0 + n], list(range(c0, c0 + n)), [b], [0, n], [ids[c0 + n]])
        else:
            E.step(iface.LAST, ids[c0:c0 + n], list(range(c0, c0 + n)), [b], [0, n], False, [])
    E.spec_begin(b, T, 1000 + b, 0, tk, tp, 0.0, 1.0, 0.0, 0.0, True)
    E.sync()


def sig(x):
    return 1.0 / (1.0 + math.exp(-x))


def rnd(sl, gate):
    E.set_gate(gate)
    conf = [[sig(x) for x in E.spec_conf(b)] for b in sl]
    t = time.perf_counter()
    out = E.spec_round(sl, True, [])
    w = (time.perf_counter() - t) * 1e3
    return out, list(E.spec_verified()), conf, w


def phase(name, sl_rounds, n):
    """sl_rounds: the slot lists of the rounds (c1: [b] per sequence in turn; c4: all 4)"""
    rng = random.Random(7)
    c4 = name == "c4"
    for b in (range(S) if c4 else [0]):
        prefill(b)
    for i in range(a.warm):  # every rule's shapes captured before the timed rounds
        rnd(list(range(S)) if c4 else [0], rules[i % len(rules)][1])
    acc = {k: [] for k, _ in rules}  # (wall, emitted, verified, sequences)
    for sl in sl_rounds:
        for b in sl:
            prefill(b)
        for _ in range(n):
            k, g = rules[rng.randrange(len(rules))]
            out, nv, conf, w = rnd(sl, g)
            acc[k].append((w, sum(len(o) for o in out), sum(nv), len(sl)))
            for i, o in enumerate(out):
                say(f"[rnd] {name} {k} {sl[i]} {nv[i]} {len(o)} {w:.2f} " + ",".join(f"{x:.3f}" for x in conf[i]))
            if not c4 and any(t in EOS for o in out for t in o):
                break
    for k, g in rules:
        v = acc[k]
        if not v:
            continue
        med = statistics.median(x[0] for x in v)
        tr = [x for x in v if x[0] <= 2 * med]
        ms = sum(x[0] for x in v) / max(1, sum(x[1] for x in v))
        mt = sum(x[0] for x in tr) / max(1, sum(x[1] for x in tr))
        B = v[0][3]
        say(f"[var] {name} {k} (gate {g:g}): {len(v)} rounds · {ms:.2f} ms per emitted token ({1e3 / ms:.1f} tok/s all "
            f"{B}) · trimmed {mt:.2f} ({len(v) - len(tr)} out) · tokens/round/seq {sum(x[1] for x in v) / len(v) / B:.3f}"
            f" · drafts/round/seq {sum(x[2] for x in v) / len(v) / B:.2f} · round median {med:.1f} ms")


if a.c1:
    phase("c1", [[b] for b in range(S)], a.c1)
if a.c4:
    phase("c4", [list(range(S))], a.c4)
E.close()
