#!/usr/bin/env python3
"""tp4_check.py — the four-node integration check of the engine (iface 1 calls, one rank a node, the server's order):
init (each rank its rank folder, its own tensor table) → (draft_init) → kv_pool_init → the reference prompts' prefill
in their slots (chunks of --chunk rows; the last chunk with the last 8 rows' logits) → 16 greedy steps of all four
prompts together (plain: run DECODE, B = 4; --draft: spec rounds, greedy) → close. Rank 0 compares against
tools/ref/ergo_ref.py's dumps on its node (<ref>/<name>.safetensors, and <name>-fp8kv.safetensors when there): the last
8 positions' logits (distance, top-1) and the greedy tokens (its `greedy`: the prompt's argmax, then 16 steps), and
prints every rank's memory (the engine's [mem] lines, MemAvailable, the pool's tokens). Run through tools/tpn.sh
(appends --rank), inside tools/pair.sh ABCD:
  tools/pair.sh ABCD tools/tpn.sh tp4c python3 engine/tests/tp4_check.py [--draft]
Every rank makes the same calls in the same order (the prompts come from the source tree: --prompts)."""
import argparse
import json
import os
import subprocess
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "server")]
import model as M  # noqa: E402
import names  # noqa: E402
import ext  # noqa: E402
import iface  # noqa: E402
import settings  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--model", default="/models/Ergo-1.0-EXL3-2.79bpw-TP4")
ap.add_argument("--prompts", default=os.path.join(HERE, "tp4_prompts.json"), help="prompts.json of tools/ref")
ap.add_argument("--ref", default="/work/ref")
ap.add_argument("--names", default="code,reason,tools,long")
ap.add_argument("--chunk", type=int, default=2048)
ap.add_argument("--ctx", type=int, default=1048576)
ap.add_argument("--steps", type=int, default=16)
ap.add_argument("--draft", action="store_true", help="greedy spec rounds with the DSpark drafter")
ap.add_argument("--reserve", type=float, default=None, help="kv_pool_init's memory_free_gib (default: the serving "
                "server.memory_free_gib — settings.pool_args)")
ap.add_argument("--pool-cap", type=float, default=None, help="the KV pool's GiB at most (default: the serving "
                "server.kv_pool_gib; 0 = no cap)")
ap.add_argument("--phases", default="default", help="--draft: the prefill + rounds again per phase (reset between), "
                "each with its patches: default · nograph (P751 off) · plain (P751, P3108, P3110 off) · nostep (P201 off) · "
                "eager (all of these off); the "
                "first drafts after each prompt and the first rounds' drafts printed (rank 0); the comparisons: the "
                "first phase")
a = ap.parse_args()
W, R0 = 4, a.rank == 0
t0 = time.time()


def say(*x):
    print(f"[tp4c] rank {a.rank} ·", *x, flush=True)


# this rank's table (a rank folder: every row rep — its files hold this rank's part)
table = f"/tmp/ergo-table-{a.rank}.tsv"
subprocess.run([sys.executable, os.path.join(ROOT, "tools", "tensor_table.py"), a.model, table, "--world", str(W)],
               check=True, stdout=subprocess.DEVNULL)
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
say(f"built · {time.time() - t0:.0f} s")
prompts = json.load(open(a.prompts))
nm = a.names.split(",")
ids = [prompts[n] for n in nm]
S = len(ids)
draft = {"kind": M.DRAFTER, "n": M.DRAFTS} if a.draft else None
cfg = iface.cfg(a.model, table, a.rank, W, os.environ[names.env("HEAD_IP")], 29611, S, a.ctx, a.chunk,
                max(64, S * (M.DRAFTS + 1)), True, draft, os.environ.get(names.env("LINKS"), ""), M.init_extra(None))
t1 = time.time()
facts = E.init(cfg)
say(f"init · {time.time() - t1:.0f} s · facts {facts}")
if a.draft:
    say(f"draft_init {E.draft_init(M.DRAFTER, M.draft_args(None))}")
chunks = E.kv_pool_init(*settings.pool_args(ROOT, a.reserve, a.pool_cap), True)  # the served pool
mf = E.mem_free()
say(f"pool {chunks} chunks · {chunks * 2 / 1024:.2f} GiB · ≈ {chunks * 2 * 1024 * 1024 / M.TOKEN_BYTES / 1e6:.2f}M "
    f"tokens a slot's caches at most · MemAvailable by rank {['%.1f' % x for x in mf]} GiB")

PH = {"default": {}, "nograph": {"draft_graph": False},
      "plain": {"draft_graph": False, "dsp_pdl": False, "draft_agree": False},
      "nostep": {"step_graph": False},
      "eager": {"step_graph": False, "draft_graph": False, "dsp_pdl": False, "draft_agree": False}}
DP = sorted({k for v in PH.values() for k in v})
base_p = {k: E.patch_on(k) for k in DP} if a.draft else {}


def phase(name):
    """prefill (each prompt in its slot, chunks of --chunk rows, the last one with its last 8 rows' logits), then 16
    greedy steps of the four together (plain decode, or draft rounds with the phase's drafter patches)"""
    for k in DP if a.draft else ():
        E.patch(k, PH[name].get(k, base_p[k]))
    for s in range(S):
        E.reset(s)
    t1 = time.time()
    lg, first = {}, []
    for s, (n, x) in enumerate(zip(nm, ids)):
        T = len(x)
        for c0 in range(0, T, a.chunk):
            c1 = min(T, c0 + a.chunk)
            rows = x[c0:c1]
            if c1 < T:
                E.fill(iface.PROMPT, rows, list(range(c0, c1)), [s], [0, c1 - c0], [])
            else:
                m = c1 - c0
                out = E.step(iface.LAST, rows, list(range(c0, c1)), [s], [0, m], False, list(range(m - 8, m)))
                lg[n] = out.float()
                # the first token from the last row (draft rounds: spec_begin draws it greedily and drafts at it)
                first.append(E.spec_begin(s, 0.0, 0, 7) if a.draft else int(out[-1].argmax()))
                if a.draft and R0:
                    say(f"[{name}] {n}: first token {first[-1]} · first drafts {E.spec_drafts(s)}")
    torch.cuda.synchronize()
    say(f"[{name}] prefill · {sum(len(x) for x in ids)} tokens · {time.time() - t1:.1f} s")
    gen = [[f] for f in first]
    pos = [len(x) for x in ids]
    t1 = time.time()
    if not a.draft:
        for _ in range(a.steps):
            toks = E.run(iface.DECODE, [g[-1] for g in gen], pos, list(range(S)), list(range(S + 1)), [0.0] * S,
                         [0] * S, [1.0] * S, [0.0] * S, [0] * S, [p + 1 for p in pos], [1.0] * S, [0.0] * S, [0.0] * S)
            for b in range(S):
                gen[b].append(int(toks[b]))
                pos[b] += 1
        say(f"decode · {a.steps} plain steps of {S} · {time.time() - t1:.1f} s")
        return gen, lg
    E.spec_stats(True)
    rounds = 0
    while min(len(g) for g in gen) < a.steps + 1:
        dr = [E.spec_drafts(b) for b in range(S)] if R0 and rounds < 3 else None
        out = E.spec_round(list(range(S)), True, [])
        if dr is not None:
            say(f"[{name}] round {rounds}: " + " | ".join(f"{nm[b]} drafts {dr[b]} → out {list(out[b])}"
                                                          for b in range(S)))
        rounds += 1
        for b in range(S):
            gen[b] += [int(t) for t in out[b]]
    st_ = E.spec_stats(False)
    say(f"[{name}] decode · {rounds} greedy draft rounds of {S} · {time.time() - t1:.1f} s · accepted a round "
        f"{st_['accepted'] / max(1, st_['seqs']):.2f} of {st_['verified'] / max(1, st_['seqs']):.2f} verified drafts (a "
        f"sequence) · emitted {st_['emitted'] / max(1, st_['seqs']):.2f} · stats {st_}")
    return gen, lg


res = [phase(p_) for p_ in (a.phases.split(",") if a.draft else ["default"])]
gen, lg = res[0]


def kl(ref, x):
    """KL(reference ‖ engine) of each row's softmax, mean over the rows (fp64)"""
    lr_, le_ = torch.log_softmax(ref.double(), -1), torch.log_softmax(x.double(), -1)
    return (lr_.exp() * (lr_ - le_)).sum(-1).mean().item()


if R0:
    from safetensors.torch import load_file
    for b, n in enumerate(nm):
        p = os.path.join(a.ref, f"{n}.safetensors")
        if not os.path.exists(p):
            say(f"{n}: no dump")
            continue
        D = load_file(p)
        g = D["greedy"].tolist()
        e = gen[b][:len(g)]
        same = 0
        while same < min(len(g), len(e)) and g[same] == e[same]:
            same += 1
        lr = D["logits"].float().cuda()
        x = lg[n].cuda()
        d = ((x.double() - lr.double()).norm() / lr.double().norm()).item()
        top = (x.argmax(-1) == lr.argmax(-1)).sum().item()
        line = (f"{n}: logits last 8 · KL {kl(lr, x):.4f} · distance {d:.3e} · top-1 {top}/8 · greedy {same}/{len(g)} "
                f"same · engine {e} · reference {g}")
        p8 = os.path.join(a.ref, f"{n}-fp8kv.safetensors")
        if os.path.exists(p8):
            D8 = load_file(p8)
            l8 = D8["logits"].float().cuda()
            g8 = D8["greedy"].tolist()
            s8 = 0
            while s8 < min(len(g8), len(e)) and g8[s8] == e[s8]:
                s8 += 1
            line += (f" · vs FP8-KV reference: KL {kl(l8, x):.4f}, distance "
                     f"{((x.double() - l8.double()).norm() / l8.double().norm()).item():.3e}"
                     f", top-1 {(x.argmax(-1) == l8.argmax(-1)).sum().item()}/8, greedy {s8}/{len(g8)}")
        say(line)
else:
    for b, n in enumerate(nm):
        say(f"{n}: greedy {gen[b]}")
E.close()
say(f"done · {time.time() - t0:.0f} s")
