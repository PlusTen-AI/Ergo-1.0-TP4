#!/usr/bin/env python3
"""tp4_prof.py — engine/tests/step_prof.py on the four-node ring, its arguments as they are (--seqs: conc_prof's draft
rounds; --verify / --prefill-at: the group profile). Through tools/tpn.sh (appends --rank), inside tools/pair.sh ABCD:
  tools/pair.sh ABCD tools/tpn.sh prof python3 engine/tests/tp4_prof.py --seqs 1,4 --ctx 8192 --pool 6
What it adds for world 4 (step_prof.py / ext.init_cfg are world 2): init's cfg with world 4 and this rank's cables
(XX_LINKS), --head-ip from XX_HEAD_IP, this rank's tensor table (tools/tensor_table.py --world 4 of its rank folder),
the doc_long filler = tp4_prompts.json's long prompt (every rank the same tokens: the source tree's file), the drafter's
verify rule of the serving settings (decode.verify / gate — not the tests' every draft), and with --pool G the server's
KV pool (kv_pool_init(G, cap, warm) right after the init calls and draft_init: the serving shape; G and cap default to
the serving server.memory_free_gib / kv_pool_gib — settings.pool_args —, --pool with no number takes memory_free_gib,
--pool-cap C sets the cap, 0 = none)."""
import json
import os
import runpy
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "server"), os.path.join(ROOT, "tools")]
import ext  # noqa: E402
import names  # noqa: E402

argv = sys.argv[1:]
rank = int(argv[argv.index("--rank") + 1])


def _num(flag):  # the number after flag, None when flag is absent or bare
    if flag not in argv:
        return None
    i = argv.index(flag)
    try:
        return float(argv[i + 1])
    except (IndexError, ValueError):
        return None


use_pool = "--pool" in argv
pool_rs, pool_cap = _num("--pool"), _num("--pool-cap")
model = argv[argv.index("--model") + 1] if "--model" in argv else f"/models/{names.CKPT}"
table = f"/tmp/ergo-table-{rank}.tsv"
subprocess.run([sys.executable, os.path.join(ROOT, "tools", "tensor_table.py"), model, table, "--world", "4"],
               check=True, stdout=subprocess.DEVNULL)
pr = "/tmp/ergo-prof-prompts.json"
with open(os.path.join(HERE, "tp4_prompts.json")) as f:
    json.dump({"doc_long": json.load(f)["long"]}, open(pr, "w"))

_cfg, _after = ext.init_cfg, ext.after_init


def init_cfg(*a, **k):
    k["world"], k["links"] = 4, os.environ.get(names.env("LINKS"), "")
    if use_pool:
        if len(a) > 11:
            a = a[:11] + (True,) + a[12:]
        else:
            k["pool"] = True
    return _cfg(*a, **k)


def after_init(E, M, draft=True):
    r = _after(E, M, draft)
    if use_pool:
        n = E.kv_pool_init(*settings.pool_args(ROOT, pool_rs, pool_cap), True)  # the served pool
        mf = E.mem_free()  # a collective (every rank's MemAvailable): every rank calls it, not only the one that prints
        if rank == 0:  # (called on rank 0 alone it put rank 0 one ring call ahead: the run hung at its end)
            print(f"[tp4p] KV pool {n} chunks · {n * 2 / 1024:.2f} GiB a rank ≈ {n * 2 ** 21 / M.TOKEN_BYTES / 1e6:.2f}M "
                  f"tokens · MemAvailable by rank {['%.1f' % x for x in mf]} GiB", flush=True)
    return r


ext.init_cfg, ext.after_init = init_cfg, after_init
# the drafter's verify rule as the server sets it (serve.toml < serve.model.toml: decode.verify / gate), not the tests'
# every-draft rule (draft_args(None))
import model as M  # noqa: E402
import settings  # noqa: E402
_S0, _da = settings.defaults(ROOT)[0], M.draft_args
M.draft_args = lambda S: _da(_S0 if S is None else S)
if "--pool" in argv and "--seqs" not in argv and "--verify" not in argv and "--prefill-at" not in argv:
    raise SystemExit("tp4_prof: --pool here is for --seqs / the group profile (step_prof's own mode takes it itself)")
for f in ("--pool", "--pool-cap"):  # (step_prof's own --pool: only its plain mode reads it)
    if f in argv:
        i = argv.index(f)
        argv = argv[:i] + argv[i + (2 if _num(f) is not None else 1):]
sys.argv = [os.path.join(HERE, "step_prof.py")] + argv + ["--head-ip", os.environ[names.env("HEAD_IP")],
                                                            "--table", table, "--prompts", pr]
runpy.run_path(sys.argv[0], run_name="__main__")
