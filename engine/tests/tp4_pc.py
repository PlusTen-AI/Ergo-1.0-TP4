#!/usr/bin/env python3
"""tp4_pc.py — engine/tests/patch_check.py on the four-node ring, its arguments as they are (tools/tpn.sh appends
--rank; inside tools/pair.sh ABCD) — the release's golden run (golden/golden_hash.py over rank 0's .pt):
  tools/pair.sh ABCD tools/tpn.sh pc python3 engine/tests/tp4_pc.py --label golden
What it adds for world 4 (patch_check.py / ext.init_cfg are world 2): init's cfg with world 4 and this rank's cables
(XX_LINKS), --head-ip from XX_HEAD_IP, this rank's tensor table (tools/tensor_table.py --world 4 of its rank folder),
and the test texts from tp4_prompts.json (doc_long = its long prompt, en_tools = its tools prompt; every rank the same
tokens: the source tree's file)."""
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
model = argv[argv.index("--model") + 1] if "--model" in argv else f"/models/{names.CKPT}"
table = f"/tmp/ergo-table-{rank}.tsv"
subprocess.run([sys.executable, os.path.join(ROOT, "tools", "tensor_table.py"), model, table, "--world", "4"],
               check=True, stdout=subprocess.DEVNULL)
pr = "/tmp/ergo-pc-prompts.json"
with open(os.path.join(HERE, "tp4_prompts.json")) as f:
    p = json.load(f)
with open(pr, "w") as f:
    json.dump({"doc_long": p["long"], "en_tools": p["tools"]}, f)

_cfg = ext.init_cfg


def init_cfg(*a, **k):
    k["world"], k["links"] = 4, os.environ.get(names.env("LINKS"), "")
    return _cfg(*a, **k)


ext.init_cfg = init_cfg
sys.argv = [os.path.join(HERE, "patch_check.py")] + argv + ["--head-ip", os.environ[names.env("HEAD_IP")],
                                                             "--table", table, "--prompts", pr]
runpy.run_path(sys.argv[0], run_name="__main__")
