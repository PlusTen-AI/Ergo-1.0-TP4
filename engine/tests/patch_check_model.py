"""Ergo's part of engine/tests/patch_check.py (its hook, docs/iface.md §2) — the four-node ring; the common test runs the
ring itself (the launcher's world and cables, --head-ip from XX_HEAD_IP, this rank's tensor table of its rank folder,
P001 kept in --base). The release's golden run (golden/golden_hash.py over rank 0's .pt):
  tools/pair.sh ABCD tools/tpn.sh pc python3 engine/tests/patch_check.py --label golden
(tools/tpn.sh appends --rank.) What it adds: world 4 required, and the test texts from engine/tests/tp4_prompts.json
(doc_long = its long prompt, en_tools = its tools prompt; every rank the same tokens: the source tree's file). The
stages and their sizes are the common ones. (Was engine/tests/tp4_pc.py, a wrapper around the common test.)"""
import json
import os

import names

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPTS = f"/tmp/{names.SHORT}-pc-prompts.json"


def args(ap):
    ap.set_defaults(prompts=PROMPTS)


def patches(a, cur):
    """world 4, and the test texts (before the engine loads)"""
    if a.world != 4:
        raise SystemExit(f"[chk] world {a.world}: this engine runs on the four-node ring (tools/tpn.sh)")
    if a.prompts == PROMPTS:  # (the default: the tree's token ids)
        with open(os.path.join(HERE, "tp4_prompts.json")) as f:
            p = json.load(f)
        with open(a.prompts, "w") as f:
            json.dump({"doc_long": p["long"], "en_tools": p["tools"]}, f)
    return None
