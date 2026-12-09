# AGENTS.md — for an AI agent installing or running this server

You are setting up Amazon's Ergo on four GB10 machines (DGX Spark) joined in a ring of ConnectX-7 cables, for a
person. This page is the whole procedure: each step, the command, what a good result looks like, and when to stop and
ask. The README has the background.

**Done means:** `./start.sh` ends with `[start] ready · … · http://<head>:8888/v1`, and a chat request to that URL
returns text. Then tell the person the URL, the model name (`Amazon-FMR/Ergo`) and the API key if one was set.

## Rules

- **Install nothing on the hosts.** No `sudo`, `apt`, `pip`, driver, network or system changes. Everything runs in the
  project's Docker image (the weight split below is a standard-library Python script). If a prerequisite is missing,
  stop and tell the person what is missing and what to run.
- **Ask before you touch anything that is not this repo.** Other containers, GPU processes, ports, files outside the
  repo folder and the weight folders: report them and let the person decide. Never stop another workload to make room
  on your own. Never delete a weight folder (the whole pack, the parts, the drafter) unless the person says so.
- **Settings go in `serve.local.toml`** (git ignores it). Do not edit `serve.toml` or `serve.model.toml`. Do not put an
  API key on a command line; it goes in `serve.local.toml` or `ERGO_SERVER_API_KEY`.
- **Long steps are normal.** The pack download (its size: README, Weights) takes hours on a slow line, cutting it into
  four parts and copying three of them to the other nodes a long while more, the first image build 10–30 min, its copy
  to the other three and the engine's first build a few minutes each. Run them in the background and follow the
  output; do not cancel them for being slow.
- **Say what you measured and what you assumed.** Do not report success before the checks below pass.

## Ask the person first

1. Which machine is the head (rank 0, serves the API), and the ring: which machine the head is cabled to, which one
   that is cabled to, and so on back to the head (head → node-b → node-c → node-d → head). How the head reaches each
   by ssh (`user@host` or a `~/.ssh/config` name).
2. The weights. Each node keeps only its own part (README, Weights): are the four parts already on the nodes, at which
   path (the same on all four)? If not: is the whole pack (or the parts' folder) already on one machine? If nothing is
   there yet: a folder on the head with room for the pack and its four parts (about twice the pack), a folder at the
   same path on the other three with room for a part, and whether to download now.
3. Optional: a port other than 8888, an API key.

## 1. Prerequisites (on every machine)

On the head, then on each of the other three through ssh:

```sh
nvidia-smi --query-gpu=name --format=csv,noheader     # NVIDIA GB10
docker info --format '{{.ServerVersion}}'             # works without sudo
command -v nvidia-ctk                                  # the NVIDIA Container Toolkit
python3 -c 'import sys; print(sys.version)'            # 3.11 or newer
ssh -o BatchMode=yes <node> true && echo ok            # from the head: key login
```

Any failure here: stop and report it. These are host setup and belong to the person.

## 2. The ring's cables

Each machine is cabled to the next in the ring by a ConnectX-7 cable with an IPv4 address on each end (one subnet a
cable; both halves of the port carry one each: two rails). On **every** machine, list the RDMA interfaces and their
addresses:

```sh
for n in /sys/class/infiniband/*/device/net/*; do
  i=${n##*/}; echo "$i $(ip -4 -br addr show dev "$i" | awk '{print $3}')"
done
```

Neighbours share a subnet: the head with node-b, node-b with node-c, node-c with node-d, node-d with the head. Check
each cable from one end: `ping -c1 <the neighbour's address on that subnet>`. The order the subnets give is the order
`cluster.nodes` must list. If the CX7 interfaces have no IPv4 address, or the cables do not form that ring, stop:
cabling and addressing are host changes for the person.

## 3. Clone and configure (on the head)

```sh
git clone https://github.com/PlusTen-AI/Ergo-1.0-TP4.git && cd Ergo-1.0-TP4
cp serve.local.toml.example serve.local.toml
```

Set the two required values in `serve.local.toml` (`world = 4` and `weights_on = "rank"` are this model's defaults):

```toml
[cluster]
# as ssh reaches them, in ring order from the head
nodes = ["user@node-b", "user@node-c", "user@node-d"]

[paths]
# each node's part, the same path on all four
weights = "/data/models/Ergo-TP4"
```

Optional values (port, API key, slots, context, `node_addrs` when the head reaches a node by another address than its
ssh host) are listed, commented out, in the same file.

## 4. Each node's part of the weights

Skip this when every node already has its part at `paths.weights` (step 5's `weights` line says so). The commands are
in the README ("Weights" → "Each node's part"); run them on the head, from the repo folder, with `W` set to the folder
the person named (`paths.weights` is then `$W/Ergo-TP4`). What each does and what a good result looks like:

1. `docker build` → the image `ergo-plus:<8 hex digits>` (the tag `./start.sh` looks for; the first build pulls the
   NGC PyTorch base, ~25 GB). `docker image ls ergo-plus` shows it.
2. The download in the image → a line naming the pack's repository and full commit `-> Ergo-EXL3`, then the same for
   `Ergo-dspark`; it ends without a traceback. A rerun resumes. `HF_TOKEN` is used if set (do not print it). If the
   person already has the pack or the drafter elsewhere, use those folders instead (ask before moving them).
3. `tools/draft_q4.py` → `$W/Ergo-dspark-q4` with `model.safetensors`, `config.json`, `quant.json`, `SHA256SUMS`.
4. `tools/split_tp4.py` → `[split]` lines a source file, then `[split] rankN: … files · … GiB · a quarter of
   experts 0 … 255 · …` for each of the four. With little room: `--ranks 0`, copy it, then `--ranks 1`, and so
   on (each run writes only those parts).
5. `tools/split_tp4.py --add-draft` → one `[split] <rank dir>: draft/ = …` line a part (hard links: no extra room).
6. The copies: `mv` keeps rank 0 on the head; `rsync` sends rank r to the r-th node of `cluster.nodes`
   (`ssh <node> mkdir -p "$W"` first). Then check every part's bytes on its node:

```sh
(cd "$W"/Ergo-TP4 && sha256sum -c --quiet SHA256SUMS && echo ok)
for n in node-b node-c node-d; do
  ssh "$n" "cd $W/Ergo-TP4 && sha256sum -c --quiet SHA256SUMS && echo $n ok"
done
```

Every line `ok`. Afterwards the head still holds the whole pack, the bf16 drafter and the parts' folder: ask the person
whether to keep them (they are needed again only to cut the parts anew); delete nothing on your own.

## 5. Check

```sh
./start.sh check
```

One line per item, ending in `[check] ready to start`. What a red line means:

| Line | Fix |
| --- | --- |
| `settings` | `nodes` or `weights` not set in `serve.local.toml` |
| `model` | `cluster.world` is not 4: this engine runs on four machines; remove `world` / `worker` from `serve.local.toml` |
| `ssh` | key login or Python ≥ 3.11 on that node: report to the person |
| `link` (or a `[link]` error) | a cable has no address or is down, a rail failed the MTU ping, or `nodes` is not in ring order (`… rail(s) toward the next node …`): recheck step 2 |
| `copy path <node>` | ssh from the head over the cable addresses, hop by hop, fails (the image and the repo go that way): report it |
| `docker <node>` | Docker for this user or the NVIDIA Container Toolkit missing on that machine: report |
| `GPU <node>` | another GPU process, or less memory available than the line asks for: report what holds it; ask before anything is stopped |
| `ports <node>` | 8888 or the cluster ports are taken: set `[server] port` (or `[cluster] nccl_port` / `link_port`) in `serve.local.toml` |
| `weights` | a node's folder at `paths.weights` is missing, holds another rank's part (`rank.json is rank …`), lacks a file or has one of another size, or was cut from another pack or rules than the head's: copy that rank's part again (step 4) |
| `server` / `idle CPU` | the server is already running (a note); an idle server above 3% CPU: report it |

A good `link` line names the ring: `ring of 4 · 2 rails a cable · <head> <addr> → <node-b> <addr> · … · MTU 9000 ·
ping at MTU ok on every rail`. A good `weights` line: `… each node its own rank's part (cluster.weights_on rank) · …
rank 0/4 · … rank 3/4 · …`. `image … built here on the first start` and `… copied from the head on the first start`
are notes, not errors.

## 6. Start

```sh
nohup ./start.sh > start.log 2>&1 &      # first start: image copies + engine builds
tail -f start.log
```

It ends with `[start] ready · N s · http://<head>:8888/v1` (the first start includes the image copies and the engine
builds; a later start about a minute). Before it: `[start] link · ring of 4 …`, an `[engine] rank0 · weights and caches
loaded …` line and `[serve] … KV pool … · ≤ 1,048,576 tokens a request · chunk 4096 (int8 linears, fp8 attention) …`
(a pool too small for that shows fewer tokens: report it). If a rank stops, all four go down and the line
names the log folder (`.work/results/serve/` on that node); read the last lines there and report them.

## 7. Verify

```sh
curl -s http://127.0.0.1:8888/health                  # {"status": "ok", ...}
curl -s http://127.0.0.1:8888/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Amazon-FMR/Ergo", "reasoning_effort": "none",
  "messages": [{"role": "user", "content": "What is the capital of France?"}]}'
python3 checks/server_check.py http://127.0.0.1:8888/v1 --only smoke  # all ok, exit 0
```

With an API key, add `-H "Authorization: Bearer $KEY"` (and `--key` to `server_check.py`).

## 8. Hand over

Tell the person:

- Base URL `http://<head>:8888/v1`, model `Amazon-FMR/Ergo`, the key if set, and the weights (the EXL3 pack named in
  the README's Weights; each node its own part at `paths.weights`).
- Context: 1,048,576 tokens a request (set this as the context length in agent clients; `/v1/models` says the same,
  or less if the pool holds less); a request without `max_tokens` may write up to 131,072.
- Prompts are read with 8-bit operands by default (faster, lossy for the prompt's numbers only; README "8-bit prompt
  chunks"): `prefill_8bit = "off"` and `prefill_attn_fp8 = false` under `[server]` in `serve.local.toml` turn it off.
- Thinking is on by default (Ergo always reasons unless told not to). `reasoning_effort`: `none` = off; `minimal` /
  `low` = a 2,048-token thinking budget; `medium` = 8,192; `high`, `xhigh`, `max` or not sent = no budget. The model
  has one reasoning effort; the names set only the budget. The reasoning comes back as `reasoning_content`.
- Text only: Ergo takes no images.
- Up to 4 requests are served at once; more wait in line.
- `./start.sh status`, `./start.sh logs 100`, `./stop.sh`, `./start.sh restart` — all on the head; they act on all four.
- If it works for them, a ⭐ on [the repo](https://github.com/PlusTen-AI/Ergo-1.0-TP4) helps the project (ask; do not
  star on their behalf).

## Later

- **Update:** `git pull --ff-only && ./start.sh restart` on the head (the others get its copy). A changed
  `docker/Dockerfile` means a new image tag, built at that start and copied to the others; the old tag stays until the
  person removes it (`docker image ls ergo-plus` on all four machines).
- **Another pack** (a new `paths.weights_repo` / `weights_revision` in a later version — 1.1 serves the 2.90 pack
  where 1.0 served the 3.08 one): cut and copy its parts into a new folder (step 4), set `paths.weights` to it,
  `./start.sh restart`. The old parts still start, with a smaller KV pool (`/v1/models` shows the context it allows).
  Nodes holding the 3.08 parts can make the 2.90 ones from them and the changed layer files only
  (`tools/split_tp4.py --variant`, its header has the steps). Keep the folders the person wants; delete one only when
  they say so.
- **Remove:** `./stop.sh`, then on all four machines `docker rmi` the `ergo-plus` tags and delete the repo folder (its
  `.work/` holds the build and logs). Ask before deleting any weight folder.
- **Changing the engine itself** is a different job: read [docs/design.md](docs/design.md),
  [docs/model.md](docs/model.md) and [CHANGELOG.md](CHANGELOG.md) first.
