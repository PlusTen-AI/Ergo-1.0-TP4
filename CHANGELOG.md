# Changelog

One line per change. The newest heading is the engine's version (shown on the server's banner and at `/version`).

## 1.2.4 — 2026-12-18
- common: the start check waits while a node's memory comes back after the image was sent to the worker (at most 300 s, only while it rises); outputs unchanged
- image `ergo-plus:8ebedc8d` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.2.3 — 2026-12-17
- common: OpenAI predicted outputs as a copy-draft source, measuring tools follow the served KV pool, EXL3 prefill / decode and vision attention options, the prefill fill_more and checkpoint-at-prefix hooks; outputs unchanged by default
- image `ergo-plus:8ebedc8d` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.2.2 — 2026-12-17
- README: rewritten short — what the engine is for (lossless, official serving as is), the key numbers, the start
  commands, the weights, the 131K agent-session numbers, requirements and the main settings; design and checks are in
  `docs/`
- docs: only the 2.79 pack is documented (README, AGENTS, docs, `serve.model.toml` comments); the 3.08 and 2.90 packs and
  the numbers measured on them removed
- image `ergo-plus:8ebedc8d` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.2.1 — 2026-12-16
- README: 1.2's numbers in a 131K-token agent session (the agent bench's `basic` test, 2026-12-15, engine 1.2.0, the
  2.79 pack, served defaults, effort max): reading the prompt, the next turn after a tool result, 1 to 4 agents at once
- image `ergo-plus:8ebedc8d` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.2.0 — 2026-12-15
- weights: the served pack is `Plus-Ten/Ergo-EXL3-2.79bpw` @ bc6d1dfe (2.7946 bpw, 395.6 GB): `Amazon-FMR/Ergo-bf16` quantized again with HawkBearPig's method and tools, each routed expert at its own width, 2–4 bits in half-bit steps (2.748 on average); KL from BF16 0.0245 over all tokens on HawkBearPig's evaluation rows (Amazon's MXFP4 0.0250; the final answers of 66 held-out conversations 0.0248); a node's part ~95 GiB. `serve.model.toml` [paths], `plus.toml` ckpt `Ergo-1.0-EXL3-2.79bpw-TP4`, `tools/split_tp4.py` SOURCE; the 2.90 and 3.08 parts still start
- KV pool: capped at `server.kv_pool_gib` 12.55 GiB a node ≈ 1.60M tokens (uncapped 13.3–13.5 GiB with this pack); `kv_pool_gib` takes fractions of a GiB (common)
- engine: mixed expert widths — a layer side's routed experts of every width in one launch, the half-integer EXL3 groups (K 2.5 / 3.5) in the common format library; one-width layers (the 2.90 and 3.08 packs) keep their kernels, the same bits. On the four nodes at 8K: verify steps 1×5 72.0 / 4×5 185.0 ms (2.90 pack 73.5 / 187.9), a 4,096-row chunk at position 0 2,225 ms (2.90 pack 2,216, another day)
- correctness: the gate passes on this pack (every layer within its bar; exllamav3's reconstruct = `tools/ref/exl3_ref.py` at every width), golden remade on it
- tools: `rank.json` carries the source's metadata, so the four parts alone give the whole pack back byte for byte (`tools/merge_tp4.py --offline`); `engine/tests/split_check.py` checks every expert's output quarter
- drafting: P684's stopping rule as settings, `decode.spec_th` 0.36 and `decode.spec_solo` 4 (from this engine's round cost), and P809 (greedy sequences by the same rule; on, but nothing until P684 is) — P684 stays off: measured on the four nodes in one load beside the 0.2 gate, slower in 4 of 8 cases (one / four sequences × code / prose × served sampling / T 0) at th 0.36 and at 0.2 (patches.def)
- common, served here: long prompts arriving together read fewest rows left first (`server.prefill_shortest` 8: 4 × 18K a second apart, first tokens 11.0 / 22.2 / 35.4 / 44.2 s, 12-13: 30.9 / 34.3 / 37.8 / 41.4), a full pool pauses replies and preempts the request placed last instead of ending one (`server.pool_full` "preempt"), `server.decode_chunk` 4096 with `decode_rounds` 1; an idle session's history kept when a new one shares its start (P146)
- common: `/v1/completions` prompt checks (an empty prompt, token ids outside the vocabulary → 400, `/detokenize` too), `stop` honoured, unimplemented fields refused; `slots × (drafts + 1)` checked at start (≤ 128 rows: at most 14 slots); P230 verify_cost retired; `./stop.sh` counts only this run's leftovers; `ERGO_PATCHES` between `serve.local.toml` and `--set`; a worker waits for the head as long as the head waits (900 s), the ring's stream waits bounded by `ERGO_RDMA_TIMEOUT_S`
- patches removed: P1305 / P1306 / P1311 (Ergo makes no such EXL3 call) and P2905 (P2911 always took the prefill core before it)
- the common layer: `common-1.6.19` → `common-1.6.20` (the GQA attention core and the memory helpers as common code, the same bits)
- image `ergo-plus:8ebedc8d` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.16 — 2026-12-13
- common: prompt-end prefix checkpoints make room in a full pool (warm long prompts reuse len − 1 again); chunk-end checkpoints thinned; /metrics prefix_ckpt counters
- image `ergo-plus:8ebedc8d` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.15 — 2026-12-13
- common: Comm::rows_rdma and POp::whole_rows_at (common, default off)
- image `ergo-plus:8ebedc8d` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.14 — 2026-12-13
- common: the reasoning text is sent under both keys again, reasoning and reasoning_content (one key dropped earlier thinking from clients that carry back reasoning_content); server.prefill_gather_ms (default 0) and the FP8 GEMM library switches e8_rast / e8_ilv (default off)
- image `ergo-plus:8ebedc8d` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.13 — 2026-12-13
- common: the server sends the reasoning text under one key, reasoning, as vLLM does (reasoning_content is no longer sent beside it); off unless an engine turns them on: prompts read together (server.prefill_pack), a checkpoint saved inside a prefill step (server.checkpoint_inside), copy drafts in shared rounds (decode.copy_shared), P133 ar_fused2, FP8 GEMM epilogue operands staged in shared memory
- image `ergo-plus:8ebedc8d` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.12 — 2026-12-12
- the rank-part folder's name in the examples and defaults is `Ergo-1.0-EXL3-2.90bpw-TP4` (`plus.toml` ckpt, the `serve.model.toml` note, the TP4 check's default, the q8kl usage line) — the served pack (`Plus-Ten/Ergo-EXL3-2.90bpw` @ `4485f26c`) and its files are unchanged; a node keeps whatever folder `paths.weights` names
- image `ergo-plus:8ebedc8d` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.11 — 2026-12-12
- common: a chat template's content format ("openai" / "string") is detected from the template as vLLM does: a message's text parts reach a template that reads parts as a list, joined by "\n" otherwise (this engine's prompts are unchanged)
- image `ergo-plus:8ebedc8d` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.10 — 2026-12-12
- common: a model can own ./start.sh download when its nodes hold one rank part each (hook download_rank); GEMM library format MXFP4 weights with FP8 activations (kGemmMx4A8) and the expert format file for it — other engines' kernels and output unchanged
- image `ergo-plus:8ebedc8d` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.9 — 2026-12-12
- common: greedy sequences can draft by the stopping rule (patch 809 spec_greedy, default off); prompt log-probabilities on /v1/completions (echo + logprobs, prompt_logprobs) through the optional engine call prompt_lp, with this engine's hook; ignore_eos and cache_salt request fields; launcher lines for optional extra files
- image `ergo-plus:8ebedc8d` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.8 — 2026-12-12
- common: mHC library schedules without bulk async copies (patch 2417, default off)
- image `ergo-plus:8ebedc8d` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.7 — 2026-12-12
- common: latent prompt kernel form without bulk async copies (patch 2034, default off); server_check's loop line judged by the loop guard's own rule; conc_prof --replies
- image `ergo-plus:8ebedc8d` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.6 — 2026-12-11
- common: ring collectives (second channel, nap form of large calls), block-drafter library additions, wavefront lanes, op and collective trace points with timeline tools, build-lock takeover — all default off
- image `ergo-plus:8ebedc8d` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.5 — 2026-12-10
- settings: the `server.chunk` comment in `serve.model.toml` says what `8192` trades (prompts are read faster, more memory: a smaller KV pool); the default stays `4096`
- image `ergo-plus:8ebedc8d` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.4 — 2026-12-10
- prompt chunks: a lane's MoE output goes as a row exchange (each rank receives only the rows it continues with, instead of an all-gather) right after that lane's combine (P710, P4502); with 8-bit prompt chunks the next layer's wqkv operand rows and the shared expert's down operand rows are written by the kernel that produces them and gathered as 8-bit rows, so those GEMMs run no operand pass (P4510, P4511)
- a 4,096-row chunk on four nodes (int8 prompt chunks + FP8 prompt attention): 2,477 → 2,216 ms at position 0 (1,654 → 1,849 tok/s); 3,073 → 2,799 ms at 131,072 (measured with a fifth patch also on, since retired, worth 3 ms at position 0); the same bits — with the four off, a chunk's 64 logit rows and the decode step after it equal 1.1.3's; on against off, the same at 4,096, 2,048 and 8,192 rows and after a 131,072-token prompt (its 32 chunks' last rows too)
- image `ergo-plus:8ebedc8d` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.3 — 2026-12-10
- prompt chunks of 4,096 rows or more run in four lanes (two before; `ERGO_PF_LANES` as before): a 4,096-row chunk 2,613 → 2,493 ms at position 0 and 3,199 → 3,082 ms at 131,072 on four nodes (int8 prompt chunks + FP8 prompt attention), the same bits (logit rows, the step after and the drafter's round compared at both positions); the KV pool as before (a 1M-token request with ~1.3 GiB to spare)
- image `ergo-plus:8ebedc8d` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.2 — 2026-12-09
- common: no thinking budget at any effort level (thinking on or off, as the other engines)
- image `ergo-plus:8ebedc8d` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.1 — 2026-12-09
- common: README: the top table without the 8-bit prompt KL row
- image `ergo-plus:8ebedc8d` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.0 — 2026-12-09
- weights: the served pack is `Plus-Ten/Ergo-EXL3-2.90bpw` @ 4485f26c (2.9017 bpw, 109 files, 410.4 GB): HawkBearPig's 3.08 pack with 23 routed-expert matrices one bit narrower, quantized again from `Amazon-FMR/Ergo-bf16` the way the 3.08 pack was (which and how: the pack's card); every other byte, the layout and the tools the same; a node's part ~97 GiB (the experts 90.46 GiB a node instead of 96.21). KL against the 3.08 pack 0.0110 over all rows (98.32 % the same top token; real function-calling sessions 0.0014); KL from BF16 about 0.030 = 0.0237 (the 3.08 pack, HawkBearPig's measurement) + 3/5 × 0.0110 (README "Weights"). `serve.model.toml` [paths], `plus.toml` ckpt `Ergo-EXL3-2.90bpw-TP4`, `tools/split_tp4.py` SOURCE
- tools: `tools/split_tp4.py --variant` makes a variant pack's rank folders from its parent's and the changed files (hard links, headers checked); `tools/merge_tp4.py` puts the four rank folders back into the whole pack, byte for byte (every file checked against the pack's SHA256SUMS)
- context: 1,048,576 tokens a request (`server.context`, the model's limit) with 4,096-row prompt chunks (`server.chunk`): the KV pool ~9.9 GiB a node ≈ 1.26M tokens at `memory_free_gib` 5, a 1M-token request with ~1.4 GiB to spare; server_check's needle at 998,154 tokens, the facts at 10 / 50 / 90 % found
- prompt chunks with 8-bit operands, on by default (lossy, the prompt's numbers only; the answer's tokens stay A16): the common settings `server.prefill_8bit` ("off" | "int8" | "fp8"; Ergo "int8": the EXL3 linears and the routed experts with the codebook values' int8 form and the rotated input as int8 per 128-block of a row, int32 sums a block on the s8 tensor cores; the MoE down's operand all-gathered as 8-bit pieces, 1,088 B instead of 2,048) and `server.prefill_attn_fp8` (Ergo true: the 16 full layers' prompt attention with q and the softmax weights in e4m3 over the FP8 cache). Measured on the four nodes: KL at prompt positions against the same prompt read A16 0.0087 (2K-token rows) / 0.0120 (a 55K prompt); a 4,096-row chunk 1,575 / 1,289 tok/s at position 0 / 128K (A16 1,385 / 1,040). Off: `prefill_8bit = "off"`, `prefill_attn_fp8 = false` (README "8-bit prompt chunks")
- server: `/v1/completions` streaming sends the usage chunk when `stream_options.include_usage` is set, as vLLM
- the common layer: the EXL3 dense library's 8-bit prompt kinds (`kernels/exl3/q8_pf.cuh`, the int8 / fp8 forms in `kernels/expert/fmt_exl3.cuh`) and the two settings — off in the other engines
- docs: README numbers as tables with a column per version (1.0's kept), and a short greedy code completion row (`server/bench_lite.py complete`)
- image `ergo-plus:8ebedc8d` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.4 — 2026-12-07
- common: log lines: only the [tag] is colored; OK text is plain (warnings yellow and failures red as before)
- image `ergo-plus:8ebedc8d` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.3 — 2026-12-07
- common: the engine build's compiler lines go to the build log only (the screen shows the build start and end; a failed build shows its first errors)
- image `ergo-plus:8ebedc8d` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.0.2 — 2026-12-07
- fix: tool_choice auto calls under the call grammar, as vLLM's Ergo parser at its default `--tool-strict-level function` (the official recipe's): from the `<ctrl3>` the model draws to its `<ctrl4>`, a declared tool name and arguments that are a JSON object (the tool's schema when it says `strict: true`); free text stays unconstrained. Before, an auto call was not constrained: a reply whose arguments broke the JSON (an agent's call with one `]` too many) came back as text and the client saw no call (P808)
- speed: a constrained call keeps its drafts — the server sends a grammar mask for each verify row along the drafts (up to the first draft the grammar refuses), the engine masks those rows; before, one token a round while constrained (P808)
- the ring's proxy thread naps after 50 ms without traffic instead of 1 s: an idle server spun one core 1 s in every 5 (the memory watch's small all-gather), ~20 % of a core on the head

## 1.0.1 — 2026-12-07
- docs: README puts the quality first — the pack's KL divergence from BF16 is 0.0237 over all tokens, Amazon's official MXFP4 checkpoint's 0.0250 in the same measurement (HawkBearPig's): a badge, the opening, the top table and the features

## 1.0.0 — 2026-12-07
- engine: Amazon Ergo (`Amazon-FMR/Ergo`, 1.1T, 55B active) with HawkBearPig's EXL3 quantization (README "Weights") on four GB10 in a switchless ring, TP4 — 64 layers (48 with a 512-token window and RoPE, 16 full without), attention heads split 16 / 2 KV heads a rank; the 256 routed experts and the shared expert split by output quarter (every rank holds a quarter of every expert and computes every (row, slot): all ranks read the same bytes a step, none waits for another's experts); dense layer 0 by intermediate quarters, embedding and head by vocabulary quarters. Collectives a layer: the attention's all-reduce; for the MoE an all-gather of the up activations ‖ the shared expert's, a small fp32 all-reduce of the sums of squares (each expert's output norm), the combine on the quarter (8 slots summed in fp32 in slot order, one rounding, as the official finalize), an all-gather of the output; fp32 sums in rank order, one rounding
- weights: each node holds and reads only its own rank's part (`cluster.weights_on = "rank"`): `tools/split_tp4.py` cuts the pack by the engine's placement (rules "ergo-split 2"; the bytes the loader would read of the whole pack: `engine/tests/split_check.py`, bit for bit), with `rank.json` and `SHA256SUMS`; `./start.sh check` compares every node's part
- precision: every linear EXL3 (mul1 codebook) A16 as stored; the F32 embedding, the bf16 router (fp32 logits), the F32 norms, gates and expert output norms as stored; K/V FP8 E4M3 (unit scale) on the 16 full layers, the official vLLM recipe's setting, bf16 rings on the 48 sliding layers
- drafting: Amazon's DSpark drafter (`Amazon-FMR/Ergo-dspark` @ dd6ea892) at 4 bits (NVFP4 W4A16, `tools/draft_q4.py`; drafts only) in each part's `draft/`: 5 layers over 5 taps of the target, 8 drafts a round (anchor-first block, Markov head) drawn from its own distribution, block verification; a sequence's drafts verified while the product of their confidences stays ≥ 0.2 (`decode.gate`, measured on the four nodes; 0 = every draft, vLLM's Fixed K); copy drafts
- memory: 560,000 tokens a request (`server.context`; the pool at `memory_free_gib` 5 held 2,363–2,477 chunks of 2 MiB a node over three starts, ~585K–613K tokens a request); the sliding layers' and the drafter's rings mapped from the KV pool as a slot grows (at most 147 MiB a node from 32,896 tokens), a prefix checkpoint copying only their rows below min(q, ring rows); step CUDA graphs as a fixed serving set of the steps of up to 9 rows, captured before the pool is sized (P4501; larger steps run eagerly: a graph saves 1–1.7 ms a step and holds ~33 MiB a node a shape); the MoE scratch sized to one expert range
- speed: EXL3 dense decode of 1–64 rows with the rows rotated once (P1313) and a 128 × 128 prefill tile (P1314); attention's decode row tile by a sequence's rows (P2910: a 9-row verify reads its keys once), the prefill core one turn a key tile with exact shortcuts (P2911–P2912); the routed experts' prefill with the decoded tile as the MMA's A operand (P2950) and in four expert ranges, each range's all-gather under the next one's up (P4500) — all bitwise the base
- chat: vLLM's Ergo renderer ported (messages straight to token ids — the checkpoint's chat template's ids, `engine/tests/chat_check.py`) and its reply parser on token ids; strict thinking as both official servers run it (P807); effort names set the thinking budget (low 2,048, medium 8,192, high none)
- the common layer: the ring transport of four nodes (P709 bulk all-reduces as reduce-scatter + all-gather posts, rails by direction), per-rank weight parts (`cluster.weights_on "rank"`), the EXL3 dense library (`kernels/exl3`, with P1313–P1314), the DSpark drafter library (`core/drafter`, `kernels/dsk`), ring caches mapped from the KV pool (`ring_kind`), lane-by-lane all-gathers in prefill lanes, the memory guard (under `memory_floor_gib` the engine gives back what it rebuilds, then a request waits at most `memory_wait_seconds` and gets a 503 with `Retry-After`), the strict-thinking sampler hook (P807) and P019 sparse logits at world 4 — off or unused in the other engines
- correctness gate (on `HawkBearPig/Ergo-EXL3-3.08bpw` @ dc4d327f): one GPU, layer by layer, the four ranks' slices against the reference forward (vLLM @ b338d208 numerics, the EXL3 weights dequantized bit-exactly) — every layer within its rounding bar; four nodes (`engine/tests/tp4_check.py`, chunked prefill over the ring), run again on the output-quarter split: at the same level — top-1 27 of 32 last positions, greedy 17 tokens as the reference's in 3 of 4 prompts (the fourth parts at a near-tie); this model's 64-layer chain amplifies rounding: two lossless variants of the reference itself differ by a mean KL of 0.12
- golden: the default patch set's stage hashes and its greedy / draft / copy / sampled tokens on the four nodes (`engine/tests/tp4_pc.py` → `engine/tests/patch_check.py`), with the image, inputs and patch list, in `golden/` (`golden_hash.py <new.pt> --cmp golden.json`)
- serving (`./start.sh`, four nodes): `checks/server_check.py` in full — needle at 557,638 tokens, the facts at 10 / 50 / 90 % found (729 s); tool_choice required / named decoded under the tool's JSON-schema grammar (P808, xgrammar 0.2.9 as vLLM): one valid call with thinking on and off; `./stop.sh` leaves nothing on any node
