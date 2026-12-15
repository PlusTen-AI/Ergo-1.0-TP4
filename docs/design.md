# Engine design — Ergo on four GB10 (TP = 4)

The model's math is [model.md](model.md). This page is how the engine computes it.

## Precision: the pack's own

The served weights are an EXL3 quantization of Amazon's BF16 release made with HawkBearPig's method (the pack, its
commit and its bits: [README](../README.md#weights)): every linear an EXL3 trellis with the mul1 codebook — the routed
experts at the pack's widths (its `config.json`: each expert its own, 2 / 2.5 / 3 / 3.5 / 4 bits), attention, the
shared expert, dense layer 0 and the head wider — and every other tensor the original's bytes. The engine runs them as stored, with 16-bit activations (A16) for every
answer token (decode, verify rows, drafts); prompt chunks take 8-bit operands by default, a lossy setting
([8-bit prompt chunks](#8-bit-prompt-chunks-a-lossy-setting)). **The K/V cache of the 16 full-attention layers is FP8
E4M3** (unit scale), the official vLLM recipe's setting (`--kv-cache-dtype fp8`, the sliding layers skipped); the 48
sliding layers keep their rings in bf16, as the recipe does.

| tensors | stored | how they run |
|---|---|---|
| routed experts (256 a layer, up / down, relu² between, non-gated) | EXL3 trellis, mul1 codebook, the pack's widths — each expert its own (2 / 2.5 / 3 / 3.5 / 4 bits; the earlier packs one a layer side) | `kernels/moe` with the common `kernels/expert/fmt_exl3.cuh` (half-integer widths too): a layer side's experts of every width in one launch (one-width layers keep the one-width kernels); the 16×16 tiles decoded in registers to fp16 (the exact dequantization), `mma.m16n8k16` f16 × f16 → fp32; the input rotated `fp16(H128(x · suh) · 2^-3.5)` per (row, expert) — the format's one rounding point; `suh` differs per expert —, the output `H128(·) · 2^-3.5 · svh` → bf16; relu² in bf16; each expert's output RMSNorm in fp32 times its F32 scale → bf16 (the row's sum of squares: the four output quarters' fp32 partials added in rank order), then weighted by its fp32 routing weight |
| attention `wqkv`, `wo`; the shared expert's up / down; layer 0's dense up / down; the head `output` | EXL3 trellis, mul1, wider | the common EXL3 dense library `kernels/exl3` (`exl3_dense.h`): the same decode and rotation; decode-kind steps through one batch-invariant chain at any row count (fused, K-split partials with a fixed-order finish, mid-size kernels), prompt chunks through the prefill tiles; the head's logits in fp32 |
| router `gate_kernel`, `router_bias` | bf16, F32 | `kernels/moe`: bf16 × bf16 products (exact in fp32) summed in a fixed order to fp32 logits; sigmoid, the bias for the choice only, top-8 with ties to the lower expert, weights `s_k · √8 / Σ s` in fp32 (vLLM's `topk_softmax` rule) |
| embedding `tok_embeddings` | F32 | a vocabulary quarter a rank (P702): its tokens' rows, 0 for the others, summed in fp32 by an all-reduce — the exact rows on every rank |
| norms (attention, post-attention, ffn, post-ffn, q / k, the experts' and the shared expert's outputs, final), residual gates | F32 | `kernels/glue`, `kernels/attn`, `kernels/moe`: fp32 math in a fixed order, the weights as stored; the gates' coefficients `c_b = σ(s)`, `c_r = √(1 − σ²)` made once at load (vLLM's form) |
| K / V cache | full layers FP8 E4M3 (unit scale, RN saturating from the bf16 projection); sliding rings bf16 | `kernels/attn`: FP8 read back exactly to bf16 for the q·k MMA; fp32 scores and online softmax, P bf16 into the P·V MMA, fp32 accumulate |
| DSpark drafter (`Amazon-FMR/Ergo-dspark`) | bf16 | its matrices as a 4-bit NVFP4 copy (`tools/draft_q4.py`: round to nearest, a global scale per group the engine fuses) through `kernels/linear` W4A16; norms and the confidence head bf16; its own K / V: K e4m3, V bf16 (its context V reaches 1e4 – 8e4, beyond e4m3). Draft precision changes only the drafts, never the output |

Every kernel is deterministic and batch-invariant: a row's result is the same chain of operations whatever M is or
whatever else is in the step (K splits by shape only, fixed attention key chunks, expert grouping by an integer
counting sort, no float atomics). Decode, verify rows, copy rounds and cache reuse therefore give the same bits for the
same token. Prefill kernels may sum in their own order: the same rounding points, deterministic, batch- and
chunk-size-invariant, but not decode's last bits; they are held to the reference gate instead (below).

## 8-bit prompt chunks (a lossy setting)

Two common settings, off in the common `serve.toml` and on in Ergo's `serve.model.toml`; the server refuses a form
the model does not offer (`server/model.py` `PREFILL_8BIT`, `PREFILL_ATTN_FP8`) and the ready line names them. They
change only prompt chunks: decode, verify rows, copy rounds and drafts run the A16 kernels above, and see the prompt
through its K/V cache.

- **`server.prefill_8bit = "int8"`** (or `"fp8"`): every EXL3 linear (`kernels/exl3/q8_pf.cuh`, kinds
  `kExl3Prefill8` / `kExl3PrefillF8`) and the routed experts' up and down (`kernels/moe/p2952_q8.cuh`) on the 8-bit
  tensor cores (`mma.m16n8k32`, twice the f16 rate on GB10). The weights: each mul1 codebook value in its int8 form,
  q = ((byte sum + 2) >> 2) − 128 and v ≈ kQ8A · q + kQ8B (`"fp8"`: e4m3 of the fp16 value) — the common
  `kernels/expert/fmt_exl3.cuh` "8-bit forms" (policies `Q8I` / `Q8F`). The activations: the input rotated in fp32 as
  the format does, then per row and 128-value block its amax → a scale s, q = rint(x / s) (int8 also keeps the
  block's Σq for the codebook's offset kQ8B). Each 128-block's products are summed exactly (s32 for int8) from zero,
  F = fmaf(s, float(acc), F) in block order, the int8 offset term added once, then the format's output transform as in
  A16. The MoE down's operand is
  made 8-bit in the up's epilogue and all-gathered as such: a rank's piece of a pair 1,024 bytes + 8 scales (+ 8 offset
  sums for int8) = 1,088 B (fp8 1,056 B) instead of 2,048 B fp16. In a chunk's lanes the next layer's wqkv operand
  rows are written by the kernel that produces x (P4510) and the shared down's by the shared up's relu² pass (P4511),
  each gathered as 8-bit rows; every other linear's activations are quantized by a pass before the GEMM.
- **`server.prefill_attn_fp8 = true`**: the 16 full layers' prompt attention (`kernels/attn/attn_pf_fp8.cuh`) reads
  the FP8 cache's K and V as they are and takes q as e4m3 per (row, head) scaled to 448 / amax; the scores in fp32,
  the online softmax as the bf16 core, the weights p scaled so the row's largest is e4m3's 448 and rounded to e4m3,
  P·V and the row sum l through the same e4m3 MMAs (l sums the rounded p, so the weights still sum to 1). The 48
  sliding layers (window 512) are unchanged.

Deterministic and batch-invariant as the A16 kernels (a row alone and inside a 4,096-row chunk give the same bits;
the expert ranges of P4500 the same as one call). Their unit tests hold each against an exact reference of its own
formula (the integer sums in fp64); the model-level loss is measured, not gated: the KL of the next-token
distributions at prompt positions against the same prompt read A16 ([engine/tests/tp4_q8kl.py](../engine/tests/tp4_q8kl.py);
the table: [README](../README.md#8-bit-prompt-chunks)) — int8 + FP8 attention 0.0087 over 2K-token rows, 0.0120 at
the end of a 55K prompt; a 4,096-row chunk 1.14× / 1.24× faster at position 0 / 128K.

## TP = 4

[tools/tensor_table.py](../tools/tensor_table.py) is the placement (a TSV the loader reads: file, dtype, shape, offset,
`tp` rule, and the EXL3 split of a linear — `out`, `in`, `qkv`, `rep`; see `engine/src/core/weights.h`);
`engine/src/model/model.cc` the step's op table on the common frame (core/program: side streams, prefetch windows, step
graphs, prefill lanes derived from it). EXL3's 128-point Hadamard is block-diagonal and a tile decodes alone, so a
slice at 128-feature boundaries is the same linear's part, bit for bit.

- **Attention** (both kinds): heads split — rank r holds q heads 16r … 16r + 15 and KV heads 2r, 2r + 1 (`wqkv`'s
  output columns in its q, k and v ranges: 2,560 a rank); the q / k norms replicated; `wo` by input rows (2,048 a
  rank) → a bf16 partial → all-reduce #1. GQA 8:1: each KV head's rows are read once for its 8 q heads.
- **Routed and shared experts**: split by output features — rank r holds a quarter of every expert: up's output
  columns 1,024r … (shared 2,048r …), down's output columns 2,048r … over its whole input, `suh` whole, `svh` and the
  output-norm scales by quarter. The router is replicated (every rank routes alike) and every rank runs every
  (row, slot) pair, so all ranks read the same bytes a step (an expert-parallel split makes each layer wait for the
  rank whose experts were hit most: 15–28 ms a verify step, measured). A MoE layer: up (+ the rotation down's input
  needs) → **all-gather #1** of the up outputs and the shared up's → down → each pair's partial Σy² (and the shared
  expert's) → **a small fp32 all-reduce** of those partials (rank order) → on its quarter each rank applies every
  expert's output RMSNorm, sums the 8 slots in fp32 in slot order rounded once (the official finalize), adds the
  normed shared expert → **all-gather #2** → the boundary. Prefill pays for it in bytes: all-gather #1 carries
  8 × 4,096 values a row (an expert-parallel all-reduce would carry 2 × 8,192); a prompt chunk runs the up / down in
  four expert ranges, each range's all-gather under the next range's up (P4500).
- **Layer 0's dense FFN**: split by its intermediate (8,192 of 32,768 a rank) → a partial → an all-reduce of
  [rows, 8,192].
- **The residual stream** (fp32 through all 64 layers), the post-attention / post-FFN norms with their gated residuals
  and the next layer's input norm run on every rank from the all-reduced or all-gathered rows (one boundary kernel
  each, weights replicated).
- **Embedding** by vocabulary quarters (65,536 F32 rows a rank) and an fp32 all-reduce of the looked-up rows (P702);
  **head** by vocabulary quarters, fp32 logits, all-gathered; in draft rounds a verify step gathers only each rank's
  top-64 candidates of its quarter (P019: greedy rows and T > 0 with top_k ≤ 64; other sampling takes the full rows) —
  the same tokens.
- **DSpark drafter**: split like the target — 16 q / 2 KV heads, the intermediate (4,096 a rank), `o` and `down` by
  input rows (2 all-reduces a draft layer), `fc` by output rows with one row gather a context call; the Markov head's
  projection (`markov_w2`) and the base logits by vocabulary quarters, `markov_w1` replicated; each round's drafts, q
  rows and confidences agreed across the ranks (P3110: every rank takes rank 0's).

Every all-reduce of bf16 partials is the fp32 sum of the ranks in rank order, rounded once — the same bits on every
rank. Collectives a layer: the attention's all-reduce, then a MoE layer's two all-gathers and its small fp32
all-reduce (layer 0: one all-reduce), over the ring's two-rail RDMA ([Communication](#communication-the-ring)).

**Each node holds only its part.** [tools/split_tp4.py](../tools/split_tp4.py) cuts the pack into one folder a rank by
the same rules — exactly the bytes the loader would read of the whole pack for that rank
([engine/tests/split_check.py](../engine/tests/split_check.py): every part decoded == the same slice of the whole,
bit for bit) — with `rank.json` (rank, world, source, rules, the files with their sizes and sha256) and `SHA256SUMS`;
`--add-draft` puts the 4-bit drafter into each part's `draft/`. A rank folder's tensor table marks every row `rep`
(its files hold that rank's part already); `cluster.weights_on = "rank"` makes `./start.sh check` compare each node's
folder with its `rank.json` (its rank, one source and rules on all).

Growing caches per token on one rank: 8 KiB (16 full layers × 2 KV heads × K, V × 128 B in FP8) — a 1,048,576-token
request takes 8.0 GiB of each node's pool. From the same pool as a slot grows, at most 147 MiB a rank: the 48
sliding layers' rings (576 rows × 1 KiB bf16: 27 MiB) and the drafter's 5 rings (32,896 rows × 768 B: K e4m3 ‖ V
bf16, 120 MiB). The weights a rank: [README](../README.md#weights).

## The four ranks and the server

- **Ranks.** `./start.sh` runs `server/main.py` in the same image on all four nodes: rank 0 (the head) serves HTTP and
  runs the scheduler, ranks 1–3 replay rank 0's engine calls. All load the engine with the same settings, so the
  collectives pair up.
- **Command link** (`server/link.py`): rank 0 connects to each rank over the address the head reaches it by
  (`cluster.node_addrs`, else its ssh host: the head has no cable to the rank across the ring). At start the ranks
  compare a digest of settings, engine switches (`ERGO_PATCHES`, …) and sources and refuse to run if they differ.
  Rank 0's engine calls go through a mirror that sends each call to every rank before running it locally; reads that
  change nothing (peeks) skip the link. If any rank goes away, the others fail their running requests and leave; all
  four go down.
- **HTTP front** (`server/app.py`): vLLM-shaped API and errors; requests are queued to the scheduler thread, which is
  the only thread that calls the engine.
- **Chat side** (`server/chat.py`, `server/chat_model.py`): Ergo's prompt is encoded straight to token ids as vLLM's
  `encode_ergo_messages` does — the same ids as the checkpoint's `chat_template.jinja` under Hugging Face
  ([engine/tests/chat_check.py](../engine/tests/chat_check.py) renders both). A turn is `Label<ctrl0>body<ctrl100>`,
  turns joined by a newline; labels System, User, Assistant, CodeExecutor (tool results); the default system prompt
  when none is sent; the tool definitions close the first system turn as JSON; every assistant turn writes its
  reasoning block `<ctrl1>…<ctrl2>` (past reasoning kept), its content and its calls `<ctrl3>{"name", "arguments"}
  <ctrl4>`. The generation prompt is `\nAssistant<ctrl0><ctrl1>`, with `<ctrl2>` after it when thinking is off. Client
  text is encoded piece by piece without the control pieces, so text spelling one stays text. The reply is parsed on
  token ids (vLLM's `ergo` parser = SGLang's): reasoning until `<ctrl2>`, then content, `<ctrl3>…<ctrl4>` a call;
  `<ctrl100>` and `<eos>` end the reply. A thinking budget closes the block with `<ctrl2>`.
- **Model hooks** (`server/model.py`): what the server needs from the model (the world, limits, the memory estimate,
  the drafter, the verify rule) — the rest of the server is model-independent.

## Scheduler (`server/scheduler.py`)

- Slots (`server.slots`): each running request holds one; prompts are read in `server.chunk`-row prefill chunks
  (4,096 here; while others decode, `decode_chunk` rows a call with `decode_rounds` decode rounds after each: 4,096 and
  1), one prompt at a time — of prompts that need several chunks the one with the fewest rows left, one that waited 8
  chunks of others first (`server.prefill_shortest` 8).
- A reply that grows past its reservation while the pool is full pauses; when no running reply can go on, the request
  placed last is preempted — its caches given back, read again from its prompt and reply so far when room frees, the
  same tokens (`server.pool_full = "preempt"`).
- Decode is a speculative round over every decoding sequence: the drafts for each (made at the end of the previous
  round) are verified in one target step, the accepted tokens plus the target's own next one are emitted, the caches
  roll back to the accepted length, and the next drafts are made. Greedy requests get plain decoding's tokens, sampled
  ones the same distribution (acceptance with the request's own sampling, penalties and seed).
- Forced tokens (thinking budget, loop guard, `tool_choice` forcing) replace the last token (`spec_last`): that
  sequence's drafts are dropped and its next round verifies none.
- Verify lengths: a sequence's drafts are verified while the product of their confidences (the drafter's confidence
  head) stays ≥ `decode.gate` (P803; 0.2, measured on the four nodes; 0 = every draft, vLLM's Fixed K); a sequence
  that may emit at most c tokens this round verifies at most c − 1 (P804). P684's stopping rule on the drafts' q
  probabilities (`decode.spec_th` 0.36, `spec_solo` 4, from the round's cost; P809 for greedy sequences) is off: beside
  the gate it was slower in 4 of 8 measured cases (patches.def). Every rule keeps the output distribution.
- `/metrics` speculative counters (vLLM's names) count the scheduler's rounds; the warm-up is not in them.

## Caches and the KV pool

- The growing caches (the 16 full layers' K / V by position) live in `cudaMallocManaged` arrays (preferred location +
  accessed by the GPU: large `cudaMalloc` / VMM buffers hit GB10's address-translation cliff on random gathers),
  context positions a slot, pages taken as rows are written. P125 `kv_pool` (`engine/src/core/kv_pool.*`) counts them
  in 2 MiB chunks (`kv_need` / `kv_held` / `kv_free`, the server's admission in `server/kvguard.py`) and a reset or
  rollback discards a slot's pages above its new length (`cudaMemDiscardBatchAsync`).
- What only moves forward: the 48 sliding layers' K / V rings (row = position mod 576: the 512-token window plus a
  step's rows) and the drafter's 5 rings (its 32,768-token window plus a round's rows), the common `ring_kind`: pool
  chunks mapped for the rows a slot has reached (up to the ring's size) as it grows, given back at reset. P146 prefix
  checkpoints copy these rows below min(q, ring rows) (19 chunks at q 3,000; 74 chunks = 147 MiB from 32,896 tokens)
  into pool buffers all slots share (least recently used first); a prompt that leaves a slot's history part-way
  restores the longest checkpoint at or below the common prefix, and a free slot takes over a busy slot's checkpoint
  with the positional caches below it shared (the same memory mapped twice) and the ring rows copied.
- Beside the pool: the step CUDA graphs are a fixed serving set (P4501) — every step of up to 9 rows (a sequence's
  draft round, the small steps) captured at the warm-up, before the pool takes the room left; a larger step runs
  eagerly (a graph saves 1–1.7 ms a step and holds ~33 MiB a rank a shape). The MoE scratch is sized to one expert
  range of a prompt chunk. A node with the 2.90 pack: the weights 97.7 GiB, the drafter 0.9, the engine's buffers
  ~2.4 at 4,096-row chunks, the driver ~1.2; the KV pool 9.6–10.0 GiB (a 1M-token request: 8.15 GiB with its rings).
  With the 2.79 pack (each expert at its own width) the pool is 13.3–13.5 GiB uncapped, served capped at
  `server.kv_pool_gib` 12.55 GiB ≈ 1.60M tokens.
- Rollback after a verify: only the history shrinks — every cache row is addressed by its absolute position, and the
  rings hold the window plus a step's rows, so a rejected row is rewritten before any query reads it. Nothing is
  recomputed.

## Speculative decoding (`engine/src/model/draft.cc`, common `core/drafter`, `kernels/dsk`)

- **Drafter**: DSpark, `Amazon-FMR/Ergo-dspark` @ `dd6ea892` made 4-bit — 5 Qwen3-style layers (64 q / 8 KV heads × 128,
  q / k norms, NeoX RoPE θ 1e6, causal with a 32,768-token window, SwiGLU 16,384). It reads 5 taps of the target for
  every committed row: the residual stream after target layers 1, 16, 31, 46 and 61 in bf16, concatenated; `fc` and
  `hidden_norm` make each row's context, and each draft layer writes its own K / V of it at the row's position (prompt
  chunks and verify rows).
- **A round** (anchor-first): one block of 8 rows at positions p … p + 7 — the last sampled token, then 7 rows of the
  mask token 4 (the target's embedding rows) —, each row predicting the next position: 8 drafts. The base logits of
  the 8 rows through the target's head in one pass; then the Markov head (a rank-256 bigram bias, `markov_w1` of the
  previous token through `markov_w2`) step by step, each a draw from the drafter's distribution at the request's
  temperature (the argmax for greedy requests), whose q rows are kept for the accept; the confidence head σ(proj([H;
  m])) gives each draft's confidence (P803).
- **Verify**: one target step over `[last, d_1 … d_8]` of every sequence (9 rows); accept with `spec_accept`
  (`kernels/sample`) and the drafts' q rows: standard speculative sampling, P016 block verification for T > 0 (the
  official recipe's `rejection_sample_method block`), the same distribution; greedy requests: argmax matching. vLLM's
  FLy acceptance (lossy) and synthetic acceptance are not used.
- **Copy drafts** (P168, `server/copy_draft.py`): a request decoding alone whose reply repeats text of its history
  verifies the tokens that followed that text there in place of the drafter's; each verify row is drawn as plain
  decoding draws it, so the reply is the one it gets without copying; a wrong copy only costs rows.

## Strict thinking (P807)

Both official servers mask, while a reply reasons (the prompt ended with `<ctrl1>` and no `<ctrl2>` has come since),
every special id but `<ctrl2>` — 0–3, 7–105, 247, 248, `<eos>` and `<ctrl100>` among them — and `<ctrl2>` itself for
the first reasoning token (vLLM `ErgoStrictThinkingLogitsProcessor`, SGLang `enable_strict_thinking`; on by default in
both). It is part of the model's served behaviour, so it is on here: a per-row "reasoning open" state in the round loop
(`core/spec`), the mask applied to every target row before a draw or an accept — each verify row by its own prefix (a
draft `<ctrl2>` earlier in the step closes it for the rows after) — and to the drafter's chain the same way. A draft the
mask forbids is rejected by the target, so the rounds stay lossless.

## Kernels (`engine/src/kernels/<family>`)

| family | what |
|---|---|
| `attn` | the prologue (q / k RMSNorm and RoPE on sliding layers, one rounding; the cache row: FP8 on full layers, bf16 into the ring on sliding ones) and the core (sliding 512 or full causal GQA, fp32 scores and online softmax, P·V), decode-kind partials folded in a fixed chunk order; the decode row tile by a sequence's rows (P2910), the prefill core's two warp groups taking turns on the tensor cores (P2911–P2912); the full layers' FP8 prompt core (`attn_pf_fp8.cuh`, `server.prefill_attn_fp8`) |
| `moe` | router + top-8 (sigmoid + bias, ties to the lower expert, √8-scaled weights), every routed expert's output quarter (mul1 decode, per-expert input rotation, relu², each pair's partial Σy²), the shared expert's quarter, and after the small all-reduce the combine on the quarter (each expert's output norm, the slot-order weighted sum, the normed shared expert); the prefill kernels with the decoded tile as the MMA's A operand (P2950), by expert range (P4500); their 8-bit forms (`p2952_q8.cuh`, `server.prefill_8bit`: int8 / fp8 up and down, the down's operand gathered as 8-bit pieces) |
| `glue` | the boundary between sublayers in one kernel a row (the post norm, the gated residual, the next norm, the drafter's taps), relu², the vocabulary-split embedding |
| `exl3` | the common EXL3 dense library (`exl3_dense.h`: decode chains by row count, K-split partials and finish, paired launches and epilogues, the 1–64-row kernel P1313, prefill tiles incl. P1314's 128 × 128, the 8-bit prompt kinds in `q8_pf.cuh`); the model's switches in `kernels/exl3/exl3.cu` |
| `expert` | the common EXL3 format library (mul1 and mcg codebooks, tile loads, Hadamard rotations, the int8 / fp8 forms of the codebook values) |
| `dsk` | the common DSpark drafter kernels (context K / V, the block attention, the Markov head's step with its draw and q rows, the confidence head) |
| `sample` | sampling (temperature, top-k / top-p / min-p, penalties, seeds), `spec_accept` (P016 block verification), the sparse top-64 candidates (P019), the strict-thinking masks (P807) |
| `linear` | bf16 and NVFP4 linears (the drafter's matrices; decode and prefill paths) |
| `comm` | the ring's RDMA collectives (all-reduce, reduce-scatter, all-gather; CPU proxy, no SMs) |
| `misc` | small glue kernels, decode PDL (P380), paced L2 prefetch under the collectives (P350) |

## Patches (`engine/src/model/patches.def`)

One line per patch: number, name, default, what it changes and what was measured. The base implementation always
stays; a patch adds a variant (`kernels/<family>/pNNN_<name>.cu(h)` or a branch in the step assembly) and has an off
switch: `[patches] name = false` in `serve.local.toml`, or `ERGO_PATCHES="+name,-name"`. A patch that changes
arithmetic must give the base's bits — each kernel patch is held against its base kernel bit for bit in its unit test
(`engine/tests/test_attn.py`, `test_moe.py`, `test_dsk.py`, `test_strict.py`; the common EXL3, linear and ring
tests). Patches that change only the drafts or how many are verified keep the output distribution; their drafts differ
by design. A prefill kernel under the prefill rule passes the reference gate instead. Patch numbers are one list across
the plus engines (common 1–999, formats 1000s, blocks 2000s, drafters 3000s, model-only 4000s): shared patches keep
theirs; Ergo's own are its attention and MoE blocks' (P2910–P2912, P2950) and the model-only P4500 (the routed
experts' prefill by expert range) and P4501 (the step graphs' serving set).

## Communication: the ring

The code: `engine/src/core/comm.*`, `engine/src/kernels/comm/ring.*`.

- **Cables.** The four nodes form a ring without a switch: each is cabled to the next in `cluster.nodes` order and the
  last back to the head. At every start the launcher (`server/control.py`, `server/settings.py`) lists each node's
  RDMA interfaces, takes a cable = the subnets two neighbours share (both halves of the CX7 port: two rails a cable),
  checks each route on its node and passes each rank its rails. The ranks across the ring (A–C, B–D) are reached
  through a neighbour.
- **Transport** (`RingRdma`, no NCCL: the ranks across the ring have no cable): one-sided RDMA WRITEs on both rails of
  each cable with a CPU proxy, no SMs; every collective — barrier and gathers included — goes over the ring. Bootstrap:
  a rendezvous at the head over the node addresses, then each rank with its neighbours on the cables.
- **P709 ring_bulk**: all-reduces from 224 KiB as reduce-scatter + all-gather posts in 8 MiB chunks (0.875 instead of
  1.5 × the bytes a link and direction), reduce-scatters as reduce-scatter posts, the rails used by direction (every
  byte toward the next node on one rail, toward the previous on the other) — the same sums.
- Prefill collectives run on a high-priority comm stream under the other lanes' compute (P075, P260); in lanes the
  row-wise boundaries run sequence-parallel on each rank's quarter of the rows (P261), their all-reduces becoming
  reduce-scatters (P673); the MoE output goes lane by lane right after each lane's combine (P4502) as a row exchange —
  each rank receives the other ranks' column quarters of its own rows only, the ones its boundary reads (P710).

## Numerics against the reference

The reference is vLLM @ `b338d208` (`vllm/models/ergo/nvidia/`, Amazon's day-0 code, and the official recipe) on the
served pack — the EXL3 weights dequantized bit-exactly ([tools/ref/exl3_ref.py](../tools/ref/exl3_ref.py),
exllamav3 v1.4.2's mul1 codebook, `b1adc573`'s half-integer rates) — written out in plain PyTorch on transformers'
Ergo modules where the two agree
([tools/ref/ergo_ref.py](../tools/ref/ergo_ref.py), [tools/ref/dspark_ergo_ref.py](../tools/ref/dspark_ergo_ref.py);
vLLM's SM100 kernels do not run on GB10). The rounding points follow it ([model.md](model.md)): the fp32 residual
stream, bf16 projection inputs (one rounding of each fp32 norm), q / k rounded once after norm and RoPE, fp32 scores
and softmax, the fp32 router with its tie rule and unrounded weights, each expert's output normed and rounded before
its weight, the gated residuals in fp32, fp32 logits. Where the engine differs, on purpose:

- the RoPE angle in fp64, its cos / sin rounded to fp32 (transformers' form; vLLM's fp32 angle is off by up to
  ~0.03 rad at 1M positions) — the same function, fewer rounding errors;
- each expert's output norm takes its row's sum of squares as four fp32 partials, one an output quarter, added in
  rank order (vLLM: one fp32 reduction over the row, in its own order); the 8 slots are then summed in fp32 in slot
  order and rounded once, as vLLM's finalize;
- every all-reduce is an fp32 rank-order sum of the bf16 partials, rounded once (NCCL's bf16 all-reduce has its own
  order);
- vLLM's decode attention picks its split count from the batch (not batch-invariant); the engine's key chunks are
  fixed by the sequence's own length;
- the official MXFP4 / MXFP8 experts run on MXFP8-rounded activations, part of those formats; EXL3 is A16, so no
  activation of an answer token is rounded below bf16;
- prefill kernels under the prefill rule sum in their own order;
- prompt chunks with the 8-bit settings on (the default) round the prompt's activations to 8 bits and the weights to
  their codebook values' int8 form ([8-bit prompt chunks](#8-bit-prompt-chunks-a-lossy-setting)) — a setting outside
  the reference, measured as KL, not gated; the gate below runs A16.

The full layers' FP8 K / V is the recipe's own setting; measured once on the reference against bf16 K / V: mean KL 0.150
(top-1 0.939), while the reference's own lossless variant with P kept in fp32 for P·V differs from it by 0.122 (0.946):
this model's 64-layer chain amplifies any rounding, so its noise floor is high. No K or V value exceeded e4m3's range
there (a scaled form gave no gain).

The gate ([engine/tests/gate.py](../engine/tests/gate.py)) runs the four ranks' slices of each layer on one GPU — each
through its own tensor-table view, the partials summed in rank order as the ring does — against the reference: the
attention core on the engine's own projections, the FFN half on the reference's inputs (the routing slot by slot,
the routed and shared outputs), the chain's drift layer by layer, and the head; each with a bar of the layer's own
rounding. [engine/tests/tp4_check.py](../engine/tests/tp4_check.py) runs the four nodes as the server does (each rank
its own part, chunked prefill, greedy steps, draft rounds) against the reference's final logits and greedy tokens.

## Phases

1. **Runs and answers correctly** — every kernel in its format, one stream, plain collectives. The gate: the engine
   against the reference forward ([tools/ref/ergo_ref.py](../tools/ref/ergo_ref.py), written from vLLM's code) layer
   by layer on one GPU, then the four nodes end to end, and a DSpark round against
   [tools/ref/dspark_ergo_ref.py](../tools/ref/dspark_ergo_ref.py).
2. **Speed** — measured first on the four nodes ([engine/tests/tp4_prof.py](../engine/tests/tp4_prof.py): the common
   step profile on the ring), then patches that keep the bits.
