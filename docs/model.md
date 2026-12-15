# Ergo — what one forward pass computes

The math the engine implements: the target model, the DSpark drafter and the accept rule, the official serving
techniques. The weights we run are an EXL3 pack made with HawkBearPig's method (format only; README "Weights");
everything else here is the model maker's behaviour.

## Sources

| what | where (all under `plus/models/ergo/ref/`, git-ignored) | commit |
|---|---|---|
| checkpoint, official MXFP4 | `hf-Ergo/` (card, config, generation_config, template, index) — `Amazon-FMR/Ergo` | `6c3135eb` |
| checkpoint, BF16 (template source) | `hf-Ergo-bf16/` (+ tokenizer.json / tokenizer.model / LICENSE.md) — `Amazon-FMR/Ergo-bf16` | `173c7520` |
| drafter | `hf-Ergo-dspark/` (card, config) — `Amazon-FMR/Ergo-dspark` | `dd6ea892` |
| weights we run | `Plus-Ten/Ergo-EXL3-2.79bpw`: `Amazon-FMR/Ergo-bf16` quantized again with HawkBearPig's method (exllamav3 `b1adc573` mul1, LDLQ), each routed expert at its own width — 2 / 2.5 / 3 / 3.5 / 4 bits, 2.748 on average (half-integer rates: exllamav3's, decoded bit-exactly by `tools/ref/exl3_ref.py` and the engine); attention, shared expert and dense 5–6 bits, head 6, embedding and norms the original's bytes. Earlier: `Plus-Ten/Ergo-EXL3-2.90bpw` @ `4485f26c` (1.1), `HawkBearPig/Ergo-EXL3-3.08bpw` @ `dc4d327f` (1.0) | `bc6d1dfe` |
| **numerics: vLLM Ergo** (`vllm/models/ergo/`, PR #71117 "Add Ergo support", with the vLLM recipe) | `vllm/` (sparse) | `b338d208` (main 2026-12-06) |
| transformers Ergo (Amazon + HF; the reference HBP's quantizer ran) | `transformers/` (sparse) | `fbdb715c` (main 2026-12-05) |
| SGLang Ergo — not in main yet: open PR #54692 "core Day-0 support" | `sglang-pr54692/` (the PR's files) | `f6437e18` (JustinTong0323/sglang) |
| SGLang cookbook + CLI presets | `sglang-main/` | `58859cd8` (main 2026-12-06) |

File references below: `v/` = `ref/vllm/vllm/`, `vr` = `ref/vllm/recipes/models/Amazon-FMR/Ergo.yaml`,
`vc/` = `ref/vllm/csrc/`, `tf:` = `ref/transformers/src/transformers/models/ergo/modeling_ergo.py`,
`sg/` = `ref/sglang-pr54692/python/sglang/`, `ck` = `ref/sglang-main/docs/cookbook/autoregressive/Amazon/Ergo.mdx`.
Numerics follow vLLM (the official day-0 serving code whose comments name "the reference"); tf and SGLang are the
cross-check, their differences at the end. GB10 is SM 12.1: the vLLM paths quoted are the ones it takes there
(e.g. the router GEMM falls to cuBLAS, `v/model_executor/layers/fused_moe/router/gate_linear.py:146-163, 378-383`).

## Shapes

| | |
|---|---|
| hidden H | 8192; residual stream **fp32** (`v/models/ergo/nvidia/model.py:5-6, 153`; `tf:` docs "kept in float32") |
| layers | 64. **Full (global) attention: 3, 7, 11, …, 63** (`(i+1) % 4 == 0`, `v/models/ergo/configs.py:68-69`; 16 layers). Sliding window 512: the other 48 |
| attention | 64 q / 8 KV heads × 128 (GQA 8:1), fused `wqkv` 8192 → 10240 (q 8192 · k 1024 · v 1024), `wo` 8192 → 8192, q/k RMSNorm per head [128] |
| position | **sliding layers: RoPE, GPT-J interleaved, θ 1e6, full 128 dims; global layers: none (NoPE)** (`v/models/ergo/nvidia/attention.py:3-4, 56-70`) |
| softmax scale | 128^-½ on every layer; `global_attention_scale` = null → no extra factor (`attention.py:71-73`) |
| dense FFN | layer 0 only: relu² 8192 → 32768 → 8192, no output norm |
| MoE | layers 1–63: 256 routed experts, top 8, relu² (non-gated) 8192 → 4096 → 8192, **per-expert output RMSNorm** (scale [256, 8192] fp32); 1 shared expert relu² 8192 → 8192 → 8192 + its own output RMSNorm |
| router | `gate_kernel` bf16 [8192 in, 256 out], `router_bias` fp32 [256], sigmoid, routed scaling 2.8284271247461903 (√8) |
| norms | RMSNorm eps **1e-12** everywhere (all weights fp32): attention_norm, post_attention_norm, ffn_norm, post_ffn_norm, q/k norm, expert / shared output norms, final norm |
| residual gates | `post_attention_residual.scale`, `post_ffn_residual.scale` [8192] fp32 |
| vocab | 262,144 (no padding); `tok_embeddings` **F32** [262144, 8192]; `output` bf16 [262144, 8192] in the official checkpoints (EXL3 6-bit in ours); untied; no logit softcap |
| eos | generation_config `[1 <eos>, 248 <ctrl100>]`; bos 2 never added (`v/tokenizers/ergo.py:155`); pad 0 |
| sampling defaults | T 1.0, top_p 0.99 (generation_config, model card); max output 131,072; context 1,048,576 |
| official checkpoint dtypes (shard headers) | wqkv / wo / shared up·down / gate_kernel / output **bf16**; experts MXFP4 (`up_proj` U8 [256, 4096, 4096] + `_scale`); every norm, gate scale, router_bias, expert norm scale, embedding **fp32** |

Primitives (fp32 math, one rounding where written `bf16(…)`):

```
RMS_w(x)   = x · rsqrt(Σx²/n + 1e-12) · w              # fp32 x, fp32 w (vLLM Triton: x·rstd·w)
lin(x, W)  = bf16 × bf16 → fp32 accumulate → bf16       # every projection unless noted
relu²(u)   = bf16( max(fp32(u), 0)² )                    # vc/activation_kernels.cu:1393-1398 (from a bf16 u)
```

## Embedding

```
r_0 = E[tok]                         # fp32 row, no scale (v/.../model.py:123-128, 153: VocabParallelEmbedding fp32)
x   = bf16( RMS_{attention_norm[0]}(r_0) )               # model.py:154
```

## One layer i (`v/models/ergo/nvidia/model.py:78-112`)

```
# attention half
qkv  = lin(x, wqkv)                                      # [T, 10240]
q_h  = bf16( rope_i( RMS_{q_norm}(fp32 q_h) ) )          # per head over 128; ONE rounding after rope
k_h  = bf16( rope_i( RMS_{k_norm}(fp32 k_h) ) )          # (vc/fused_qknorm_rope_kernel.cu:202-235, 252-275, 300-312)
v    = qkv[v]                                            # no norm
o    = Attn(q, K, V)                                     # scale 128^-½; local: keys p-511…p; global: keys 0…p
a    = lin(o, wo)                                        # TP: partial → all-reduce
# boundary (one kernel: v/models/ergo/nvidia/ops/norm.py:12-54, 104-126)
n    = RMS_{post_attention_norm}(fp32 a)                 # fp32, NOT rounded
r    = c_b ⊙ n + c_r ⊙ r                                 # fp32 residual
y    = bf16( RMS_{ffn_norm}(r) )
# FFN half
f    = Dense(y) (i = 0)  |  MoE(y) → (routed, s)  (i ≥ 1)
if MoE:  f = bf16( routed + bf16( RMS_{shared_expert_output_norm}(fp32 s) ) )   # ops/norm.py:34-39
n    = RMS_{post_ffn_norm}(fp32 f)                       # fp32
r    = c_b' ⊙ n + c_r' ⊙ r
x    = bf16( RMS_{attention_norm[i+1]}(r) )              # the last layer: RMS_{norm} → the head's input
```

### Attention details

- **RoPE (sliding layers only)**: pairs (2j, 2j+1), j = 0…63, `inv_freq_j = 1 / 1e6^(2j/128)` (fp32),
  `x'_{2j} = x_{2j}·cos − x_{2j+1}·sin`, `x'_{2j+1} = x_{2j}·sin + x_{2j+1}·cos`, angle `pos · inv_freq_j`, in fp32 after
  the q/k norm (`attention.py:56-70` `is_neox_style=False`, `dtype=float32`; kernel `:252-275`). vLLM computes the angle
  in fp32 (`v/model_executor/layers/rotary_embedding/base.py:81-104`); tf computes it in **fp64** and rounds cos/sin to
  fp32 ("float32 angles lose their phase at the positions a long context reaches", `tf:108-118`). At 1M positions the
  fp32 angle is off by up to ~0.03 rad for j = 0. **We take the exact angle (fp64 → fp32 cos/sin table)**: same
  function, fewer rounding errors; it differs from vLLM's table only in the last bits at large positions.
- **Global layers**: no position encoding at all; the kernel runs the norm only (`attention.py:68-70`, `:100-102`).
- **Sliding window = 512 keys including the current one**: query at p sees p−511 … p ("vLLM's window counts the
  current token", `attention.py:81-84`; SGLang passes 511 in its own convention, `sg/srt/models/ergo.py:256`; tf
  `sliding_window` 512). The draft-verify rows of one step each see their own window (positions p+j−511 … p+j).
- Attention is plain causal GQA: fp32 logits × scale, fp32 softmax, P·V, bf16 output; no sink, no bias, no softcap.

### Residual gate (`v/models/ergo/nvidia/norm.py:18-41`)

```
σ   = sigmoid(s)                          # s = post_*_residual.scale, fp32 [8192]
c_b = σ
c_r = sqrt(1 − σ²)                 if s < 1
      σ · sqrt(2e^{−s} + e^{−2s})  else    # the same value without the cancellation
```
Computed once at load in fp32 (SGLang the same, `sg/srt/models/ergo.py:496-508`; tf writes
`sqrt(1+σ)·exp(−½ softplus(s))` per call, `tf:417-428` — the same function). The residual stays fp32 through all 64
layers; it is rounded only where a projection reads it.

### MoE (layers 1–63; `v/models/ergo/nvidia/moe.py:97-312`)

Router (`moe.py:133-166`):
```
ℓ    = y · gate_kernel                    # bf16 × bf16 → fp32, NOT rounded (GateLinear out_dtype fp32; on GB10
                                          #  torch.mm(..., out_dtype=fp32), gate_linear.py:378-383)
s_e  = 1 / (1 + exp(−ℓ_e))                # fp32 (__expf), NaN/Inf → 0 (vc/moe/topk_softmax_kernels.cu:560-579)
pick = top-8 of (s_e + router_bias_e)     # bias for the choice only; ties → the lower expert index
                                          #  (topk_softmax_kernels.cu:608-626, 650-675); slots in pick order
w_k  = s_k · (fp32(2.8284271247461903) / Σ_k s_k)   # weights from the UNBIASED sigmoid, renormalised over the 8,
                                          #  × √8; sum in slot order, one fp32 division (topk_softmax_kernels.cu:716-728)
```
(`renormalize=True`, `scoring_func="sigmoid"`, `e_score_correction_bias=router_bias`,
`routed_scale_mode=ROUTER` = the factor goes into the weights.) The weights stay fp32 (tf rounds them to bf16,
`tf:392` — below).

Routed experts (`activation="relu2_no_mul"`, non-gated):
```
u_e  = lin(y, up_e)                       # [4096]
h_e  = relu²(u_e)                         # bf16
o_e  = lin(h_e, down_e)                   # [8192] bf16, NOT weighted (the weight comes after the norm)
```
Finalize (`moe.py:265-290` → `v/model_executor/layers/fused_moe/post_expert_norm.py:72-136`, `round_routes=True`):
```
z_k     = bf16( RMS_{expert_output_norm[e_k]}(fp32 o_{e_k}) )   # per route, full 8192 row, rounded
routed  = bf16( Σ_{k in slot order} fp32(z_k) · w_k )            # fp32 sum
```
Shared expert (`moe.py:214-231, 292-296`): `s = lin(relu²(lin(y, shared_up)), shared_down)` (bf16, 8192 → 8192 →
8192); its output norm is applied in the boundary kernel after any all-reduce (whole row): `bf16(RMS_g(fp32 s))`,
then `f = bf16(routed + that)`.

Parallel layouts in the official stacks: vLLM EP (TP = EP) masks non-local routes in the finalize and all-reduces
each rank's bf16 partial; the shared expert is TP-split and all-reduced (`reduce_results`, `moe.py:222-229`). With
TP-split experts vLLM instead packs the 8 partial route rows + the shared partial into one all-reduce
(`v/models/ergo/nvidia/ops/moe.py`) because the per-expert norm needs whole rows. SGLang requires EP = TP
(`sg/srt/models/ergo.py:335-337`) and can TP-split the shared expert (`--enable-shared-experts-attn-tp`). **Ours**:
every expert split by its output features (up 1,024, down 2,048 columns a rank, down over its whole input); the up
outputs all-gathered, each pair's Σy² partial all-reduced in fp32 (rank order), the 8 routed slots summed in fp32 in
slot order and rounded once as the official finalize, the shared expert the same way, the MoE output all-gathered —
the same values, our fixed orders, and no rank waits for the one whose experts were hit most (as under EP).

### Dense layer 0 (`moe.py:64-94`)

`f = lin(relu²(lin(y, up)), down)` (8192 → 32768 → 8192), no output norm; then the boundary as above.

## Final norm and logits

```
h      = bf16( RMS_{norm}(r_64) )         # the last boundary's "next norm" (model.py:160-164)
logits = h · output                       # bf16 × bf16 → fp32 accumulate, fp32 logits, no softcap
```
("The reference serves logits from a bf16 x bf16 GEMM accumulated into fp32", `v/models/ergo/configs.py:64-65`;
`tf:355-374, 622`; SGLang `--enable-fp32-lm-head`.) Ours: the EXL3-6 head decoded, bf16 activations, fp32 out.

## Where the official code rounds (vLLM)

| value | dtype |
|---|---|
| embedding row, residual r, post-norm outputs n, gate coefficients, router logits / scores / weights, fp32 sums | fp32 |
| projection inputs x, y (after the input / ffn / final norm) | bf16 (one rounding of the fp32 norm) |
| qkv, q/k after norm+rope (one rounding), attention output, wo / down outputs, relu² outputs | bf16 |
| each normed expert route z_k; the routed sum; the normed shared output; routed + shared | bf16 |
| all-reduces | bf16 operands (NCCL); ours: fp32 rank-order sum of the bf16 partials, one rounding |
| logits | fp32 |

## KV cache (official serving)

- vLLM recipe: FP8 e4m3 (scale 1.0) on the 16 global layers **and the 5 draft layers; the 48 sliding layers stay
  bf16**; queries stay bf16 ("FP8 queries lower DSpark acceptance") (`vr:133-134, 152`, `--kv-cache-dtype fp8
  --kv-cache-dtype-skip-layers sliding_window`). Default (no flag) = bf16.
- SGLang: `--kv-cache-dtype fp8_e4m3` overlay (`ck:398`, "validate accuracy before production"); the draft KV is forced
  to bf16 ("Draft context-projection values exceed FP8 E4M3 range", `sg/srt/arg_groups/model_overrides/ergo.py:55-58`).
- Ours: FP8 KV in our common form on the 16 full layers, the sliding rings bf16 (as vLLM's recipe). A 1M-token request: 16 layers × 2 KV heads × 256 B a rank = 8 KiB/token/rank.

## Strict thinking (a sampling rule of the official servers — not in the chat side)

While a reply reasons (the prompt ended with `<ctrl1>` and no `<ctrl2>` has been sampled yet), **every special id but
`<ctrl2>` is masked to −inf, and `<ctrl2>` itself is masked for the first reasoning token** (no empty block). On by
default in both servers: vLLM `ErgoStrictThinkingLogitsProcessor` (`v/models/ergo/strict_thinking.py:5-7, 76-101`;
recipe "Strict thinking is always on for Ergo", `vr:49`), SGLang `enable_strict_thinking` default on
(`sg/srt/arg_groups/model_overrides/ergo.py:27-40`). Special ids = SentencePiece CONTROL + UNKNOWN pieces: 0–3, 7–105,
247, 248 (`v/tokenizers/ergo.py:71-76`); `<eos>` 1 and `<ctrl100>` 248 are among them, so a reasoning reply cannot end
before closing its block. Draft rows: the mask follows the row's own prefix (a draft `<ctrl2>` earlier in the same
verify step closes it for the rows after, `strict_thinking.py:93-96`). It changes which tokens can be chosen, so it is
part of the model's served behaviour: the sampler needs a per-row "reasoning open" mask (common scheduler/sampler hook —
main's call). Draft rounds stay lossless if the same mask is applied to the target rows (the drafter may propose a
masked token; the target then rejects it).

## SM100-only in the official stacks (we write these for sm_121)

- MoE: DeepGEMM / MegaMoE (`--moe-backend deep_gemm_mega_moe`), TRTLLM-Gen MXFP4, FlashInfer MXFP4, Prims-TS — SM100+
  (`ck:419`; SGLang refuses MXFP4 off SM100, `model_overrides/ergo.py:44-45`). Marlin (vLLM, also Hopper) and Triton
  BF16 are the generic paths. None reads EXL3: our expert kernels are ours anyway (common `expert/fmt_exl3`).
- Attention: trtllm-gen decode (`use_trtllm_attention`), FlashInfer FP8-KV paths, FA4 draft decode — Blackwell DC.
- Router low-M GEMM tiers (cuteDSL ll_bf16, bf16x3) are SM90 / SM100 only; GB10 takes cuBLAS bf16→fp32.
- The Triton kernels (boundary `residual_norm`, `post_expert_finalize`, `pack_routes`) and `fused_qk_norm_rope` run
  anywhere: their arithmetic is what we port.

## Approximations and options

Nothing in the official default changes a selection: exact sigmoid top-8 with the bias, no grouped / approximate
routing, no dropped experts. Options off by default: adaptive verification (verify length from the confidence head —
lossless, off in the recipe "Fixed K", `vr:53`), DSpark top-k drafting (`dspark_draft_topk`, draft-only), FLy
rejection (lossy; never used), synthetic acceptance (benchmarking). FP8 KV is an official option (above). The official
MXFP4/MXFP8 expert paths round expert **activations** to MXFP8 ("the reference runs its MXFP8 and MXFP4 experts on
MXFP8 activations", `moe.py:161-163`) — part of those weight formats, not of the model; our EXL3 experts are A16.
Not official, ours: the `server.prefill_8bit` / `prefill_attn_fp8` settings (on by default in this engine) read prompt
chunks with 8-bit operands — lossy for the prompt's numbers only, measured as KL (README "8-bit prompt chunks",
`docs/design.md`); the answer's tokens are A16.
Transcendentals (`__expf` sigmoid, `rsqrt`) are evaluation choices; ours are free within our fixed order.

## Where vLLM, transformers and SGLang differ

All differences are rounding places; the structure agrees. We follow vLLM unless noted.
- Router weights: tf rounds `w_k` to bf16 before the sum and adds 1e-20 to the denominator (`tf:391-392`); vLLM and
  SGLang keep fp32. tf's `topk(sorted=False)` has no tie rule; vLLM breaks ties to the lower index.
- Router logits: SGLang `F.linear(x.float(), W.float())` (`sg/srt/models/ergo.py:426`) = the same products, its own
  sum order.
- q/k: tf rounds the norm output to bf16 and again after rope (`tf:237-243`, `:147-154`); vLLM rounds once.
- RoPE angle: vLLM fp32, tf fp64 (we take fp64, above). SGLang's rope cache dtype not checked (its `get_rope` default).
- Routed combine: tf sums `z_k · w_k` with `.sum(1)` then rounds (`tf:346-349`), the same rounding places as vLLM.
- Draft taps: vLLM captures the residual entering layer L+1 (`model.py:156-159` with ids +1), SGLang the residual
  after layer L (`sg/srt/models/ergo.py:91-93`): the same tensor.

## Techniques to take (target)

| technique | source | lossless? | expected gain (estimate unless marked) | take |
|---|---|---|---|---|
| DSpark, 8 drafts a round (anchor-first block + Markov chain) | card → recipes; `vr:51-57`; `ck:73, 404` | yes | the decode multiplier: vLLM smoke AL 4.8–4.9 accepted/step at T 1 on GB300 (their number) | yes |
| Probabilistic drafts + block verification | `vr:56` `draft_sample_method probabilistic`, `rejection_sample_method block`; `v/v1/worker/gpu/spec_decode/rejection_sampler_utils.py:653-680, 772` | yes | higher acceptance at T 1 than greedy drafts; ours: P16 block_verify, drafts drawn from the drafter's distribution | yes |
| Draft length by concurrency | SGLang Pareto table `ck:285-389`: block 7 at c 1, 6 at c 8, 4–6 at c 16–64; 3 on 2× DGX Station (`ck:73, 407`); vLLM fixed 8, adaptive +4–13 % only at c 32–128, slower at c 1 (`vr:53`) | yes | c1: full 8 (7); c4: shorter by rule — our P684 / P805 / P803 / P804 (DSpark confidence head exists: `conf` usable) | yes: P803 gate 0.2 (measured on the four nodes) + P804; P805 and P684 off |
| Strict thinking mask | `v/models/ergo/strict_thinking.py`; `sg/srt/arg_groups/model_overrides/ergo.py:27-40` | it IS the behaviour | none (correctness: no stray control tokens, no empty reasoning) | yes (P807, a sampler hook) |
| One boundary kernel: shared add + post-norm + gated residual + next norm (fold into the AR receive) | `v/models/ergo/nvidia/ops/norm.py:12-54`; `sg/kernels/ops/layernorm/ergo_norm_residual.py` | yes | 128 boundaries a step: ~3 launches + 2 re-reads of [rows, 8192] fp32 saved each, est. 0.3–0.6 ms/step | yes |
| Per-expert norm + weighted sum in the down-projection epilogue (no route rows written) | `post_expert_norm.py:72-136`; SGLang `expert_rmsnorm_weighted_sum` (`sg/kernels/ops/moe/ep_moe_kernels.py:1390-1449`); MegaMoE fuses it | yes (same rounding places) | decode small (8 × 16 KiB rows/token); prefill: avoids T×8×8192 bf16 round-trip, est. 5–10 % of MoE prefill | yes |
| q/k norm + interleaved RoPE (+ FP8 KV write) in one launch | `vc/fused_qknorm_rope_kernel.cu`; SGLang `SGLANG_ERGO_FUSE_QK_NORM_ROPE_KV` (CLI presets) | yes | 1 launch / layer instead of 3, est. 0.1–0.2 ms/step | yes |
| Router GEMM + sigmoid/bias top-8 in one launch | vLLM topk kernel; ours P757 route_side (beside the shared expert) | yes | est. 0.1–0.2 ms/step | yes |
| EP routed experts, TP-split shared expert | SGLang EP = TP (`sg/srt/models/ergo.py:335-337`), `--enable-shared-experts-attn-tp`; vLLM EP | yes | fixes the layout (per-expert norm needs whole rows) | no: the output-feature split instead (no wait for the busiest rank: 15–28 ms a verify step under EP, measured) |
| Sliding layers' KV in bf16, global + draft in FP8 | `vr:133-134, 152` | official option | sliding ring is ~25 MiB/slot/rank in bf16 (48 × ~528 rows × 1 KiB) vs ~13 in FP8: memory-free | yes (the full layers FP8, the sliding rings bf16) |
| Batch-sharded sampling (each rank samples its own requests, no fp32 full-vocab gather) | `vr` `--enable-batch-sharded-sampling`; `v/v1/worker/gpu/spec_decode/dspark/speculator.py:25-27, 364+` | yes | at TP4 the vocab is split 4 ways; ours P19's top-64 records cover the gather | via P19 |
| Prefill SP residual + GEMM/collective fusion | `vr:153` (`VLLM_ERGO_SP_FUSED_ALL_GATHER_MIN_ROWS`, `VLLM_ENABLE_GEMM_RS`) | yes | ours: P261 lane SP, P673 kWhole | yes (common) |
| Draft KV bf16 (SGLang) vs FP8 scale 1.0 (vLLM) | `model_overrides/ergo.py:55-58`; `vr:152` | draft-only | — | K e4m3 (unit scale), V bf16 (the context V reaches 1e4–8e4, beyond e4m3) |
| Drafter matrices 4-bit | ours (`tools/draft_q4.py`: every matrix NVFP4, `markov_w1` / `markov_w2` included; no lm_head of its own: the base logits through the target's head) | draft-only | the drafter's reads ÷4 | yes |

## DSpark drafter (`Amazon-FMR/Ergo-dspark`)

### Shapes (draft)

| | |
|---|---|
| model | `DSparkDraftModel`, `model_type qwen3` → vLLM `Qwen3DSparkForCausalLM` (`v/model_executor/models/qwen3_dspark.py:234-319`) on the DFlash Qwen3 backbone (`qwen3_dflash.py`); bf16, 3.24 B |
| layers | 5 Qwen3 decoder layers, all `sliding_attention`, window **32768** (vLLM: incl. the current key) |
| attention | 64 q / 8 KV × 128, q/k RMSNorm per head (eps 1e-12), **RoPE NeoX (rotate-half), θ 1e6** (`is_neox_style` default True, `qwen3_dflash.py:360-365`), scale 128^-½, **causal** (all-sliding layers → causal, `qwen3_dflash.py:88-98`; SGLang the same default, `sg/srt/models/dflash.py:335-366`) |
| MLP | SwiGLU (silu), inter 16384 |
| features | `fc` [8192 ← 40960] (5 taps × 8192), `hidden_norm` [8192]; final `norm` [8192] |
| block | `block_size 8` → **8 drafts a round, anchor-first** (`sample_from_anchor` default True, `v/v1/worker/gpu/spec_decode/dspark/config.py:126-134, 197-202`); verify = 9 rows (last + 8; `ck:404`) |
| mask | `mask_token_id 4` (`<mask>`): mask rows embed the **target's** embedding row 4 (fp32 → bf16) |
| Markov | `vanilla`, rank 256: `markov_w1` [262144, 256] (embedding), `markov_w2` [262144, 256] (projection) |
| confidence | `confidence_head.proj` [1, 8448] = hidden 8192 + markov 256, with bias, fp32 (`confidence_head_with_markov`) |
| shared with target | embedding (fp32 rows cast to bf16) and lm_head (`v/v1/worker/gpu/spec_decode/dspark/utils.py:143-153`; `qwen3_dflash.py:545-552`) |

### 1 Target features (taps)

`dflash_config.target_layer_ids` = [1, 16, 31, 46, 61]. **Tap L = the residual stream after target layer L (after its
post-FFN residual gate, before any norm), fp32 rounded to bf16.** vLLM adds 1 to the ids (`v/v1/worker/gpu/spec_decode/
eagle/eagle3_utils.py:57-61`) and captures `residual.to(bf16)` at the entry of layer L+1 (`v/models/ergo/nvidia/
model.py:156-159`); SGLang captures `res.to(bf16)` right after layer L (`sg/srt/models/ergo.py:91-93`). Every target
row (prompt chunks and verify rows) produces its 5 taps; concatenated in id order → [T, 40960].

### 2 Context K/V (every committed target row r, every draft layer l)

```
c      = RMS_{hidden_norm}( fc · [tap1; tap16; tap31; tap46; tap61] )   # fc bf16 GEMM → bf16; norm → bf16
                                                    # (qwen3_dflash.py:982-1003 combine; :685-693 hidden_norm)
k, v   = c · W_k^l, c · W_v^l                       # the layer's own k / v projections (the K/V rows of qkv_proj)
k      = rope_neox( RMS_{k_norm^l}(k per head), pos r )   # norm, then RoPE at the row's position (:800-803)
→ written into draft layer l's KV cache at position r     # V: no norm
```
The draft never reads the target's KV cache: its attention runs over these context rows (its own cache, 5 layers) plus
the block rows. `precompute_and_store_context_kv`, `qwen3_dflash.py:695-829` (one fused GEMM over the 5 layers' K/V
weights). SGLang:
`project_target_hidden` = `hidden_norm(fc(target_hidden))` (`sg/srt/models/dflash.py:1374-1400`).

### 3 Block (anchor-first)

```
rows j = 0..7 at positions p+j, p = the position of the anchor (the last sampled token, not yet through the target)
x_0    = bf16(E[anchor])          x_1..7 = bf16(E[4])             # target fp32 embedding, cast
row j predicts the token at p+j+1  → d_1 … d_8                   # sample_pos = query_pos + 1
```
(`v/v1/worker/gpu/spec_decode/dspark/speculator.py:9-20`: "each request emits exactly N query tokens (anchor + N−1
noise) … the anchor predicts the first draft token"; prepare kernel `dflash/speculator.py:985-1050`.) The block is
anchor-first, not a fill-in layout.

### 4 Layer (plain Qwen3 pre-norm, 5×; `qwen3_dflash.py:303-330, 399-420, 832-845`)

```
h   = RMS_in(x)                       (layers > 0: fused add + norm with the residual)
q,k,v = h · [Wq;Wk;Wv];  q,k = rope_neox(RMS_{q|k_norm}(per head), pos)
write block k, v at p…p+7 into the same cache as the context rows
o   = causal attention: row j sees the context rows in its window (positions ≥ p+j−32767) and block rows 0…j
x  += o · Wo;  x += down(silu(gate(RMS_post(x))) · up(RMS_post(x)))
H   = RMS_norm(x)                     # the row's hidden
```

### 5 Logits, Markov chain, confidence (`speculator.py:250-362`, `qwen3_dspark.py:47-94, 165-190, 293-319`)

```
base_j = H_j · lm_head                  # the target's head, all 8 rows at once (draft vocab = 262144)
prev_0 = anchor
for j = 1..8:                           # sequential
    m_j    = markov_w1[prev_{j-1}]      # [256]
    z_j    = base_j + m_j · markov_w2ᵀ  # [V] bias, rounded to the logits dtype (speculator.py:330-341)
    d_j    = greedy: argmax z_j | probabilistic: Gumbel draw from softmax(z_j / T), keyed by (seed, pos−1),
             the pre-temperature logits kept as q (speculator.py:182-233)
    prev_j = d_j
conf_j = sigmoid( proj([H_j ; m_j]) + b )   # fp32; used only with adaptive verification (speculator.py:168-175, 351-362)
```
The Markov head is a vanilla low-rank bigram bias (no RNN state): `_markov_step` returns `markov_embed(prev)` and
no state (`speculator.py:235-248`).

### 6 Draft KV and rollback

All 5 layers are sliding (32768): a ring of ≥ 32768 + 8 rows per layer per slot (or the 1M positional pool clipped to
the window). Every position is written by the context write of its target row and, before that, by the block of the
round that drafted it; a rejected row is rewritten by the next round's block / context write before any query reads
it — the same no-rollback argument as the target's sliding rings. Per KV head 128 × 2 × bf16: 8 KV heads / 4 ranks →
2 heads a rank → 5 layers × 1 KiB = 5 KiB/token/rank in bf16 over the 32768 window = 160 MiB per slot per rank (bf16).

## Draft sampling and the accept rule

- Official recipe: probabilistic drafts (Gumbel, temperature only on the draft) + **block verification** (Sun et al.
  2024; `rejection_sampler.py:165-189`, kernel `rejection_sampler_utils.py:653-680`, residual `:979-1010`) — lossless:
  the output distribution is the target's (the sampled token sequence can differ from token-wise speculative sampling).
- Target p: penalties, temperature, top-k / top-p / min-p (T 1.0, top_p 0.99 by default); greedy (T 0): accept while
  draft == target argmax, emit the argmax at the first mismatch (`rejection_sampler_utils.py:734`).
- Draft count fixed at 8 (`vr:53, 56`); adaptive verification (confidence head) is off by default and lossless.
- Ours: common `Spec::round` + P16 block_verify (exact integers) + probabilistic drafts (`server/model.py`
  `PROB_DRAFTS`); P803 (on: `decode.gate` 0.2) / P805 / P684 (off) for the verify length (the confidence head exists
  here); the strict-thinking mask must apply to the verify rows as above.

## Chat protocol (server/chat_model.py)

`<ctrl0>` 7 opens a turn after its label, `<ctrl1>` 8 / `<ctrl2>` 9 the reasoning block, `<ctrl3>` 10 / `<ctrl4>` 11 a
tool call (JSON `{"name","arguments"}`), `<ctrl100>` 248 ends a turn (= eos). The prompt is encoded segment by segment
as vLLM's `encode_ergo_messages` (`v/renderers/ergo.py:156-213`), identical to the checkpoint's `chat_template.jinja`
under Hugging Face for client text without control-looking strings (`engine/tests/chat_check.py`). Thinking off =
`<ctrl1><ctrl2>` at the end of the prompt (the template's `enable_thinking`, vLLM / SGLang `thinking`); the model card
has one reasoning effort ("Fixed reasoning effort"): thinking on or off, every effort name but none = on. Parser: vLLM
`v/parser/ergo.py:54-95` = SGLang `serving_ergo.py:438-606` (details in chat_model.py's docstring).
