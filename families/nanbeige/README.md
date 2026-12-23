# Nanbeige Family

Self-contained TensorRT-Model-Connect family for `NanbeigeForCausalLM` checkpoints
(`model_type="nanbeige"`), serving the `text_continuation` (`trtmc::TextContinuation`)
Task in BF16 on a single GPU.

## Architecture Summary

- Looped decoder-only Transformer (`num_loops` passes over `num_hidden_layers` physical decoder
  layers, producing `num_loops * num_hidden_layers` logical KV-cache layers).
- Physical layer weights (`input_layernorm`, `q/k/v/o_proj`, `post_attention_layernorm`,
  `gate/up/down_proj`) and final `model.norm` are instantiated once as TensorRT constants and
  reused across all loop passes.
- Supports explicit `head_dim` independent of `hidden_size // num_attention_heads` (for example,
  `Nanbeige4.3-3B` uses `hidden_size=3072`, `num_attention_heads=48`, `num_key_value_heads=8`,
  `head_dim=128`, `num_loops=2` over 22 physical layers / 44 KV-cache layers).
- Applies `model.norm` at the end of every loop when `skip_loop_final_norm=false` (default) or
  only after the final loop when `skip_loop_final_norm=true`.
- Each decoder layer uses pre-attention RMSNorm, GQA with RoPE (`1 / sqrt(head_dim)` scaling),
  SwiGLU MLP (`silu`), and in-place BF16 KV caches (`add_kv_cache_update`).
- Native C++ runtime implements `trtmc::internal::ITextContinuation`, in-place BF16 KV caches
  for all logical loop layers, and a native Metaspace-BPE tokenizer with byte fallback matching
  `tokenizer.json`.

## Bundle Trust Boundary

Serialized `.trtmc` bundles contain a TensorRT engine plan (`engine.plan`). Following the
repository's local-bundle trust boundary, callers must only load bundles built locally or
obtained through a trusted, authenticated channel before passing them to the runtime for
TensorRT engine deserialization.

## Quantization

`quantization` accepts `none` (default) and `fp8` (with `precision="bf16"`). FP8 quantizes the
BF16 checkpoint while the engine is built; FP8 weights are never stored.

- Source: the publisher FP8 checkpoint (`Nanbeige/Nanbeige4.3-3B-FP8`) uses 128x128 block weight
  scales with dynamic per-token activation scales, which TensorRT runs only as unfused weight-only
  GEMMs. So the FP8 path self-quantizes the BF16 checkpoint instead.
- Recipe: W8A8 on the MLP projections (`gate_proj`, `up_proj`, `down_proj`) of every physical
  layer and loop pass. Per-tensor weight scale `amax / 448` (floored at 2^-24), shared by both
  loop passes. Static per-tensor input scale per loop pass from max calibration (as ModelOpt
  `FP8_DEFAULT_CFG`). An input scale above 20 times the median of its kind stays BF16
  (`down_proj` of layers 1 and 21 in both passes). Attention projections, embedding and head stay
  BF16.
- Scales: `fp8_activation_scales.json` (key `nanbeige-h3072-l22-x2-i10752` plus the first 8
  values of the final norm weight, so other checkpoints of the same model config are refused).
  `calibrate_scales.py` regenerates it from 512 Nemotron post-training v1 conversations and
  cnn_dailymail articles (at most 1024 tokens each).
- FP8 builds use builder optimization level 3, detailed plan names and the fused gate/up (dual
  GEMM) kernel off.

Measured with TensorRT 11.5, batch 1, default 4096-token cache (request = 512-token prompt +
128 decode steps; decode at position 600):

| GPU | Decode (CUDA graph) BF16 / FP8 | Decode (eager) | 512-token prompt | Request | Engine |
|---|---|---|---|---|---|
| B200 | 5.11 / 4.22 ms (1.21x) | 5.56 / 4.70 ms (1.18x) | 51.0 / 45.2 ms (1.13x) | 785 / 668 ms (1.17x) | 7973 / 5958 MiB |
| B300 | 4.90 / 4.17 ms (1.18x) | 5.16 / 4.44 ms (1.16x) | 49.1 / 45.1 ms (1.09x) | 745 / 649 ms (1.15x) | 7970 / 5958 MiB |

Quality against Transformers BF16, teacher-forced on 37 held-out samples (6834 tokens):

| Engine | KL mean | Top-1 | Perplexity |
|---|---|---|---|
| BF16 | 0.0054 | 98.3% | 7.07 |
| FP8 (MLP) | 0.018 | 95.9% | 7.10 |
| FP8 (all seven projections, not used) | 0.040 | 94.7% | 7.11 |

In one B200 job, all seven projections in FP8 gave a 1.27x request (MLP only: 1.21x) but
double the KL, so the attention projections stay BF16. NVFP4 (block 16) on the MLP was
measured and is not used: decode is not faster than FP8 (0.98x to 0.99x) and the KL is 0.121
(6.8x FP8).

The FP8 E2E manifest (`nanbeige4.3-3b-fp8`) checks the answer, a 4.0-logit near-tie tolerance and
a teacher-forced KL bound of 0.04 (FP8: 0.012). Builds with every activation scale multiplied by
0.1 or 0.3 fail it (KL 1.68 and 0.22).
