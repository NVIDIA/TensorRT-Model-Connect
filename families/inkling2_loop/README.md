# `inkling2_loop` Model Family

TensorRT-Model-Connect native family for Thinking Machines' **Inkling 2 Loop**
vision-language checkpoints (`thinkingmachines/Inkling-2-Mini`,
`Inkling2LoopForConditionalGeneration`).

## Supported Tasks and Precisions

- **Tasks**: `images_text_to_text` (default), `text_continuation`
- **Precision**: `bf16` (native BF16 execution with on-demand TRT dequantization
  of NVFP4 and MXFP8 routed MoE experts matching Hugging Face Transformers)
- **Backend**: `trt`

## Architecture Overview

- **Vision encoder (`visual.plan`)**: 23-layer ViT (`hidden_size=1024`,
  16 heads, `patch_size=20`, `spatial_merge_size=2`) with bilinear-interpolated
  32x32 learned positional embeddings, prepended CLS token, axial 2D RoPE,
  LayerScale, and a 2-layer GELU patch merger projecting to `hidden_size=2304`.
- **Looped MoE decoder (`embed.plan`, `message_pass.plan`,
  `layer.{0..23}.attn.plan`, `layer.{0..23}.post.plan`, `expert_nvfp4.plan`,
  `expert_mxfp8.plan`, `head.plan`)**:
  - 24 physical layers executed across 48 effective decoder depth slots
    (`0..5`, three loop passes over `6..17`, `18..23`), with per-pass KV and
    short-convolution cache slots.
  - Block attention residuals (`n_layers_per_attn_res_block=6`) and cross-pass
    message gates (`loop_gate_rank=64`) over previous-pass loop block states.
  - Hybrid sliding (`window=1024`, static causal depthwise `k/v` sconv, scaled
    L2 clip) and full (`log_scaling`, dynamic causal depthwise `k/v` sconv)
    attention with relative position bias (`d_rel=16`, `rel_extent=1024`),
    per-token attention sinks, and sigmoid-gated output projections.
  - Sparse MoE (128 routed experts, top-8, FP32 sigmoid router with correction
    bias and `route_scale=8.0`, SoftcappedSwiGLU experts). Layers 0–19 keep
    compressed NVFP4 expert weights and layers 20–23 keep compressed MXFP8
    expert weights in bundle sections, dequantized inside TensorRT only for
    selected experts.
  - Unpadded LM head (`200058` tokens) with `30.0 * tanh(logits / 30.0)`
    softcapping.

## Build and Run

```bash
trtmc build thinkingmachines/Inkling-2-Mini -o inkling2-mini.bundle --precision bf16
trtmc run inkling2-mini.bundle --image photo.jpeg --prompt "What color is the car?" --max-new-tokens 16
```
