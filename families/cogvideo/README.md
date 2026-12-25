# CogVideoX (`cogvideo`)

Native TensorRT family for `CogVideoXPipeline` checkpoints such as `zai-org/CogVideoX-2b`.

## Supported Task and Precision

- Task: `text_to_video` (`trtmc::TextToVideo`, `trtmc generate-video`).
- Precision: `fp16` (default), `bf16`, `fp32`.
- Single-GPU (`tensor_parallel_size=1`, `context_parallel_size=1`).

## Architecture

Each bundle embeds:

- `text_encoder.plan`: T5-v1.1-XXL encoder with unmasked bidirectional relative-position attention (FP32 attention, GEGLU product, and `wo` down-projections).
- `transformer.plan`: `CogVideoXTransformer3DModel` 3D DiT with 3D sinusoidal positional embeddings, joint text-video attention with QK LayerNorm, and AdaLN-Zero modulation (batch 1; CFG runs unconditional and conditional passes sequentially). Every projection runs in the build precision; LayerNorm, AdaLN modulation, GELU-tanh and the residual stream run in FP32. In FP16 the attention output and feed-forward down projections use the weight times 1/32 and multiply their output by 32 in FP32, so outputs above the FP16 range reach the residual stream intact.
- `vae_decoder_init.plan` (and `vae_decoder_step.plan` when `latent_frames >= 4`): `AutoencoderKLCogVideoX` 3D causal decoder matching diffusers' temporal chunking and causal convolution cache carry-over.
- `tokenizer.json` and `runtime.json`: native T5 Unigram tokenizer (with added-token `lstrip`/`rstrip`) and `CogVideoXDDIMScheduler` parameters.
