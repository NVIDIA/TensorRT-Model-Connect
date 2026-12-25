# CogVideoX (`cogvideo`)

Native TensorRT family for `CogVideoXPipeline` checkpoints such as `zai-org/CogVideoX-2b`.

## Supported Task and Precision

- Task: `text_to_video` (`trtmc::TextToVideo`, `trtmc generate-video`).
- Precision: `fp16` (default), `bf16`, `fp32`.
- Quantization: `none` (default), `fp8` (see [Quantization](#quantization)).
- Single-GPU (`tensor_parallel_size=1`, `context_parallel_size=1`).

## Architecture

Each bundle embeds:

- `text_encoder.plan`: T5-v1.1-XXL encoder with unmasked bidirectional relative-position attention (FP32 attention, GEGLU product, and `wo` down-projections).
- `transformer.plan`: `CogVideoXTransformer3DModel` 3D DiT with 3D sinusoidal positional embeddings, joint text-video attention with QK LayerNorm, and AdaLN-Zero modulation (batch 1; CFG runs unconditional and conditional passes sequentially). Every projection runs in the build precision; LayerNorm, AdaLN modulation, GELU-tanh and the residual stream run in FP32. In FP16 the attention output and feed-forward down projections use the weight times 1/32 and multiply their output by 32 in FP32, so outputs above the FP16 range reach the residual stream intact.
- `vae_decoder_init.plan` (and `vae_decoder_step.plan` when `latent_frames >= 4`): `AutoencoderKLCogVideoX` 3D causal decoder matching diffusers' temporal chunking and causal convolution cache carry-over.
- `tokenizer.json` and `runtime.json`: native T5 Unigram tokenizer (with added-token `lstrip`/`rstrip`) and `CogVideoXDDIMScheduler` parameters.

## Quantization

`quantization="fp8"` (`trtmc build ... --quantization fp8`) quantizes the transformer while it is built. No ModelOpt FP8 or NVFP4 checkpoint of CogVideoX exists, so the build quantizes the original FP16 weights (per-tensor scale `amax / 448`) and uses static FP8 input scales stored in [`fp8_activation_scales.json`](fp8_activation_scales.json). The scales were calibrated once with [`calibrate_fp8_scales.py`](calibrate_fp8_scales.py): `max(abs(input)) / 448` over 16 prompts x 50 steps of the Diffusers FP16 pipeline at 49 frames, 480x720. Only `zai-org/CogVideoX-2b` has scales; another checkpoint raises.

- FP8: `attn1.to_q`, `to_k`, `to_v`, `ff.net.0.proj` and `ff.net.2` of all 30 blocks (150 GEMMs).
- Kept in the build precision: the attention output projections (TensorRT 11.5 cannot build an FP8 Quantize right after a fused attention), the AdaLN modulation, the embeddings, the output projection, the T5 text encoder and the VAE.

Measured with TensorRT 11.5.0.63, 49 frames at 480x720, guidance 6, against the FP16 bundle on the same GPU:

| | B200 | B300 |
|---|---|---|
| Transformer call, FP16 -> FP8 | 148.4 -> 128.1 ms (1.16x) | 132.0 -> 111.7 ms (1.18x) |
| 50-step request (native runtime), FP16 -> FP8 | 55.3 -> 52.4 s (1.06x) | 75.6 -> 72.0 s (1.05x) |
| Transformer plan / bundle | 3.23 -> 2.09 GiB / 15.24 -> 14.10 GiB | same |
| Video LPIPS / PSNR / SSIM, FP8 vs FP16 (8 prompts, 50 steps) | 0.112 / 24.0 dB / 0.874 | 0.120 / 23.6 dB / 0.873 |

The FP16 bundles of B200 and B300 already differ by LPIPS 0.073 (PSNR 26.4 dB) on the same prompts, and the FP16 bundle differs from the Diffusers FP16 pipeline by LPIPS 0.043 (B200) and 0.081 (B300). One FP8 transformer call is 2.1% (relative L2) away from Diffusers FP16 on real denoising inputs; the FP16 call is 0.2% to 0.3% away. No output is non-finite. NVFP4 is not offered.
