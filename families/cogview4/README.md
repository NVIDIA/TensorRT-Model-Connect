# CogView4 Model Family

Self-contained TensorRT-Model-Connect family for [zai-org/CogView4-6B](https://huggingface.co/zai-org/CogView4-6B) (`CogView4Pipeline`), implementing the `text_to_image` semantic Task (`trtmc::TextToImage`).

## Architecture

A CogView4 `text_to_image` bundle packs three TensorRT engines alongside the host GLM token embedding table and ByteLevel BPE tokenizer:

1. **`text_encoder.plan`** (`GlmModel`, layers `0 .. num_hidden_layers - 2`): causal GQA encoder (32 query heads, 2 KV heads, head dim 128, interleaved partial RoPE, RMSNorm, SwiGLU MLP) producing `hidden_states[-2]` over prompts tokenized with `[gMASK] <sop>` and left-padded with `pad_token_id` to a multiple of 16.
2. **`denoiser.plan`** (`CogView4Transformer2DModel`): 28-layer joint text-image DiT with 12-way AdaLN-Zero, QK LayerNorm, resolution-scaled 2D split-half RoPE on image patches, SDXL-style `(original_size, crop_coords, target_size)` conditioning, shared `gelu-approximate` MLP, and `FlowMatchEulerDiscreteScheduler` (linear dynamic time shift).
3. **`vae_decoder.plan`** (`AutoencoderKL` decoder, FP32): scales 16-channel latents by `1 / scaling_factor` and decodes RGB pixels.

Supported build precisions are `bf16` (default) and `fp32`.

## Runtime Config Fields

- `seed` (`int64`, default `0`): seed for Gaussian initial latents when `initial_latents` is empty.
- `num_steps` (`int64`, default `50`): FlowMatch Euler denoising steps in `[1, num_train_timesteps]`; an override must also produce strictly decreasing truncated timesteps and strictly decreasing float32 shifted sigmas or the scheduler rejects it.
- `cfg_scale` (`float64`, default `5.0`): classifier-free guidance scale (active when `> 1.0`).
- `negative_prompt` (`string`, default `""`): negative prompt encoded when `cfg_scale > 1.0`.
- `height`, `width` (`int64`): fixed output dimensions of the built bundle.
- `original_height`, `original_width` (`int64`, default bundle `height`, `width`): SDXL micro-conditioning original size.
- `crop_top`, `crop_left` (`int64`, default `0`, `0`): SDXL micro-conditioning top-left crop coordinates.

## FP8 quantization study (not shipped)

FP8 self-quantization of the denoiser linears was built and measured on
TensorRT 11.5 on B200 and B300. It is not shipped: one denoiser call is 1.43x
(B200) to 1.45x (B300) faster than bf16 and the bundle is 22% smaller, but the
final images move far more than the bf16 engine moves between two GPUs (LPIPS
0.20 against a GPU-to-GPU floor of 0.064, worst image 0.43). This section
records the recipe, the method and the numbers, so that the study does not
have to be repeated. The FP8 code was not merged; this family has no FP8 or
NVFP4 build. All numbers come from a local study.

### Summary and decision

| Item | bf16 (manifest) | FP8 | FP8 vs bf16 |
|---|---|---|---|
| Denoiser call, 1024 x 1024, B200 / B300 | 56.98 / 52.34 ms | 39.90 / 36.14 ms | 1.43x / 1.45x |
| Denoiser plan / bundle size | 15.26 / 36.59 GiB | 7.08 / 28.4 GiB | -54% / -22% |
| Velocity relative error vs bf16 engine, mean | 0 (1.7% vs diffusers) | 7.0% | 4x the bf16 error |
| Final image vs bf16 engine, LPIPS mean / max | 0.064 / 0.16 (B200 vs B300 floor) | 0.203 / 0.427 | 3.2x the floor |
| Final image vs bf16 engine, PSNR mean / min | 26.7 dB (floor) | 19.0 / 12.7 dB | -7.7 dB |
| Non-finite outputs | 0 | 0 | none |

Decision: do not ship FP8 or NVFP4 for CogView4.

- Speed: the denoiser linears are about 88% of one denoiser call, so FP8
  gives a real 1.4x on the denoiser. The text encoder and the VAE stay bf16
  and fp32.
- Quality: the error comes from activation quantization of the large
  activations of this DiT, is spread over all 28 blocks and all projection
  kinds, and is not removed by any of the variants below. The final images
  keep the layout but change details, color and texture well past the
  GPU-to-GPU floor.

### Recipe that was measured

No FP8 or NVFP4 checkpoint of CogView4-6B exists on the Hub, and no official
quantization config exists for it. The recipe follows the GLM-Image family
recipe (same model maker, same DiT layout): quantize the DiT linears, keep
normalization, AdaLN, RoPE and attention math in bf16.

| Choice | Decision |
|---|---|
| Quantized (140 projections) | `attn1.to_q`, `attn1.to_k`, `attn1.to_v`, `ff.net.0.proj`, `ff.net.2` of the 28 blocks |
| bf16 | `attn1.to_out.0` (an FP8 Quantize after fused attention fails to build on TensorRT 11.5), AdaLN, norms, attention, patch embedding, time and size embeddings, output projection, text encoder; VAE decoder in fp32 |
| Weight scale | per tensor, amax / 448, at build time |
| Activation scale | static, per tensor, max calibration with forward hooks on the diffusers `CogView4Pipeline` (bf16), 16 prompts at 1024 x 1024 and 512 x 512, 50 steps, guidance 5.0, all steps and both guidance branches |
| Graph | Quantize, Dequantize to bf16, MatMul (fused to FP8 GEMMs; 138 FP8 GEMM layers in the plan) |

The activations are large: the median q/k/v input amax is 34k and the largest
is 157k (block 19); the `ff.net.0.proj` input reaches 207k in block 27. A few
input channels hold the outliers in every block. The amax is about 100k in
steps 0 to 10 and only 2k to 4k in steps 25 to 49.

### Variants that were measured

Velocity error is the mean relative error of the denoiser output against the
bf16 engine on 10 captured inputs (2 prompts x steps 0, 10, 25, 40, 49).
LPIPS is against the bf16 engine on 8 held-out prompts (1024 x 1024, 50 steps,
guidance 5.0, B200).

| Variant | Denoiser call B200 / B300 | Velocity error | LPIPS |
|---|---|---|---|
| bf16 (default) | 56.98 / 52.34 ms | 0 | 0.064 (B200 vs B300 floor) |
| FP8, all 5 kinds (above) | 39.90 / 36.14 ms | 7.0% | 0.203 |
| FP8, feed-forward only | 44.55 / 40.43 ms | 6.6% | 0.167 |
| FP8, q/k/v only | 52.56 / 48.04 ms | 3.1% | 0.150 |
| FP8, q/k/v and `ff.net.0.proj` | 47.46 / - ms | 6.5% | 0.184 |
| FP8, block 27 feed-forward in bf16 | 40.21 / - ms | 7.0% | 0.200 |
| FP8, blocks 0 to 13 only / 14 to 27 only | - | 5.6% / 4.2% | - |
| FP8 weights, bf16 activations (weight only) | - | 3.0% | - |
| FP8, per-channel weight scales | - / 36.46 ms | 7.0% | - |
| FP8, SmoothQuant factors (alpha 0.5, powers of 2) | 41.64 / - ms | 6.5% | - |
| FP8, dynamic per-tensor activation scale | - / 61.6 ms | 6.5% | - |
| MXFP8 (block 32), q/k/v / `ff.net.0.proj` | - / 49.4, 48.55 ms | 2.7% / 5.5% | - |
| NVFP4 `ff.net.0.proj`, rest FP8 | 39.76 / 35.92 ms | 14.2% | 0.241 |

- Even FP8 on q/k/v alone (1.08x) is 2.3x the LPIPS floor. FP8 on half of
  the blocks, the worst block in bf16, per-channel weight scales and
  SmoothQuant factors do not bring the error down.
- A dynamic per-tensor scale does not help quality and is slower than bf16.
- MXFP8 keeps less error but gives little speed (1.06x to 1.08x per kind);
  MXFP8 on the `ff.net.2` input (GELU output) gives non-finite outputs on
  TensorRT 11.5.
- NVFP4 on `ff.net.0.proj` adds no speed over FP8 (1.00x) and raises LPIPS
  to 1.19x of FP8, so NVFP4 was not pursued further.

### Method

- Checkpoint: `zai-org/CogView4-6B`, revision
  `63a52b7f6dace7033380cd6da14d0915eab3e6b5`.
- TensorRT 11.5.0.63, bf16 builds at optimization level 3, denoiser profile
  for 1024 x 1024 with 128 text tokens; latency is the mean of one denoiser
  call with CUDA events after warm-up.
- Calibration prompts and the 8 held-out prompts do not overlap. Each image
  uses a fixed noise seed, the same for all variants.
- Noise floors: bf16 engine on B200 against B200 on B300 (LPIPS 0.064, PSNR
  26.7 dB, SSIM 0.934); bf16 engine against the diffusers pipeline (LPIPS
  0.069, PSNR 25.6 dB; velocity error 1.7%).

## Licensing

See `NOTICE` and `UNICODE_LICENSE.txt` in this directory for third-party notices, and the repository root `ASSET_LICENSES.md` for media asset licenses.
