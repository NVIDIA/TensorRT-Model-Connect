# Lumina-Image 2.0

The `lumina2` family builds the Gemma 2 text encoder, NextDiT denoiser, and
AutoencoderKL decoder as strongly typed TensorRT engines from
[unsloth/Lumina-Image-2.0](https://huggingface.co/unsloth/Lumina-Image-2.0),
in BF16 by default (`--precision fp32` keeps the FP32 engines).
The native runtime implements `text_to_image` for one RGB image on one GPU.

The build fixes the image dimensions and maximum text length. Each image
side must be a multiple of 16 up to 1024, with 1024 × 1024 and 256 tokens
as defaults. Inference supports `negative_prompt`, `num_steps`,
`guidance_scale`, `cfg_trunc_ratio`, and `seed`. User-provided initial latents
have shape `[1, 16, height / 8, width / 8]` and use FP32.

## Precision

BF16 is the default. The weights, matrix products, convolutions, attention and
hidden states are BF16; normalization statistics and the rotary embedding run
in FP32, as in the Diffusers and Transformers BF16 models. The engine inputs
and outputs stay FP32 in both precisions, so the runtime and the bundle layout
do not change.

TensorRT 11.5.0.63, 1024 × 1024, 30 steps, guidance 4 on the first quarter of
the steps (37 DiT calls and 2 text-encoder calls per image):

| Item | B200 FP32 | B200 BF16 | B300 FP32 | B300 BF16 |
|---|---|---|---|---|
| DiT call, ms | 541.6 | 30.7 (17.6x) | 465.1 | 29.3 (15.9x) |
| Text encoder / VAE decoder, ms | 23.6 / 179.2 | 2.4 / 60.7 | 20.3 / 172.5 | 2.1 / 57.7 |
| Request, ms | 20267 | 1203 (16.8x) | 17422 | 1148 (15.2x) |
| Bundle, GB | 20.9 | 10.4 | 20.9 | 10.4 |

Request time is the sum of the engine times (2 text-encoder calls, 37 DiT calls,
one VAE call), each the median of repeated CUDA-event timings.

Quality on 8 held-out prompts with matched initial latents, against the
Diffusers FP32 pipeline (RGB PSNR mean / min, LPIPS mean / max):

| Pipeline | PSNR, dB | LPIPS |
|---|---|---|
| TensorRT FP32 (B200) | 48.5 / 39.1 | 0.002 / 0.005 |
| TensorRT BF16 (B200) | 34.6 / 20.1 | 0.041 / 0.237 |
| TensorRT BF16 (B300) | 35.5 / 20.1 | 0.040 / 0.237 |
| Diffusers BF16 (B200) | 35.4 / 22.7 | 0.030 / 0.185 |

The BF16 engines stay at the distance of the Diffusers BF16 pipeline from FP32;
one prompt in both diverges to a different but valid image (PSNR 20 to 23 dB).
No engine output is non-finite. The `lumina-image-2.0-bf16` E2E case bounds the
PSNR against Diffusers FP32 at 30 dB (measured 35.0 dB on B200 and 35.1 dB on
B300); the FP32 case keeps its 32 dB bound.

## FP8 quantization

`--quantization fp8` (BF16 build) self-quantizes the NextDiT denoiser at build
time (`quantization.py`). FP8 weights are never stored. The default stays
`--quantization none`.

| Item | Value |
|---|---|
| Quantized (W8A8, per-tensor scales) | attention `to_q`, `to_k`, `to_v` and feed-forward `linear_1`, `linear_3`, `linear_2` of the 26 joint layers (156 linears) |
| Kept BF16 | attention output projections (TensorRT 11.5 cannot build an FP8 Quantize right after the fused attention); context-refiner blocks (text tokens only); noise-refiner blocks (no measurable speed); AdaLN modulation, embedders and final layer; Gemma 2 encoder; VAE |
| Graph | `input -> Quantize -> Dequantize(bf16) -> MatMul`, weight `FP8 constant -> Dequantize(bf16)` |
| Weight scale | `amax / 448` of the checkpoint weight, computed at build time |
| Activation scale | static, `max(abs(input)) / 448` (the ModelOpt `FP8_DEFAULT_CFG` max statistic) over 32 prompts x 30 steps x both guidance branches at 1024 × 1024 (`calibrate_fp8_scales.py`); stored in `fp8_activation_scales.json`, keyed by the model config and the first values of `x_embedder.bias` |
| Checks | another checkpoint, a missing or non-positive scale and other formats are refused; the loader accepts only FP32 checkpoint tensors |

The published `unsloth/Lumina-Image-2.0-FP8` checkpoint is not used: it stores
torchao `Float8Tensor` weights with per-row weight scales and dynamic per-token
activation scales, which TensorRT cannot consume. Its layer list (every DiT
linear except `x_embedder`, the first timestep linear and the final projection)
is the starting point of the recipe; the projections that cannot or need not be
FP8 here are left out (table above).

Results, TensorRT 11.5.0.63, 1024 × 1024, 30 steps, guidance 4 on the first
quarter of the steps:

| | B200 BF16 | B200 FP8 | B300 BF16 | B300 FP8 |
|---|---|---|---|---|
| DiT call, ms | 30.7 | 25.2 (1.22x) | 29.3 | 24.5 (1.20x) |
| Request, ms | 1203 | 999 (1.20x) | 1148 | 968 (1.19x) |
| DiT plan, GiB | 4.87 | 3.12 | 4.87 | 3.12 |
| Bundle, GB | 10.4 | 8.5 | 10.4 | 8.5 |

Quality on the 8 held-out prompts of the Precision section (identical on both
GPUs within 0.5 dB):

| Comparison | PSNR mean / min, dB | LPIPS mean / max |
|---|---|---|
| BF16 engine vs Diffusers FP32 | 34.6 / 20.1 | 0.041 / 0.237 |
| FP8 engine vs Diffusers FP32 | 31.5 / 19.6 | 0.051 / 0.251 |
| FP8 engine vs BF16 engine | 35.0 to 35.4 / 26.8 | 0.015 / 0.044 |

- Request time: the sum of the engine times (2 text-encoder calls, 37 DiT calls,
  one VAE call), each the median of repeated CUDA-event timings.
- The plan has 78 GEMM kernels with FP8 inputs (one fused q/k/v, one fused
  `linear_1`/`linear_3` and `linear_2` per layer). No non-finite output.
- Smaller sets measured on B200 (DiT speed, LPIPS vs Diffusers FP32):
  `linear_1`/`linear_3` only 1.09x, 0.043; plus q/k/v 1.12x, 0.049; adding the
  noise-refiner blocks gives no further speed.

The premerge case `lumina-image-2.0-fp8` checks the native FP8 bundle against
Diffusers FP32 (PSNR >= 30 dB, measured 33.4 dB on B200 and B300). FP8 builds
with all activation scales x0.1 and x0.3 fail it (7.9 and 8.7 dB).
