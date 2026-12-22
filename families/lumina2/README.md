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
