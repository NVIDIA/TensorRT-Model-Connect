# Latent Consistency Model runtime

The family accepts prompts of at most 65,536 UTF-8 bytes. Both SDK and legacy entry points reject larger prompts before copying or tokenizing them, bounding preprocessing work while retaining the separate CLIP context-token limit. Oversized prompts are rejected without truncation.

Supplied initial latents must have the built profile size and contain only finite FP32 values. Empty latents request seeded noise generation.

## Precision

The text encoder, UNet and VAE decoder build in fp16 by default; `--precision fp32` keeps the
FP32 engines. The engine inputs and outputs stay FP32 in both.

```sh
trtmc build SimianLuo/LCM_Dreamshaper_v7 -o lcm.bundle --image-height 512 --image-width 512
```

fp16 needs no FP32 islands: no non-finite value appeared in any engine output over 16 held-out
Parti prompts at 1 and 4 steps on B200 and B300.

TensorRT 11.5, 512x512, batch 1, engines timed alone (median of 50 to 100 launches, CUDA
events), request time = text encoder + steps x UNet + VAE decoder:

| GPU | Precision | UNet call | 1-step request | 4-step request | Plans |
|---|---|---|---|---|---|
| B200 | FP32 | 30.27 ms | 72.6 ms | 163.4 ms | 5.1 GiB |
| B200 | fp16 | 4.18 ms | 7.7 ms | 20.2 ms | 1.9 GiB |
| B300 | FP32 | 29.12 ms | 69.9 ms | 157.3 ms | 5.1 GiB |
| B300 | fp16 | 3.94 ms | 7.6 ms | 19.4 ms | 1.9 GiB |

fp16 is 7.2x to 7.4x faster per UNet call and 8.1x faster per 4-step request.

Quality against the Diffusers FP32 pipeline (same initial latents and noise, guidance 8,
16 held-out Parti prompts, mean / worst prompt; B200 first, B300 in brackets):

| Steps | Precision | PSNR | LPIPS (AlexNet) |
|---|---|---|---|
| 1 | FP32 | 96.5 / 90.1 dB (96.5 / 90.1) | 0.000 |
| 1 | fp16 | 55.7 / 49.1 dB (54.9 / 49.0) | 0.0007 / 0.0017 (0.0008 / 0.0017) |
| 4 | FP32 | 88.6 / 80.7 dB (88.7 / 80.7) | 0.000 |
| 4 | fp16 | 48.4 / 38.0 dB (47.9 / 36.0) | 0.0024 / 0.011 (0.0030 / 0.016) |

## FP8 quantization

`--quantization fp8` (with the default fp16 precision) quantizes the UNet at build time; the
text encoder and VAE decoder stay fp16. No FP8 or NVFP4 checkpoint of this model exists on the
Hub, so the weights are self-quantized from the original checkpoint: the weight scale is
`amax / 448` per tensor, and the static per-tensor activation scales come from
`fp8_activation_scales.json`, calibrated once with `calibrate_fp8_scales.py` (max of the layer
input over 128 Parti prompts x 4 steps at 512x512, guidance 8). Only the LCM Dreamshaper v7 UNet
at 512x512 is calibrated; other sizes and models are refused.

```sh
trtmc build SimianLuo/LCM_Dreamshaper_v7 -o lcm-fp8.bundle --quantization fp8 \
  --image-height 512 --image-width 512
```

Recipe: the public ModelOpt / TensorRT UNet recipe, as in the `stable_diffusion` family. Every
Conv2d and Linear of the UNet is FP8 (220 layers) except `conv_in`, `conv_out`, `conv_shortcut`,
the second convolution of each resnet (`conv2`), `time_emb_proj` and the time embedding. Both
Dequantize layers output fp16. The attention score matmuls, norms, text encoder and VAE stay
fp16.

TensorRT 11.5, 512x512, batch 1, fp16 and FP8 plans built and timed in the same job per GPU
(median of 100 UNet launches, CUDA events); request = text encoder + steps x UNet + VAE decoder:

| GPU | UNet call fp16 | UNet call FP8 | 4-step request fp16 | 4-step request FP8 |
|---|---|---|---|---|
| B200 | 4.15 ms | 3.91 ms (1.06x) | 20.1 ms | 19.2 ms (1.05x) |
| B300 | 3.96 ms | 3.54 ms (1.12x) | 19.4 ms | 17.7 ms (1.10x) |

UNet plan: 1646 MiB fp16, 1073 MiB FP8 (-35%).

Quality: 16 held-out Parti prompts (not calibration prompts), fixed seeds, guidance 8, all three
engines from TensorRT; mean / worst prompt, B200 first, B300 in brackets. No engine output was
non-finite.

| Steps | LPIPS FP8 vs fp16 engine | PSNR vs Diffusers FP32, fp16 | PSNR vs Diffusers FP32, FP8 |
|---|---|---|---|
| 1 | 0.034 / 0.060 (0.037 / 0.067) | 56.0 dB (55.0) | 35.4 / 31.0 dB (35.1 / 30.9) |
| 4 | 0.085 / 0.138 (0.080 / 0.147) | 49.0 dB (46.4) | 28.8 / 23.5 dB (29.2 / 23.4) |

For comparison, the shipped SDXL-Turbo FP8 UNet of `stable_diffusion` has LPIPS 0.067 (1 step)
and 0.107 to 0.113 (4 steps) against its fp16 engine. NVFP4 was not tried: the FP8 gain is small
(1.05x to 1.10x per request), and on the larger SDXL-Turbo UNet NVFP4 added only 1.00x to 1.04x
over FP8 at 1.5x to 2.1x the FP8 LPIPS.
