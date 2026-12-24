# Marigold IID Appearance v1-1

The [appearance checkpoint](https://huggingface.co/prs-eth/marigold-iid-appearance-v1-1) estimates albedo, roughness and metallicity from one RGB image. This family exposes the SDK's `trtmc::ImagesTextToImageEdit` Task. Pass one RGB image with an empty prompt and set `output` to `albedo` (default), `roughness` or `metallicity`. Albedo is sRGB. Material maps are linear values replicated across three RGB channels.

Build a bundle with TensorRT. The VAE encoder, the UNet and the VAE decoder compute in fp16 by default; `--precision fp32` keeps the FP32 engines. The engine inputs and outputs, the DDIM update and the empty-prompt CLIP condition stay FP32 in both cases. Both image sides default to 768 and can be set through the builder's image height and width parameters to multiples of 64 between 64 and 768. The request image must match the compiled dimensions. It can use UInt8 pixels or floats in [0, 1].

`num_steps` sets the deterministic DDIM schedule (1–50, default 4). Choose either `seed` to generate the starting noise or supply eight FP32 latent planes in the shape `[1, 8, height / 8, width / 8]` for exact replay. Each request evaluates one ensemble member.

The E2E test feeds the same PNG and replay latents to the SDK and the official Diffusers pipeline. The source photograph is listed in [ASSET_LICENSES.md](../../ASSET_LICENSES.md).

## Precision

fp16 is the default: the FP32 engines are 9x to 11x slower. TensorRT 11.5, batch 1, one request = VAE encoder + 4 UNet steps + one VAE decode, engines timed in the same job per GPU:

| GPU | Size | FP32 | fp16 | Speedup |
|---|---|---|---|---|
| B200 | 768x768 | 364.1 ms | 32.1 ms | 11.3x |
| B200 | 384x640 | 176.0 ms | 19.6 ms | 9.0x |
| B300 | 768x768 | 352.0 ms | 30.8 ms | 11.4x |
| B300 | 384x640 | 169.6 ms | 18.9 ms | 9.0x |

The UNet plan shrinks from 4.4 GiB to 1.6 GiB. Against the Diffusers FP32 pipeline with the same image and starting noise (16 held-out COCO photographs, 4 steps), the fp16 maps have a mean PSNR of 59.2 to 60.9 dB (worst image 51.8 dB) and LPIPS below 0.001 on both sizes (FP32 engines: 93.6 to 95.9 dB); no value is non-finite. For scale, two Diffusers FP32 runs of the same image with different starting noise differ by 21 to 25 dB.

## Quantization

`--precision fp16 --quantization fp8` quantizes the UNet at build time; the default stays `--quantization none`. No quantized Marigold checkpoint exists, so the build self-quantizes the original weights: one FP8 scale `amax / 448` per weight tensor, and static per-tensor activation scales from `fp8_activation_scales.json`. The scales were calibrated once with `calibrate_fp8_scales.py` (max of each layer input over 96 COCO photographs at the native 768 processing resolution, 1, 4 and 10 steps). The recipe is the UNet recipe of the stable_diffusion family (ModelOpt / TensorRT demo list): every Conv2d and Linear of the UNet is FP8 except `conv_in`, `conv_out`, `conv_shortcut`, the resnet `conv2` layers, the timestep embeddings and the cross-attention keys and values of the constant empty prompt (188 FP8 layers). The VAE stays fp16.

TensorRT 11.5, same request and timing as above:

| GPU | Size | fp16 request | FP8 request | Speedup | fp16 UNet | FP8 UNet |
|---|---|---|---|---|---|---|
| B200 | 768x768 | 32.1 ms | 30.5 ms | 1.05x | 5.48 ms | 5.07 ms |
| B200 | 384x640 | 19.6 ms | 18.6 ms | 1.05x | 3.77 ms | 3.52 ms |
| B300 | 768x768 | 30.8 ms | 28.4 ms | 1.08x | 5.33 ms | 4.73 ms |
| B300 | 384x640 | 18.9 ms | 17.3 ms | 1.09x | 3.64 ms | 3.25 ms |

The UNet plan shrinks from 1.6 GiB to 1.1 GiB. Quality against the Diffusers FP32 pipeline (same 16 held-out photographs and starting noise as above; B200 shown, B300 means within 0.3 dB and its worst material LPIPS at 384x640 is 0.074):

| Size | Map | fp16 PSNR | FP8 PSNR (worst) | FP8 LPIPS (worst) |
|---|---|---|---|---|
| 768x768 | albedo | 60.1 dB | 33.3 dB (28.7) | 0.017 (0.032) |
| 768x768 | roughness | 60.9 dB | 32.4 dB (25.5) | 0.021 (0.042, material) |
| 768x768 | metallicity | 60.2 dB | 33.8 dB (27.4) | |
| 384x640 | albedo | 59.6 dB | 31.9 dB (30.1) | 0.018 (0.024) |
| 384x640 | roughness | 60.5 dB | 32.3 dB (27.2) | 0.027 (0.045, material) |
| 384x640 | metallicity | 60.5 dB | 32.4 dB (27.9) | |

The FP8 error is well below the spread of the model itself: two FP32 runs with different starting noise differ by 24 to 25 dB (LPIPS 0.11) at 768x768 and 21 to 22 dB (LPIPS 0.16) at 384x640. No output value was non-finite.
