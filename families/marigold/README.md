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
