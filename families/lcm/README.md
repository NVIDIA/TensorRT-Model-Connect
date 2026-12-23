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
