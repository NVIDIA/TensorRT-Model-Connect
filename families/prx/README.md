# PRX

PRX serves [Photoroom/prx-1024-t2i-beta](https://huggingface.co/Photoroom/prx-1024-t2i-beta)
through the `text_to_image` task on one GPU. The family builds a T5Gemma text
encoder, PRX denoiser, and FLUX VAE decoder in TensorRT, with a native
FlowMatch Euler sampling loop.

Build a BF16 or FP32 bundle for one image. The default profile is 1024×1024
and 256 text tokens. Select other fixed dimensions at build time with
positive multiples of 16 and up to 1,048,576 total pixels. The runtime
accepts positive and negative prompts of up to 65,536 UTF-8 bytes each.
It pads or truncates token IDs to the build profile.
It accepts a negative prompt, guidance scale, step count, and seed. To
replay initial noise, provide float32 latents in row-major patch order
`[height / 16, width / 16, 64]` with values ordered by channel, patch row,
and patch column within each patch.

## FP8 Quantization Study (Not Shipped)

Only `quantization=none` is offered. A self-quantized FP8 denoiser was built
and measured with TensorRT 11.5 and is not shipped: it is only slightly
faster and the image changes visibly. No FP8 or NVFP4 export of this
checkpoint is published.

Recipe measured: the 16 denoiser blocks with the image q/k/v projection and
the gate, up and down projections as FP8 (e4m3) GEMMs (64 GEMMs), per-tensor
weight scale amax / 448, static per-tensor activation scales from max
calibration (16 prompts, 28 steps, guidance 4, both guidance branches,
1024 x 1024). The attention output projection, text encoder and VAE stayed
BF16.

Speed, one 1024 x 1024 image, 28 steps, guidance 4, native runtime:

| GPU | BF16 request | FP8 request | Speed | Bundle BF16 / FP8 |
|---|---|---|---|---|
| B200 | 843 ms | 771 ms | 1.09x | 7.19 / 6.54 GiB |
| B300 | 834 ms | 749 ms | 1.11x | 7.19 / 6.54 GiB |

Quality, B200, 8 held-out prompts, the same initial latents for Diffusers
and both builds:

| Build | PSNR / LPIPS vs Diffusers |
|---|---|
| BF16 (default) | 33.9 dB / 0.031 |
| FP8 | 28.6 dB / 0.084 |

FP8 LPIPS is 2.7 times the BF16 floor; on one prompt the FP8 image shows
a different person. Smaller FP8 sets do not stay near the floor either
(LPIPS against the BF16 build: all 64 GEMMs 0.082, q/k/v only 0.063,
gate/up/down only 0.065, blocks 2 to 13 only 0.069), so no subset gives
a useful speedup at a small quality loss. NVFP4 was not tried because FP8
does not ship.
