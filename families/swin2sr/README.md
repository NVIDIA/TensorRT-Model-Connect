# Swin2SR Classical SR ×2

The `swin2sr` family builds [caidas/swin2SR-classical-sr-x2-64](https://huggingface.co/caidas/swin2SR-classical-sr-x2-64)
as one strongly typed TensorRT engine, in fp16 by default (`--precision fp32` keeps the
FP32 engine; the input and output images are FP32 in both). It exposes the
`images_text_to_image_edit` Task for deterministic 2× RGB super-resolution.

A bundle accepts one contiguous HWC float32 RGB image in [0, 1], an empty prompt, and
no inference options or latents. Set the source height and width at build time with
`--image-height` and `--image-width` (both default to 64, each allowed from 8 through
511). The runtime applies the checkpoint processor's symmetric padding to the next
8-pixel boundary and crops the engine result to twice the original dimensions.
It preserves the original image geometry and returns clamped RGB.

```sh
trtmc build caidas/swin2SR-classical-sr-x2-64 --revision cee1c923c6a37361c6e5650b65dcf4be821e5d52 \
  --image-height 64 --image-width 64 -o swin2sr.bundle
trtmc generate-image swin2sr.bundle --task images_text_to_image_edit \
  --prompt '' --image input-64x64.png --output upscaled.png
```

The E2E fixtures in `tests/data/` are documented in [ASSET_LICENSES.md](../../ASSET_LICENSES.md).

## Precision

fp16 is the default: 1.9x to 3.4x faster than FP32 with the same reconstruction
quality. The encoder residual stream reaches 7.4e4 on real images, above the fp16
maximum (65504), and the per-head sum of squares of the query and key reaches 1.3e5,
so the fp16 engine keeps the residual stream and the query and key normalization in
FP32 (the projections read the stream divided by 8 and carry the factor in their
weights). An all-fp16 engine returned non-finite pixels for 16 of 200 images.

TensorRT 11.5, batch 1, medians of interleaved runs; quality on 200 held-out ImageNet
validation crops (bicubic 2x downscale as input), against the Transformers FP32 model
(8-bit RGB samples) and against the original crop:

| Item | FP32 | fp16 (default) |
|---|---|---|
| 64x64 latency B200, eager / CUDA graph | 5.75 / 5.54 ms | 2.87 / 2.69 ms (2.0x) |
| 64x64 latency B300, eager / CUDA graph | 5.50 / 5.31 ms | 2.91 / 2.71 ms (1.9x / 2.0x) |
| 256x256 latency B200 / B300, eager | 55.0 / 53.1 ms | 16.0 / 15.4 ms (3.4x) |
| Plan size, 64x64 / 256x256 | 58.3 / 74.1 MiB | 28.1 / 38.9 MiB |
| Largest sample error vs Transformers, 64x64 / 256x256 | 1 / 1 | 2 to 3 / 2 |
| Mean squared sample error, 64x64 / 256x256 | 0.011 / 0.010 | 0.048 to 0.060 / 0.030 to 0.041 |
| PSNR vs the original crop, 64x64 / 256x256 (Transformers 31.22 / 35.81 dB) | 31.22 / 35.81 dB | 31.22 / 35.81 dB |
| Non-finite pixels | 0 | 0 |

The fp16 E2E case (`swin2sr-classical-sr-x2-64-square-fp16`) bounds the largest sample
error at 4 and the mean squared sample error at 0.25 (measured 1 and 0.042 on B200 and
B300); the FP32 cases keep their bounds.

## FP8 study (not shipped)

`--quantization fp8` is not offered: FP8 gives no reliable speedup, no smaller plan and
visible local pixel errors. No FP8 or NVFP4 Swin2SR checkpoint exists on the Hub and no
official quantization config, so the study quantized the original checkpoint on top of
the fp16 engine: per-tensor weight scale `amax / 448` at build time, static per-tensor
input scales (max over 100 ImageNet crops at 64x64 and 256x256, divided by 448),
fp16 Dequantize. Projections that read the FP32 residual stream got the scale of the
stream divided by 8, as the fp16 engine feeds them.

TensorRT 11.5, batch 1, eager latency (medians of interleaved runs, each FP8 engine
against the fp16 engine of the same job); quality on 100 to 200 held-out ImageNet crops
against the Transformers FP32 model (8-bit RGB samples):

| Quantized | 64x64 B200 / B300 | 256x256 B200 / B300 | Plan 64x64 / 256x256 | Largest sample error 64x64 / 256x256 | Mean squared sample error 64x64 | PSNR vs crop 64x64 |
|---|---|---|---|---|---|---|
| none (fp16 default) | 2.87 / 2.91 ms | 16.1 / 15.5 ms | 28.1 / 38.9 MiB | 2 to 3 / 2 | 0.05 to 0.07 | 31.22 dB |
| attention output and `output.dense` (72 GEMMs) | 1.09x / 1.10x | 0.97x / 0.97x | 29.4 to 30.0 / 42.9 MiB | 22 to 24 / 38 to 46 | 0.14 to 0.15 | 31.30 dB (fp16 31.30) |
| all linears (144 GEMMs) | 1.18x / 1.22x | 0.94x / 0.95x | 26.9 to 27.6 / 41.0 MiB | 57 to 58 / 53 | 0.25 | 31.21 dB |
| all linears and the dense 3x3 / 1x1 convolutions | 1.23x / 1.28x | 1.02x / 1.02x | 24.6 / 38.0 to 39.0 MiB | 62 to 63 / 47 | 3.67 | 30.84 dB |

(The attention-output row comes from a second run with 100 images, whose fp16 PSNR is
31.30 dB.) The plan inspector shows the FP8 layers (180, 360 and 386), but the plans
do not shrink. The speedup at the default 64x64 size turns into a slowdown at
256x256, and the largest pixel error grows 10x to 30x over fp16 (single pixels off by
up to 65 of 255), which the E2E parity gate (2 counts for FP32) cannot accept. No
non-finite pixel in any FP8 build. NVFP4 was not tried: it does not apply to the
convolutions, and FP8 already loses at the larger size.
