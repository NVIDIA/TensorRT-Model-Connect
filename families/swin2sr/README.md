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
