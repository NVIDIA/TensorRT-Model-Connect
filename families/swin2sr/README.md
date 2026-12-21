# Swin2SR Classical SR ×2

The `swin2sr` family builds [caidas/swin2SR-classical-sr-x2-64](https://huggingface.co/caidas/swin2SR-classical-sr-x2-64)
as one strongly typed FP32 TensorRT engine. It exposes the
`images_text_to_image_edit` Task for deterministic 2× RGB super-resolution.

A bundle accepts one contiguous HWC float32 RGB image in [0, 1], an empty prompt, and
no inference options or latents. Set the source height and width at build time with
`--image-height` and `--image-width` (both default to 64, each allowed from 8 through
511). The runtime applies the checkpoint processor's symmetric padding to the next
8-pixel boundary and crops the engine result to twice the original dimensions.
It preserves the original image geometry and returns clamped RGB.

```sh
trtmc build caidas/swin2SR-classical-sr-x2-64 --revision cee1c923c6a37361c6e5650b65dcf4be821e5d52 \
  --precision fp32 --image-height 64 --image-width 64 -o swin2sr.bundle
trtmc generate-image swin2sr.bundle --task images_text_to_image_edit \
  --prompt '' --image input-64x64.png --output upscaled.png
```

The E2E fixtures in `tests/data/` are documented in [ASSET_LICENSES.md](../../ASSET_LICENSES.md).
