# SAM-HQ image encoder features

This family builds the image path of `syscv-community/sam-hq-vit-base` at
revision `f906a2e3f60fda2f12eb717cef18614f66c43124` for
`image_to_spatial_features`, FP32, batch one, and one GPU.
It implements all 12 vision blocks, padded local windows, global attention,
learned absolute and decomposed relative positions, exact GELU MLPs,
and the complete convolution/normalization neck. It returns
`image_embeddings` (`256 x 64 x 64`) and `early_features` (`768 x 64 x 64`),
the first global block's intermediate used by the HQ decoder. Both maps
have stride 16 in processed-image coordinates.

The native Task accepts square float32 RGB HWC images in `[0,1]`.
It quantizes source pixels to uint8, resizes with Pillow bilinear filtering
to 1024, and applies ImageNet normalization. For square images the official
processor needs no effective padding. The returned transform maps source
image edges onto this 1024 grid. Non-square images, point/box prompts,
mask decoding, and reduced precisions are outside this image-feature slice.

The direct test compares both maps for two source image sizes to the
independent Transformers 5.2 `SamHQModel.vision_encoder` and complete
published processor at `atol=0.001`, `rtol=0.0001`. CPU tests independently
compare preprocessing for upsampling, downsampling, and unchanged size.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/sam_hq/tests --e2e-model sam_hq -q
```

Set `TRTMC_SAM_HQ_MODEL_DIR` to the pinned checkpoint directory,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the native build directory.
