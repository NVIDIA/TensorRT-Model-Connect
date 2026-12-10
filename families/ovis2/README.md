# Ovis2 aligned visual-token features

This family builds the complete image path of `thisisiron/Ovis2-1B-hf` at
revision `9d91fce00dd32ac9bc5b53bc93c5d4ef804e0c8b` for
`image_to_spatial_features` in FP32, batch one, on one GPU.
It includes all 24 RMS-normalized vision blocks, 2x2 patch merging,
the 65,531-class visual tokenizer, LayerNorm and softmax, and multiplication
by the learned language-space visual embedding table. The output is an
`image_features` map of shape `896 x 16 x 16`, stride 28.

The native Task accepts only 448x448 float32 RGB HWC source images in `[0,1]`.
Pixels are quantized to uint8 and normalized with the checkpoint's CLIP means
and deviations. At this size the complete published image processor selects
one canvas, keeps the image dimensions, and introduces no crop or padding.
The source-to-processed transform is identity. Other source sizes are rejected;
resizing, multi-tile inputs, visual indicators, and language generation are
outside this initial Task slice.

The direct test compares two image inputs against the independent
Transformers 5.16.1 `Ovis2Model.get_image_features` output with the official
Torchvision processor defaults, at `atol=0.001`, `rtol=0.0001`.
A CPU test separately compares the complete native preprocessing output.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/ovis2/tests --e2e-model ovis2 -q
```

Set `TRTMC_OVIS2_MODEL_DIR` to the pinned checkpoint directory,
`TRTMC_BINARY` to `trtmc`, and `TRTMC_RUNTIME_ROOT` to the native build directory.
