# TextNet

Native TensorRT spatial features for `czczup/textnet-base` at revision
`6d2531fd3c7cb367bbfd570ca94ea7a0784b3099`.

The FP32, single-image path implements the RGB stem and all RepConv branches,
including asymmetric convolutions and identity batch normalization. It returns
the checkpoint's four CHW feature maps, named `stage1` through `stage4`, with
strides 4, 8, 16, and 32 in processed-image pixels.

Preprocessing matches the checkpoint: Pillow-compatible bilinear resize to a
shortest edge of 640, floor the scaled long edge and then round up to a multiple
of 32, rescale by 1/255, and ImageNet normalization. There is no crop or padding.
The result records the actual independent x/y resize scales in edge coordinates.
The resized long edge must not exceed 1280; larger aspect ratios are rejected.

Only `TextNetBackbone` and `image_to_spatial_features` are supported. Classifier
heads, FP16, quantization, batching, and custom image sizes are rejected.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/textnet/tests --e2e-model textnet -q
```

Set `TRTMC_TEXTNET_MODEL_DIR`, `TRTMC_BINARY`, and `TRTMC_RUNTIME_ROOT` to the
pinned checkpoint, native CLI, and directory containing the family DSO.
The E2E compares every map value with the independent Transformers reference,
checks resize metadata in both orientations, and rejects out-of-profile input.
