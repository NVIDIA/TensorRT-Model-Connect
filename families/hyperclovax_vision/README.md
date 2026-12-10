# HyperCLOVAX continuous image features

This family implements the complete continuous vision component of
`naver-hyperclovax/HyperCLOVAX-SEED-Think-32B` at revision
`3c2b6338613c4e5ede30788d868363125a262934`: all 32 Qwen2.5-style vision
blocks, windowed attention with global stages 7/15/23/31, two-dimensional
rotary positions, RMS normalization, biased SwiGLU layers, the 2x2 patch
merger and its exact-GELU MLP, and the checkpoint's final linear projector.
The component split follows the official OmniServe continuous encoder.

The `image_to_spatial_features` Task accepts one native 224x224 RGB image
and returns a 5120x8x8 `image_features` map with stride 28 in FP32.
The published Qwen2VL image processor preserves this source geometry,
normalizes RGB with its CLIP statistics, repeats the image along the
patch embedding's temporal axis, and packs 2x2 groups before windowing.
The native runtime rejects other source geometries. The language decoder,
text generation, arbitrary image resizing and video are outside this slice.

The direct native Task test compares two generated images and a licensed
vehicle photograph with the independent,
unmodified Transformers 5.2 `Qwen2_5_VisionTransformerPretrainedModel`
and `torch.nn.Linear` projector, loading the exact pinned checkpoint
subsets strictly. The test compares the output feature maps at
`atol=0.001` and `rtol=0.0001`.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/hyperclovax_vision/tests --e2e-model hyperclovax_vision -q
```

Set `TRTMC_HYPERCLOVAX_VISION_MODEL_DIR`, `TRTMC_BINARY` and
`TRTMC_RUNTIME_ROOT` to the local checkpoint and native runtime build.
