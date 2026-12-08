# CvT

This family builds `microsoft/cvt-13` at revision
`84e365a5f6a5ca987486abb25f3d8e5265cdc44d` for `image_to_class_scores`.
It reads `model.safetensors` and builds a strongly typed FP32 TensorRT graph
with three convolutional stages, depthwise Q/K/V projections, learned batch
normalization, and the final class-token head. Attention scales by the full
embedding width, matching CvT's reference implementation.

The native runtime reproduces the checkpoint's bicubic shortest-edge resize,
center crop, and RGB normalization. Results contain raw logits and the
checkpoint's labels in class order. The supported build uses one image, one
GPU, and a 224×224 crop.

Run the pinned checkpoint test after providing `TRTMC_BINARY`,
`TRTMC_RUNTIME_ROOT`, and `TRTMC_CVT_MODEL_DIR`:

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/cvt/tests --e2e-model cvt -q
```

The E2E oracle compares every native logit with the upstream Transformers
reference on nonsquare original and mirrored inputs.

Preprocessing accepts up to 16 million pixels in the source image, resized
image, and intermediate horizontal resize buffer.
