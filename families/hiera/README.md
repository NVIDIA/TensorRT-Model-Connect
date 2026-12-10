# Hiera

This family builds `facebook/hiera-tiny-224-hf` at revision
`0c4c06ac3760513079095ee4f400c3445fb1577a` for `image_to_pooled_features`.
Its strongly typed FP32 TensorRT graph owns overlapping patch embedding,
nested spatial unrolling, mask-unit attention, the one-layer attention-window
transition, max-pooled queries and residual projections, and global attention.

The returned vector reproduces the backbone's spatial mean followed by the
learned pooler LayerNorm. Native metadata declares `pooling=spatial_mean` and
`normalization=layer_norm`. This path evaluates unmasked images and does not
run the MAE decoder or an image-classification head.

Preprocessing uses bicubic shortest-edge resize to 256, a 224×224 center crop,
and checkpoint RGB normalization. The supported path reads
`model.safetensors` and uses one image on one GPU without quantization.

After setting `TRTMC_BINARY`, `TRTMC_RUNTIME_ROOT`, and `TRTMC_HIERA_MODEL_DIR`, run:

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/hiera/tests --e2e-model hiera -q
```

The E2E oracle compares every pooled feature with the upstream Transformers
backbone on nonsquare original and mirrored inputs.

Preprocessing accepts up to 16 million pixels in the source image, resized
image, and intermediate horizontal resize buffer.
