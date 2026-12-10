# Data2Vec Vision

This family builds `facebook/data2vec-vision-base` at revision
`72a7bdadab41d0e9a2c8d6887b9f8a50eebb8e0f` for `image_to_token_features`.
The FP32 graph preserves shared relative-position bias, LayerScale, exact
GELU, and the final layer normalization. The native runtime resizes the whole
RGB image with the checkpoint's processor and returns the class row followed
by spatial patch rows, with normalized source-image patch footprints.

The checkpoint publishes `pytorch_model.bin`; loading uses PyTorch's
`weights_only=True`. Install this family's `requirements.txt` for builds.
The supported build uses one image, one GPU, and the native 224×224 resolution.

Run the pinned checkpoint test after providing `TRTMC_BINARY`,
`TRTMC_RUNTIME_ROOT`, and `TRTMC_DATA2VEC_VISION_MODEL_DIR`:

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/data2vec_vision/tests --e2e-model data2vec_vision -q
```

The E2E oracle checks every FP32 feature and each patch coordinate against the
upstream Transformers reference on nonsquare original and mirrored inputs.
