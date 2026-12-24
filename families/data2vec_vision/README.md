# Data2Vec Vision

This family builds `facebook/data2vec-vision-base` at revision
`72a7bdadab41d0e9a2c8d6887b9f8a50eebb8e0f` for `image_to_token_features`.
The graph preserves shared relative-position bias, LayerScale, exact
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

The E2E oracle checks every feature and each patch coordinate against the
upstream Transformers FP32 reference on nonsquare original and mirrored inputs.

## Precision

The default build is fp16; `--precision fp32` builds the float32 engine (TF32 off).
In fp16 the encoder projections, attention, GELU and LayerScale run in fp16. The
patch convolution, the class and position embeddings and every layer-norm statistic
and affine term stay float32, and the engine still reads float32 pixels and writes
float32 features, so the runtime is unchanged.

TensorRT 11.5, one image, B200 / B300 (median of 7 rounds; GPU time with a CUDA
graph, request = pixel upload, engine and feature download):

| Build | GPU time | Request | Plan |
|---|---|---|---|
| fp32 | 2.07 / 2.00 ms | 2.29 / 2.20 ms | 329 MiB |
| fp16 (default) | 0.48 / 0.53 ms | 0.60 / 0.67 ms | 167 / 168 MiB |

fp16 against the Transformers FP32 model on 512 ImageNet validation images
(B200 / B300): mean token cosine 0.999996 / 0.999986 (lowest 0.99995 / 0.99963),
largest absolute feature error 0.030 / 0.108, relative L2 error 0.29% / 0.51%,
and no non-finite output. The fp32 case keeps the 1e-3 check; the fp16 case
bounds the largest absolute error at 0.25 and the lowest token cosine at 0.999
(measured at most 0.07 and at least 0.99993 on its two images).
