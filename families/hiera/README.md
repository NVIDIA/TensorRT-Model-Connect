# Hiera

This family builds `facebook/hiera-tiny-224-hf` at revision
`0c4c06ac3760513079095ee4f400c3445fb1577a` for `image_to_pooled_features`.
Its strongly typed TensorRT graph owns overlapping patch embedding,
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
backbone on nonsquare original and mirrored inputs, for the fp32 and the fp16
build.

Preprocessing accepts up to 16 million pixels in the source image, resized
image, and intermediate horizontal resize buffer.

## Precision

The default precision is fp16: the encoder runs in fp16, while the layer-norm
statistics, the spatial mean and the pooler layer norm stay float32.
`--precision fp32` builds the whole graph in float32 with TF32 off. The engine
input and the pooled features are float32 in both precisions, so the runtime is
unchanged.

| GPU (TensorRT 11.5, batch 1, CUDA graph, 224x224) | fp32 | fp16 | Speedup |
|---|---|---|---|
| B200 | 1.15 ms | 0.347 ms | 3.3x |
| B300 | 1.11 ms | 0.352 ms | 3.1x |

The plan shrinks from 105 to 54 MiB. On 500 held-out ImageNet validation images
(`clip-benchmark/wds_imagenet1k`) the fp16 pooled features have a cosine of at
least 0.999999 to the Transformers FP32 features (largest absolute error 0.014,
mean relative L2 error 0.0007) and no non-finite value; the nearest neighbour
among the 500 images is the same as with the FP32 features for 499 of 500. The
largest residual-stream value on 256 other validation images is 37.
