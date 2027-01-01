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

## FP8 quantization study (not shipped)

`--quantization fp8` is not offered. No FP8 or NVFP4 checkpoint of Hiera
exists, so the study quantized the pinned weights at build time: one FP8 weight
scale per projection (`max(abs(weight)) / 448`), one static activation scale per
projection input (largest input value / 448 over 256 ImageNet validation images
through the Transformers model), fp16 Dequantize, fp16 graph. The patch
convolution, the tables, the layer norms, the attention matmuls and the pooler
stay fp16 or float32. `mlp.fc1` and `mlp.fc2` are always quantized together.

Measured with TensorRT 11.5, batch 1, CUDA graph, 224x224, on 500 other
validation images against the Transformers FP32 pooled features ("same nearest
neighbour": the closest other image by cosine is the one the FP32 features
pick):

| Variant | B200 | B300 | Plan | Smallest cosine | Mean relative L2 error | Same nearest neighbour |
|---|---|---|---|---|---|---|
| fp16 default | 0.347 ms | 0.349 to 0.352 ms | 54 to 55 MiB | 0.999999 | 0.0006 | 99.6 to 99.8% |
| all 51 projections (`qkv`, `attn.proj`, `proj`, `fc1`, `fc2`) | 0.342 to 0.346 ms | 0.303 to 0.321 ms | 29 MiB | 0.9979 | 0.030 | 85% |
| all but `attn.proj` (39) | 0.328 ms | 0.309 to 0.310 ms | 31 MiB | 0.9982 | 0.028 | 86% |
| `fc1` and `fc2` of every layer (24) | 0.330 ms | 0.308 to 0.309 ms | 37 MiB | 0.9984 | 0.024 | 88 to 89% |
| `fc1` and `fc2` of the last two stages (18) | 0.332 ms | 0.315 ms | 37 MiB | 0.9996 | 0.017 | 93 to 95% |

All variants are finite, and the engine inspector lists FP8 inputs for every
quantized GEMM. FP32 Dequantize gives the same error and no speedup on B200
(0.350 ms). Scales taken from 64 generated patterns instead of images give the
same error.

Not shipped: on B200 FP8 is at most 1.06x the fp16 default, because one
224x224 image is too small for the GEMMs to dominate, and on B300 1.09x to
1.16x. The quantization error is about 30 to 50 times the fp16 error and changes the
nearest neighbour of 5% to 15% of the images, where fp16 changes it for fewer
than 1%. NVFP4 was not measured because FP8 is not shipped.
