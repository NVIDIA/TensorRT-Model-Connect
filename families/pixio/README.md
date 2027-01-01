# Pixio image features

This family builds `LiheYoung/pixio-vith16` for the
`image_to_token_and_pooled_features` Task. The TensorRT engine (fp16 by
default, see [Precision](#precision)) returns
the complete final hidden state: eight class rows followed by the 16 × 16
patch grid, each with 1280 features. The native pipeline returns their token
roles and patch footprints, and averages the eight class rows to produce the
pooled vector from the same inference.

Preprocessing reproduces the checkpoint's bicubic resize to 256 × 256 and
ImageNet channel statistics. It resizes the complete image without cropping.
The initial path accepts one image on one GPU and the checkpoint's trained
grid. It does not expose quantization, alternate image grids, or text/video
inputs.

## Precision

fp16 (the default) runs the 32 encoder layers and the final layer norm in
float16; the patch embedding, the class-token and position tables, the
layer-norm statistics and the engine I/O stay float32. `--precision fp32` runs
every layer in float32 with TF32 off. Both use builder optimization level 3.

Measured with TensorRT 11.5, one 256 × 256 image, engine time (median of 200
runs), and the complete final hidden state of 128 ImageNet validation images
against the Transformers float32 model:

| Precision | B200 | B300 | Plan | Relative L2 error | Smallest token cosine |
|---|---|---|---|---|---|
| fp32 | 12.2 ms | 11.2 ms | 2,409 MiB | < 1e-6 | 1.000000 |
| fp16 (default) | 1.53 ms (8.0x) | 1.76 ms (6.4x) | 1,212 MiB | 0.0023 to 0.0026 | 0.99999 |

The pinned checkpoint holds randomly initialized weights (its model card says
so; the class and position tables are zero and every layer norm is the
identity), so these numbers check the numerics of the engine, not the accuracy
of a trained Pixio. The largest residual-stream value over the 128 images is
10, far from the fp16 limit.

## FP8 quantization study (not shipped)

`--quantization fp8` stays unsupported. No FP8 or NVFP4 checkpoint of Pixio
exists, so the study quantized the pinned weights at build time: one weight
scale per projection (`max(abs(weight)) / 448`) and one static activation
scale per projection input (largest input value / 448 over 256 ImageNet
validation images through the Transformers model), with fp16 Dequantize
unless noted. Measured with TensorRT 11.5 on the same 128 held-out images as
above:

| Variant | B200 | B300 | Plan | Relative L2 error | Smallest token cosine |
|---|---|---|---|---|---|
| fp16 default | 1.53 ms | 1.76 ms | 1,212 MiB | 0.0023 to 0.0026 | 0.99999 |
| q, k, v, attention output, fc1, fc2 | 1.41 ms | 1.34 ms | 613 MiB | 0.074 | 0.995 |
| the same, FP32 Dequantize | 1.75 ms | 1.55 ms | 613 MiB | 0.074 | 0.995 |
| q, k, v, fc1, fc2 | 1.38 ms (1.11x) | 1.30 ms (1.36x) | 662 MiB | 0.058 | 0.996 |
| fc1, fc2 | 1.47 ms | 1.35 ms | 811 MiB | 0.045 | 0.998 |

The plans hold real FP8 GEMMs (8-bit weights, half the fp16 plan) and no
output is non-finite. FP8 is not shipped because its accuracy cannot be
judged: the pinned checkpoint holds randomly initialized weights, so the
error above says nothing about a trained Pixio, and activation scales taken
from it do not transfer to trained weights of the same model config. Scales
taken from 64 generated patterns instead of images give the same error
(relative L2 0.058), another sign that the random weights do not tell the
data apart. The trained Pixio checkpoints are gated and were not available
for this study. NVFP4 was not measured.

Build `trtmc`, `trtmc_backend_trt`, `trtmc_model_pixio`, and
`test_pixio_image_preprocess` from the repository root. After caching the
manifest's pinned checkpoint, run:

```bash
ctest --test-dir /path/to/build -R '^pixio_image_preprocess$' --output-on-failure
PYTHONPATH=core/builder:apps/benchmark:. \
TRTMC_BINARY=/path/to/build/trtmc \
TRTMC_RUNTIME_ROOT=/path/to/build \
python3 -m pytest families/pixio/tests --e2e-model pixio -q
```

The E2E cases (two fp32 and two fp16) compare all 264 × 1280 token features
and the pooled vector with the Transformers float32 reference on asymmetric
generated images; fp16 uses a feature bound of 0.05 and a cosine bound of
0.9999 instead of 0.005 and 0.99999. They also
check class-token counts, row-major patch order, and original-image patch
footprints. Native tests cover resizing and channel normalization; focused
Python tests reject incompatible checkpoint geometry and image transforms.
