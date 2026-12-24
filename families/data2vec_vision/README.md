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

## FP8 quantization

`--quantization fp8` builds FP8 self-quantization of the encoder projections on
the fp16 graph (`--precision fp16`, the default; FP8 with the fp32 graph is
refused, NVFP4 is refused). The default build stays unquantized. No FP8 or
NVFP4 checkpoint and no official quantization config exist for this model, so
the recipe is the public ModelOpt / TensorRT one for ViT encoders: every linear
of every encoder layer, per-tensor scales.

- Quantized (72 GEMMs): `query`, `key`, `value`, `attention.output.dense`,
  `intermediate.dense` and `output.dense` of all 12 layers. Each becomes
  `input -> Quantize -> Dequantize(fp16) -> MatMul <- Dequantize(fp16) <- FP8 weight`.
- Unquantized: the patch convolution, the embeddings, the relative-position
  bias, the norms and LayerScale.
- Weights are quantized while the graph is built (one scale per tensor,
  `max(abs(weight)) / 448`); FP8 weights are never stored.
- Activation scales are static, one per projection, in
  `fp8_activation_scales.json`. `calibrate_fp8_scales.py` (developer tool, not
  used by the build) records `max(abs(input)) / 448` over 256 ImageNet
  validation images through the Transformers fp32 model. No scale is above 4.2x
  the median of its kind. A checkpoint without an entry is refused and the
  error names the tool; an already quantized checkpoint is refused.

TensorRT 11.5, same measurement as in "Precision", B200 / B300:

| Build | GPU time | Request | Plan |
|---|---|---|---|
| fp16 (default) | 0.48 / 0.53 ms | 0.60 / 0.67 ms | 167 / 168 MiB |
| fp16 + FP8 | 0.46 / 0.43 ms | 0.59 / 0.69 ms | 87 / 88 MiB |
| FP8 vs fp16 | 1.04x / 1.24x | 1.02x / 0.98x | -48% |

The plan inspector shows FP8 GEMM kernels for the quantized projections. One
image is bound by launches and copies, so the gain is mostly the plan size.

Quality against the Transformers fp32 model on the 512 images of "Precision"
(B200 / B300). Nearest neighbour agreement is the share of images whose class
row has the same nearest other image (cosine) as in the Transformers features.

| Engine | Mean token cosine | Lowest token cosine | Relative L2 error | Nearest neighbour agreement |
|---|---|---|---|---|
| fp16 | 0.999996 / 0.999986 | 0.99995 / 0.99963 | 0.29% / 0.51% | 99.6% / 99.0% |
| fp16 + FP8 | 0.9976 | 0.976 / 0.981 | 6.7% | 91.8% / 92.2% |
| FP8, activation scales x0.3 | 0.656 | 0.23 | 85% | 35% / 36% |
| FP8, activation scales x0.1 | 0.371 | 0.005 | 111% | 21% / 20% |

The class row cosine stays at or above 0.99986 with FP8, and no FP8 output is
non-finite. Leaving `attention.output.dense` in fp16 (relative error 6.2%,
93 MiB) or quantizing only the MLP (5.3%, 113 MiB) kept most of the error and
was not faster on B200.
