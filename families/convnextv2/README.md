# ConvNeXt V2

This family supports the [facebook/convnextv2-base-22k-384](https://huggingface.co/facebook/convnextv2-base-22k-384)
classifier through `image_to_class_scores`. The model returns 1,000 logits in
checkpoint label order. The runtime uses the 384 × 384 bicubic resize and
normalization from the checkpoint's image processor. The engine uses one image
per request.

## Precision

The plan builds in fp16 by default; `--precision fp32` builds the previous FP32
plan (TF32 off). In fp16 the convolutions, layer norms, GELU and the residual
stream run in fp16. Global Response Normalization keeps its statistics in FP32:
the spatial sum of squares over up to 9,216 positions overflows fp16, so the
input is cast to FP32 for the sum, the square root and the channel mean, and only
the per-channel ratio is cast back. The spatial pooling, the final layer norm and
the classifier also run in FP32. The input pixels and the logits are FP32 in both
precisions, and a weight beyond the fp16 range fails the build.

TensorRT 11.5, batch 1, medians of 7 interleaved rounds of 50 runs (engine =
CUDA graph replay; request = pinned input copy, engine and logit copy to the
host); 500 ImageNet validation images (one every 100 of the class-sorted set),
logits against the Transformers FP32 model (top-1 accuracy 86.6% on these
images):

| Item | FP32 | fp16 (default) |
|---|---|---|
| Engine B200 / B300 | 5.22 / 4.99 ms | 1.37 / 1.31 ms (3.8x / 3.8x) |
| Request B200 / B300 | 5.43 / 5.15 ms | 1.52 / 1.43 ms (3.6x / 3.6x) |
| Plan size | 341.4 MiB | 173.5 MiB |
| Top-1 accuracy | 86.6% | 86.6% |
| Top class equal to Transformers | 100% | 100% |
| Mean KL to Transformers / largest logit error | below 1e-8 / 7e-6 | 3e-6 / 0.038 |
| Non-finite logits (also zero, constant and noise inputs) | 0 | 0 |

## FP8 quantization

`--quantization fp8` (with the default fp16 precision) self-quantizes the original
checkpoint at build time; the default stays `--quantization none`. No FP8 or NVFP4
ConvNeXt V2 checkpoint exists on the Hub, and no official quantization config.

| Choice | Decision |
|---|---|
| Quantized | `pwconv1` and `pwconv2` of all 36 blocks (1x1 convolutions on NCHW), with an FP8 weight and a static FP8 input; 71 of 72 (see below) |
| fp16 / FP32 | patch embedding, depthwise 7x7 convolutions, downsampling convolutions, layer norms, GELU (fp16); Global Response Normalization statistics, pooling, final layer norm, classifier (FP32), as in the fp16 engine |
| Weight scale | per tensor, `amax / 448` of the original weight, at build time; FP8 weights are not stored |
| Activation scale | static, per tensor; ModelOpt `FP8_DEFAULT_CFG` (max calibration) over 500 ImageNet validation images (`calibrate_fp8_scales.py`), stored in `fp8_activation_scales.json` for this checkpoint |
| Left in fp16 | `stages.2.layers.26.pwconv2`: its input scale is more than 20x (about 36x) the median of its kind (a massive activation; the table stores `null`) |
| Dequantize type | fp16 |
| Refused | FP32 precision, another checkpoint (no scales), an already quantized checkpoint, other `--quantization` values |

TensorRT 11.5, same timing and the same 500 held-out ImageNet validation images as in
[Precision](#precision) (not used for calibration):

| Item | fp16 (default) | FP8 |
|---|---|---|
| Engine B200 / B300 | 1.37 / 1.31 ms | 1.31 / 1.26 ms (1.04x / 1.04x) |
| Request B200 / B300 | 1.52 / 1.43 ms | 1.47 / 1.40 ms (1.03x / 1.03x) |
| Plan size | 173.5 MiB | 98.7 MiB (-43%) |
| Top-1 accuracy (Transformers FP32: 86.6%) | 86.6% | 87.0% to 87.2% |
| Top class equal to Transformers | 100% | 99.2% to 99.4% |
| Mean KL to Transformers / largest logit error | 3e-6 / 0.038 | 8e-4 / 0.62 |
| Non-finite logits (also zero, constant and noise inputs) | 0 | 0 |

The pointwise projections hold 94% of the weights, so the plan is 43% smaller; the
engine is 4% faster. The plan inspector shows 142 layers that read or write FP8 (the
71 convolutions and the Quantize layers in front of them). Quantizing the three downsampling
convolutions as well made the plan 2.5 MiB smaller and was not faster. NVFP4 does not
apply to convolutions.

The premerge case `convnextv2-base-22k-384-fp8` builds the FP8 bundle and runs the
native runtime on the test image with its own bounds: largest logit error 0.4 and logit
cosine 0.998 against Transformers FP32 (measured 0.19 and 0.9991 on B200, 0.16 and
0.9992 on B300). With every activation scale x0.3 the error is 0.54 and the cosine
0.9959, with x0.1 4.2 and 0.73: both fail.

The E2E tests compare the full native logit vector and vocabulary against
Transformers on the vehicle test image. The FP32 case keeps its bounds (largest
logit error 1e-3, cosine 0.99999); the fp16 case
(`convnextv2-base-22k-384-fp16`) uses 0.1 and 0.9999 (measured 0.009 and
0.999998 on B200, 0.008 and 0.999998 on B300). See
[ASSET_LICENSES.md](../../ASSET_LICENSES.md) for the test image.
