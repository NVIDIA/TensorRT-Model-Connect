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

The E2E test compares the full native logit vector and vocabulary against
Transformers on the vehicle test image. The FP32 case keeps its bounds (largest
logit error 1e-3, cosine 0.99999); the fp16 case
(`convnextv2-base-22k-384-fp16`) uses 0.1 and 0.9999 (measured 0.009 and
0.999998 on B200, 0.008 and 0.999998 on B300). See
[ASSET_LICENSES.md](../../ASSET_LICENSES.md) for the test image.
