# EfficientLoFTR

This family matches keypoints in a pair of 480 × 640 grayscale RGB images.
It builds a single TensorRT plan (fp16 by default, see Precision) from the
pinned EfficientLoFTR checkpoint. The C++ Task returns the postprocessed pixel coordinates and
matching scores. The caller supplies each image at the processor geometry.

The E2E uses two views of the Middlebury Stereo 2006 Aloe scene. See
[ASSET_LICENSES.md](../../ASSET_LICENSES.md) for the source and attribution.

## Precision

The plan builds in fp16 by default; `--precision fp32` builds the previous fp32
plan (TF32 off). In fp16 each RepVGG block of the backbone (3x3 and 1x1
convolutions with batch norms, plus the identity batch norm) is first folded into
one 3x3 convolution in fp32, then the backbone, the attention layers and the fine
fusion convolutions run in fp16. The image input, the rotary position tables and
the coarse and fine matching (similarity, dual softmax, thresholds, coordinate
regression) stay fp32.

TensorRT 11.5, one 480 × 640 image pair, request = input copy, engine and output
copy (median of 7 rounds of 50):

| GPU | fp32 ms | fp16 ms | fp16 vs fp32 | plan MiB fp32 / fp16 |
|---|---|---|---|---|
| B200 | 16.78 | 6.49 | 2.59x | 92.1 / 33.7 |
| B300 | 16.19 | 6.19 | 2.61x | 92.1 / 33.9 |

Quality against Transformers fp32 on 96 held-out pairs (a COCO image and a
homography-warped copy with gain and offset changes) plus the Aloe pair: the fp16
engine returns 99.6% of the same matches (lowest pair 98.1%, Aloe 99.8%), and
the number of matches within 3 pixels of the true homography is unchanged (1418
per pair on average for both); no non-finite output. After fp16 most of the time
is the fp32 matching over the 4800 × 4800 coarse grid; the convolutions take
0.13 ms of a 5.2 ms engine run on B200.

## FP8 study (not shipped)

FP8 was measured on top of the fp16 plan with TensorRT 11.5 and is not offered.
Recipe tried (no official FP8 config exists for EfficientLoFTR): the dense
convolutions as e4m3 with a per-output-channel weight scale and a static
per-tensor input scale (largest input over 64 calibration pairs / 448), fp16
Dequantize; the input convolution (one channel), the depthwise attention
aggregation, the attention and MLP projections and all matching stay as in the
fp16 plan. Same request, images and reference as in Precision:

| GPU | Variant | Request ms | vs fp16 | Plan MiB | Same matches as Transformers fp32 (mean / lowest pair) | Matches within 3 px of the true homography per pair |
|---|---|---|---|---|---|---|
| B200 | fp16 | 6.49 | 1.00x | 33.7 | 99.6% / 98.1% | 1418 |
| B200 | FP8, all dense convolutions (25) | 6.41 | 1.01x | 23.9 | 86.8% / 58.4% | 1387 |
| B200 | FP8, last backbone stage only (14) | 6.42 | 1.01x | 26.2 | 90.8% / 75.5% | 1410 |
| B300 | fp16 | 6.19 | 1.00x | 33.9 | 99.7% / 99.1% | 1418 |
| B300 | FP8, all dense convolutions (25) | 6.14 | 1.01x | 25.1 | 86.8% / 58.9% | 1389 |
| B300 | FP8, last backbone stage only (14) | 6.13 | 1.01x | 26.3 | 90.8% / 74.9% | 1410 |

Why it is not shipped: after the fp16 change the convolutions take 0.13 ms of a
5.2 ms engine run (B200); the rest is the fp32 coarse and fine matching, which
FP8 does not touch, so the request gains 1%. The plan is 22% to 29% smaller, but
FP8 changes 9% to 13% of the returned matches (fp16: 0.4%) and loses up to 2% of
the correct ones (Transformers fp32: 1418 per pair). Plan inspection shows e4m3 convolution kernels for every
quantized layer, so the small gain is not a missing FP8 lowering. NVFP4 was not
tried: TensorRT has no FP4 convolution.
