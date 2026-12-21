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
