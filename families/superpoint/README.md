# SuperPoint dense features

This first implementation supports one preprocessed 480 × 640 grayscale image
from the pinned Magic Leap checkpoint. Its spatial-feature outputs are the
dense pixel score map before non-maximum suppression and the normalized
stride-eight descriptor grid. The sparse keypoint and descriptor operation
requires a public keypoint detection contract.

The E2E uses the maintainer-provided vehicle photograph and a brick wall photograph distributed under CC0. See [ASSET_LICENSES.md](../../ASSET_LICENSES.md) for both sources.

## Precision

The default build is fp16: the convolutions, ReLUs and max pooling run in
fp16, while the 65-way score softmax, the descriptor normalization and the
engine inputs and outputs stay FP32, so the native runtime is unchanged.
`--precision fp32` builds the previous FP32 engine.

TensorRT 11.5, one 480 × 640 image, engine time (median of 3 builds):

| GPU | FP32 | fp16 (default) | Speedup | Engine |
|---|---|---|---|---|
| B200 | 1.045 ms | 0.141 ms | 7.4x | 8.8 → 2.8 MiB |
| B300 | 1.008 ms | 0.133 ms | 7.6x | 8.8 → 2.8 MiB |

Against the PyTorch FP32 model on 67 real images (the two E2E images and 65
held-out test images of other families), fp16 is as close as the PyTorch
fp16 model:

| Build | Score map max error | Descriptor min cosine | Keypoint F1 mean (min) |
|---|---|---|---|
| TensorRT fp16 | 0.027 | 0.988 | 0.981 (0.926) |
| PyTorch fp16 | 0.026 | 0.988 | 0.983 (0.945) |

Keypoints use the checkpoint's post-processing (threshold 0.005, non-maximum
suppression radius 4, border 4). bf16 is worse (score map error 0.10,
descriptor min cosine 0.82) and is not offered. The fp16 E2E case checks
score map error <= 0.03, descriptor error <= 0.05 and descriptor cosine >= 0.99
(measured 0.0075, 0.013 and 0.998).

## FP8 quantization (not shipped)

`--quantization` accepts only `none`. No FP8 or NVFP4 checkpoint of SuperPoint
is published, so FP8 was measured with self-quantized convolutions on top of
the fp16 build: FP8 weights with per-output-channel scales computed from the
checkpoint, static per-tensor activation scales (maximum over 24 calibration
images), every convolution except the first one (one input channel).
TensorRT 11.5, one 480 × 640 image, against the PyTorch FP32 model on the same
67 images as above:

| Build | B200 time | B300 time | Engine | Score map max error | Descriptor min cosine | Keypoint F1 mean (min) |
|---|---|---|---|---|---|---|
| fp16 (default) | 0.140 ms | 0.135 ms | 2.8 MiB | 0.027 | 0.988 | 0.981 (0.926) |
| FP8 convolutions | 0.148 ms (0.95x) | 0.139 ms (0.97x) | 1.8 MiB | 0.39 | 0.63 | 0.60 (0.40) |

FP8 is not faster than fp16 on either GPU and loses about 40% of the
keypoints; keeping the two output convolutions of the heads in fp16 does not
change this (keypoint F1 0.60). NVFP4 was not measured: it does not support
convolutions, and FP8 already fails the accuracy check.
