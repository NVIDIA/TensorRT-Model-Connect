# MobileNet V1

This family supports Transformers `MobileNetV1ForImageClassification`
checkpoints (validated on
[optimum-intel-internal-testing/mobilenet_v1_0.75_192](https://huggingface.co/optimum-intel-internal-testing/mobilenet_v1_0.75_192))
through `image_to_class_scores`. The model returns unnormalized class logits in
checkpoint `id2label` order (1,001 classes for the ImageNet-1k + background
checkpoint). The runtime reproduces the checkpoint's `MobileNetV1ImageProcessor`
preprocessing: shortest-edge bilinear resize, center crop, rescale, and
per-channel normalization.

Build with `--precision fp32`. The strongly typed TensorRT graph runs in FP32
throughout (TF32 disabled), folds eval-mode BatchNorm2d into convolution weights
and biases in FP64 before casting to FP32, and preserves TensorFlow-style
asymmetric SAME padding when `tf_padding` is enabled. The engine processes one
image per request.

The E2E test compares the full native logit vector and vocabulary through the
CLI and the C and C++ Task SDK consumers against Transformers. See
[ASSET_LICENSES.md](../../ASSET_LICENSES.md) for the test image.

## Quantization

The family builds FP32 only; FP8 and NVFP4 are not used and were not measured.
MobileNet V1 0.75 at 192x192 has about 2.6M parameters and 0.23 GFLOP of
multiply-adds per image; the largest model config (1.0 at 224x224) has 4.2M
parameters and 0.57 GFLOP. 13 of the 27 convolutions are depthwise 3x3, which
are memory bound and have no FP8 GEMM path, and the pointwise 1x1
convolutions are small (32 to 1,024 channels, the wide ones on 7x7 and 14x14
maps), so a batch-1 call is bound by kernel launches. TensorRT does not run NVFP4 on
convolutions.
