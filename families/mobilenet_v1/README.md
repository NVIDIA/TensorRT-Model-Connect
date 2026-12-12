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
