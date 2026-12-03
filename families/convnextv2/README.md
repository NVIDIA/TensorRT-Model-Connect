# ConvNeXt V2

This family supports the [facebook/convnextv2-base-22k-384](https://huggingface.co/facebook/convnextv2-base-22k-384)
classifier through `image_to_class_scores`. The model returns 1,000 logits in
checkpoint label order. The runtime uses the 384 × 384 bicubic resize and
normalization from the checkpoint's image processor.

Build with `--precision fp32`. The strongly typed TensorRT graph uses FP32
throughout, including the spatial sum of squares and channel mean in Global
Response Normalization, convolution accumulation, layer normalization, and
spatial pooling. The engine uses one image per request.

The E2E test compares the full native logit vector and vocabulary against
Transformers. See [ASSET_LICENSES.md](../../ASSET_LICENSES.md) for the test image.
