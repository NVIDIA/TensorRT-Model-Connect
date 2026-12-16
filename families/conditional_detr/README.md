# Conditional DETR

The family builds [Fashion Object Detection](https://huggingface.co/yainage90/fashion-object-detection)
for the `image_to_boxes` task. The TensorRT network owns the timm ResNet-50
backbone, Conditional DETR transformer, class logits and box regression. It
uses FP32 throughout, including attention accumulations, normalization and
the inverse-logit reference-point update.

The native task accepts one RGB image at a time and preserves aspect ratio
when it resizes the input. It returns at most 100 boxes in original image
coordinates, ranked by sigmoid score with a confidence threshold of 0.4.

The E2E uses the exact checkpoint revision in the manifest, with the
Transformers processor and PyTorch model as its reference. See
[asset licenses](../../ASSET_LICENSES.md) for the test photograph.
