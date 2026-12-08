# Distilled DeiT image classification

The `deit` family qualifies
[facebook/deit-base-distilled-patch16-384](https://huggingface.co/facebook/deit-base-distilled-patch16-384)
for the `image_to_class_scores` task. It builds a single-image FP32 TensorRT
engine and returns the mean of the class-token and distillation-token logits
with the checkpoint's class labels.

The runtime accepts RGB input. It uses Pillow-compatible bicubic resize to the
configured square, center crops to the model's patch grid, and normalizes each
channel before patch projection. The family E2E checks all logits and labels
against Transformers. See [Asset Licenses](../../ASSET_LICENSES.md) for the
test photograph.
