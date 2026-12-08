# DAB-DETR ResNet-50

This family runs [IDEA-Research/dab-detr-resnet-50](https://huggingface.co/IDEA-Research/dab-detr-resnet-50)
for the `image_to_boxes` task. It reads the original timm-backed safetensors
checkpoint and builds a strongly typed FP32 TensorRT engine. The decoder refines
four-dimensional anchor boxes at each layer and modulates the cross-attention
position signal by the anchor width and height.

The native runtime accepts one RGB image, applies the checkpoint's resize and
normalization, and returns up to 100 query/class pairs with sigmoid scores
strictly above 0.4. Box corners are in original-image pixel coordinates.
The checkpoint and test image are covered by the terms referenced in
[`ASSET_LICENSES.md`](../../ASSET_LICENSES.md).

The premerge case `dab-detr-resnet-50` compares native CLI and Task SDK detections
against the offline Hugging Face FP32 reference.
