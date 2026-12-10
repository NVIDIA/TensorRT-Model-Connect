# LW-DETR

This family runs [AnnaZhang/lwdetr_small_60e_coco](https://huggingface.co/AnnaZhang/lwdetr_small_60e_coco)
for the `image_to_boxes` task. It reads the safetensors checkpoint directly and builds a
strongly typed FP32 TensorRT engine covering the interleaved window/global ViT backbone,
multi-scale C2F projector, two-stage encoder proposal selection, and deformable-attention
decoder.

The native runtime accepts one RGB image, resizes it to the checkpoint's fixed input size
with ImageNet normalization, and returns up to 100 query/class detections with sigmoid
scores strictly above 0.5 in original-image XYXY pixel coordinates. The test image is
covered by the terms referenced in [`ASSET_LICENSES.md`](../../ASSET_LICENSES.md).

The premerge case `lwdetr-small-60e-coco` compares native CLI and C/C++ Task SDK detections
against the offline Hugging Face FP32 reference.
