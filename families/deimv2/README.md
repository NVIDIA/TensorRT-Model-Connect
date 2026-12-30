# DEIMv2 DINOv3 detection

Builds `alessioarcara/deimv2-deimv2_dinov3_x_coco` at revision
`e045db5ceced93eabce064f06a7dd0005393181e` into one FP32 TensorRT detector.
The family owns DINOv3 feature extraction, multiscale/deformable decoding,
640x640 antialiased RGB resizing and ImageNet normalization, focal probabilities,
global top-query selection and conversion to original-image XYXY boxes.

Use `image_to_boxes` with one RGB UInt8 or finite Float32 `[0,1]` image.
`score_threshold` defaults to 0.3 and accepts finite values in `[0,1]`.
Outputs retain checkpoint-local class IDs, descending scores and continuous
original-image pixel coordinates. The family does not clip boxes or suppress
multiple class predictions for the same query.

The manifest compares a street image and its mirrored view through the public
SDK against Transformers 5.20.2. Gates require the same detection count and
class IDs, IoU at least 0.99, box error at most one pixel and score error at most
0.005. Native tests pin normalization, flattened focal ranking, repeated-query
labels and threshold equality.

## FP8 quantization (not shipped)

`--quantization` accepts only `none`, and FP8 was not measured. The detector
has 51M parameters: a DINOv3 ViT-S/16 backbone (12 layers, width 384, 1,600
patch tokens at 640x640), one encoder layer and six deformable decoder layers
over 300 queries. Its GEMMs are narrow (width 384 to 1,536, at most 1,600
rows), and deformable attention runs as grid sampling, not as GEMMs, so FP8
GEMMs would cover a small part of an already short engine time. The E2E gates
(IoU at least 0.99, box error at most one pixel, score error at most 0.005)
also leave little room for 8-bit rounding. No FP8 or NVFP4 checkpoint of this
model is published. The family builds FP32 only; a 16-bit build would be the
first step to a faster engine.
