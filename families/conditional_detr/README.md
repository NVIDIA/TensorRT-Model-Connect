# Conditional DETR

The family builds [Fashion Object Detection](https://huggingface.co/yainage90/fashion-object-detection)
for the `image_to_boxes` task. The TensorRT network owns the timm ResNet-50
backbone, Conditional DETR transformer, class logits and box regression.

The default precision is fp16: the ResNet-50 backbone, the input projection and
the encoder run in fp16, while the decoder, the heads and the inverse-logit
reference-point update stay float32. `--precision fp32` builds the whole graph
in float32 with TF32 off. The engine input and outputs are float32 in both
precisions.

| GPU (TensorRT 11.5, batch 1, CUDA graph, 800x1066) | fp32 | fp16 | Speedup |
|---|---|---|---|
| B200 | 7.16 ms | 2.16 ms | 3.3x |
| B300 | 7.26 ms | 2.05 ms | 3.5x |

The plan shrinks from 168 to 108 MiB. On 200 COCO val2017 images (every 12th
row of the first `detection-datasets/coco` validation shard) the fp16 engine
finds 231 of the 232 PyTorch FP32 detections above score 0.4 again (same
class, mean IoU 0.999). No non-finite output.

The decoder stays float32 because an fp16 decoder is wrong: its outputs become
NaN from the fifth decoder layer on. Keeping only the decoder attention in
float32 still loses about 10% of the detections.

The native task accepts one RGB image at a time and preserves aspect ratio
when it resizes the input. It returns at most 100 boxes in original image
coordinates, ranked by sigmoid score with a confidence threshold of 0.4.

The E2E uses the exact checkpoint revision in the manifest, with the
Transformers processor and PyTorch model as its reference. See
[asset licenses](../../ASSET_LICENSES.md) for the test photograph.
