# DAB-DETR ResNet-50

This family runs [IDEA-Research/dab-detr-resnet-50](https://huggingface.co/IDEA-Research/dab-detr-resnet-50)
for the `image_to_boxes` task. It reads the original timm-backed safetensors
checkpoint and builds a strongly typed TensorRT engine. The decoder refines
four-dimensional anchor boxes at each layer and modulates the cross-attention
position signal by the anchor width and height.

The default precision is fp16: the ResNet-50 backbone, the input projection and
the encoder run in fp16, while the decoder, the anchor updates and the heads stay
float32. `--precision fp32` builds the whole graph in float32 with TF32 off. The
engine input and outputs are float32 in both precisions.

| GPU (TensorRT 11.5, batch 1, CUDA graph, 800x1066) | fp32 | fp16 | Speedup |
|---|---|---|---|
| B200 | 7.59 ms | 2.46 ms | 3.1x |
| B300 | 7.73 ms | 2.40 ms | 3.2x |

The plan shrinks from 170 to 110 MiB. On 200 COCO val2017 images (every 12th row
of the first `detection-datasets/coco` validation shard) the COCO AP is 0.496 for
PyTorch FP32, 0.496 for the fp32 engine and 0.496 for the fp16 engine; 1009 of
the 1011 PyTorch detections above score 0.4 are found again (same class, mean IoU
0.999). No non-finite output.

The decoder stays float32 because an fp16 decoder is wrong: the COCO AP drops to
0.19. Keeping the decoder attention in float32 recovers the AP on a 50-image
check, but the boxes drift more (mean IoU 0.989 against 0.999), so the whole
decoder stays float32.

The native runtime accepts one RGB image, applies the checkpoint's resize and
normalization, and returns up to 100 query/class pairs with sigmoid scores
strictly above 0.4. Box corners are in original-image pixel coordinates.
The test image is covered by the terms referenced in
[`ASSET_LICENSES.md`](../../ASSET_LICENSES.md).

The premerge cases `dab-detr-resnet-50` (fp32) and `dab-detr-resnet-50-fp16` compare
native CLI and Task SDK detections against the offline Hugging Face FP32 reference.
