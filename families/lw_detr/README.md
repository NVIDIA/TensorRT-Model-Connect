# LW-DETR

This family runs [AnnaZhang/lwdetr_small_60e_coco](https://huggingface.co/AnnaZhang/lwdetr_small_60e_coco)
for the `image_to_boxes` task. It reads the safetensors checkpoint directly and builds a
strongly typed TensorRT engine covering the interleaved window/global ViT backbone,
multi-scale C2F projector, two-stage encoder proposal selection, and deformable-attention
decoder.

The default precision is fp16: the ViT backbone and the projector run in fp16, while the
proposal selection, the decoder and the heads stay float32 (top-k and box refinement keep
the reference precision). `--precision fp32` builds the whole graph in float32 with TF32
off. The engine input and outputs are float32 in both precisions.

| GPU (TensorRT 11.5, batch 1, CUDA graph) | fp32 | fp16 | Speedup |
|---|---|---|---|
| B200 | 2.57 ms | 0.87 ms | 2.9x |
| B300 | 2.49 ms | 0.83 ms | 3.0x |

The plan shrinks from 47 to 34 MiB. On 200 COCO val2017 images (every 12th row of the
first `detection-datasets/coco` validation shard) the COCO AP is 0.540 for PyTorch FP32,
0.540 for the fp32 engine and 0.540 to 0.541 for the fp16 engine; 910 to 915 of the 925
PyTorch detections above score 0.5 are found again (same class, mean IoU 0.997). No
non-finite output.

The native runtime accepts one RGB image, resizes it to the checkpoint's fixed input size
with ImageNet normalization, and returns up to 100 query/class detections with sigmoid
scores strictly above 0.5 in original-image XYXY pixel coordinates. The test image is
covered by the terms referenced in [`ASSET_LICENSES.md`](../../ASSET_LICENSES.md).

The premerge cases `lwdetr-small-60e-coco` (fp32) and `lwdetr-small-60e-coco-fp16` compare
native CLI and C/C++ Task SDK detections against the offline Hugging Face FP32 reference.
