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

## FP8 quantization study (not shipped)

FP8 was measured and is not offered: it does not make the engine faster and it costs
detection quality. No ModelOpt FP8 or NVFP4 checkpoint of LW-DETR exists, so the study
self-quantized the original checkpoint: per-tensor FP8 weights (`amax / 448`) and static
input scales (max over 512 COCO val2017 images that are not in the evaluation set) on the
query, key, value, attention output and the two MLP projections of all 10 ViT layers
(the public ViT recipes); the projector convolutions, the decoder (FP8 on its deformable
sampling projections is unsafe, see rt_detr_v2) and the heads stayed unquantized. The
plan inspector shows the 60 projections lowered to FP8 GEMMs. Measured with TensorRT
11.5, batch 1, CUDA graph, against the fp16 default; quality on the 200 evaluation images
above (COCO AP and the PyTorch FP32 detections above score 0.5 found again):

| Checkpoint | GPU | fp16 | FP8 | Plan fp16 / FP8 | AP fp16 / FP8 | Detections found fp16 / FP8 |
|---|---|---|---|---|---|---|
| small (this family) | B200 | 0.875 ms | 0.895 ms (0.98x) | 34 / 31 MiB | 0.541 / 0.528 | 910 / 817 of 925 |
| small (this family) | B300 | 0.833 ms | 0.827 ms (1.01x) | 35 / 31 MiB | 0.540 / 0.528 | 915 / 817 of 925 |
| xlarge (local patch) | B200 | 2.05 ms | 1.99 ms (1.03x) | 240 / 174 MiB | 0.610 / 0.604 | 1077 / 1054 of 1081 |
| xlarge (local patch) | B300 | 2.15 ms | 1.91 ms (1.13x) | 241 / 174 MiB | 0.614 / 0.595 | 1076 / 1050 of 1081 |

Smaller recipes on the small checkpoint (B200) do not remove the loss: MLP only 0.866 ms
and AP 0.534 (869 found), no `fc2` 0.901 ms and AP 0.524, no attention output 0.897 ms
and AP 0.532. The reason is the time split: the ViT backbone is 42% (small, 0.37 of
0.87 ms) and 36% (xlarge, 0.74 of 2.05 ms) of the fp16 engine and is itself not GEMM
bound (FP8 backbone alone: 0.37 -> 0.40 ms small, 0.744 -> 0.735 ms xlarge); the
deformable decoder and the proposal selection take about half of the time. NVFP4 was not
built: 4-bit weights cannot help where 8-bit weights do not.

`AnnaZhang/lwdetr_xlarge_60e_coco` (and other checkpoints whose 2x feature level has
border anchors outside (0.01, 0.99), or with an infinite BatchNorm running variance) is not
supported by this family; it was measured with a local patch that follows the
Transformers reference. That reference returns all-NaN logits for about 3% of the COCO
images (2 of 60 checked), when zeroed border anchors enter the top 300 proposals, which
the native runtime refuses.
