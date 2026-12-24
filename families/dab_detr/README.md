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

## FP8 quantization

`--quantization fp8` (with the default fp16 precision) quantizes the encoder
MLPs of `IDEA-Research/dab-detr-resnet-50` to FP8. The default build is
unchanged (`--quantization none`). FP8 makes the plan 5% smaller and keeps the
speed of the fp16 engine and the COCO AP.

| Item (TensorRT 11.5, batch 1, CUDA graph, 800x1066) | fp16 (default) | FP8 | FP8 vs fp16 |
|---|---|---|---|
| Latency, B200 | 2.519 ms | 2.516 ms | 1.00x |
| Latency, B300 | 2.396 ms | 2.374 ms | 1.01x |
| Plan size | 109.5 MiB | 103.6 MiB | -5% |
| COCO AP, B200 / B300 (PyTorch FP32 0.496) | 0.496 / 0.496 | 0.495 / 0.496 | unchanged |
| Found PyTorch detections, B200 / B300 (of 1011) | 1009 / 1009 | 1002 / 1000 | -0.8% |
| Mean box IoU of the found detections | 0.999 | 0.995 | -0.004 |
| Non-finite outputs | 0 | 0 | none |

Quality is measured on 200 COCO val2017 images (every 12th row of the first
`detection-datasets/coco` validation shard), against the transformers FP32
model at score 0.4: a detection is found when the engine has one of the same
class with IoU at least 0.5. AP is `pycocotools` COCO box AP on these images.

Why there is no speed gain: the engine is launch bound (about 370 plan layers),
the encoder GEMMs have at most about 1000 rows, the convolutions get no gain
from FP8 (table below), and the decoder runs in float32 (see above), so it has
no FP8 path.

### Recipe

No FP8 checkpoint of this model exists on the Hub, and no official quantization
config exists for it. Each part was measured alone on top of the fp16 engine,
and every part that loses detections was put back to fp16.

| Choice | Decision |
|---|---|
| Quantized (12 linears) | `fc1`, `fc2` of the 6 encoder layers |
| fp16 | ResNet-50 backbone and input projection (convolutions), encoder attention projections and query scale MLP, layer norms |
| float32 | decoder, class and box heads (no FP8 path) |
| Graph | `input -> Quantize -> Dequantize(fp16) -> MatMul`; weight `FP8 constant -> Dequantize(fp16)` |
| Weight scale | per tensor, amax / 448 of each linear, at build time (FP8 weights not stored) |
| Activation scale | static, per tensor, amax / 448 (max calibration) over 512 COCO validation images at native size, batch 1, from a float32 engine of this family; stored in `fp8_activation_scales.json` |
| Outlier rule | a scale above 20x the median of its kind, or an all-zero input, stays fp16; measured: none |
| Scale key | model config plus weight sums, so other checkpoints raise instead of using wrong scales |
| Refused | fp32 precision, an already quantized checkpoint, a model config without scales, other `--quantization` values |

To support another checkpoint, run `python -m
families.dab_detr.calibrate_fp8_scales --model-dir <checkpoint>` and commit the
updated `fp8_activation_scales.json`.

TensorRT picks real FP8 GEMMs for the 12 linears (18 FP8 layers in the plan).

Parts measured (TensorRT 11.5, batch 1, CUDA graph, 800x1066):

| Variant on top of fp16 | B200 | B300 | AP B200 / B300 | Found B200 / B300 (of 1011) |
|---|---|---|---|---|
| none (fp16) | 2.454 ms | 2.341 ms | 0.496 / 0.496 | 1009 / 1009 |
| encoder MLP (shipped) | 2.455 ms | 2.401 ms | 0.495 / 0.496 | 1002 / 1000 |
| encoder MLP + q, k, v | 2.462 ms | 2.337 ms | 0.495 / 0.495 | 991 / 993 |
| encoder MLP + `out_proj` | 2.524 ms | 2.345 ms | 0.496 / 0.496 | 1000 / 1000 |
| all convolutions (per-channel weights) | 2.511 ms | 2.383 ms | 0.492 / 0.492 | 958 / 958 |
| 1x1 convolutions only | 2.592 ms | 2.469 ms | 0.491 / 0.491 | 968 / 968 |
| all convolutions + encoder MLP | 2.482 ms | 2.376 ms | 0.492 / 0.492 | 958 / 955 |

The `dab-detr-resnet-50-fp8` premerge case builds the FP8 bundle and runs the
native runtime and both SDK consumers against PyTorch; each detection must match
with box IoU at least 0.99 and score error at most 0.01. The calibrated build
has IoU 0.998 or better and score error 0.001 or less; builds with the
activation scales multiplied by 0.1 or 0.3 fail (IoU 0.966 and 0.981, score
error 0.13 and 0.027).
