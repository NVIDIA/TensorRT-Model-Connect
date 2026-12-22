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

## FP8 quantization

`--quantization fp8` (with the default fp16 precision) quantizes the encoder
MLPs of `yainage90/fashion-object-detection` to FP8. The default build is
unchanged (`--quantization none`). FP8 makes the plan 5% smaller, keeps the
speed of the fp16 engine, and finds 229 of the 232 PyTorch FP32 detections
(fp16: 230 to 231).

| Item (TensorRT 11.5, batch 1, CUDA graph, 800x1066) | fp16 (default) | FP8 | FP8 vs fp16 |
|---|---|---|---|
| Latency, B200 | 2.161 ms | 2.066 ms | 1.05x |
| Latency, B300 | 1.981 ms | 1.949 ms | 1.02x |
| Plan size | 107.7 MiB | 102.2 MiB | -5% |
| Found PyTorch detections, B200 / B300 (of 232) | 231 / 230 | 229 / 229 | -2 |
| Mean box IoU of the found detections | 0.999 | 0.994 | -0.005 |
| Non-finite outputs | 0 | 0 | none |

Quality is measured on 200 COCO val2017 images (every 12th row of the first
`detection-datasets/coco` validation shard), against the transformers FP32
model at score 0.4: a detection is found when the engine has one of the same
class with IoU at least 0.5.

Why there is no speed gain: the engine is launch bound (about 310 plan layers),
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
| fp16 | ResNet-50 backbone and input projection (convolutions), encoder attention projections, layer norms |
| float32 | decoder, class and box heads (no FP8 path) |
| Graph | `input -> Quantize -> Dequantize(fp16) -> MatMul`; weight `FP8 constant -> Dequantize(fp16)` |
| Weight scale | per tensor, amax / 448 of each linear, at build time (FP8 weights not stored) |
| Activation scale | static, per tensor, amax / 448 (max calibration) over 512 COCO validation images at native size, batch 1, from a float32 engine of this family; stored in `fp8_activation_scales.json` |
| Outlier rule | a scale above 20x the median of its kind, or an all-zero input, stays fp16; measured: none |
| Scale key | model config plus weight sums, so other checkpoints raise instead of using wrong scales |
| Refused | fp32 precision, an already quantized checkpoint, a model config without scales, other `--quantization` values |

To support another checkpoint, run `python -m
families.conditional_detr.calibrate_fp8_scales --model-dir <checkpoint>` and
commit the updated `fp8_activation_scales.json`.

TensorRT picks real FP8 GEMMs for the 12 linears (18 FP8 layers in the plan).

Parts measured (TensorRT 11.5, batch 1, CUDA graph, 800x1066; found detections
of 232):

| Variant on top of fp16 | B200 | B300 | Found B200 / B300 |
|---|---|---|---|
| none (fp16) | 2.095 ms | 1.970 ms | 231 / 230 |
| encoder MLP (shipped) | 2.063 ms | 2.036 ms | 229 / 229 |
| encoder MLP + q, k, v | 2.061 ms | 1.964 ms | 219 / 220 |
| encoder MLP + `out_proj` | 2.068 ms | 1.951 ms | 225 / 226 |
| all convolutions (per-channel weights) | 2.111 ms | 2.016 ms | 201 / 201 |
| 1x1 convolutions only | 2.191 ms | 2.090 ms | 208 / 208 |
| all convolutions + encoder MLP | 2.097 ms | 2.001 ms | 204 / 204 |

The `fashion-object-detection-fp8` premerge case builds the FP8 bundle and runs
the native runtime and both SDK consumers against PyTorch; each detection must
match with box IoU at least 0.99 and score error at most 0.02. The calibrated
build has IoU 0.997 or better and score error 0.005 or less; builds with the
activation scales multiplied by 0.1 or 0.3 fail (IoU 0.946 and 0.974, score
error 0.18 and 0.06).
