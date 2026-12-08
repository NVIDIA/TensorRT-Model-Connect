# YOLOv8

This family builds the YOLOv8 detector `yolov8n` (`yolov8n.pt` of
`Ultralytics/YOLOv8`) for `image_to_boxes` as one TensorRT engine: 640 x 640
input, batch 1, fp16 or fp32 (the manifest uses fp16). The head is not end to
end: the engine reports every anchor with its box and strongest class, and the
runtime drops weak scores and runs greedy per-class non-max suppression.
`--quantization fp8` builds an FP8 engine (see below); the default stays
unquantized.

## FP8 quantization

`--quantization fp8` (with the default fp16 precision) quantizes 62 of the 63
convolutions of `yolov8n` to FP8. The default build is unchanged
(`--quantization none`). FP8 makes the plan 37% smaller (2.7 MiB) but is a
little slower than fp16 (0.93x to 0.96x at batch 1), and COCO AP drops by 0.4
point; 7% to 11% of the detections at score 0.25 change against PyTorch.

### Summary

Re-measured on the shipped code:

| Item | fp16 (default) | FP8 | FP8 vs fp16 |
|---|---|---|---|
| Latency, batch 1, B200 / B300 (TensorRT 11.4) | 0.318 / 0.290 ms | 0.334 / 0.313 ms | 0.95x / 0.93x |
| Latency, batch 1, B200 / B300 (TensorRT 11.1) | 0.317 / 0.291 ms | 0.331 / 0.314 ms | 0.96x / 0.93x |
| Bundle size | 7.3 MiB | 4.6 MiB | -37% |
| COCO AP, 500 held-out images (PyTorch fp32 0.3971) | 0.3971 | 0.3929 | -0.4 point |
| Detections that match PyTorch at score 0.25 (prec / rec) | 0.998 / 1.000 | 0.928 / 0.893 | 7% to 11% changed |
| Non-finite outputs (500 images, 20 stress inputs) | 0 | 0 | none |

Why FP8 is slower: the FP8 convolutions run on FP8 kernels, but bias, SiLU and
the Quantize of the next convolution are not fused into them. They run as extra
pointwise kernels (89 to 99 plan layers) and take the gain back; `yolov8n` is
small, so it is launch and pointwise bound. The sibling families `yolov5`
(`yolov5n`) and `yolo11` (`yolo11n`) gave the same result with the same recipe
(FP8 at 0.89x to 0.95x and 0.90x to 0.93x of fp16 at batch 1).

### Recipe

No FP8 or NVFP4 checkpoint of any YOLO detector exists on the Hub, and no
official quantization config exists for one. The recipe is the one of the
`yolov10` study: quantize the dense convolutions, keep the input convolution.
Each quantized convolution is built as
`input -> Quantize -> Dequantize(fp16) -> Convolution(+bias)`, with the kernel
`FP8 constant -> Dequantize(fp16, axis 0)`.

| Choice | Decision |
|---|---|
| Quantized (62 of 63 convolutions) | every dense convolution whose input and output channels are multiples of 16: Conv blocks, C2f, bottlenecks, SPPF, head box and class convolutions |
| fp16 | stem `model.0` (3 input channels), DFL decode, top-1 class |
| Weight scale | per output channel, amax / 448 of the batch-norm-folded kernel, at build time |
| Activation scale | static, per tensor, from `fp8_activation_scales.json`; ModelOpt 0.46.1 `FP8_DEFAULT_CFG` (max calibration) on the family's PyTorch reference, COCO 2017 validation images 0 to 255 of `detection-datasets/coco`, letterboxed like the runtime |
| Outlier rule | a scale above 20x the median of its kind (1x1 or spatial) stays fp16 (`null` in the file); measured: no outlier (median amax 11.0, largest 178) |
| Dequantize type | fp16; no non-finite value, fp32 Dequantize was not needed |
| Scale key | stem width, classes, input size plus two weight sums, so other widths or weights raise instead of using wrong scales |
| Refused | fp32 precision, an already quantized checkpoint, a model config without scales, other `--quantization` values |

To support another model config, run
`python -m families.yolov8.calibrate_fp8_scales fetch --out <dir>` and then
`calibrate --model-dir <checkpoint> --images <dir>`, and add the printed table
to `fp8_activation_scales.json`.

### Method

- GPUs: B200 and B300, one GPU per job; TensorRT 11.4.0.106 (target) and
  11.1.0.106.
- Quality: COCO 2017 validation images 300 to 799 of `detection-datasets/coco`
  (500 held out; 0 to 255 are the calibration set), letterboxed like the
  runtime. AP is `pycocotools` COCO AP (IoU 0.50 to 0.95), comparable only
  inside these tables. Agreement: detections at score 0.25 matched to the
  PyTorch fp32 detections (same class, IoU at least 0.5, NMS IoU 0.7 on both
  sides).
- Non-finite scan: the 500 images and 3 stress inputs (noise, black, white).
- Speed: CUDA graph replay, median of 9 interleaved rounds, all variants of a
  row in one job. Batch 8 is a scratch build (the family builds batch 1 only).
- E2E: the `yolov8n-fp8` premerge case builds the FP8 bundle and runs the
  native runtime and both SDK consumers against PyTorch. Each detection must
  match a PyTorch detection of the same class with box IoU at least 0.97 and
  score error at most 0.15; detections within 0.05 of the 0.25 threshold may
  appear or vanish. The calibrated build has IoU 0.990 and score error 0.089
  through the CLI (its own JPEG decode) and 0.0003 through the SDK consumers;
  builds with the activation scales multiplied by 0.1 (missed detection), 0.3
  (wrong class) and also 3 (score error 0.29) fail.

### Study results

Speed and size (x is fp16 time over FP8 time):

| GPU | TensorRT | fp32 ms | fp16 ms | FP8 ms | x batch 1 | batch 8 fp16 / FP8 ms | x batch 8 | plan MiB fp16 to FP8 |
|---|---|---|---|---|---|---|---|---|
| B200 | 11.4 | 0.477 | 0.317 | 0.335 | 0.95 | 0.612 / 0.673 | 0.91 | 7.36 to 4.60 |
| B300 | 11.4 | 0.455 | 0.287 | 0.312 | 0.92 | 0.578 / 0.643 | 0.90 | 7.38 to 4.72 |
| B200 | 11.1 | - | 0.321 | 0.332 | 0.97 | 0.597 / 0.672 | 0.89 | 7.33 to 4.62 |

Quality, B200, TensorRT 11.4 (B300 and TensorRT 11.1 within 0.0003 AP):

| Engine | AP | AP50 | prec / rec vs PyTorch | box IoU | score error |
|---|---|---|---|---|---|
| PyTorch fp32 | 0.3971 | 0.5389 | - | - | - |
| fp32 engine | 0.3967 | 0.5391 | 0.999 / 1.000 | 0.9996 | 0.0005 |
| fp16 engine | 0.3969 | 0.5387 | 0.998 / 1.000 | 0.995 | 0.0008 |
| FP8 engine | 0.3922 | 0.5336 | 0.926 / 0.888 | 0.955 | 0.042 |
| FP8 without the six last head convolutions | 0.3931 | 0.5338 | 0.931 / 0.892 | 0.962 | 0.040 |

The variant without the six last head convolutions (56 quantized) runs at 0.95x
(B200) and 0.91x (B300) of fp16 at batch 1, so keeping the head in fp16 does
not help either.

### NVFP4 (not tried)

TensorRT does not support NVFP4 on convolutions (4-D tensors), and the model
has no large matmul. The engine is launch bound, not weight-bandwidth bound,
so 4-bit weights would not help.

### What was not tried

| Item | Note |
|---|---|
| Percentile or entropy calibration, per-tensor weight scales | not measured |
| A SiLU form that TensorRT might fuse into the FP8 convolution epilogue | not measured |
| Larger widths (s, m, l, x), full 5000-image COCO validation, H100, GB300 | not measured; the family builds only `yolov8n` |

### When to revisit

- A TensorRT release that fuses bias, SiLU and the next Quantize into the FP8
  convolution epilogue (as it does for most fp16 convolutions).
- The family adds a larger width: on `yolov10x` the same recipe reached fp16
  speed with a 43% smaller plan, so a large YOLOv8 may be worth a new
  measurement.

Batch 8 gave a lower ratio than batch 1, so larger batches alone do not change
the result.
