# YOLOv10

This family builds YOLOv10 detectors (`jameslahm/yolov10n`, `yolov10s`,
`yolov10x`) for `image_to_boxes` as one end-to-end TensorRT engine: 640 x 640
input, batch 1, fp16 or fp32 (the manifests use fp16). The one-to-one head emits
one box per object, so decode and top-k run in the engine and no non-max
suppression is needed. `--quantization fp8` builds an FP8 engine for
`yolov10x` (see below); the default stays unquantized.

## FP8 quantization

`--quantization fp8` (with the default fp16 precision) quantizes the
convolutions of `jameslahm/yolov10x` to FP8. The default build is unchanged
(`--quantization none`). FP8 makes the plan 43% smaller at the fp16 latency
and lowers COCO AP by 0.3 point. yolov10n and yolov10s have no FP8 scales and
raise: FP8 is slower than fp16 for them (0.93x / 0.97x) and loses 0.35 to 0.9
AP point.

### Summary

| Item | fp16 (default) | FP8 | FP8 vs fp16 |
|---|---|---|---|
| yolov10x latency, batch 1, B200 / B300 (TensorRT 11.4) | 1.412 / 1.327 ms | 1.381 / 1.326 ms | 1.02x / 1.00x |
| yolov10x bundle size | 61.9 MiB | 35.4 MiB | -43% |
| yolov10x COCO AP, B200 / B300 (PyTorch fp32 0.5731) | 0.5731 / 0.5731 | 0.5697 / 0.5701 | -0.3 point |
| Detections vs PyTorch at score 0.25 (prec / rec) | 0.998 / 1.000 | 0.977 / 0.959 | 2% of the detections change |
| Non-finite outputs (500 images, 20 stress inputs) | 0 | 0 | none |

Why there is no speedup: the FP8 convolutions are about 11% faster than the
fp16 ones, but the bias, SiLU and the Quantize of the next convolution are not
fused into the FP8 convolution. They run as separate pointwise kernels (62 in
the fp16 plan, 104 in the FP8 plan) and take the gain back. The depthwise
convolutions (about a sixth of the time) have no FP8 kernel and stay fp16.

### Recipe

No FP8 or NVFP4 checkpoint of any YOLO detector exists on the Hub, and no
official quantization config exists for one. The recipe follows the convolution
guidance used for the `stable_diffusion` FP8 build: quantize the convolutions,
keep the input convolution. Each quantized convolution is built as
`input -> Quantize -> Dequantize(fp16) -> Convolution(+bias)`, with the kernel
`FP8 constant -> Dequantize(fp16, axis 0)`. FP8 weights are made at build time
and never stored.

| Choice | Decision |
|---|---|
| Quantized (108 of 173 convolutions in yolov10x) | every dense convolution whose input and output channels are multiples of 16: Conv blocks, C2f, bottleneck 3x3, CIB 1x1, SCDown `cv1`, SPPF, PSA `cv1`, `cv2`, `attn.qkv`, `attn.proj`, `ffn`, head dense steps and the final box and class convolutions |
| fp16 | stem `model.0` (3 input channels), all 64 depthwise convolutions (CIB, SCDown `cv2`, PSA `attn.pe`, class branch), attention matmuls and softmax, DFL decode and top-k |
| Weight scale | per output channel, amax / 448 of the batch-norm-folded kernel, at build time |
| Activation scale | static, per tensor, from `fp8_activation_scales.json`; ModelOpt 0.46.1 `FP8_DEFAULT_CFG` (max calibration) on the family's PyTorch reference, COCO 2017 validation images 0 to 255 of `detection-datasets/coco`, letterboxed like the runtime |
| Outlier rule | a scale above 20x the median of its kind (1x1 or spatial) stays fp16 (`null` in the file); measured: no outlier (largest input amax 164, median 14.5) |
| Dequantize type | fp16; no non-finite value, fp32 Dequantize was not needed |
| Scale key | model config (architecture, classes, input size) plus two weight sums, so other weights or input sizes raise instead of using wrong scales |
| Refused | fp32 precision, an already quantized checkpoint, a model config without scales, other `--quantization` values |

To support another model config, run
`python -m families.yolov10.calibrate_fp8_scales fetch --out <dir>` and then
`calibrate --model-dir <checkpoint> --images <dir>`, and add the printed table
to `fp8_activation_scales.json`.

### Method

- GPUs: B200 and B300, one GPU per job; TensorRT 11.4.0.106 (target) and
  11.1.0.106.
- Quality: COCO 2017 validation images 300 to 799 of `detection-datasets/coco`
  (500 held out, disjoint from the 256 calibration images), letterboxed like the
  runtime. AP is `pycocotools` COCO AP (IoU 0.50 to 0.95) of the 300 detections
  per image, comparable only inside these tables. Agreement: detections at score
  0.25 matched to the PyTorch fp32 detections (same class, IoU at least 0.5).
- Non-finite scan: the 500 images and 20 stress inputs (noise, constants).
- Speed: CUDA graph replay, median of 9 interleaved rounds of 200 calls. Batch 8
  is a scratch build (the family builds batch 1 only).
- E2E: the `yolov10x-fp8` premerge case builds the FP8 bundle and runs the
  native runtime and both SDK consumers. Each detection must match a PyTorch
  detection of the same class with box IoU at least 0.97 and score error at most
  0.012; detections within 0.05 of the 0.25 threshold may appear or vanish.
  The calibrated build has IoU 0.996 and score error 0.005; builds with the
  activation scales multiplied by 0.1 or 0.3 fail (missed detection, score error
  0.023); x3 scales pass (over-scaling only loses resolution near zero).

### Results

Speed and size, yolov10x (x is fp16 time over FP8 time):

| GPU | TensorRT | fp32 ms | fp16 ms (default) | FP8 ms | x batch 1 | x batch 8 | plan MiB fp16 to FP8 |
|---|---|---|---|---|---|---|---|
| B200 | 11.4 | 2.022 | 1.412 | 1.381 | 1.02 | 0.99 | 62.0 to 35.5 |
| B300 | 11.4 | 1.931 | 1.327 | 1.326 | 1.00 | 0.99 | 62.0 to 35.5 |
| B200 | 11.1 | 2.025 | 1.402 | 1.386 | 1.01 | 1.02 | 61.6 to 35.1 |
| B300 | 11.1 | 1.912 | 1.305 | 1.333 | 0.98 | 1.02 | 61.7 to 35.2 |

Quality, yolov10x, TensorRT 11.4 (11.1 gives the same numbers):

| Engine | AP B200 / B300 | AP50 B200 / B300 | prec / rec vs PyTorch | box IoU | score error |
|---|---|---|---|---|---|
| PyTorch fp32 | 0.5731 | 0.7334 | - | - | - |
| fp32 engine | 0.5730 | 0.7334 | 1.000 / 0.999 | 1.000 | 0.0006 |
| fp16 engine (default) | 0.5731 / 0.5731 | 0.7338 / 0.7337 | 0.998 / 1.000 | 0.995 | 0.0008 |
| FP8 engine | 0.5697 / 0.5701 | 0.7302 / 0.7294 | 0.977 / 0.959 | 0.983 | 0.024 |

Kernel time per group, yolov10x, batch 1, B200, TensorRT 11.4 (layer profiler,
ms (count)):

| Kernel group | fp16 | FP8 |
|---|---|---|
| dense convolutions | 1.415 (111) | 1.212 FP8 (108) + 0.049 fp16 (3) |
| depthwise convolutions | 0.531 (64) | 0.529 (64) |
| bias + SiLU (+ Quantize) pointwise | 0.484 (62) | 0.800 (104) |
| layout transposes | 0.343 (47) | 0.386 (54) |
| other | 0.326 | 0.175 |
| sum | 3.09 | 3.15 |

Variants measured earlier (TensorRT 11.4, B200 speed vs fp16):

| Variant | x batch 1 / batch 8 | plan MiB | AP B200 / B300 |
|---|---|---|---|
| recipe above | 1.02 / 1.00 | 35.5 | 0.5707 / 0.5720 |
| per-tensor weight scale (ModelOpt default) | 1.01 / - | 35.4 | 0.5681 / 0.5681 |
| without the six last head convolutions | 1.00 / - | 35.4 | 0.5699 / 0.5699 |
| 3x3 convolutions only (33) | 1.01 / 1.02 | 55.4 | 0.6014 (100 images, fp16 0.5953) |
| 1x1 convolutions only (75) | 0.96 / 0.95 | 42.4 | 0.5956 (100 images, fp16 0.5953) |
| builder optimization level 3 / 5 | 1.00 / 1.01 | 35.2 | - |
| depthwise convolutions in FP8 | build fails on 11.4 ("no tactics") | | |
| yolov10n | 0.93 (B300 0.92) / 0.88 | 6.2 to 4.5 | 0.4128 / 0.4102 (fp16 0.4190) |
| yolov10s | 0.97 (B300 0.95) / 0.95 (0.94) | 15.7 to 9.5 | 0.4865 / 0.4882 (fp16 0.4917) |

### NVFP4 (not tried)

TensorRT does not support NVFP4 on convolutions (4-D tensors), and the only
matmuls of the model (the PSA attention) are a negligible share of the time.

### What was not tried

| Item | Note |
|---|---|
| FP8 attention matmuls, percentile or entropy calibration | not measured |
| A SiLU form that TensorRT might fuse into the FP8 convolution epilogue | not measured |
| Full 5000-image COCO validation, H100 | not measured |

### When to revisit

- A TensorRT release that fuses bias, SiLU and the next Quantize into the FP8
  convolution epilogue (as it does for most fp16 convolutions): the saved 0.15
  to 0.2 ms of convolution time would then show up as a speedup.
- A TensorRT FP8 kernel for depthwise convolutions.

Batch 8 gave the same ratio as batch 1, so larger batches alone do not change
the result.
