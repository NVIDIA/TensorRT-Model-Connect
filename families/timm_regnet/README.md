# timm RegNet

This family builds `timm/regnety_040.ra3_in1k` (RegNetY-4.0GF, 224 x 224) for
`image_to_class_scores` as one TensorRT engine at batch 1. The manifest builds
fp16 (fp32 is also supported). `quantization=fp8` builds an FP8 engine (see
below).

## FP8 quantization

`trtmc build ... --quantization fp8` (precision fp16) self-quantizes the original
checkpoint at build time; no FP8 checkpoint exists for these classifiers and no FP8
weights are stored. The default stays `none`. The dense 1x1 convolutions of every block run
as FP8 convolutions: the batch norm is folded in first, the weight gets one e4m3 scale per
output channel (`max(abs(weight)) / 448`), and the input a static per-tensor scale from
`fp8_activation_scales.json`, calibrated once with `calibrate_fp8_scales.py` (ModelOpt
`FP8_DEFAULT_CFG`, max calibration). Users do not run calibration. Only
`regnety_040.ra3_in1k` is calibrated; another checkpoint or input size is refused with an
error that names the calibration tool, and an already quantized checkpoint is refused too.

FP8 does not make this model faster (0.92x to 0.94x of fp16); the gain is the plan size
(24% smaller).

| Choice | Decision |
|---|---|
| Quantized (48 of 115 convolutions) | `conv1`, `conv3` and the downsample shortcut of every block; `conv1` and the downsample share one Quantize of the block input |
| fp16 | the 3x3 stem, the 22 grouped 3x3 `conv2` (in FP8 TensorRT splits a grouped convolution into one convolution per group, about 2x slower), the 44 squeeze-excitation convolutions on the pooled map, the classifier |
| Weight scale | per output channel, amax / 448 of the folded kernel, fp32 scale, at build time |
| Activation scale | static per tensor, ModelOpt max calibration on 500 images, amax / 448 |
| Outlier rule | a scale above 20x the median would be `null` (fp16); measured: none |
| Dequantize type | fp16 (no non-finite output, fp32 Dequantize not needed) |

### Results

`timm/regnety_040.ra3_in1k`, batch 1, TensorRT 11.4, builder optimization level 3 (the
family default) for both engines. x is fp16 time over FP8 time.

| GPU | fp16 ms | FP8 ms | x | plan MiB fp16 to FP8 |
|---|---|---|---|---|
| B200 | 0.457 | 0.494 | 0.92 | 42.9 to 32.5 (-24%) |
| B300 | 0.470 | 0.500 | 0.94 | 43.0 to 31.7 (-26%) |

Quality on 1500 held-out ImageNet validation images (batch 1, TensorRT 11.4):

| Engine | Top-1 | Agreement with PyTorch | KL mean | Non-finite |
|---|---|---|---|---|
| PyTorch fp32 | 82.93% | - | - | - |
| fp16 engine, B200 / B300 | 82.87% / 82.87% | 99.93% / 99.87% | 0.00001 | 0 |
| FP8 engine, B200 / B300 | 82.40% / 82.40% | 97.33% / 97.07% | 0.0084 | 0 |

Loss against the original model: top-1 -0.5 point, 2.7% of top-1 classes change,
KL 0.0084.

### Method

- Data: 2000 ImageNet validation images from `clip-benchmark/wds_imagenet1k` (every 25th
  image of the class-sorted set). Every 4th image (500) calibrates, the other 1500 are held out for quality.
  The two sets do not overlap.
- Reference: the timm PyTorch fp32 model with the checkpoint's preprocessing (TF32 off).
  Agreement is the share of images with the same top-1 class as PyTorch; KL is the mean
  KL divergence of the softmax to PyTorch.
- Non-finite scan: the held-out images and 29 stress inputs (Gaussian noise with standard
  deviation 1, 3 and 10, constants 0, +-1, +-10), every engine, B200 and B300.
- Speed: CUDA graph replay, fp16 and FP8 engines in the same job, median of 15
  interleaved rounds of 200 calls, one GPU per job.
- TensorRT 11.1: B200 builds both engines (fp16 0.449 ms, FP8 0.489 ms, 0.92x, plan 42.4 to
  32.9 MiB); on 500 held-out images FP8 agreement 96.8%, KL 0.0082, no non-finite output.

### E2E check

The FP8 case `regnety-040-ra3-in1k-fp8` (premerge) builds the bundle through the public
build, runs the native runtime and both SDK consumers, and requires the timm top-1 class
and a cosine of at least 0.99 between the native logits and the timm fp32 logits. It uses
`data/stop.png` (a copy of a synthetic test image of another family): the calibrated
build measures 0.996 while the builds with every activation scale multiplied by 0.1 or
0.3 measure 0.68 and 0.97, so both fail. On the shared vehicle photograph the x0.3 build
keeps a cosine of 0.993. A build with scales multiplied by 3 passes: e4m3 is a
floating-point format, so an over-estimated scale only moves the smallest values closer
to zero, and its held-out quality equals the calibrated build (agreement 97.7%, KL
0.0083).

### NVFP4

TensorRT does not support NVFP4 on convolutions (block-scaled FP4 needs a 2-D
GEMM), FP8 already loses to fp16, and the engine is not limited by weight
reads (plan 40 MiB).
