# timm HRNet

This family builds `timm/hrnet_w18.ms_aug_in1k` (architecture `hrnet_w18`) for
`image_to_class_scores` as one TensorRT engine: 224 x 224 input, batch 1, fp16
or fp32 (the manifest uses fp16), builder optimization level 1.
`quantization=fp8` builds an FP8 engine (see below).

## FP8 quantization

`trtmc build ... --quantization fp8` (precision fp16) self-quantizes the original
checkpoint at build time; no FP8 checkpoint exists for these classifiers and no FP8
weights are stored. The default stays `none`. Every convolution except the first stem
convolution runs as an FP8 convolution: the batch norm is folded in first, the weight gets
one e4m3 scale per output channel (`max(abs(weight)) / 448`, never below 2^-24), and the
input a static per-tensor scale from `fp8_activation_scales.json`, calibrated once with
`calibrate_fp8_scales.py` (ModelOpt `FP8_DEFAULT_CFG`, max calibration). Users do not run
calibration. Only `hrnet_w18.ms_aug_in1k` is calibrated; another checkpoint or input size
is refused with an error that names the calibration tool, and an already quantized
checkpoint is refused too.

FP8 is slower than fp16 here (0.91x to 0.93x); the gain is the plan size (38% smaller), and the
quality loss is the largest of the timm FP8 builds (see below).

| Choice | Decision |
|---|---|
| Quantized (324 of 325 convolutions) | the second stem convolution, `layer1`, the transitions, every branch block, every fuse convolution and the classification head (`incre`, `downsamp`, `final`); convolutions that read the same tensor share one Quantize |
| fp16 | the first stem convolution (3 input channels), the classifier |
| Weight scale | per output channel, amax / 448 of the folded kernel, fp32 scale, never below 2^-24 (39 channels of this checkpoint have an amax so small that amax / 448 underflows float32 and would turn their weights into NaN) |
| Activation scale | static per tensor, ModelOpt max calibration on 500 images, amax / 448 |
| Outlier rule | a scale above 20x the median would be `null` (fp16); measured: none |
| Dequantize type | fp16 (no non-finite output, fp32 Dequantize not needed) |

### Results

`timm/hrnet_w18.ms_aug_in1k`, batch 1, TensorRT 11.4, builder optimization level 1 (the
family default) for both engines. x is fp16 time over FP8 time.

| GPU | fp16 ms | FP8 ms | x | plan MiB fp16 to FP8 |
|---|---|---|---|---|
| B200 | 1.316 | 1.441 | 0.91 | 43.1 to 26.9 (-38%) |
| B300 | 1.249 | 1.339 | 0.93 | 42.7 to 26.7 (-38%) |

Quality on 1500 held-out ImageNet validation images (batch 1, TensorRT 11.4):

| Engine | Top-1 | Agreement with PyTorch | KL mean | Non-finite |
|---|---|---|---|---|
| PyTorch fp32 | 78.53% | - | - | - |
| fp16 engine, B200 / B300 | 78.60% / 78.40% | 99.93% / 99.73% | 0.00001 | 0 |
| FP8 engine, B200 / B300 | 77.80% / 78.00% | 95.27% / 95.67% | 0.021 | 0 |

Loss against the original model: top-1 -0.5 to -0.7 point, 4.3% to 4.7% of top-1 classes
change, KL 0.021. A borderline result that the ship rule accepts and records here; keeping some
stages in fp16 was not measured.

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
- TensorRT 11.1: B200 builds both engines (fp16 1.315 ms, FP8 1.465 ms, 0.90x, plan 43.1 to
  26.9 MiB); on 500 held-out images FP8 agreement 95.8%, KL 0.020, no non-finite output.

### E2E check

The FP8 case `hrnet-w18-ms-aug-in1k-fp8` (premerge) builds the bundle through the public
build, runs the native runtime, and requires the timm top-1 class and a cosine of at
least 0.958 between the native logits and the timm fp32 logits. It uses `data/stop.png` (a
copy of a synthetic test image of another family), the image that leaves the most room on
both sides: the calibrated build measures 0.971 to 0.972 (native runtime, B200 and B300) on it while the builds with every
activation scale multiplied by 0.1 or 0.3 measure 0.25 and 0.94, so both fail. The floor
is low because FP8 moves the logits of this model more than in the other timm families
(cosine 0.97 to 0.99 on the test images). A build with scales multiplied by 3 passes:
e4m3 is a floating-point format, so an over-estimated scale only moves the smallest values
closer to zero, and its held-out quality equals the calibrated build (agreement 95.3%,
KL 0.020).

### NVFP4

TensorRT does not support NVFP4 on convolutions (block-scaled FP4 needs a 2-D
GEMM), FP8 already loses 0.7 to 0.8 top-1 point, and the engine is not limited
by weight reads.
