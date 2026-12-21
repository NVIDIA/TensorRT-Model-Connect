# timm ResNeSt

This family builds `timm/resnest50d.in1k` as one image classification engine
(224 x 224, batch 1, fp16 in the manifest, TensorRT builder optimization level
3) and implements `image_to_class_scores`. `quantization=fp8` builds an FP8
engine (see below).

## FP8 quantization

`trtmc build ... --quantization fp8` (precision fp16) self-quantizes the original
checkpoint at build time; no FP8 checkpoint exists for these classifiers and no FP8
weights are stored. The default stays `none`. The block convolutions of the stages
`layer2` to `layer4` run as FP8 convolutions: the batch norm is folded in first, the weight
gets one e4m3 scale per output channel (`max(abs(weight)) / 448`), and the input a static
per-tensor scale from `fp8_activation_scales.json`, calibrated once with
`calibrate_fp8_scales.py` (ModelOpt `FP8_DEFAULT_CFG`, max calibration). Users do not run
calibration. Only `resnest50d.in1k` is calibrated; another checkpoint or input size is
refused with an error that names the calibration tool, and an already quantized
checkpoint is refused too.

FP8 runs at about the fp16 speed; the gain is the plan size (39% smaller).

| Choice | Decision |
|---|---|
| Quantized (42 of 87 convolutions) | in `layer2` to `layer4`: block `conv1`, the grouped split-attention `conv2.conv`, `conv3`, the downsample projection |
| fp16 | the three deep-stem convolutions, the whole stage `layer1`, the split-attention gate convolutions `conv2.fc1` / `conv2.fc2` (1x1 on the pooled map), the classifier |
| Weight scale | per output channel, amax / 448 of the folded kernel, fp32 scale, at build time, never below 2^-24 (`layer2.0.conv3` has channels with an amax so small that amax / 448 underflows float32 and would turn their weights into NaN) |
| Activation scale | static per tensor, ModelOpt max calibration on 500 images, amax / 448 |
| Outlier rule | a scale above 20x the median would be `null` (fp16); measured: none |
| Dequantize type | fp16 (no non-finite output, fp32 Dequantize not needed) |

### Results

`timm/resnest50d.in1k`, batch 1, TensorRT 11.4, builder optimization level 3 (the
family default) for both engines. x is fp16 time over FP8 time.

| GPU | fp16 ms | FP8 ms | x | plan MiB fp16 to FP8 |
|---|---|---|---|---|
| B200 | 0.553 | 0.559 | 0.99 | 55.8 to 34.2 (-39%) |
| B300 | 0.550 | 0.539 | 1.02 | 56.0 to 34.3 (-39%) |

Quality on 1500 held-out ImageNet validation images (batch 1, TensorRT 11.4):

| Engine | Top-1 | Agreement with PyTorch | KL mean | Non-finite |
|---|---|---|---|---|
| PyTorch fp32 | 82.47% | - | - | - |
| fp16 engine, B200 / B300 | 82.47% / 82.47% | 100.0% / 100.0% | 0.00001 | 0 |
| FP8 engine, B200 / B300 | 82.20% / 82.00% | 98.47% / 97.87% | 0.0045 | 0 |

Loss against the original model: top-1 -0.27 to -0.47 point, 1.5% to 2.1% of top-1
classes change, KL 0.0045. With every block convolution in FP8 (`layer1` and the gates too) the
loss was about 1 top-1 point (KL 0.013) and the engine was slower.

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
- TensorRT 11.1: B200 builds both engines (fp16 0.546 ms, FP8 0.558 ms, 0.98x, plan 55.9 to
  34.2 MiB); on 500 held-out images FP8 agreement 97.8%, KL 0.0038, no non-finite output.

### E2E check

The FP8 case `resnest50d-in1k-fp8` (premerge) builds the bundle through the public build,
runs the native runtime and both SDK consumers, and requires the timm top-1 class and a
cosine of at least 0.9975 between the native logits and the timm fp32 logits. It uses
`data/stop.png` (a copy of a synthetic test image of another family), the image that best
separates the builds: the calibrated build measures 0.9986 (native runtime, B200) while
the builds with every activation scale multiplied by 0.1 or 0.3 fail (top-1 change, and
cosine 0.9957 to 0.9962). The
x0.3 build is close to the calibrated one for this model (agreement 97.1%, KL 0.016), so
the floor has little room on both sides (0.0011 below the calibrated build). A build with
scales multiplied by 3 passes: e4m3 is a floating-point format, so an over-estimated scale
only moves the smallest values closer to zero, and its held-out quality equals the
calibrated build (agreement 98.3%, KL 0.0047).

### NVFP4

TensorRT does not support NVFP4 on convolutions (block-scaled FP4 needs a 2-D
GEMM), the only GEMM is the classifier, and FP8 already loses about 1 top-1
point with all convolutions quantized.
