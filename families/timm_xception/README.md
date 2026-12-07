# timm Xception

This family builds the timm Xception-41 image classifier
(`timm/xception41.tf_in1k` in the test manifest) as one TensorRT engine:
299 x 299 input, batch 1, fp16 in the manifest (fp32 is also supported),
builder optimization level 3. The block layout (separable convolutions, strides,
shortcut projections) is read from the checkpoint; see `model.py`. The output
contains every class logit in checkpoint order. `quantization=fp8` builds an
FP8 engine (see below).

## FP8 quantization

`trtmc build ... --quantization fp8` (precision fp16) self-quantizes the original
checkpoint at build time; no FP8 checkpoint exists for this classifier and no FP8 weights
are stored. The default stays `none`. The dense convolutions of the blocks run as FP8
convolutions: the batch norm is folded in first, the weight gets one e4m3 scale per output
channel (`max(abs(weight)) / 448`), and the input a static per-tensor scale from
`fp8_activation_scales.json`, calibrated once with `calibrate_fp8_scales.py` (ModelOpt
`FP8_DEFAULT_CFG`, max calibration). Users do not run calibration. Only
`xception41.tf_in1k` is calibrated; another checkpoint or input size is refused with an
error that names the calibration tool, and an already quantized checkpoint is refused too.

FP8 does not make this model faster (0.90x to 0.99x of fp16); the gain is the plan size
(43% smaller).

| Choice | Decision |
|---|---|
| Quantized (43 of 84 convolutions) | the 1x1 pointwise half (`stack.convN.pw`) of every separable convolution and the 1x1 shortcut projection of the projecting blocks |
| fp16 | the two stem convolutions, the 3x3 depthwise half of every separable convolution (in FP8 it costs 0.5 top-1 point, KL 0.103, and is not faster at batch 1), the classifier |
| Weight scale | per output channel, amax / 448 of the folded kernel, fp32 scale, at build time |
| Activation scale | static per tensor, ModelOpt max calibration on 500 images, amax / 448 |
| Outlier rule | a scale above 20x the median would be `null` (fp16); measured: none |
| Dequantize type | fp16 (no non-finite output, fp32 Dequantize not needed) |

### Results

`timm/xception41.tf_in1k`, batch 1, TensorRT 11.4, builder optimization level 3 (the
family default) for both engines. x is fp16 time over FP8 time.

| GPU | fp16 ms | FP8 ms | x | plan MiB fp16 to FP8 |
|---|---|---|---|---|
| B200 | 0.359 | 0.402 | 0.89 | 53.0 to 31.3 (-41%) |
| B300 | 0.341 | 0.344 | 0.99 | 54.5 to 30.9 (-43%) |

Quality on 1500 held-out ImageNet validation images (batch 1, TensorRT 11.4):

| Engine | Top-1 | Agreement with PyTorch | KL mean | Non-finite |
|---|---|---|---|---|
| PyTorch fp32 | 79.73% | - | - | - |
| fp16 engine, B200 / B300 | 79.73% / 79.73% | 99.80% / 99.80% | 0.00001 | 0 |
| FP8 engine, B200 / B300 | 79.47% / 79.47% | 97.27% / 97.27% | 0.0077 | 0 |

Loss against the original model: top-1 -0.27 point, 2.7% of top-1 classes change,
KL 0.0077.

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
- TensorRT 11.1: B200 builds both engines (fp16 0.355 ms, FP8 0.390 ms, 0.91x, plan 52.5 to
  30.7 MiB); on 500 held-out images FP8 agreement 98.6%, KL 0.0074, no non-finite output.

### E2E check

The FP8 case `xception41-tf-in1k-fp8` (premerge) builds the bundle through the public
build, runs the native runtime, and requires the timm top-1 class and a cosine of at least
0.99 between the native logits and the timm fp32 logits. It uses `data/stop.png` (a copy
of a synthetic test image of another family): its top-1 class has a clear margin, and the
calibrated build measures 0.9965 while the builds with every activation scale multiplied
by 0.1 or 0.3 measure 0.82 and 0.98, so both fail. On the shared vehicle photograph the
x0.3 build keeps a cosine of 0.995 (it fails there only on a top-1 change). A build with
scales multiplied by 3 passes: e4m3 is a floating-point format, so an over-estimated scale
only moves the smallest values closer to zero, and its held-out quality equals the
calibrated build (agreement 97.7%, KL 0.0072).

### NVFP4

TensorRT does not support NVFP4 on convolutions (block-scaled FP4 needs a 2-D
GEMM), and the only GEMM, the classifier (2048 x 1000), holds about 8% of the
weights.
