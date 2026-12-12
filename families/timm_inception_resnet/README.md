# timm Inception-ResNet

This family builds the timm Inception-ResNet-v2 classifier
(`timm/inception_resnet_v2.tf_in1k`) for `image_to_class_scores` as one
TensorRT engine: 299 x 299 input, batch 1, fp16 or fp32 (the manifest uses
fp16), builder optimization level 3. The batch norms are folded into the
convolutions at build time. `quantization=fp8` builds an FP8 engine (see below).

## FP8 quantization

`trtmc build ... --quantization fp8` (precision fp16) self-quantizes the original
checkpoint at build time; no FP8 checkpoint exists for this classifier and no FP8 weights
are stored. The default stays `none`. Every convolution after the stem runs as an FP8
convolution: the batch norm is folded in first, the weight gets one e4m3 scale per output
channel (`max(abs(weight)) / 448`), and the input a static per-tensor scale from
`fp8_activation_scales.json`, calibrated once with `calibrate_fp8_scales.py` (ModelOpt
`FP8_DEFAULT_CFG`, max calibration). Users do not run calibration. Only
`inception_resnet_v2.tf_in1k` is calibrated; another checkpoint or input size is refused
with an error that names the calibration tool, and an already quantized checkpoint is
refused too.

| Choice | Decision |
|---|---|
| Quantized (239 of 244 convolutions) | every convolution of `mixed_5b`, the 40 residual blocks (`repeat`, `repeat_1`, `repeat_2`, `block8`, including the 1x1 projection with bias), `mixed_6a`, `mixed_7a` and `conv2d_7b` |
| fp16 | the five stem convolutions (`conv2d_1a` to `conv2d_4a`), the classifier, every pointwise layer |
| Shared Quantize | convolutions that read the same tensor share one Quantize; the pooling branch of `mixed_5b`, `mixed_6a` and `mixed_7a` reads that FP8 copy too |
| Residual add | reads the fp16 block input (an FP8 residual stream doubles to quadruples the error) |
| Weight scale | per output channel, amax / 448 of the folded kernel, fp32 scale, at build time |
| Activation scale | static per tensor, ModelOpt max calibration on 500 images, amax / 448 |
| Outlier rule | a scale above 20x the median would be `null` (fp16); measured: none |
| Dequantize type | fp16 (no non-finite output, fp32 Dequantize not needed) |

### Results

`timm/inception_resnet_v2.tf_in1k`, batch 1, TensorRT 11.4, builder optimization level 3 (the
family default) for both engines. x is fp16 time over FP8 time.

| GPU | fp16 ms | FP8 ms | x | plan MiB fp16 to FP8 |
|---|---|---|---|---|
| B200 | 0.810 | 0.792 | 1.02 | 111.9 to 61.3 (-45%) |
| B300 | 0.794 | 0.735 | 1.08 | 111.8 to 62.0 (-45%) |

Quality on 1500 held-out ImageNet validation images (batch 1, TensorRT 11.4):

| Engine | Top-1 | Agreement with PyTorch | KL mean | Non-finite |
|---|---|---|---|---|
| PyTorch fp32 | 80.80% | - | - | - |
| fp16 engine, B200 / B300 | 80.87% / 80.80% | 99.87% / 99.93% | 0.00001 | 0 |
| FP8 engine, B200 / B300 | 80.80% / 80.67% | 98.00% / 98.33% | 0.0069 | 0 |

Loss against the original model: top-1 0.0 to -0.13 point, 1.7% to 2.0% of top-1
classes change, KL 0.0069 (the shipped Inception-v3 and Inception-v4 FP8 recipes have
0.008 to 0.009). With the stem in FP8 too the KL grows to 0.028, so the stem stays fp16.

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
- TensorRT 11.1: B200 builds both engines (fp16 0.824 ms, FP8 0.779 ms, 1.06x, plan 111.7 to
  61.5 MiB); on 500 held-out images FP8 top-1 80.8%, agreement 97.6%, no non-finite
  output.

### E2E check

The FP8 case `inception-resnet-v2-tf-in1k-fp8` (premerge) builds the bundle through the
public build, runs the native runtime and both SDK consumers, and requires the timm top-1
class and a cosine of at least 0.985 between the native logits and the timm fp32 logits.
It uses `data/orc_test_img.jpeg` (a copy of the image of the other Inception FP8 cases):
the shared vehicle photograph is a near-tie for this model (top-2 margin 0.11), and FP8
flips its top-1 class on one of the TensorRT versions. Builds with every activation
scale multiplied by 0.1 or 0.3 fail the check. A build with scales multiplied by 3 passes:
e4m3 is a floating-point format, so an over-estimated scale only moves the smallest values
closer to zero, and its held-out quality equals the calibrated build (agreement 97.9%,
cosine 0.9975).

### NVFP4

TensorRT does not support NVFP4 on convolutions (4-D tensors), and the only
matmul (the 1536 x 1000 classifier) holds about 2.8% of the weights.
