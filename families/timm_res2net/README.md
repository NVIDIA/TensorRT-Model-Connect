# timm Res2Net

This family builds timm Res2Net and Res2NeXt image classifiers
(`timm/res2net50_26w_4s.in1k`, `timm/res2net50d.in1k`, `timm/res2next50.in1k`
in the test manifests) as one TensorRT engine per checkpoint: batch 1, fp16 in
the manifests (fp32 is also supported). The network layout (stage depths,
scale, chunk width, groups, stem) is read from the checkpoint; see
`model.py`.

## FP8 quantization

`trtmc build ... --quantization fp8` (precision fp16) self-quantizes the original
checkpoint at build time; no FP8 checkpoint exists for these classifiers and no FP8
weights are stored. The default stays `none`. The convolutions of the stages `layer2` to
`layer4` run as FP8 convolutions: the batch norm is folded in first, the weight gets one
e4m3 scale per output channel (`max(abs(weight)) / 448`), and the input a static
per-tensor scale from `fp8_activation_scales.json`, calibrated once with
`calibrate_fp8_scales.py` (ModelOpt `FP8_DEFAULT_CFG`, max calibration). Users do not run
calibration. Only `res2net50_26w_4s.in1k` is calibrated; `res2net50d`, `res2next50` and
any other checkpoint are refused with an error that names the calibration tool, and an
already quantized checkpoint is refused too.

FP8 is about as fast as fp16 here; the gain is the plan size (38% smaller).

| Choice | Decision |
|---|---|
| Quantized (68 of 85 convolutions) | in `layer2` to `layer4`: the 1x1 `conv1`, the three 3x3 `convs.N` of the chunk chain, the 1x1 `conv3`, the downsample projection; `conv1` and the downsample share one Quantize of the block input |
| fp16 | the 7x7 stem, the whole stage `layer1` (26-channel chunks; in FP8 it costs 0.3 to 0.5 top-1 point), the classifier |
| Weight scale | per output channel, amax / 448 of the folded kernel, fp32 scale, at build time |
| Activation scale | static per tensor, ModelOpt max calibration on 500 images, amax / 448 |
| Outlier rule | a scale above 20x the median would be `null` (fp16); measured: none |
| Dequantize type | fp16 (no non-finite output, fp32 Dequantize not needed) |

### Results

`timm/res2net50_26w_4s.in1k`, batch 1, TensorRT 11.4, builder optimization level 3 (the
family default) for both engines. x is fp16 time over FP8 time.

| GPU | fp16 ms | FP8 ms | x | plan MiB fp16 to FP8 |
|---|---|---|---|---|
| B200 | 0.489 | 0.495 | 0.99 | 52.6 to 32.5 (-38%) |
| B300 | 0.455 | 0.453 | 1.00 | 52.6 to 32.5 (-38%) |

Quality on 1500 held-out ImageNet validation images (batch 1, TensorRT 11.4):

| Engine | Top-1 | Agreement with PyTorch | KL mean | Non-finite |
|---|---|---|---|---|
| PyTorch fp32 | 79.27% | - | - | - |
| fp16 engine, B200 / B300 | 79.27% / 79.27% | 99.87% / 99.93% | 0.00001 | 0 |
| FP8 engine, B200 / B300 | 79.40% / 79.47% | 97.73% / 97.73% | 0.0048 | 0 |

Loss against the original model: top-1 unchanged (+0.13 point), 2.3% of top-1 classes
change, KL 0.0048.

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
- TensorRT 11.1: B200 builds both engines (fp16 0.479 ms, FP8 0.492 ms, 0.97x, plan 52.1 to
  31.7 MiB); on 500 held-out images FP8 agreement 97.8%, KL 0.0050, no non-finite output.

### E2E check

The FP8 case `res2net50-26w-4s-in1k-fp8` (premerge) builds the bundle through the public
build, runs the native runtime, and requires the timm top-1 class and a cosine of at least
0.99 between the native logits and the timm fp32 logits. It uses `data/stop.png` (a copy
of a synthetic test image of another family): the calibrated build measures 0.997 while
the builds with every activation scale multiplied by 0.1 or 0.3 measure 0.50 and 0.96, so
both fail. On the shared vehicle photograph the x0.3 build keeps a cosine of 0.992. A
build with scales multiplied by 3 passes: e4m3 is a floating-point format, so an
over-estimated scale only moves the smallest values closer to zero, and its held-out
quality equals the calibrated build (agreement 97.4%, KL 0.0047).

### NVFP4

TensorRT does not support NVFP4 on convolutions (block-scaled FP4 needs a 2-D
GEMM); the only GEMM in this network is the classifier.
