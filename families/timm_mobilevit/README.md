# timm MobileViT

This family builds the timm MobileViT image classifiers (`timm/mobilevit_xxs`,
`mobilevit_xs` and `mobilevit_s`, `cvnets_in1k`) for `image_to_class_scores` as
one TensorRT engine: 256 x 256 input, batch 1, fp16 or fp32 (the manifests use
fp16). Most of the network is MobileNetV2 inverted residual blocks; three stages
end in a MobileViT block (convolutions plus a small transformer over 2 x 2
patches). `quantization=fp8` builds an FP8 engine (see below).

## FP8 quantization

`trtmc build ... --quantization fp8` (precision fp16) self-quantizes the original
checkpoint at build time; no FP8 checkpoint exists for these classifiers and no FP8
weights are stored. The default stays `none`. Three linears of every transformer layer
inside the MobileViT blocks run as FP8 GEMMs: the weight gets one e4m3 scale per tensor
(`max(abs(weight)) / 448`) and the input a static per-tensor scale from
`fp8_activation_scales.json`, calibrated once with `calibrate_fp8_scales.py` (ModelOpt
`FP8_DEFAULT_CFG`, max calibration). Users do not run calibration. `mobilevit_xxs`,
`mobilevit_xs` and `mobilevit_s` (`cvnets_in1k`) are calibrated; another checkpoint or
input size is refused with an error that names the calibration tool, and an already
quantized checkpoint is refused too.

FP8 does not make these models faster (about 0.96x of fp16); the gain is the plan size
(16% smaller for `s`, 4% to 5% for `xxs`, where the convolutions hold most of the weights).

| Choice | Decision |
|---|---|
| Quantized | per transformer layer: the fused `attn.qkv` (one shared input scale, one weight scale per q, k, v), `mlp.fc1`, `mlp.fc2` |
| fp16 | `attn.proj` (a Quantize on its input makes the TensorRT 11.4 attention fusion try an FP8 softmax and the build fails), the stem, the inverted residual convolutions, the 1x1 and fusion convolutions of the MobileViT blocks, the attention matmuls, the layer norms, the classifier |
| Weight scale | per tensor, amax / 448, at build time |
| Activation scale | static per tensor, ModelOpt max calibration on 500 images, amax / 448 |
| Outlier rule | a scale above 20x the median of the same projection kind would be `null` (fp16); measured: none |
| Dequantize type | fp16 |

### Results

`timm/mobilevit_s.cvnets_in1k`, batch 1, TensorRT 11.4, builder optimization level 3 (the
family default) for both engines. x is fp16 time over FP8 time.

| Model, GPU | fp16 ms | FP8 ms | x | plan MiB fp16 to FP8 |
|---|---|---|---|---|
| `s`, B200 | 0.393 | 0.408 | 0.96 | 14.1 to 11.8 (-16%) |
| `s`, B300 | 0.364 | 0.378 | 0.96 | 14.1 to 11.8 (-16%) |
| `xxs`, B200 | 0.330 | 0.350 | 0.94 | 5.7 to 5.5 (-4%) |
| `xxs`, B300 | 0.307 | 0.319 | 0.96 | 5.7 to 5.5 (-5%) |

Quality on 1500 held-out ImageNet validation images (batch 1, TensorRT 11.4):

| Engine | Top-1 | Agreement with PyTorch | KL mean | Non-finite (held-out / stress) |
|---|---|---|---|---|
| `s` PyTorch fp32 | 78.73% | - | - | - |
| `s` fp16 engine, B200 / B300 | 78.73% / 78.80% | 99.80% / 99.87% | 0.00002 | 0 / 0 |
| `s` FP8 engine, B200 / B300 | 78.80% / 78.60% | 98.67% / 98.73% | 0.0027 | 0 / 0 |
| `xxs` PyTorch fp32 | 68.67% | - | - | - |
| `xxs` fp16 engine, B200 / B300 | 68.67% / 68.67% | 99.67% / 99.67% | 0.00011 | 0 / 1 |
| `xxs` FP8 engine, B200 / B300 | 68.80% / 68.93% | 95.33% / 94.87% | 0.0092 | 0 / 1 |

Loss against the original model: `s` top-1 +0.07 to -0.13 point, 1.3% of top-1 classes
change (KL 0.0027); `xxs` top-1 unchanged but 5% of top-1 classes change (KL 0.0092), a
borderline result that the ship rule accepts and records here. The one non-finite output
of `xxs` comes from a stress input (the constant -10 image) and occurs in the fp16
engine too; no held-out image gives a non-finite output.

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
- TensorRT 11.1: B200 builds both engines; `s`: fp16 0.412 ms, FP8 0.408 ms (1.01x), plan 14.0
  to 11.7 MiB, FP8 agreement 98.4% on 500 held-out images; `xxs`: 1.00x, agreement 96.2%.
  Non-finite outputs as on 11.4 (only the `xxs` constant -10 stress input, fp16 too).

### E2E check

The FP8 case `mobilevit-s-cvnets-in1k-fp8` (premerge) builds the bundle through the public
build, runs the native runtime and both SDK consumers, and requires the timm top-1 class
and a cosine of at least 0.99 between the native logits and the timm fp32 logits (the
calibrated build measures 0.9986). Builds with every activation scale multiplied by 0.1
or 0.3 measure -0.27 and 0.65 and fail. A build with scales multiplied by 3 passes: e4m3
is a floating-point format, so an over-estimated scale only moves the smallest values
closer to zero, and its held-out quality equals the calibrated build (agreement 98.5%,
KL 0.0028).

### NVFP4

The only GEMMs are the small transformer linears (K = 64 to 480); FP8 is
already slower than fp16 there, and NVFP4 would add block-scale handling on the
same tiny GEMMs and lose more accuracy. TensorRT does not support NVFP4 on the
convolutions that dominate the time.
