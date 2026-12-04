# timm CrossViT

This family builds the timm CrossViT classifier (`timm/crossvit_9_240.in1k`) for
`image_to_class_scores` as one TensorRT engine: 240 x 240 input, batch 1, fp16 or
fp32 (the manifest uses fp16). The two branches (patch 12, width 128, 401 tokens;
patch 16, width 256, 197 tokens) and the cross-attention between their class
tokens run in the same engine. `quantization=fp8` builds an FP8 engine (see
below).

## FP8 quantization

`trtmc build ... --quantization fp8` (precision fp16) self-quantizes the original
checkpoint at build time; no FP8 checkpoint exists for this classifier and no FP8 weights
are stored. The default stays `none`. The projections that read all tokens run as FP8
GEMMs: the weight gets one e4m3 scale per tensor (`max(abs(weight)) / 448`) and the input a
static per-tensor scale from `fp8_activation_scales.json`, calibrated once with
`calibrate_fp8_scales.py` (ModelOpt `FP8_DEFAULT_CFG`, max calibration). Users do not run
calibration. Only `crossvit_9_240.in1k` is calibrated; another checkpoint or input size is
refused with an error that names the calibration tool, and an already quantized
checkpoint is refused too.

FP8 runs at about the fp16 speed; the gain is the plan size (28% smaller).

| Choice | Decision |
|---|---|
| Quantized | every encoder block of both branches: the fused `attn.qkv`, `mlp.fc1`, `mlp.fc2`; every cross-attention block: the key and value projections `attn.wk`, `attn.wv` (one shared input scale, own weight scales) |
| fp16 | the encoder `attn.proj` (TensorRT 11.4 cannot compile an FP8 Quantize right after the fused attention: the build fails with an fp8 operand reaching the softmax), the patch embeddings, class tokens, position embeddings, layer norms, attention matmuls, the one-token class projections (`projs`, `revert_projs`, cross-attention `wq` and `proj`) and the heads |
| Weight scale | per tensor, amax / 448, at build time |
| Activation scale | static per tensor, ModelOpt max calibration on 500 images, amax / 448 |
| Outlier rule | a scale above 20x the median of the same projection kind would be `null` (fp16); measured: none |
| Dequantize type | fp16 (no non-finite output, fp32 Dequantize not needed) |

### Results

`timm/crossvit_9_240.in1k`, batch 1, TensorRT 11.4, builder optimization level 3 (the
family default) for both engines. x is fp16 time over FP8 time.

| GPU | fp16 ms | FP8 ms | x | plan MiB fp16 to FP8 |
|---|---|---|---|---|
| B200 | 0.463 | 0.466 | 0.99 | 20.3 to 14.6 (-28%) |
| B300 | 0.440 | 0.428 | 1.03 | 21.2 to 14.7 (-31%) |

Quality on 1500 held-out ImageNet validation images (batch 1, TensorRT 11.4):

| Engine | Top-1 | Agreement with PyTorch | KL mean | Non-finite |
|---|---|---|---|---|
| PyTorch fp32 | 74.40% | - | - | - |
| fp16 engine, B200 / B300 | 74.40% / 74.40% | 99.93% / 100.0% | 0.00001 | 0 |
| FP8 engine, B200 / B300 | 74.67% / 74.93% | 97.07% / 96.93% | 0.0060 | 0 |

Loss against the original model: top-1 unchanged (+0.3 to +0.5 point on this set),
but about 3% of top-1 classes change (KL 0.0060); a borderline result that the ship rule
accepts and records here.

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
- TensorRT 11.1: B200 builds both engines (fp16 0.473 ms, FP8 0.468 ms, 1.01x, plan 20.3 to
  14.6 MiB); on 500 held-out images FP8 agreement 97.0%, KL 0.0064, no non-finite output.

### E2E check

The FP8 case `crossvit-9-240-in1k-fp8` (premerge) builds the bundle through the public
build, runs the native runtime and both SDK consumers, and requires the timm top-1 class
and a cosine of at least 0.99 between the native logits and the timm fp32 logits (the
calibrated build measures 0.996). Builds with every activation scale multiplied by 0.1 or
0.3 measure 0.38 and 0.91 and fail. A build with scales multiplied by 3 passes: e4m3 is a
floating-point format, so an over-estimated scale only moves the smallest values closer
to zero, and its held-out quality equals the calibrated build (agreement 97.1%, KL
0.0060).

### NVFP4

NVFP4 was not built. FP8 already gives no speedup at these GEMM sizes, and a
4-bit format would lose more quality on a model that changes about 3% of its
top-1 classes in FP8.
