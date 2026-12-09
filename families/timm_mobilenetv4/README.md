# timm MobileNetV4

This family implements `image_to_class_scores` through `IImageToClassScores`.
The family binds the interface on its loaded model; the shared C ABI and the
header-only C++ `ImageToClassScores` wrapper discover that binding without a
family-specific shared registry.

The input is contiguous host RGB float32 in `[0, 1]`. The family owns the
checkpoint's resize, crop, normalization and engine call. The output contains
every class logit in checkpoint order, without softmax or top-k truncation.
`label_names` and `vocabulary_id` are retained when explicitly supplied by the
checkpoint. Missing metadata is returned as empty labels/identity: the class
indices remain model-local ordinals. There are no runtime Config options;
unsupported overrides are rejected.

Build a new bundle with this family version; the old `classification` bundle
mode is not retained. The existing CLI command remains simple:

```sh
trtmc build timm/mobilenetv4_conv_small_050.e3000_r224_in1k -o mobilenetv4.bundle
trtmc classify mobilenetv4.bundle --image photo.jpg
```

## Validation

The existing official-checkpoint test still compares the native top-1 class
against the timm reference using the original image and preprocessing. It also
checks the complete logits and class metadata exposed by the semantic Task.
That same E2E executes both public SDK consumers, using the existing
`TRTMC_NATIVE_BUILD_DIR` to locate their built binaries. They receive identical
decoded RGB input, must agree on every score, and retain the original top-1
reference check. No new CI selector or environment variable is introduced.

The CPU contract test checks binding, unknown and explicit class identity,
normalization, complete owned output, and rejection before inference of invalid
input or unsupported Config. It also builds the two public SDK consumers:

```sh
cmake --build build --target test_timm_mobilenetv4_task_contract test_timm_mobilenetv4_image_preprocess
ctest --test-dir build --output-on-failure -R '^timm_mobilenetv4_(task_contract|image_preprocess)$'
```

`tests/sdk_consumer.c` and `tests/sdk_consumer.cpp` use only the public SDK. For
an already-built bundle, supply an unprocessed RGB float32 HWC file and its
original height and width:

```sh
build/test_timm_mobilenetv4_sdk_c mobilenetv4.bundle build image.rgb.f32 480 640
build/test_timm_mobilenetv4_sdk_cpp mobilenetv4.bundle build image.rgb.f32 480 640
```

Each prints all scores as JSON and reads the result after releasing its model
handle. These commands perform real inference and require the matching runtime
and checkpoint bundle; the CPU contract test alone does not qualify a checkpoint.

## FP8 quantization

`trtmc build ... --quantization fp8` (precision fp16) self-quantizes the original
checkpoint at build time; no FP8 checkpoint exists for these classifiers and no FP8
weights are stored. The default stays `none`. Every 1x1 convolution inside the blocks runs
in FP8: the batch norm that follows it is folded in, the weight gets one e4m3 scale per
output channel (`max(abs(weight)) / 448`) and the input a static per-tensor scale from
`fp8_activation_scales.json`, calibrated once with `calibrate_fp8_scales.py` (ModelOpt
`FP8_DEFAULT_CFG`, max calibration). Users do not run calibration. Only
`mobilenetv4_conv_large.e500_r256_in1k` is calibrated; another config raises with an
error that names the calibration tool:

```sh
python -m families.timm_mobilenetv4.calibrate_fp8_scales fetch --out images
python -m families.timm_mobilenetv4.calibrate_fp8_scales calibrate \
    --model-dir <checkpoint> --images images
```

FP8 does not make this model faster: the gain is the plan size (42% smaller). The smaller
widths were measured too and are not calibrated (FP8 2% to 14% slower than fp16, and
`conv_small` lost 3.2 top-1 points).

| Choice | Decision |
|---|---|
| Quantized (54 of 102 convolutions) | every 1x1 convolution inside the blocks: `blocks.0.0.conv_pwl`, `pw_exp.conv` and `pw_proj.conv` of every universal inverted bottleneck, `blocks.4.0.conv` |
| fp16 | the 3x3 stem, the 3x3 `conv_exp` of the edge residual block, the 45 depthwise convolutions (TensorRT splits an FP8 depthwise convolution into one convolution per group), the head convolution on the pooled 1x1 map, the classifier |
| Weight scale | per output channel, amax / 448 of the batch-norm-folded kernel, at build time |
| Activation scale | static per tensor, ModelOpt max calibration on 500 images, amax / 448 (54 scales, 0.0085 to 0.30) |
| Outlier rule | a scale above 20x the median would be `null` (fp16); measured: none |
| Dequantize type | fp16 (no non-finite output, fp32 Dequantize not needed) |

### Results

`timm/mobilenetv4_conv_large.e500_r256_in1k`, batch 1, TensorRT 11.4, builder optimization level 3 (the
family default) for both engines. x is fp16 time over FP8 time.

| GPU | fp16 ms | FP8 ms | x | plan MiB fp16 to FP8 |
|---|---|---|---|---|
| B200 | 0.358 | 0.387 | 0.93 | 64.6 to 37.3 (-42%) |
| B300 | 0.337 | 0.354 | 0.95 | 64.6 to 37.2 (-42%) |

Quality on 1500 held-out ImageNet validation images (batch 1, TensorRT 11.4):

| Engine | Top-1 | Agreement with PyTorch | KL mean | Non-finite |
|---|---|---|---|---|
| PyTorch fp32 | 81.53% | - | - | - |
| fp16 engine, B200 / B300 | 81.53% / 81.53% | 100.0% / 100.0% | 0.00001 | 0 |
| FP8 engine, B200 / B300 | 81.40% / 81.40% | 97.0% / 97.0% | 0.0105 | 0 |

Loss against the original model: top-1 -0.13 point, 3.0% of top-1 classes change,
KL 0.0105. PyTorch fake quantization of the same recipe gives the same KL (0.011), so the
loss comes from the recipe, not from TensorRT.

### Method

- Data: 2000 ImageNet validation images from `clip-benchmark/wds_imagenet1k` (every 25th
  image of the class-sorted set). The first 500 images calibrate, the other 1500 are held out for quality.
  The two sets do not overlap.
- Reference: the timm PyTorch fp32 model with the checkpoint's preprocessing (TF32 off).
  Agreement is the share of images with the same top-1 class as PyTorch; KL is the mean
  KL divergence of the softmax to PyTorch.
- Non-finite scan: the held-out images and 29 stress inputs (Gaussian noise with standard
  deviation 1, 3 and 10, constants 0, +-1, +-10), every engine, B200 and B300.
- Speed: CUDA graph replay, fp16 and FP8 engines in the same job, median of 15
  interleaved rounds of 200 calls, one GPU per job.
- TensorRT 11.1: B200 builds both engines (fp16 0.348 ms, FP8 0.379 ms, 0.92x, plan 64.6 to
  37.2 MiB); on 500 held-out images FP8 agreement 97.0%, KL 0.0094, no non-finite output.

### E2E check

The FP8 case `mobilenetv4-conv-large-fp8` (premerge) builds the bundle through the
public build, runs the native runtime and both SDK consumers, and requires the timm top-1
class and a cosine of at least 0.9995 between the native logits and the timm fp32 logits
(the calibrated build measures 0.99983). Builds with every activation scale multiplied by
0.1 or 0.3 fail the check. A build with scales multiplied by 3 passes: e4m3 is a
floating-point format, so an over-estimated scale only moves the smallest values closer
to zero, and its held-out quality equals the calibrated build (agreement 97.5%, cosine
0.99982).

### NVFP4

TensorRT does not support NVFP4 on convolutions (block-scaled FP4 needs a 2-D
GEMM), and the engine is not limited by weight reads (36 MiB FP8 plan, about
0.45 ms per image).

## Benchmark timing

`tests/performance.yaml` takes over the existing `timm_mobilenetv4.classify`
entry through the benchmark's family-owned reference protocol. The workload,
precision, 3 warmups, 10 measurements, 5% margin and top-class oracle are unchanged.
The reference times inference, complete float32 host logits and synchronization;
argmax, finite checks and JSON reporting happen after timing, as in the semantic
SDK benchmark worker. The existing reference policy still excludes input
preparation (`task-model-call-wall`), while the native public Task call includes
family preprocessing. This fixes reduction/reporting placement, not that existing
scope difference, and does not establish a performance improvement.
