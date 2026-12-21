# Fast-FoundationStereo

This family builds `nvidia/c-fast-foundationstereo` with the pinned
`NVlabs/Fast-FoundationStereo` source for `stereo_images_to_disparity` as two TensorRT
engines: a feature engine (EdgeNeXt-style encoder, 704 x 704 input, fp32
convolution accumulation) and a post engine (cost volume through the family
plugins, 3-D cost aggregation, 8 GRU refinement iterations at 1/4 resolution,
upsampling). The build is fp16, batch 1, at a fixed 704 x 704 input.
`--quantization fp8` runs the eligible feature-engine convolutions in FP8 (see
FP8 quantization); the default stays `none`.

Rebuild older `stereo_disparity` bundles. The public C11 and C++17 interfaces
take a rectified pair of 700 × 700 RGB images (Float32 samples in [0, 1]).
The result owns a 700 × 700 raster on the original left-image grid. Disparity
is measured in original-image pixels as `x_left - x_right`. The family clips
negative network predictions to zero and exposes no per-request settings.
The CLI command is `trtmc disparity BUNDLE --left LEFT --right RIGHT`.

## FP8 quantization

`--quantization fp8` quantizes the original checkpoint at build time; no FP8 or
NVFP4 checkpoint and no official quantization config exist for this model. The
feature engine runs its eligible 2-D convolutions in FP8; the post engine is the
default one.

### Summary

TensorRT 11.4.0.106, batch 1, against the fp16 default (feature + post engine):

| Item | default | FP8 | FP8 vs default |
|---|---|---|---|
| Feature + post latency, B200 / B300 | 11.092 / 10.865 ms | 11.109 / 10.872 ms | 0.998x / 0.999x |
| Feature plan | 37.8 MiB | 33.5 MiB | -11% |
| Feature + post plans | 72.7 MiB | 68.3 MiB | -6% |
| EPE, 7 held-out Middlebury-Q scenes, B200 / B300 (PyTorch 0.343 px) | 0.342 / 0.342 px | 0.348 / 0.345 px | +0.006 / +0.004 px |
| E2E office pair vs PyTorch, B200: mean abs difference / bad-2 | 0.154 px / 1.5% | 0.599 px / 5.6% | worse |
| Non-finite outputs | 0 | 0 | none |

The gain is the smaller feature plan; the speed is unchanged. The quality loss
is small on Middlebury-Q but clear on the office pair of the E2E case, whose
disparities differ more from PyTorch (mean 0.6 px instead of 0.15 px).

### Recipe

| Choice | Decision |
|---|---|
| Quantized | 2-D convolutions of the feature engine (EdgeNeXt-style encoder, decoder, 2x stem) with groups = 1 and input and output channels that are multiples of 16: 11 eligible, 9 in FP8 |
| Kept fp16 | 2 eligible convolutions with outlier inputs (`feature.deconv32_16.conv2.conv1`, `feature.deconv16_8.conv2.conv1`, input scale above 20x the median; `null` in the scale file), depthwise and grouped convolutions, convolutions with fewer than 16 or non-multiple-of-16 channels, deconvolutions, GEMMs, the whole post engine (cost volume, 3-D aggregation, GRU refinement, family plugins) |
| Graph | `input -> Quantize -> Dequantize(fp16) -> Convolution(+bias)`, kernel `FP8 constant -> Dequantize(fp16, axis 0)`; batch norm folded first, as in the fp16 build |
| Weight scale | per output channel, amax / 448 of the (folded) kernel, at build time; a channel scale is at least 2^-14 (the smallest normal fp16 value; no channel of this checkpoint needs it) |
| Activation scale | static, per tensor, max \|input\| / 448 (the ModelOpt max-calibration statistic) from forward pre-hooks on the official PyTorch model under fp16 autocast, 8 iterations, on the 8 calibration scenes (`calibrate_fp8_scales.py`) |
| Scale file | `fp8_activation_scales.json`, keyed by the build profile (704 x 704, 192 disparities, 8 iterations), the count of eligible convolutions and two kernel sums; a missing or extra convolution is an error |
| Checks | an already-quantized checkpoint, formats other than `fp8` and tensor parallelism are refused |

### Method

- GPUs: B200 and B300, one GPU per job; TensorRT 11.4.0.106 (target) and
  11.1.0.106 (B300 check). Both bundles are built through the family `build()`;
  the feature engine is built three times per variant (11.4) and the median of
  the per-build medians is reported.
- Data: Middlebury v3 trainingQ, the 15 scenes of the 700 x 700 profile of
  `tests/prepare_middlebury_q.py`. Calibration: the first 8 scenes by name
  (Adirondack to Pipes). Held out: Playroom, Playtable, PlaytableP, Recycle,
  Shelves, Teddy, Vintage. The E2E office pair is in neither set.
- Quality: end-point error (EPE) and bad-2 against the ground truth on
  non-occluded pixels; mean absolute difference and cosine against the official
  PyTorch model (fp16 autocast, 8 iterations).
- Speed: feature engine and feature + post engines back to back, median of 9
  interleaved rounds of 20 calls (3 warmups). The copy between the two engines
  is not timed.
- Non-finite scan: the 15 scenes, the office pair and four stress pairs
  (uniform noise, all black, all white, a checkerboard; right image shifted by
  7 px).

### Results

| GPU | TensorRT | default feature + post (ms) | FP8 (ms) | x | default feature (ms) | FP8 feature (ms) |
|---|---|---|---|---|---|---|
| B200 | 11.4 | 11.092 | 11.109 | 0.998 | 1.850 | 1.861 |
| B300 | 11.4 | 10.865 | 10.872 | 0.999 | 1.763 | 1.766 |
| B300 | 11.1 | 9.987 | 10.038 | 0.995 | 1.644 | 1.656 |

Feature plan size (MiB): 37.8 to 33.5 (B200 and B300, 11.4), 36.5 to 29.2
(B300, 11.1). The post plan is unchanged (34.7 to 34.9 MiB).

| GPU, TensorRT | Build | EPE held-out (px) | bad-2 held-out | EPE all 15 (px) | mean abs diff vs PyTorch, held-out (px) | office: cosine / mean abs diff / bad-2 vs PyTorch |
|---|---|---|---|---|---|---|
| B200, 11.4 | default | 0.342 | 2.25% | 0.440 | 0.011 | 0.99990 / 0.154 / 1.5% |
| B200, 11.4 | FP8 | 0.348 | 2.44% | 0.443 | 0.069 | 0.99838 / 0.599 / 5.6% |
| B300, 11.4 | default | 0.342 | 2.24% | 0.440 | 0.011 | 0.99993 / 0.157 / 1.6% |
| B300, 11.4 | FP8 | 0.345 | 2.35% | 0.442 | 0.066 | 0.99850 / 0.593 / 5.3% |
| B300, 11.1 | default | 0.342 | 2.25% | 0.440 | 0.011 | 0.99993 / 0.147 / 1.4% |
| B300, 11.1 | FP8 | 0.344 | 2.30% | 0.440 | 0.067 | 0.99806 / 0.641 / 5.8% |

PyTorch EPE on the held-out scenes: 0.343 px. No non-finite output in any build.

The premerge case `fast-foundation-stereo-fp8` (office pair, native runtime
against PyTorch) has its own thresholds (cosine >= 0.99, mean abs error <= 2.0
px, bad-2 <= 15%), because the FP8 build does not meet the fp16 case's (0.999,
0.5 px, 3%) on this pair. Native runs, B200 / B300 (TensorRT 11.4):

| Build | cosine | mean abs error (px) | bad-2 | Result |
|---|---|---|---|---|
| FP8 | 0.9980 to 0.9985 / 0.9986 to 0.9987 | 0.61 to 0.68 / 0.57 to 0.59 | 5.6% to 6.2% / 5.4% to 5.8% | pass |
| FP8, activation scales x0.1 | 0.713 / 0.743 | 17.5 / 17.1 | 79% / 79% | fail |
| FP8, activation scales x0.3 | 0.944 / 0.943 | 7.3 / 7.3 | 39% / 39% | fail |
| FP8, activation scales x3 | 0.9988 / 0.9985 | 0.64 / 0.69 | 6.2% / 7.2% | pass (e4m3 keeps large values) |

Why there is no speed gain: the convolutions that TensorRT runs as convolution
kernels are a small part of the pipeline, and only part of them can use FP8.
From the earlier study (B200, TensorRT 11.4, when the pipeline took 17.2 ms),
kernel time per group of the fp16 engines (layer profiler, ms; the profiler
serializes layers, so the sums differ from the latencies):

| Engine | Fused element-wise kernels | Convolutions | Plugins | Deconvolution | GEMM | Other |
|---|---|---|---|---|---|---|
| feature | 1.94 | 0.43 | 0.02 | 0.05 | 0.10 | 0.10 (pooling) |
| post | 8.34 | 1.30 | 1.05 | 0.37 | 0.10 | 0.24 (reformat, pooling) |

With FP8, the post 2-D variant moves about 0.2 ms of convolution time into
0.10 ms of FP8 kernels, and the fused element-wise time grows by about the
same amount (8.34 to 8.47 ms); the feature-engine variant runs 0.32 ms in FP8
kernels and 1.63 ms in the other fused kernels (1.94 ms before). Net: no change.

### NVFP4 (not tried)

TensorRT does not support NVFP4 on convolutions, and the GEMMs are about 1% of
the time.

### What was not tried

| Item | Note |
|---|---|
| FP8 in the post engine (2-D and 3-D convolutions) | measured before this change: 0.998x to 0.999x, plan size -2% to +1%; not shipped |
| FP8 on the plugin-owned convolutions or inside the plugins | needs plugin changes; plugins are about 9% of the post-engine profile |
| Percentile or entropy calibration, more or other calibration scenes | not measured; could lower the office-pair difference |
| H100 | not measured |

### When to revisit

- A larger input or batch in this family, where convolutions take a larger
  share of the time.
- Calibration data closer to the office scene of the E2E case, if its
  disparity difference matters more than the plan size.
