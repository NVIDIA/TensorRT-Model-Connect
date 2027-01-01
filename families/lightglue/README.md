# LightGlue with SuperPoint

The `lightglue` family implements the C/C++ SDK Task `images_to_keypoint_matches`
for [ETH-CVG/lightglue_superpoint](https://huggingface.co/ETH-CVG/lightglue_superpoint).
Use `trtmc::ImagesToKeypointMatches` with a pair of RGB images. The result owns
matched point pairs in the original image coordinates, per-image detector
indices, and confidence scores.

The family supports one FP32 pair per request on TensorRT. It resizes the
images independently to 480×640 and enforces a maximum of 2,048 detector
candidates per image. It returns an error if that maximum is exceeded.
Original images can differ in extent and may be up to 4,096 pixels per side.
Normalized Float32 RGB is converted to RGB bytes by truncating each channel
after multiplication by 255, before the same Pillow-style resize as UInt8.

The upstream model card documents the checkpoint's noncommercial research
terms. The checkpoint weights are distributed by the upstream model authors.

## Precision and FP8 study (not shipped)

fp16 builds and FP8 self-quantization of the matcher were built and measured
with TensorRT 11.5.0.63 on B200 and B300. Neither is shipped: the default stays
FP32. A request is bound by host work in the runtime, so even a 3x shorter GPU
time gives at most 1.08x per request, while every 16-bit or FP8 variant moves
the matches away from the reference. This section records the method and the
numbers so that the study does not have to be repeated. The fp16 and FP8 code
was not merged.

### Summary

Request time is the mean over 34 image pairs; GPU time is the engine time per
request. Quality is measured on 16 held-out pairs against Transformers FP32:
coordinate IoU of the matched pairs (mean and lowest pair) and the largest
score error on shared pairs. The E2E bound is IoU >= 0.90 and score error
<= 0.02. Quality columns are B200; the B300 means are within 0.03.

| Variant | Request ms B200 / B300 | vs FP32 | GPU ms B200 / B300 | Bundle MiB | IoU mean / min | Max score error |
|---|---|---|---|---|---|---|
| FP32 (default) | 25.70 / 39.26 | 1.00x / 1.00x | 4.93 / 4.94 | 72.4 | 0.999 / 0.983 | 0.0002 |
| fp16, all engines | 25.47 / 40.96 | 1.01x / 0.96x | 1.45 / 1.71 | 39.0 | 0.91 / 0.64 | 0.64 |
| FP32 detector, fp16 matcher | 24.08 / 37.75 | 1.07x / 1.04x | 3.27 / 3.43 | 45.0 | 0.994 / 0.92 to 0.95 | 0.12 to 0.18 |
| FP8 matcher, 108 projections (FP32 detector, fp16 matcher) | 24.47 / 38.34 | 1.05x / 1.02x | 3.42 / 3.67 | 33.9 | 0.86 / 0.31 | 0.89 |
| FP8 matcher, MLP only (36) | 23.85 / 37.83 | 1.08x / 1.04x | 3.26 / 3.47 | 40.0 | 0.90 / 0.44 | 0.88 |
| FP8 matcher, attention only (72) | 24.19 / 37.99 | 1.06x / 1.03x | 3.35 / 3.55 | 39.8 | 0.91 / 0.56 | 0.89 |

Decision: keep FP32, ship neither an fp16 default nor FP8.

- Speed: averaged over the 34 pairs the GPU runs 4.9 ms of a 25.7 ms (B200)
  or 39.3 ms (B300) request; the rest is host work in the runtime (image conversion, keypoint and descriptor extraction, pruning between
  layers, mutual matching and copies). fp16 cuts the GPU time 3x but the
  request only by 1% on B200 and not at all on B300. FP8 GEMMs do not reduce the
  GPU time against the fp16 matcher (0.93x to 1.00x).
- fp16 detector: the SuperPoint scores and the non-maximum suppression in fp16
  move keypoints, so the matched pairs change (IoU 0.91 mean, 0.62 to 0.64 on
  the worst pair). Keeping only the matcher in FP32 does not help; keeping
  the detector in FP32 does.
- fp16 matcher with an FP32 detector: 1.04x to 1.07x per request, IoU 0.99,
  but the score error on shared pairs is 0.12 to 0.18 on held-out pairs and
  0.024 to 0.039 on the E2E pair, above the 0.02 bound that FP32 meets with a
  wide margin (0.0002).
- FP8: every subset drops IoU to 0.86 to 0.91 (lowest pair 0.31 to 0.56) with
  score errors near 0.9; the attention-only subset is the closest. No outlier
  projection explains it (the largest calibrated input scale is at most 2.04x
  the median of its kind); 8-bit activations change the attention and the
  matchability enough to flip matches and the pruning between layers.
- No non-finite output in any variant.

### Method

- Data: the 2 E2E pairs (identity and a 16, 8 pixel shift) and 32 pairs from 32
  distinct repository test images: two overlapping crops of 85% of the image,
  the second shifted by 7% and 5%, resized to 640x480. 16 pairs are used for FP8
  calibration and the other 16 for evaluation.
- Reference: Transformers 5.2.0 `LightGlueForKeypointMatching` in FP32 on the
  CPU, the same comparison as the E2E test (matches keyed by rounded
  coordinates).
- Speed: the native runtime (`trtmc::ImagesToKeypointMatches`), one bundle
  loaded once, 3 warm-up and 20 timed requests per pair, median per pair. GPU
  time is the runtime's CUDA-event time of every engine call, summed per
  request. Times move by about 3% (B200) and 5% (B300) between builds and runs.
- fp16: weights, convolutions, matmuls, attention and normalization in fp16;
  every engine keeps FP32 inputs and outputs, so the runtime is unchanged; the
  rotary phases stay FP32 and only their cosine and sine are cast.
- FP8 recipe (no official config exists; ViT and small-encoder guidelines):
  query, key, value and output projections and both MLP projections of the
  self and cross blocks of all 9 layers, W8A8 FP8 (e4m3) with one scale per
  tensor. Weight scale `max(abs(weight)) / 448`, computed at build time. Static
  activation scale `max(abs(input)) / 448` over the 16 calibration pairs through
  Transformers FP32, once with the default early exit and pruning and once with
  both off, so every layer sees data. Positional projection, match assignment,
  token confidence, matchability, layer norms and the detector stay unquantized.
  The Dequantize and the GEMM run in fp16.
- Kernels: in a FP8 matching-layer plan the fused query, key and value GEMMs and
  the output projections run on `e4m3` CUTLASS GEMM kernels; the plan shrinks
  from 4.17 MB to 2.84 MB.
