# RT-DETR v2

This family builds RT-DETR v2 detectors (`PekingU/rtdetr_v2_r18vd`) for
`object_detection` as one TensorRT engine: 640 x 640 input, batch 1, fp16 or
fp32 (the manifest uses fp16). The engine holds the ResNet-D backbone, the
hybrid encoder (one AIFI transformer layer on the stride-32 level, then the CCFM
fusion of RepVGG convolutions) and the decoder (query selection on 8400 anchors,
3 layers with self-attention, deformable cross-attention and a feed-forward, box
and class heads). `--quantization fp8` builds an FP8 engine (see below); the
default stays unquantized.

## FP8 quantization

`--quantization fp8` (with the default fp16 precision) quantizes 12 linears to
FP8: the AIFI transformer layer of the hybrid encoder (6) and the value and
output projections of the deformable cross-attention (6). The default build is
unchanged (`--quantization none`). FP8 runs at the fp16 latency, makes the
bundle about 2% smaller and keeps COCO AP. All other parts stay fp16; the
measurements of every part are kept below so that the study does not have to be
repeated.

### Summary

Re-measured on the shipped code, batch 1, 640 x 640:

| Item | fp16 (default) | FP8 | FP8 vs fp16 |
|---|---|---|---|
| Latency, B200, TensorRT 11.4 / 11.1 | 0.669 / 0.669 ms | 0.663 / 0.664 ms | 1.01x / 1.01x |
| Latency, B300, TensorRT 11.4 / 11.1 | 0.645 / 0.645 ms | 0.641 / 0.642 ms | 1.01x / 1.00x |
| Bundle size, B200 / B300, TensorRT 11.4 | 42.4 / 42.8 MiB | 41.4 / 41.4 MiB | -2% / -3% |
| COCO AP, 200 held-out images, native runtime at score 0.3, B200 / B300 (PyTorch fp32 0.4974) | 0.4974 / 0.4975 | 0.4994 / 0.4953 | -0.2 to +0.2 point |
| Precision / recall vs PyTorch, same images, B200 | 0.983 / 0.985 | 0.970 / 0.968 | -1.3 / -1.7 points |
| Non-finite outputs | 0 | 0 | none |

Speed: the public build path, plan timed with CUDA graph replay, median of 9
interleaved rounds of 200 runs. Quality: native runtime (`trtmc detect`, score
0.3) on COCO validation images 300 to 499 (held out from the calibration
images) against PyTorch fp32 with the same threshold; AP is `pycocotools` AP
of the thresholded detections against the COCO boxes of these images.

Why there is no speedup:

- The engine runs in about 0.7 ms as 182 small kernels. The linear GEMMs
  (the FP8 candidates) are 22% of the kernel time, about 9 microseconds each,
  close to the launch floor. FP8 makes them 4% faster (355 to 342
  microseconds), and the added Quantize and cast kernels (about 45
  microseconds) take that back.
- The convolutions (42% of the kernel time) have no FP8 path in this family and
  stay fp16.
- The weights are 42 MiB; reading them takes about 5 microseconds, under 1% of
  the latency, so the engine is not weight-bandwidth bound.
- The default parts are the two that move the detections least. Each part moves
  2 to 3 percent of the detections at the 0.3 threshold and the effect adds up
  (5 percent with all 44 linears), for no speed gain.

### E2E check

The premerge case `rtdetr-v2-r18-fp8` builds the FP8 bundle, runs the native
runtime on the test image and matches its detections at score 0.6 and above to
PyTorch fp32 (box IoU at least 0.5, score error at most 0.05). Lower scores are
left out: the truck label on the car of the test image (0.41) moves by up to
0.06 between FP8 builds, too close to the 0.3 threshold for a count check.

The detections alone cannot tell a good FP8 build from a broken one, so the case
also bounds the encoder memory (the decoder input), which an engine of the
backbone and hybrid encoder with the same quantization writes out
(`model.build_encoder_engine`): its relative L2 error against PyTorch fp32 on the
same pixels must be at most 0.05.

Encoder memory error against PyTorch fp32 on the test image (bound 0.05):

| Build | B200, 11.4 | B300, 11.4 | B200, 11.1 | B300, 11.1 |
|---|---|---|---|---|
| fp16 engine (floor) | 0.006 | 0.007 | - | - |
| FP8, calibrated scales | 0.024 | 0.024 | 0.023 | 0.024 |
| FP8, all activation scales x0.3 | 0.103 | 0.104 | 0.103 | 0.103 |
| FP8, all activation scales x0.1 | 0.324 | 0.324 | 0.324 | 0.324 |
| FP8, all activation scales x3 (reported) | 0.022 | 0.022 | 0.022 | 0.023 |

The calibrated build is about 2x inside the bound, scales x0.3 about 2x outside
and x0.1 more than 6x outside. Scales x3 pass: a larger scale only loses
resolution near zero. On 10 more images (COCO validation and other test images
of this repository) the calibrated build stays at 0.012 to 0.024 and scales
x0.3 reach 0.039 to 0.107, so the test image is a good choice, not a typical
one.

Why the detections do not show too small activation scales:

- The scales come from max calibration over 256 images, so a single image uses
  only part of the range: on the test image the inputs of the value and output
  projections reach 8% to 18% of the clip value, the AIFI inputs 22% to 78%.
  With all scales x0.3 only AIFI `fc1` and `fc2` clip (1.8% and 0.1% of the
  values); their output error grows from 0.017 to 0.094 and from 0.021 to 0.100.
  The value and output projections do not clip, and their output error stays at
  0.026 to 0.031.
- AIFI runs on the 400 tokens of the stride-32 level only. Its error reaches the
  8400-token memory through the CCFM fusion and is diluted there: the memory
  error grows from 0.023 to 0.103, while the class logits and boxes stay inside
  the noise between the fp16 engine and PyTorch.
- The detection score error is set by one near-tie: the car of the test image is
  also a truck at score 0.41. That second label moves by up to 0.04 in any
  engine (fp16 0.005, FP8 0.043, scales x0.3 0.027), in a direction that does
  not follow the scale. Box IoU separates the builds by half a pixel only.
- The decoder outputs cannot be compared query by query: the top-k query
  selection already orders the queries of the fp16 engine differently from
  PyTorch (relative error of the last decoder layer 0.59 for fp16).

### Recipe

No FP8 or NVFP4 checkpoint of RT-DETR v2 exists on the Hub, and no official
quantization config exists for it. The layer list follows the usual guidance
for small vision encoders and detectors: attention, MLP and head linears with
static per-tensor activation scales; convolutions, norms and position tables
stay fp16. Each quantized linear is built as
`input -> Quantize -> Dequantize(fp16) -> MatMul (+bias)`, with the weight
`FP8 constant -> Dequantize(fp16)`. Linears that read the same tensor with the
same scale share one Quantize/Dequantize pair.

| Choice | Decision |
|---|---|
| Parts (55 linears in total) | `aifi` (6), `decoder_self` (q, k, v, out of 3 layers; 12), `decoder_value` (value and output projection of the deformable attention; 6), `decoder_sampling` (sampling offsets and attention weights; 6), `decoder_ffn` (6), `query_select` (encoder output projection, class and box heads; 4), `refine` (query position head, per-layer box deltas and class heads; 10) |
| Default (shipped) | `aifi` + `decoder_value` (12 linears), the two parts that move the detections least together |
| fp16 | all convolutions (backbone, CCFM, input projections), norms, attention matmuls and softmax, grid sample, top-k; a linear whose input or output width is not a multiple of 16 (position head input of 4, last box-head layers with 4 outputs) |
| Weight scale | per tensor, amax / 448, at build time |
| Activation scale | static, per tensor; ModelOpt 0.46.1 `FP8_DEFAULT_CFG` (max calibration) on the transformers `RTDetrV2ForObjectDetection` model, 256 COCO validation images resized like the runtime |
| Outlier rule | a scale above 20x the median of its kind stays fp16; measured: no outlier |
| Dequantize type | fp16; no non-finite value except the sampling pair on 11.4 (below), fp32 Dequantize was not needed |
| Scale table key | model config (hidden size, layers, feed-forward sizes, queries, labels, input size) and a numeric weight fingerprint |
| Refused | fp32 precision, an already quantized checkpoint, a model config without scales, other `--quantization` values |

To support another checkpoint, run `python -m families.rt_detr_v2.calibrate_fp8_scales`
(see its help) and add the printed table to `fp8_activation_scales.json`.

### Method

- GPUs: B200 and B300, one GPU per job, all variants of a table built and timed
  in that job; TensorRT 11.4.0.106 (target) and 11.1.0.106. Builder
  optimization level 3 (the family default), strongly typed networks.
- Reference: PyTorch fp32 `RTDetrV2ForObjectDetection` (transformers 5.17.0) on
  the same preprocessed pixels.
- Quality: COCO validation images 256 to 555 of `detection-datasets/coco`
  (300 held out; 0 to 255 are the calibration set), resized to 640 x 640 without
  normalization, as the runtime does. Detections are the transformers
  post-processing (sigmoid, top 300 of queries x classes). AP is a COCO-style AP
  (101-point, IoU 0.50 to 0.95) from a small numpy implementation on these 300
  images, comparable only inside these tables. Agreement: detections at score
  0.3 (the runtime threshold) matched greedily to the reference detections (same
  class, IoU at least 0.5); `prec` is the share of the engine's detections that
  match, `rec` the share of the reference's.
- Non-finite scan: the 300 images and 3 stress inputs (noise, all white, all
  black).
- Speed: `execute_async_v3` loop, 400 calls after 50 warm-up, 5 interleaved
  rounds; the table shows the fastest round (the median round differs by at
  most 0.0004 ms). x is fp16 time over FP8 time.

### Results

Study spot check, TensorRT 11.4 (one job per GPU, all variants built and timed in
that job; x is fp16 time over variant time):

| GPU | fp32 ms | fp16 ms | FP8 default ms (x) | FP8 all 44 ms (x) | plan MiB fp16 / default / 44 | AP fp16 / default / 44 |
|---|---|---|---|---|---|---|
| B200 | 1.085 | 0.727 | 0.723 (1.01) | 0.726 (1.00) | 42.8 / 41.6 / 39.0 | 0.5077 / 0.5085 / 0.5085 |
| B300 | 1.046 | 0.705 | 0.703 (1.00) | 0.698 (1.01) | 42.8 / 41.8 / 39.2 | 0.5077 / 0.5094 / 0.5073 |

Default build against its fp16 control, earlier jobs (TensorRT 11.4 and 11.1):

| GPU | TensorRT | fp32 ms | fp16 ms | FP8 default ms | x | plan MiB fp16 / default | prec / rec vs PyTorch, default | AP default |
|---|---|---|---|---|---|---|---|---|
| B200 | 11.4 | 1.086 | 0.734 | 0.726 | 1.01 | 42.7 / 41.7 | 0.974 / 0.973 | 0.5092 |
| B300 | 11.4 | 1.030 | 0.688 | 0.682 | 1.01 | 42.7 / 41.5 | 0.972 / 0.973 | 0.5094 |
| B200 | 11.1 | 1.081 | 0.723 | 0.719 | 1.01 | 42.4 / 41.5 | 0.973 / 0.975 | 0.5080 |
| B300 | 11.1 | 1.034 | 0.688 | 0.687 | 1.00 | 42.6 / 41.3 | 0.971 / 0.975 | 0.5089 |

The fp16 engine of the same GPU and TensorRT version varied by 1.5% between
jobs by up to 2.4% (B200, 11.4: 0.727 to 0.744 ms in five jobs), which is as
large as every FP8 gain measured.

Each part alone and all parts together, x against the fp16 engine of the same
job:

| FP8 linears | B200 11.4 | B300 11.4 | B200 11.1 | B300 11.1 |
|---|---|---|---|---|
| fp16 ms | 0.744 | 0.689 | 0.730 | 0.686 |
| `aifi` (6) | 1.010 | 0.999 | 0.996 | 1.002 |
| `decoder_self` (12) | 1.016 | 0.998 | 0.995 | 0.995 |
| `decoder_value` (6) | 1.010 | 0.991 | 1.013 | 0.992 |
| `decoder_ffn` (6) | 1.017 | 0.998 | 0.998 | 0.998 |
| `query_select` (4) | 1.013 | 0.991 | 0.995 | 0.978 |
| `refine` (10) | 1.004 | 0.994 | 1.000 | 0.989 |
| all except `decoder_sampling` (44) | 0.995 | 0.994 | 1.001 | 0.988 |
| `decoder_sampling` (6) | non-finite | non-finite | 0.984 | 0.982 |
| all 50 | non-finite | not run | 0.983 | 0.992 |

Combinations, B200, TensorRT 11.4, one more job (fp16 0.741 ms):
`decoder_value` + `aifi` 1.012, `decoder_value` + `decoder_ffn` 1.025,
`decoder_value` + `decoder_ffn` + `aifi` 1.015, the same plus `decoder_self` (30
linears) 1.028, the best seen, with 4.5 percent of the detections moved.

Quality of each part, B200, TensorRT 11.4 (300 held-out images; the first row
is the floor):

| Engine (FP8 linears) | AP | prec / rec vs PyTorch | prec / rec vs fp16 engine | box IoU vs fp16 | score error vs fp16 |
|---|---|---|---|---|---|
| PyTorch fp32 | 0.5080 | - | - | - | - |
| fp16 engine (floor) | 0.5077 | 0.991 / 0.991 | - | - | - |
| `aifi` (6) | 0.5098 | 0.979 / 0.980 | 0.978 / 0.979 | 0.994 | 0.0056 |
| `decoder_self` (12) | 0.5088 | 0.971 / 0.971 | 0.972 / 0.972 | 0.991 | 0.0067 |
| `decoder_value` (6) | 0.5088 | 0.982 / 0.982 | 0.982 / 0.983 | 0.993 | 0.0050 |
| `decoder_ffn` (6) | 0.5090 | 0.975 / 0.976 | 0.975 / 0.976 | 0.992 | 0.0064 |
| `query_select` (4) | 0.5068 | 0.975 / 0.976 | 0.977 / 0.979 | 0.990 | 0.0055 |
| `refine` (10) | 0.5088 | 0.980 / 0.972 | 0.981 / 0.973 | 0.992 | 0.0066 |
| all except `decoder_sampling` (44) | 0.5090 | 0.951 / 0.946 | 0.950 / 0.946 | 0.983 | 0.0140 |
| `decoder_sampling` (6), TensorRT 11.1 | 0.5087 | 0.987 / 0.986 | 0.987 / 0.988 | 0.993 | 0.0034 |
| `decoder_sampling` (6), TensorRT 11.4 | 0 (non-finite) | | | | |

B300 and TensorRT 11.1 give the same picture (AP 0.507 to 0.510 for every
part). Each part moves 2 to 3 percent of the detections at the 0.3 threshold
and the effect adds up; the boxes stay (IoU 0.98 to 0.99).

Non-finite scan: 0 non-finite outputs on the 300 images and the 3 stress inputs
for every variant, except `decoder_sampling` (and every set that contains it) on
TensorRT 11.4: the outputs are non-finite on every input, on B200 and B300,
while each of the two sampling linears alone is finite and TensorRT 11.1 is
finite with both. This part is not in the default.

Kernel time per group of the fp16 engine and of the FP8 engine with 44 linears,
B200, TensorRT 11.4 (layer profiler; the profiler adds overhead, so the sums are
above the wall time; microseconds (count)):

| Kernel group | fp16 | FP8, 44 linears |
|---|---|---|
| convolutions | 686 (65) | 673 (65) |
| linear GEMMs | 355 (41) | 342 (41) |
| norms, softmax, casts, adds, resizes, Quantize | 347 (49) | 392 (54) |
| deformable attention tail | 78 (9) | 87 (10) |
| grid sample | 76 (9) | 77 (9) |
| attention matmuls (AIFI) | 39 (4) | 40 (4) |
| pooling, top-k | 59 (5) | 59 (5) |
| sum | 1640 | 1668 |

B300 and TensorRT 11.1 show the same split (linear GEMMs 20% to 22% of the
kernel time). The GEMMs are small (M = 300 queries or 400 tokens for most, M =
8400 for the value projections and the query-selection heads).

### NVFP4 (not tried)

The engine is launch and latency bound, not weight-bandwidth bound, and FP8 on
all linears gives no gain. NVFP4 cannot save more than the linears' own time
(22%) while adding dynamic-quantize kernels, and TensorRT has no NVFP4
convolution for the 42% of the time spent in convolutions.

### What was not tried

| Item | Note |
|---|---|
| FP8 convolutions (backbone, CCFM) | no FP8 convolution path in this family; the largest share of the time |
| FP8 attention matmuls or softmax, percentile calibration, per-channel weights | not measured |
| Larger checkpoints (r34vd, r50vd, r101vd), batch greater than 1 | not measured; the family builds batch 1 only |
| Full 5000-image COCO validation, H100 | not measured |
| Isolating the TensorRT 11.4 non-finite output of the sampling pair | a tiny engine with two FP8 linears of 192 and 96 outputs on one activation does not reproduce it; separate Quantize/Dequantize pairs do not avoid it |

### When to revisit

- An FP8 convolution path for this family: the convolutions are 42% of the
  kernel time, so this is the only part large enough to give a real speed-up.
- Larger RT-DETR v2 checkpoints or larger batches, where the linears become a
  larger share of the time.
- A TensorRT release that fuses the Quantize into the producer of each FP8
  linear, so the added kernels no longer take back the GEMM gain.
