# OneFormer

This family builds OneFormer universal-segmentation checkpoints with a Swin
backbone (`shi-labs/oneformer_cityscapes_swin_large`, 219 M parameters, FP32
weights, 19 Cityscapes classes) for `image_to_semantic_segmentation` as one
TensorRT engine: batch 1, dynamic image height and width (32 to 2048 pixels per
side, optimized for 1024 x 2048), fp16 by default or fp32 with TF32 disabled
(see "Precision" below). The family has no quantized build (see "FP8
quantization study" below).

## What runs where

| Stage | Where | Matches |
|---|---|---|
| uint8 conversion, resize so the shortest edge is 1024 and the longest at most 2048, normalization | native runtime (C++) | ATen's uint8 antialiased bilinear kernel (int16 weights, horizontal pass first) and the fast `OneFormerImageProcessor`'s fused `mean * 255` / `std * 255` normalization, bit for bit; torchvision 0.27 and later use that kernel for uint8 CPU tensors on AVX2 / AVX-512 x86 and on aarch64, so the native pixels equal the processor's there (verified with torchvision 0.27 and 0.30 on x86-64 with AVX2) |
| Swin-L backbone, pixel decoder (multi-scale deformable attention, FPN), task-conditioned transformer decoder, semantic score map at stride 4 | TensorRT engine | `OneFormerForUniversalSegmentation` with the task prompt "the task is semantic" |
| resize of the score map to the input image and argmax | native runtime (C++) | `post_process_semantic_segmentation` (ATen float antialiased bilinear, first maximum) |

The task prompt is tokenized at build time with the checkpoint's CLIP tokenizer
and its ids enter the task MLP as values, as in the reference. The engine's
`pixel_values` input is the processed image (no padding for one image); its
`semantic_scores` output is
`einsum("qc,qhw->chw", softmax(class_logits)[:, :-1], sigmoid(mask_logits))`.

The Task returns the label map at the input resolution, the class ids and the
class names from `config.json`. It returns no score maps: the semantic scores
are sums over queries, neither logits nor probabilities, and the shared result
contract accepts only those two kinds.

Images are RGB, uint8 or float32 in [0, 1]; float pixels are quantized to the
same 8-bit values the reference processor resizes. An image whose processed
size falls outside the engine profile (an aspect ratio beyond about 64:1, or a
smaller `image_height` / `image_width` build capacity) is rejected.

The resampling code is adapted from PyTorch v2.12.0 (BSD-3-Clause, derived from
Pillow and Pillow-SIMD, MIT-CMU) and the size rule from Transformers v5.2.0
(Apache-2.0); see `NOTICE`.

## Limits

- Instance and panoptic segmentation, which the checkpoint also performs with
  other task prompts, need an instance / panoptic segments Task that the shared
  API does not define; they are not exposed.
- DiNAT backbones (`shi-labs/oneformer_*_dinat_*`) and training checkpoints (text
  mapper) are rejected by the builder.

## Precision

`--precision fp16` is the default. The backbone, pixel decoder and transformer
decoder run in float16; the task MLP (its inputs are token ids up to about
5e4), the sine positions, the deformable-attention sampling locations and
bilinear sampling, the GroupNorm statistics and the final semantic scores run
in float32, and the engine input and output stay float32. `--precision fp32`
builds the checkpoint's own precision with TF32 off.

Measured with TensorRT 11.5, batch 1 (median engine time, no pre- or
post-processing). Quality: stride-4 argmax label maps against Transformers FP32
(TF32 off) on 30 COCO val2017 images and on 30 street-like COCO val2017 images
(road and sidewalk cover at least 20% of the reference map), each resized by
the checkpoint's processor. "Transformers FP16" is the reference model itself
run in float16 on the same inputs.

| Item | FP32 | FP16 (default) | Transformers FP16 |
|---|---|---|---|
| Latency at 1024 x 2048, B200 / B300 | 127.3 / 122.9 ms | 27.0 / 28.0 ms (4.7x / 4.4x) | - |
| Latency at 1024 x 1556, B200 / B300 | 111.4 / 107.6 ms | 30.8 / 30.9 ms (3.6x / 3.5x) | - |
| Plan size | 890 MiB | 451 to 454 MiB | - |
| Equal pixels, COCO (worst image) | 99.998% (99.98%) | 99.62% to 99.70% (98.1%) | 99.65% (98.0%) |
| Mean IoU, COCO | 1.000 | 0.982 to 0.986 | 0.979 |
| Equal pixels, street-like COCO (worst image) | 99.98% (99.55%) | 99.44% (95.2%) | 99.34% (93.6%) |
| Mean IoU, street-like COCO | 0.999 | 0.954 | 0.953 |
| Non-finite outputs | 0 | 0 | - |

The FP16 engine changes as many pixels as the reference model does in float16:
the loss comes from float16 itself, not from the graph. Every changed pixel is
one where the reference's two best class scores are within 0.2 of each other
(scores span 0 to about 1.4). No single part is responsible: running the Swin
backbone in float32 and the rest in float16 still changes 0.24% of the COCO
pixels at 3.2x the FP16 time, and a float32 residual stream or float32 window
attention changes nothing measurable. The FP16 build takes about 5 minutes
instead of 2.

## FP8 quantization study (not shipped)

`--quantization fp8` is not offered. FP8 builds were measured against the FP16
default with real TensorRT engines (the study code is not in the family): they
are at most 1.08x faster and change ten times more pixels than FP16. No FP8 or
NVFP4 OneFormer checkpoint exists on the Hub, so the study self-quantized the
original checkpoint: per-tensor weight scales for linears and
per-output-channel weight scales for convolutions (`max(abs) / 448`), static
activation scales from the max input over 128 COCO val2017 images,
`input -> Quantize -> Dequantize(fp16) -> MatMul or Convolution`, on top of the
FP16 graph. The Swin attention output projections and both deformable-attention
sampling projections stayed FP16. NVFP4 was not tried: FP8 already loses too
much.

TensorRT 11.5, batch 1, latency at 1024 x 2048. Quality: 30 other COCO val2017
images, stride-4 argmax label maps against Transformers FP32 (B200 / B300).

| Variant (FP8 layers) | B200 | B300 | Plan (B300) | Pixels equal (worst image) | Mean IoU |
|---|---|---|---|---|---|
| FP16 (default) | 27.1 ms | 28.0 ms | 454 MiB | 99.68% / 99.70% (98.1%) | 0.984 / 0.986 |
| Swin q/k/v, MLP and patch merging (123) | 26.7 ms (1.02x) | 25.9 ms (1.08x) | 285 MiB | 96.65% / 96.62% (58.9%) | 0.880 / 0.887 |
| Swin MLP only (48) | 26.9 ms (1.01x) | 26.1 ms (1.07x) | 335 MiB | 98.33% / 98.22% (92.4%) | 0.919 / 0.915 |
| Swin stages 1 and 2 only (22) | 27.0 ms (1.00x) | 27.7 ms (1.01x) | 448 MiB | 97.18% / 97.22% (58.8%) | 0.916 / 0.916 |
| Pixel-decoder linears and convolutions (30) | 27.2 ms (0.99x) | 28.0 ms (1.00x) | 449 MiB | 97.73% / 97.95% (86.9%) | 0.830 / 0.874 |
| Pixel-decoder convolutions only (6) | 27.2 ms (1.00x) | 28.0 ms (1.00x) | 452 MiB | 98.65% / 98.68% (92.5%) | 0.928 / 0.926 |
| Swin and pixel decoder (153) | 26.9 ms (1.00x) | 26.0 ms (1.08x) | 279 MiB | 96.18% / 96.34% (63.5%) | 0.837 / 0.823 |
| Same and the transformer-decoder linears (202), B300 only | - | 26.0 ms (1.08x) | 268 MiB | 96.34% (62.8%) | 0.853 |

Reasons:

- Quality: every variant, even six convolutions or the 22 linears of the first
  two Swin stages, changes 1.3% to 3.8% of the pixels against 0.3% for FP16,
  drops the mean IoU against Transformers from about 0.985 to 0.82 to 0.93, and
  flips whole regions on some images (worst image 59% equal pixels); differing
  pixels reach a reference score margin of 0.86 (FP16: 0.11). No activation
  scale is an outlier (largest ratio to the median of its kind: 8.0, the Swin
  stage-3 MLP), so no exclusion list fixes this.
- Speed: at most 1.02x on B200 and 1.08x on B300.
- No output was non-finite. The plans hold real FP8 kernels (12 to 251 layers
  with FP8 tensors).

## Validation

```bash
# CPU: support, configuration and request policy; with a native build, the
# pre- and post-processing against the official processor (needs torchvision).
TRTMC_NATIVE_BUILD_DIR=<build> python -m pytest families/oneformer/tests -k "not e2e" -rs

# GPU: E2E against the official pipeline (fixture, portrait, downscaled, 2048 x 1024
# frame, wide) and the stage-by-stage graph check.
TRTMC_BINARY=<build>/trtmc TRTMC_RUNTIME_ROOT=<build> TRTMC_NATIVE_BUILD_DIR=<build> \
  python -m pytest families/oneformer/tests/test_e2e.py --e2e-model oneformer -vv
```

The E2E reads the same lossless PNG on both sides. The FP32 case requires at
least 99.99 % label agreement, with every differing pixel within 1e-3 of a tie
in the reference's own scores; the FP16 case requires at least 99 % agreement,
with every differing pixel within 0.15 of a tie (measured 99.57 % to 99.96 %
and 0.082 on B200 and B300). The graph check (FP32 case) compares the backbone
stages, the pixel-decoder levels, the mask features and the class and mask
logits of an engine built with them as extra outputs against the reference's
tensors.
