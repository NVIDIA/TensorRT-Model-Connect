# TextNet

Native TensorRT spatial features for `czczup/textnet-base` at revision
`6d2531fd3c7cb367bbfd570ca94ea7a0784b3099`.

The single-image path implements the RGB stem and all RepConv branches,
including asymmetric convolutions and identity batch normalization. It returns
the checkpoint's four CHW feature maps, named `stage1` through `stage4`, with
strides 4, 8, 16, and 32 in processed-image pixels.

Preprocessing matches the checkpoint: Pillow-compatible bilinear resize to a
shortest edge of 640, floor the scaled long edge and then round up to a multiple
of 32, rescale by 1/255, and ImageNet normalization. There is no crop or padding.
The result records the actual independent x/y resize scales in edge coordinates.
The resized long edge must not exceed 1280; larger aspect ratios are rejected.

Only `TextNetBackbone` and `image_to_spatial_features` are supported. Classifier
heads, quantization, batching, and custom image sizes are rejected.

## Precision

The engine builds in fp16 by default; `--precision fp32` builds an fp32 engine
(TF32 off). Input and feature maps stay fp32 in both. Each RepConv block (main,
vertical, horizontal and identity branches, batch norms folded) is built as one
convolution: the branches share the stride and padding, so their sum is one
kernel. In fp32 the maps stay within 3e-5 of the largest PyTorch value.

TensorRT 11.5, batch 1. Engine time (GPU only) and request time (native task,
CPU preprocessing and output copy included, median of 100 runs, pinned to one
core) on document pages:

| GPU | Engine 640x640 ms: fp32 before / fp32 / fp16 | Request ms, 648x432 page: fp32 before / fp16 | 1000x754 | 468x931 | 3508x2481 |
|---|---|---|---|---|---|
| B200 | 3.36 / 1.88 / 0.22 | 23.5 / 12.7 (1.86x) | 26.4 / 17.1 (1.54x) | 30.7 / 17.5 (1.76x) | 113.0 / 109.2 (1.03x) |
| B300 | 3.24 / 1.83 / 0.26 | 23.8 to 34.2 / 19.3 (1.24x to 1.78x) | 30.9 to 40.3 / 27.3 (1.13x to 1.48x) | 32.0 to 45.9 / 27.0 (1.19x to 1.70x) | 191.5 / 187.1 (1.02x) |

On B300 the fp32 request time moved between two levels across three runs (the
range is shown); fp16 was stable. Very large pages are bound by the CPU resize. The bundle shrinks from 53 to
17 MiB. Against PyTorch fp32 on 136 held-out receipt, form and invoice pages,
the fp16 maps have a relative L2 error of at most 0.004, 0.008, 0.012 and 0.024
(stage1 to stage4) and a cosine of at least 0.9997; no non-finite values. The
fp16 E2E case bounds the relative L2 error (0.03) and the cosine (0.9995) of
every map.

```bash
PYTHONPATH=core/builder:apps/benchmark:. python -m pytest \
  families/textnet/tests --e2e-model textnet -q
```

Set `TRTMC_TEXTNET_MODEL_DIR`, `TRTMC_BINARY`, and `TRTMC_RUNTIME_ROOT` to the
pinned checkpoint, native CLI, and directory containing the family DSO.
The E2E compares every map value with the independent Transformers reference,
checks resize metadata in both orientations, and rejects out-of-profile input.

## FP8 quantization study (not shipped)

FP8 was measured on top of the fp16 build and is not used. Recipe (no official
FP8 config exists; same as `timm_repvgg`): the fused 3x3, 3x1 and 1x3
convolution of all 33 RepConv blocks with one weight scale per output channel
and a static input scale (max over 306 document pages); the stem (3 input
channels) stays fp16. The plan runs e4m3 implicit-GEMM convolution kernels.
TensorRT 11.5, batch 1, 136 held-out document pages against PyTorch fp32:

| Build | Engine 640x640 ms B200 / B300 | Plan MiB | Relative L2 error, worst page, stage1 to stage4 | Lowest cosine stage4 |
|---|---|---|---|---|
| fp16 (default) | 0.22 / 0.26 | 17.3 | 0.004 / 0.008 / 0.012 / 0.024 | 0.9997 |
| FP8, all blocks | 0.21 / 0.28 | 9.0 | 0.12 / 0.21 / 0.39 / 0.59 | 0.83 |
| FP8, stage1 only | 0.27 (B300) | 17.1 | 0.12 / 0.16 / 0.20 / 0.28 | 0.96 |

Why not shipped: the feature maps change by 10% to 60% (relative L2), and even
FP8 in the first stage alone gives 10% error, while fp16 stays below 2.5%.
Speed does not pay for it: the engine is 1.07x faster on B200 and 0.95x on B300,
and the engine is only 1% to 2% of a request (12.7 ms for a 648x432 page on
B200, mostly CPU resize and output copy). NVFP4 does not apply: TensorRT has no
FP4 convolution.
