<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# ViT-MAE masked image features

This family runs the masked ViT-MAE encoder of
[`facebook/vit-mae-base`](https://huggingface.co/facebook/vit-mae-base)
(`image_to_token_features`). The runtime resizes and normalizes the image,
draws the checkpoint's mask ratio of patches from the request's mask seed and
returns the class token and the visible patch features with their grid cells.
Batch is 1.

## Precision

The default precision is fp16: the patch embedding, the encoder layers and the
final norm run in fp16, and the engine casts the FP32 pixels after the input
and the features back to FP32, so the runtime is the same for both precisions.
`--precision fp32` builds the FP32 network (TF32 off). The largest hidden value
on ImageNet validation images is about 59, far inside the fp16 range.

TensorRT 11.5, one masked image (50 tokens), medians of interleaved runs;
request = pixels and visible indices to the GPU, engine, features to the host:

| Build | B200 engine / request | B300 engine / request | Plan |
|---|---|---|---|
| fp32 | 1.491 / 1.600 ms | 1.291 / 1.401 ms | 328 MiB |
| fp16 (default) | 0.369 / 0.478 ms (3.3x) | 0.365 / 0.481 ms (2.9x) | 165 MiB |

On 300 held-out ImageNet validation images (one seeded mask each) the fp16
features differ from the Transformers FP32 model by a relative L2 error of
0.0042 on average (largest 0.016), token cosine 0.99999 on average (lowest
0.9990); no output is non-finite, also for black, white and checkerboard
images.

## Quantization

`--quantization fp8` (with the default fp16 precision) quantizes the original
checkpoint at build time; FP8 weights are never stored. No FP8 or NVFP4
checkpoint of ViT-MAE exists, so the recipe follows the public ViT recipes (as
the `vit` family): the query, key, value, attention output,
`intermediate.dense` and `output.dense` projections of all 12 layers (72
projections) get per-tensor FP8 weights (amax / 448) and static activation
scales from `fp8_activation_scales.json`, calibrated with ModelOpt
`FP8_DEFAULT_CFG` (max) on 500 ImageNet validation images with one seeded mask
each (`calibrate_fp8_scales.py`). Dequantize and the GEMMs run in fp16. The
patch embedding, position table, class token, norms and attention matmuls stay
fp16. A checkpoint without an entry in the table raises; FP8 with
`--precision fp32` raises.

TensorRT 11.5, same measurement as above, fp16 and FP8 built in the same job:

| Build | B200 engine / request | B300 engine / request | Plan |
|---|---|---|---|
| fp16 (default) | 0.369 / 0.478 ms | 0.365 / 0.481 ms | 165 MiB |
| fp16 + FP8 | 0.339 / 0.452 ms (1.06x) | 0.285 / 0.405 ms (1.19x) | 85 MiB |

On the same 300 held-out images (not used for calibration) the FP8 features
differ from the Transformers FP32 model by a relative L2 error of 0.049 on
average (largest 0.083; fp16: 0.0042), token cosine 0.9988 on average (lowest
0.966); no output is non-finite, also for black, white and checkerboard images.
The error is spread over all layers: leaving any one projection kind in fp16
keeps it at 0.039 to 0.045, and leaving the first and last layer in fp16 at
0.033.

NVFP4 was not tried: at 50 tokens the call is bound by launches and small
GEMMs, not by weight reads (85 MiB of FP8 weights take about 0.01 ms at 8 TB/s
of a 0.29 to 0.34 ms call).
