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
