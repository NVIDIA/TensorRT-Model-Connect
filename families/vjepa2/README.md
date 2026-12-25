<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# V-JEPA2 video features

This family provides a fixed clip encoder for
[`facebook/vjepa2-vitl-fpc64-256`](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256).
It returns patch features and their source-frame spans and spatial boxes.
It does not expose the predictor or classification heads.

The FP32 TensorRT graph uses family-owned FP32 normalization, linear, rotary,
softmax and GELU operations through the public TVM-FFI BYOK bridge. Build with
`TRTMC_ENABLE_BYOK=ON` (the default) and install the matching native wheel
before building or loading a bundle. TensorRT supplies each kernel's stream and
workspace. This family uses CUDA runtime and cuBLASLt; it does not call native
PyTorch GPU operators. The CPU resize computes only the columns needed by the
center crop and uses fused accumulation to preserve the processor's rounding.

The E2E cases compare both forward and reversed clips with the original eager
Transformers reference. Their `reference_environment: isolated` manifests use
`tests/requirements.txt`; the family invokes that prepared interpreter while
the builder remains in the normal package environment. Prepare the environment
through the repository's setup step before selecting the E2E cases. The tests
retain the original checkpoint, inputs and numerical gates.

## Precision

The default precision is fp16: the query/key/value, attention output and MLP
projections and GELU run in fp16 on TensorRT layers, while the patch
embedding, the rotary embedding, the layer norms, the attention and the
residual stream stay FP32. `--precision fp32` builds the FP32 network above
(TF32 off). Pixels in and features out are FP32 in both precisions, so the
runtime is the same. The largest hidden value on UCF101 clips is about 378.
Running the attention in fp16 too is as fast but less accurate (relative
L2 error 0.037 instead of 0.029); bf16 work types give 0.092.

TensorRT 11.5, one 64-frame 256x256 clip, medians of interleaved runs;
request = pixels to the GPU (50 MB of FP32), engine, features to the host:

| Build | B200 engine / request | B300 engine / request | Plan |
|---|---|---|---|
| fp32 | 322.6 / 344.4 ms | 313.8 / 318.4 ms | 1160 MiB |
| fp16 (default) | 15.5 / 34.7 ms (9.9x request) | 15.6 / 19.9 ms (16.0x request) | 590 MiB |

On 24 UCF101 test clips the fp16 features differ from the Transformers FP32
eager model by a relative L2 error of 0.029 on average (largest 0.048), token
cosine 0.9996 on average; no output is non-finite. A few of the 8192 tokens of
a clip have a lower cosine (lowest 0.28, 0.1th percentile 0.81). PyTorch with
fp16 or bf16 SDPA attention gives 0.047 or 0.21 on the same clips, so this is
the 16-bit error of the model, not of TensorRT. The fp16 E2E case bounds the
relative L2 error at 0.06 (measured 0.009 to 0.035 on B200 and B300).
