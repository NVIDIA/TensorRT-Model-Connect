<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# JetMoE

JetMoE serves the `text_continuation` task for [JetMoE-8B](https://huggingface.co/jetmoe/jetmoe-8b).
The family recognizes the release's `JetMoEForCausalLM` and Transformers' `JetMoeForCausalLM` spelling.

The TensorRT network loads the BF16 checkpoint and uses BF16 projection GEMMs and FP32 attention,
normalization, routing, and expert reductions. Attention routes query and output projections together and shares one
set of key and value heads across the routed slots. The native task supports greedy decoding with a
fixed BF16 KV cache, a single sequence of up to 4,096 tokens, and the checkpoint's embedded tokenizer.

## Precision

The query, key-value and attention output projections and the expert MLPs are BF16 GEMMs on the
checkpoint's BF16 weights, with FP32 accumulation in the kernel and one BF16 rounding of the
product; the result is FP32 again. The attention and MLP routers and the tied language head stay
FP32 GEMMs, so the expert choice is not changed by rounding. Every expert of a layer still runs
on every token, and the routed results are gathered from them, as before. The norms, the SwiGLU,
the attention and the expert reductions run in FP32; the KV cache is BF16 and the logits are FP32.

TensorRT 11.5, default 4,096-row cache, one decode step after 128, 1,024 and 3,000 cached tokens,
one 64-token prefill chunk and one request of 100 prompt tokens and 64 new tokens, against the
earlier build with FP32 projection GEMMs at optimization level 1:

| GPU | Build | Decode 128 | Decode 1,024 | Decode 3,000 | Prefill 64 | Request | Plan |
|---|---|---|---|---|---|---|---|
| B200 | FP32 GEMMs | 14.04 ms | 15.59 ms | 20.21 ms | 38.90 ms | 996 ms | 32,647 MiB |
| B200 | BF16 GEMMs | 5.29 ms (2.65x) | 6.82 ms (2.29x) | 11.04 ms (1.83x) | 7.86 ms (4.9x) | 370 ms (2.69x) | 16,521 MiB |
| B300 | FP32 GEMMs | 11.97 ms | 13.45 ms | 17.95 ms | 32.98 ms | 858 ms | 32,647 MiB |
| B300 | BF16 GEMMs | 5.20 ms (2.30x) | 6.69 ms (2.01x) | 10.84 ms (1.66x) | 7.58 ms (4.4x) | 376 ms (2.28x) | 16,521 MiB |

Teacher forced over 12,288 next-token positions (24 WikiText-2 test and 24 CNN/DailyMail
validation windows of 256 tokens) against the Transformers FP32 model, the BF16-GEMM engine has
KL 3.4e-3, top-1 agreement 97.6% and perplexity 7.857 (FP32 7.852; FP32-GEMM engine KL 2.5e-3,
top-1 98.5%, perplexity 7.863; Transformers BF16 KL 6.8e-3 to 7.2e-3, top-1 96.2% to 96.5%). No
logit is non-finite.

## FP8

`quantization="fp8"` quantizes the original BF16 checkpoint while the engine is built (no FP8
checkpoint of JetMoE-8B exists). The expert input projections (`mlp.input_linear`, the fused
gate and up projection of each of the 8 MLP experts) of every decoder layer run as FP8 GEMMs:
one weight scale `max(abs(weight)) / 448` per expert and one static input scale per layer,
shared by its experts, from max calibration (the ModelOpt `FP8_DEFAULT_CFG` statistic), stored
in `fp8_activation_scales.json`. The input is quantized once per layer; the Dequantize layers
and the GEMM output are BF16. An input scale more than 20 times the median stays BF16 (none in
JetMoE-8B). The expert output projections, the attention experts, the key-value projection, the
routers, the embedding, the language head, the norms and the attention stay as in the BF16
build: in FP8, the expert output projections raise the KL divergence below from 0.014 to 0.020
for no decode speed, and all of them together raise it to 0.025 for 1.09x more decode speed. Other model configs need a new table from `calibrate_fp8_scales.py`; the build refuses
them until then.

TensorRT 11.5, same measurements as above, BF16 and FP8 timed in the same job:

| GPU | Build | Decode 128 | Decode 1,024 | Decode 3,000 | Prefill 64 | Request | Plan |
|---|---|---|---|---|---|---|---|
| B200 | BF16 | 5.55 ms | 7.11 ms | 11.32 ms | 7.75 ms | 387 ms | 16,521 MiB |
| B200 | FP8 | 4.63 ms (1.20x) | 6.19 ms (1.15x) | 10.40 ms (1.09x) | 7.06 ms (1.10x) | 333 ms (1.16x) | 12,307 MiB |
| B300 | BF16 | 5.30 ms | 6.77 ms | 10.94 ms | 7.69 ms | 383 ms | 16,521 MiB |
| B300 | FP8 | 4.68 ms (1.13x) | 6.15 ms (1.10x) | 10.33 ms (1.06x) | 6.85 ms (1.12x) | 355 ms (1.08x) | 12,307 MiB |

Over the same 12,288 positions against the Transformers FP32 model, the FP8 engine has KL 0.013,
top-1 agreement 94.3% and perplexity 7.867 on both GPUs (FP32 7.852; BF16 engine KL 0.0034,
top-1 97.6%). No logit is non-finite.
