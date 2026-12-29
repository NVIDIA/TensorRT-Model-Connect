<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# ERNIE 4.5 (`ernie4_5`)

This family runs the dense ERNIE 4.5 decoder ([baidu/ERNIE-4.5-0.3B-PT](https://huggingface.co/baidu/ERNIE-4.5-0.3B-PT)
in the manifests) through the `text_generation` Task at batch 1. One engine decodes one token
per step; the runtime keeps the float32 KV cache.

## Precision

It builds in bf16 by default; `--precision fp32` builds the float32 engine. The bf16 engine
stores the q, k, v, o, gate, up and down projections and the tied embedding and head in bf16
(the checkpoint's own values) and runs those GEMMs in bf16. The norms, rotary positions,
attention, residual stream, KV cache and logits stay float32, so the runtime is the same for both
precisions.

TensorRT 11.5, 128-row cache, median decode step (two interleaved runs):

| GPU | fp32 | bf16 | speed |
|---|---|---|---|
| B200 | 0.98 to 1.06 ms | 1.08 to 1.15 ms | 0.91x |
| B300 | 0.92 to 1.00 ms | 0.91 to 0.99 ms | 1.0x |

The engine is 0.67 to 0.87 GiB instead of 1.34 GiB. Teacher forced over 3,048 held-out tokens
(24 cnn_dailymail and 24 WikiText-2 windows) against Transformers in float32, the bf16 engine has
KL 0.0009 and top-1 agreement 97.7% (Transformers in bf16: KL 0.007, 97.2%); perplexity is
33.2 for both precisions. The bf16 E2E case feeds the float32 greedy tokens to the engine and
bounds the mean KL at 0.03 and the top-1 agreement at 0.9 (measured 0.012 and 0.984).
