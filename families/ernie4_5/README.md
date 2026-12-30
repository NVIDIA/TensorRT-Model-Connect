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

## FP8 Quantization (not shipped)

FP8 was built and measured and is not shipped; `--quantization fp8` is refused. No FP8
checkpoint of this model exists, so the study self-quantized the checkpoint at build time with the
dense-decoder guideline (ModelOpt `FP8_DEFAULT_CFG`): FP8 e4m3 W8A8 with a per-tensor weight
scale `amax / 448` and static per-tensor input scales from max calibration over 512 cnn_dailymail
articles (512 tokens, every eighth one 1,024). The `down_proj` of layers 1 and 17 have massive
inputs (above 20 times the median) and stay bf16. The FP8 GEMMs dequantize to bf16; an fp16
work type gives non-finite logits.

TensorRT 11.5, 128-row cache, decode step (two runs), and teacher forced over the same 3,048
held-out tokens against Transformers in float32:

| Projections in FP8 | Decode B200 / B300 | vs bf16 | Engine | KL | Top-1 | Perplexity |
|---|---|---|---|---|---|---|
| none (bf16 default) | 1.08-1.15 / 0.91-0.99 ms | 1.0x | 0.67-0.87 GiB | 0.0009 | 97.7% | 33.2 |
| q, k, v, o, gate, up, down | 0.97-0.99 / 0.80-0.89 ms | 1.12-1.16x / 1.11-1.14x | 0.44-0.64 GiB | 0.060 | 89.3% | 34.7 |
| gate, up, down | 1.03-1.06 / 0.86-0.94 ms | 1.05-1.08x / 1.05-1.06x | 0.52-0.72 GiB | 0.048 | 91.8% | 34.2 |
| gate, up | 1.05 / 0.97 ms | 1.03x / 1.02x | 0.57 GiB | 0.033 | 93.1% | 34.1 |

Reasons:

- Quality: with every projection in FP8 one greedy token in nine differs from float32 (bf16: one
  in 43) and the KL is 70 times that of bf16; the smallest FP8 set still has KL 0.033 and top-1
  93.1%. Keeping the first and last two layers in bf16 as well lowered the KL only to 0.043
  (gate, up, down) and 0.053 (all projections).
- Speed: the 0.36B decoder is bound by kernel launches at batch 1, so FP8 is at most 1.16x faster
  than bf16 and 1.0x to 1.12x of float32.
