<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# ERNIE Encoder Family (`ernie`)

Self-contained TensorRT-Model-Connect family for bidirectional ERNIE (`ErnieModel`) text encoders,
validated on [`shibing624/text2vec-base-chinese-paraphrase`](https://huggingface.co/shibing624/text2vec-base-chinese-paraphrase).

## Supported Tasks and Precision

It builds in fp16 by default; `--precision fp32` builds the float32 engine and
`--precision fp16 --quantization fp8` an FP8 engine (see FP8 Quantization). One bundle serves all
three semantic Tasks:

- `text_to_embedding` (default): mean-pooled `last_hidden_state` (`pooling="mean"`, `normalization="none"`), matching the checkpoint's Sentence Transformers pooling recipe.
- `text_to_pooled_features`: `ErniePooler` output (`tanh(pooler.dense(last_hidden_state[0]))`, `pooling="cls"`, `normalization="none"`).
- `text_to_token_features`: full unpadded `last_hidden_state` (`[seq_len, hidden_size]`) with per-token metadata.

## Usage

```bash
python3 -m tensorrt_model_connect build /path/to/text2vec-base-chinese-paraphrase \
  --output text2vec-ernie.bundle \
  --family ernie \
  --task text_to_embedding

trtmc embed text2vec-ernie.bundle --text '如何更换花呗绑定银行卡'
trtmc encode text2vec-ernie.bundle --task text_to_pooled_features --text '如何更换花呗绑定银行卡'
trtmc encode text2vec-ernie.bundle --task text_to_token_features --text '如何更换花呗绑定银行卡'
```

## fp16 Engine

The fp16 engine stores every linear weight and the embedding tables in fp16 and runs the linears,
the attention products and softmax, GELU and the pooler in fp16. The embedding sum, every residual
sum, the LayerNorms and both outputs stay float32, so the runtime is the same for both precisions.

TensorRT 11.5, engine time at 16 / 64 / 256 tokens:

| GPU | fp32 | fp16 | speed |
|---|---|---|---|
| B200 | 1.37 / 1.39 / 2.09 ms | 0.34 / 0.33 / 0.39 ms | 4.0x / 4.2x / 5.4x |
| B300 | 1.33 / 1.35 / 1.94 ms | 0.37 / 0.37 / 0.42 ms | 3.6x / 3.7x / 4.6x |

The plan is 224 MiB instead of 446 MiB. On 2,000 LCQMC test pairs and the STSB test pairs (C-MTEB)
the mean sentence-embedding cosine to the float32 engine is 0.999997 (smallest 0.994), and the
Spearman correlation of the pair cosines with the labels is unchanged (LCQMC 0.7383, STSB 0.7894).
A few token rows of rare inputs differ by more than 5% (relative L2); the mean is 0.4%. The fp16 E2E
cases bound the relative L2 per row at 0.05 and the cosine at 0.999 (measured at most 0.008 and at
least 0.99997).

## FP8 Quantization

`--precision fp16 --quantization fp8` quantizes the original checkpoint while the engine is built;
no FP8 weights are stored. No FP8 checkpoint of this model exists, so the recipe follows the
small-encoder guideline (ModelOpt and Edge-LLM public recipes, static per-tensor scales, max
calibration), limited to the feed-forward block:

| Part | Precision |
|---|---|
| intermediate dense and output dense of the 12 layers | FP8 e4m3 W8A8: weight scale `amax / 448` per tensor, static per-tensor input scale |
| query/key/value and attention output projections, attention, GELU, pooler | fp16 |
| embedding sum, residual sums, LayerNorms, outputs | float32 |

The input scales are `max(abs(input)) / 448` over the first 1,024 distinct sentences of the C-MTEB
LCQMC train split (`calibrate_fp8_scales.py`), stored in `fp8_activation_scales.json` and keyed by
the model config. A scale above 20 times the median of its kind would stay fp16 (none did).
Quantizing the attention projections too gave no extra speed and lowered the smallest
sentence-embedding cosine from 0.994 to 0.975. The FP8 GEMMs dequantize to fp16: with TensorRT
11.5 a float32 Dequantize inside this fp16 graph gives wrong embeddings (cosine 0.59).

TensorRT 11.5, engine time against the fp16 default (16 / 64 / 256 tokens):

| GPU | fp16 | FP8 | speed |
|---|---|---|---|
| B200 | 0.34 / 0.33 / 0.39 ms | 0.32 / 0.32 / 0.37 ms | 1.06x / 1.05x / 1.06x |
| B300 | 0.37 / 0.37 / 0.42 ms | 0.30 / 0.30 / 0.34 ms | 1.23x / 1.24x / 1.23x |

The plan is 171 MiB instead of 224 MiB. On 2,000 LCQMC test pairs and the STSB test pairs the
mean sentence-embedding cosine to the float32 engine is 0.9988 (smallest 0.994), the Spearman
correlations stay within 0.0003 of the float32 engine (LCQMC 0.7381 to 0.7385, STSB 0.7891 to
0.7895) and the token rows differ by 7% relative L2 on average. No output is non-finite.
The FP8 E2E cases bound the relative L2 per row at 0.15, the cosine at 0.99 and the paraphrase
and unrelated pair cosines at 0.02 from float32 Transformers (measured at most 0.097, at least
0.9955 and 0.0095). Activation scales multiplied by 0.1 or 0.3 fail them (relative L2 0.22 or
more, cosine 0.976 or less, pair-cosine change 0.06).
