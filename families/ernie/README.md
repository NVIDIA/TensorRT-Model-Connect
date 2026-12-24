<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# ERNIE Encoder Family (`ernie`)

Self-contained TensorRT-Model-Connect family for bidirectional ERNIE (`ErnieModel`) text encoders,
validated on [`shibing624/text2vec-base-chinese-paraphrase`](https://huggingface.co/shibing624/text2vec-base-chinese-paraphrase).

## Supported Tasks and Precision

It builds in fp16 by default; `--precision fp32` builds the float32 engine. One bundle serves all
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
