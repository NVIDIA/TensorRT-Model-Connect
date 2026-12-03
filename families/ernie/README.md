<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# ERNIE Encoder Family (`ernie`)

Self-contained TensorRT-Model-Connect family for bidirectional ERNIE (`ErnieModel`) text encoders,
validated on [`shibing624/text2vec-base-chinese-paraphrase`](https://huggingface.co/shibing624/text2vec-base-chinese-paraphrase).

## Supported Tasks and Precision

One FP32 bundle serves all three semantic Tasks:

- `text_to_embedding` (default): mean-pooled `last_hidden_state` (`pooling="mean"`, `normalization="none"`), matching the checkpoint's Sentence Transformers pooling recipe.
- `text_to_pooled_features`: `ErniePooler` output (`tanh(pooler.dense(last_hidden_state[0]))`, `pooling="cls"`, `normalization="none"`).
- `text_to_token_features`: full unpadded `last_hidden_state` (`[seq_len, hidden_size]`) with per-token metadata.

## Usage

```bash
python3 -m tensorrt_model_connect.build \
  --model-dir /path/to/text2vec-base-chinese-paraphrase \
  --output text2vec-ernie.bundle \
  --family ernie \
  --task text_to_embedding \
  --precision fp32

trtmc embed text2vec-ernie.bundle --text '如何更换花呗绑定银行卡'
trtmc encode text2vec-ernie.bundle --task text_to_pooled_features --text '如何更换花呗绑定银行卡'
trtmc encode text2vec-ernie.bundle --task text_to_token_features --text '如何更换花呗绑定银行卡'
```
