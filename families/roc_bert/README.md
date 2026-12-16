<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# RoCBert Family (`roc_bert`)

Self-contained TensorRT-Model-Connect family for `RoCBertForPreTraining` checkpoints
(`model_type: "roc_bert"`), validated on
[`weiweishi/roc-bert-base-zh`](https://huggingface.co/weiweishi/roc-bert-base-zh).

## Supported Tasks and Precision

One strongly typed FP32 TensorRT bundle (TF32 disabled) serves all three semantic Tasks:

- `masked_text_to_token_scores` (default): `RoCBertOnlyMLMHead` vocabulary logits (`[selected_positions, vocab_size]`), returning `[MASK]` rows in input order when `[MASK]` is present, or all non-padding rows (`attention_mask == 1`) when no `[MASK]` is present.
- `text_to_pooled_features`: `RoCBertPooler` output (`tanh(pooler.dense(last_hidden_state[0]))`, `pooling="cls"`, `normalization="none"`).
- `text_to_token_features`: full `last_hidden_state` (`[seq_len, hidden_size]`) with per-token metadata (`input_index = -1` for inserted `[CLS]`/`[SEP]`, `-2` for caller padding tokens, `0` otherwise).

## Multimodal Chinese Embeddings and Native Tokenizer

`RoCBert` fuses WordPiece token embeddings (`vocab.txt`), glyph-shape embeddings (`word_shape.json`),
and phonetic embeddings (`word_pronunciation.json`) through `map_inputs_layer` (when `concat_input=true`)
or elementwise averaging (when `concat_input=false`).

The native C++ runtime (`trtmc_model_roc_bert`) implements `RoCBertTokenizer` directly using ICU:
trie splitting on special tokens, text cleaning, CJK character isolation, NFC normalization,
Unicode lowercasing and NFD non-spacing-mark stripping, punctuation splitting, greedy WordPiece,
and simultaneous `(input_ids, input_shape_ids, input_pronunciation_ids)` lookup with `[CLS]`/`[SEP]`
framing. Pre-tokenized `--token-ids` inputs pass caller IDs with `attention_mask = (id != pad_token_id)`
and omit auxiliary shape/pronunciation modalities (`0` when concatenated, omitted from the average when
`concat_input=false`), matching `RoCBertForPreTraining(input_ids=..., attention_mask=...)`.

## Usage

Install the family build dependency before building a bundle from a clean wheel environment:

```bash
python3 -m pip install -r families/roc_bert/requirements.txt
```

Bundles embed a serialized TensorRT plan (`engine.plan`) and follow the repository's standard
bundle trust boundary: only load `.bundle` artifacts produced by trusted builds.

```bash
python3 -m tensorrt_model_connect build /path/to/roc-bert-base-zh \
  --output roc-bert-base-zh.bundle \
  --family roc_bert \
  --task masked_text_to_token_scores \
  --precision fp32

trtmc encode roc-bert-base-zh.bundle --task masked_text_to_token_scores --text "ba黎系[MASK]国的首都"
trtmc encode roc-bert-base-zh.bundle --task text_to_pooled_features --text "巴黎是法国的首都。"
trtmc encode roc-bert-base-zh.bundle --task text_to_token_features --text "巴黎是法国的首都。"
```

## Validation Checkpoint Staging

End-to-end tests (`families/roc_bert/tests/test_e2e.py`) run offline (`local_files_only=True`).
Before running local E2E validation, stage the pinned checkpoint in one of two ways:

- Populate the local Hugging Face cache with `weiweishi/roc-bert-base-zh` at revision
  `0348c672af2fc2aea383cd1275e43398e7a1ebd1`.
- Or set `TRTMC_ROC_BERT_MODEL_DIR` to a local directory containing that snapshot.
