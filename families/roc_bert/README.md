<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# RoCBert Family (`roc_bert`)

Self-contained TensorRT-Model-Connect family for `RoCBertForPreTraining` checkpoints
(`model_type: "roc_bert"`), validated on
[`weiweishi/roc-bert-base-zh`](https://huggingface.co/weiweishi/roc-bert-base-zh).

## Supported Tasks and Precision

One strongly typed TensorRT bundle (TF32 disabled) serves all three semantic Tasks. It is
built in fp16 by default; `--precision fp32` builds the FP32 engine.

- `masked_text_to_token_scores` (default): `RoCBertOnlyMLMHead` vocabulary logits (`[selected_positions, vocab_size]`), returning `[MASK]` rows in input order when `[MASK]` is present, or all non-padding rows (`attention_mask == 1`) when no `[MASK]` is present.
- `text_to_pooled_features`: `RoCBertPooler` output (`tanh(pooler.dense(last_hidden_state[0]))`, `pooling="cls"`, `normalization="none"`).
- `text_to_token_features`: full `last_hidden_state` (`[seq_len, hidden_size]`) with per-token metadata (`input_index = -1` for inserted `[CLS]`/`[SEP]`, `-2` for caller padding tokens, `0` otherwise).

## Precision

In fp16 the weights, embeddings, residual stream, attention and GEMMs are float16; every
layer norm takes its statistics in float32, and all outputs leave the engine as float32,
so the runtime and the bundle format are the same for both precisions. The hidden states
reach about 42 on Chinese Wikipedia text (fp16 limit 65504).

TensorRT 11.5.0.63, engine GPU time per call (median), batch 1, 512-token profile:

| Tokens | B200 FP32 | B200 fp16 | B300 FP32 | B300 fp16 |
|---|---|---|---|---|
| 16 | 1.52 ms | 0.378 ms | 1.45 ms | 0.392 ms |
| 64 | 1.54 ms | 0.379 ms | 1.47 ms | 0.396 ms |
| 512 | 4.16 ms | 0.678 ms | 3.98 ms | 0.749 ms |

The plan shrinks from 513 to 228 MiB. Against the FP32 Transformers model on held-out
Chinese Wikipedia passages with 15% of the tokens masked (200 passages of 8 to 126
tokens and 24 of 200 to 510 tokens, 2141 and 1189 masks), the fp16 engine ranks the same
top token at 99.5% to 99.7% of the masks, the mean KL is at most 3e-5, the masked-token
accuracy stays 43.1% and 19.3% (within 0.05 point), and every last-hidden-state row keeps
a cosine of at least 0.9996. No output was non-finite.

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
  --precision fp16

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
