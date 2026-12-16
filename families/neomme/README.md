<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# NeoMME Family (`families/neomme`)

Self-contained TensorRT-Model-Connect family for `NeoMMEModel` and `NeoMMEForMaskedLM` checkpoints (for example `Hcompany/NeoMME-260M`).

## Supported Tasks and Precisions

- `image_to_token_features` (default for `NeoMMEModel`): encodes an RGB image as `<doc><img>` plus a row-major `patch_size x patch_size` patch grid and `<row>` markers with two-axis interleaved M-RoPE, returning the full contextual token sequence and normalized source-image patch footprints.
- `text_to_token_features`: encodes UTF-8 text or explicit `--token-ids` into contextual token features. UTF-8 byte offsets are returned only for text input; explicit `--token-ids` carry no offsets.
- `masked_text_to_token_scores` (default for `NeoMMEForMaskedLM`, and available on `NeoMMEModel` checkpoints with `tie_word_embeddings=true`): scores `<mask>` positions (or all positions when no `<mask>` is present) through the factorized unembedding head.
- Supported precisions: `bf16` (default), `fp16`, and `fp32`.
- `NeoMMEForRetrieval` checkpoints with trained multi-vector/dense retrieval heads are outside this family's scope.

## Assets and Provenance

Test image fixtures under `tests/data/` are recorded in the repository root `ASSET_LICENSES.md`. Third-party code and specification notices are in `NOTICE`.
