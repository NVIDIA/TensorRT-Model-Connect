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
- Supported precisions: `bf16` (default), `fp16`, and `fp32`. `bf16` builds run the attention and MLP projections as bf16 GEMMs with fp32 accumulation; norms, RoPE, attention scores, the exclusive-attention correction and the residual stream stay in fp32. `fp16` and `fp32` builds keep the projections in fp32 (the fp16 range cannot hold the squared-ReLU MLP activations).
- `NeoMMEForRetrieval` checkpoints with trained multi-vector/dense retrieval heads are outside this family's scope.

## Speed and accuracy of the bf16 build

Engine time per request, batch 1, TensorRT 11.5, `--max-sequence-length 512`: a 512-token text and a 502-token document image. Before this change the bf16 build ran every projection as an fp32 GEMM with TF32 off and split the MLP down projection into exponent buckets (seven fp32 GEMMs per layer).

| GPU | fp32 projections (ms, text / image) | bf16 projections (ms, text / image) | speedup | engine MiB |
|---|---|---|---|---|
| B200 | 22.62 / 23.00 | 2.49 / 2.89 | 9.1x / 8.0x | 1117 -> 639 |
| B300 | 21.74 / 22.11 | 2.27 / 2.66 | 9.6x / 8.3x | 1117 -> 639 |

Against the float32 PyTorch model on held-out data (36 images: CORD-v2, FUNSD and other document pages plus ImageNet photos; 24 texts; the same texts with 15% of the tokens masked): last-hidden-state relative L2 error 0.038 (images, mean) and at most 0.027 (texts), masked-token top-1 agreement 99.8%, KL 8.5e-5. The PyTorch model run in bf16 lands at 0.082, 0.049, 97.6% and 2.0e-3 on the same data, so the bf16 engine stays well inside the bf16 noise floor.

## Assets and Provenance

Test image fixtures under `tests/data/` are recorded in the repository root `ASSET_LICENSES.md`. Third-party code and specification notices are in `NOTICE`.
