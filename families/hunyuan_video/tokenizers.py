# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export the published native text frontend assets."""

import json


def descriptions(root):
    from transformers import LlamaTokenizerFast, CLIPTokenizer

    llama = LlamaTokenizerFast.from_pretrained(root / "tokenizer", local_files_only=True)
    clip = CLIPTokenizer.from_pretrained(root / "tokenizer_2", local_files_only=True)
    a = json.loads(llama.backend_tokenizer.to_str())
    if (
        a["normalizer"] is not None
        or a["model"]["byte_fallback"]
        or not a["model"]["ignore_merges"]
    ):
        raise ValueError("hunyuan_video requires the published Llama byte BPE tokenizer")
    pairs = [list(pair) for pair, _ in sorted(clip.bpe_ranks.items(), key=lambda item: item[1])]
    from ftfy.chardata import HTML_ENTITIES

    return (
        a,
        dict(vocab=clip.encoder, merges=pairs),
        {key[1:]: value for key, value in HTML_ENTITIES.items()},
    )
