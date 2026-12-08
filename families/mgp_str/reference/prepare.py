# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prefetch the GPT-2 and BERT subword tokenizer files used by MGP-STR."""

from huggingface_hub import snapshot_download

from families.mgp_str.model import BPE_REPOSITORY, BPE_REVISION, WP_REPOSITORY, WP_REVISION

BPE_TOKENIZER_FILES = (
    "config.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.json",
    "tokenizer_config.json",
)
WP_TOKENIZER_FILES = (
    "config.json",
    "vocab.txt",
    "tokenizer.json",
    "tokenizer_config.json",
)

if __name__ == "__main__":
    snapshot_download(
        BPE_REPOSITORY, revision=BPE_REVISION, allow_patterns=list(BPE_TOKENIZER_FILES)
    )
    snapshot_download(WP_REPOSITORY, revision=WP_REVISION, allow_patterns=list(WP_TOKENIZER_FILES))
