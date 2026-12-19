# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prefetch the GPT-2 and BERT subword tokenizer files used by MGP-STR."""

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

PINNED_EXTERNAL_FILE_BYTES = {
    "gpt2/config.json": 665,
    "gpt2/vocab.json": 1042301,
    "gpt2/merges.txt": 456318,
    "gpt2/tokenizer.json": 1355256,
    "gpt2/tokenizer_config.json": 26,
    "bert/config.json": 570,
    "bert/vocab.txt": 231508,
    "bert/tokenizer.json": 466062,
    "bert/tokenizer_config.json": 48,
}

EXPECTED_EXTERNAL_FILES = [
    *(
        {
            "path": f"gpt2/{fn}",
            "url": f"https://huggingface.co/{BPE_REPOSITORY}/resolve/{BPE_REVISION}/{fn}",
        }
        for fn in BPE_TOKENIZER_FILES
    ),
    *(
        {
            "path": f"bert/{fn}",
            "url": f"https://huggingface.co/{WP_REPOSITORY}/resolve/{WP_REVISION}/{fn}",
        }
        for fn in WP_TOKENIZER_FILES
    ),
]

if __name__ == "__main__":
    from huggingface_hub import snapshot_download

    snapshot_download(
        BPE_REPOSITORY, revision=BPE_REVISION, allow_patterns=list(BPE_TOKENIZER_FILES)
    )
    snapshot_download(WP_REPOSITORY, revision=WP_REVISION, allow_patterns=list(WP_TOKENIZER_FILES))
