# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.jetmoe.model import validate_tokenizer


def _tokenizer():
    special = ["<unk>", "<s>", "</s>"]
    vocab = special + [f"<0x{byte:02X}>" for byte in range(256)] + ["▁", "a", "b", "ab"]
    return {
        "version": "1.0",
        "model": {
            "type": "BPE",
            "vocab": dict(zip(vocab, range(len(vocab)), strict=True)),
            "merges": [["a", "b"]],
            "byte_fallback": True,
            "unk_token": "<unk>",
            "fuse_unk": True,
        },
        "added_tokens": [
            {
                "id": token_id,
                "content": token,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
            for token_id, token in enumerate(special)
        ],
        "normalizer": {
            "type": "Sequence",
            "normalizers": [
                {"type": "Prepend", "prepend": "▁"},
                {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
            ],
        },
        "decoder": {
            "type": "Sequence",
            "decoders": [
                {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
                {"type": "ByteFallback"},
                {"type": "Fuse"},
                {"type": "Strip", "content": " ", "start": 1, "stop": 0},
            ],
        },
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<s>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
            ],
            "special_tokens": {"<s>": {"id": "<s>", "ids": [1], "tokens": ["<s>"]}},
        },
    }


@pytest.mark.parametrize("merges", [[["a", "b"]], ["a b"]])
def test_accepts_each_supported_merge_encoding(merges):
    tokenizer = _tokenizer()
    tokenizer["model"]["merges"] = merges
    validate_tokenizer(tokenizer, len(tokenizer["model"]["vocab"]), 1, 2)


@pytest.mark.parametrize(
    "merges",
    [[["a", "b"], ["a", "b"]], [["a", "b"], "a b"], ["a  b"], [["b", "a"]], [["a", "missing"]]],
)
def test_rejects_merges_the_native_runtime_cannot_use(merges):
    tokenizer = _tokenizer()
    tokenizer["model"]["merges"] = merges
    with pytest.raises(ValueError, match="merge"):
        validate_tokenizer(tokenizer, len(tokenizer["model"]["vocab"]), 1, 2)


def test_rejects_model_ids_with_no_decoded_token():
    tokenizer = _tokenizer()
    with pytest.raises(ValueError, match="vocabulary"):
        validate_tokenizer(tokenizer, len(tokenizer["model"]["vocab"]) + 1, 1, 2)
