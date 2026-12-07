# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the distinction between tokenizer IDs and padded embedding rows."""

import json

import pytest

from families.olmo_hybrid.tokenizer import _WORD_REGEX, byte_tokens, validated_tokenizer


@pytest.fixture
def tokenizer_file(tmp_path):
    def write(*, eos_is_special=True, eos_id=256):
        document = {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "normalizer": None,
            "post_processor": None,
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": _WORD_REGEX}, "behavior": "Removed", "invert": True},
                    {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
                ],
            },
            "model": {
                "type": "BPE",
                "dropout": None,
                "unk_token": None,
                "continuing_subword_prefix": "",
                "end_of_word_suffix": "",
                "fuse_unk": False,
                "byte_fallback": False,
                "ignore_merges": False,
                "vocab": {token: i for i, token in enumerate(sorted(byte_tokens()))},
                "merges": [],
            },
            "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
            "added_tokens": [
                {
                    "id": eos_id, "content": "<|endoftext|>", "single_word": False,
                    "lstrip": False, "rstrip": False, "normalized": False, "special": eos_is_special,
                }
            ],
        }
        path = tmp_path / "tokenizer.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        return path

    return write


def test_tokenizer_prefix_excludes_padded_rows(tokenizer_file):
    serialized, count = validated_tokenizer(tokenizer_file(), 320, 256)
    assert count == 257
    assert len(serialized) > 0


@pytest.mark.parametrize(("embed_rows", "eos_special", "eos_id"), [(256, True, 256), (320, False, 256), (320, True, 257)])
def test_tokenizer_rejects_unsafe_ids(tokenizer_file, embed_rows, eos_special, eos_id):
    with pytest.raises(ValueError):
        validated_tokenizer(tokenizer_file(eos_is_special=eos_special, eos_id=eos_id), embed_rows, 256)
