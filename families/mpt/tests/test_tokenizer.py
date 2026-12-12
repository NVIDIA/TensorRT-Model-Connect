# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from families.mpt.tokenizer import byte_symbols, load_tokenizer


@pytest.fixture
def tokenizer_json():
    byte_level = {
        "type": "ByteLevel",
        "add_prefix_space": False,
        "trim_offsets": True,
        "use_regex": True,
    }
    return {
        "version": "1.0",
        "normalizer": {"type": "NFC"},
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "pre_tokenizer": byte_level,
        "decoder": byte_level,
        "post_processor": byte_level,
        "model": {
            "type": "BPE",
            "byte_fallback": False,
            "fuse_unk": False,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "dropout": None,
            "merges": [],
            "vocab": {symbol: index for index, symbol in byte_symbols()},
        },
    }


def load(tmp_path, data):
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return load_tokenizer(path, 512)


def test_accepts_native_bytelevel_dialect(tmp_path, tokenizer_json):
    assert load(tmp_path, tokenizer_json)


@pytest.mark.parametrize(
    "field,value", [("byte_fallback", True), ("fuse_unk", True), ("dropout", 0.25)]
)
def test_rejects_modes_the_native_tokenizer_cannot_load(tmp_path, tokenizer_json, field, value):
    tokenizer_json["model"][field] = value
    with pytest.raises(ValueError):
        load(tmp_path, tokenizer_json)


def test_rejects_decomposed_normalized_added_token(tmp_path, tokenizer_json):
    tokenizer_json["added_tokens"] = [
        {
            "id": 256,
            "content": "e\u0301",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": True,
            "special": False,
        }
    ]
    with pytest.raises(ValueError, match="must already be NFC"):
        load(tmp_path, tokenizer_json)


def test_rejects_missing_bytelevel_symbol(tmp_path, tokenizer_json):
    base = tokenizer_json["model"]["vocab"]
    del base["a"]
    tokenizer_json["model"]["vocab"] = {symbol: index for index, symbol in enumerate(base)}
    with pytest.raises(ValueError, match="UTF-8 ByteLevel symbol"):
        load(tmp_path, tokenizer_json)


def test_accepts_added_token_unchanged_by_unicode_9_nfc(tmp_path, tokenizer_json):
    tokenizer_json["added_tokens"] = [
        {
            "id": 256,
            "content": "\U00011935\U00011930",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": True,
            "special": False,
        }
    ]
    assert load(tmp_path, tokenizer_json)
