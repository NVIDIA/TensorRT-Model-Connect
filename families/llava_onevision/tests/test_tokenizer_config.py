# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the build-time contract for the native tokenizer."""

import json
from types import SimpleNamespace

import pytest

from families.llava_onevision.tokenizer_config import _QWEN_SPLIT, validate_tokenizer


@pytest.fixture
def tokenizer_document():
    raw = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    symbols = [chr(x) for x in raw] + [chr(256 + i) for i in range(256 - len(raw))]
    byte_level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}
    split = {"type": "Split", "behavior": "Isolated", "invert": False, "pattern": {"Regex": _QWEN_SPLIT}}
    added = [
        {"id": i, "content": token, "single_word": False, "lstrip": False,
         "rstrip": False, "normalized": False, "special": True}
        for i, token in enumerate(("<|im_start|>", "<image>", "<video>", "<|im_end|>"), start=256)
    ]
    return {
        "version": "1.0", "truncation": None, "padding": None, "normalizer": {"type": "NFC"},
        "decoder": dict(byte_level), "post_processor": dict(byte_level),
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [split, dict(byte_level)]},
        "model": {
            "type": "BPE", "dropout": None, "unk_token": None, "byte_fallback": False,
            "ignore_merges": False, "fuse_unk": False,
            "continuing_subword_prefix": "", "end_of_word_suffix": "",
            "vocab": {token: i for i, token in enumerate(symbols)}, "merges": ["#version: 0.2"],
        },
        "added_tokens": added,
    }


def _check(document, *, eos=259):
    model = SimpleNamespace(text=SimpleNamespace(vocab_size=260), image_token_id=257,
                            video_token_id=258, eos_token_id=eos)
    validate_tokenizer(json.dumps(document), model)


def test_accepts_the_native_tokenizer_pipeline_and_comment(tokenizer_document):
    _check(tokenizer_document)


@pytest.mark.parametrize(("field", "value", "error"), [
    ("version", "2.0", "version"),
    ("version", 1.0, "version"),
    ("normalizer", {"type": "NFKC"}, "normalizer"),
    ("added_tokens", [], "<image>"),
])
def test_rejects_incompatible_tokenizer_structure(tokenizer_document, field, value, error):
    tokenizer_document[field] = value
    with pytest.raises(ValueError, match=error):
        _check(tokenizer_document)


def test_rejects_conflicting_generation_eos(tokenizer_document):
    with pytest.raises(ValueError, match=r"<\|im_end\|>"):
        _check(tokenizer_document, eos=260)


def test_rejects_duplicate_base_token_ids(tokenizer_document):
    vocab = tokenizer_document["model"]["vocab"]
    vocab["!"] = vocab['"']
    with pytest.raises(ValueError, match="duplicate tokenizer base vocabulary"):
        _check(tokenizer_document)


def test_rejects_mixed_merge_formats(tokenizer_document):
    tokenizer_document["model"]["merges"].append(["a", "b"])
    with pytest.raises(ValueError, match="string merges"):
        _check(tokenizer_document)
