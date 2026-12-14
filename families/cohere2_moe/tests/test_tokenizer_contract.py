# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify that Python and native tokenizer limits agree."""

import json
from types import SimpleNamespace

import pytest

from .. import tokenizer_contract as contract


@pytest.fixture
def tokenizer():
    bos, eos = "<BOS_TOKEN>", "<EOS_TOKEN>"
    vocab = {token: index for index, token in enumerate([*contract._byte_chars(), bos, eos])}
    added = [
        {
            "content": token,
            "id": vocab[token],
            "special": True,
            "single_word": False,
            "normalized": False,
            "lstrip": False,
            "rstrip": False,
        }
        for token in (bos, eos)
    ]
    pre = [
        {
            "type": "Split",
            "pattern": {"Regex": pattern},
            "behavior": "Isolated",
            "invert": False,
        }
        for pattern in (contract.DIGITS, contract.WORDS)
    ]
    pre.append(
        {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": False,
        }
    )
    return {
        "normalizer": None,
        "decoder": {"type": "ByteLevel"},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": pre},
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": [],
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
        },
        "added_tokens": added,
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": bos, "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
            ],
            "special_tokens": {bos: {"id": bos, "ids": [256], "tokens": [bos]}},
        },
    }


def _load(root, tmp_path):
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps(root), encoding="utf-8")
    cfg = SimpleNamespace(vocab_size=512, bos_token_id=256, eos_token_id=257)
    return contract.load_tokenizer(path, cfg)


@pytest.mark.parametrize("field", ["decoder", "post_processor"])
def test_rejects_null_subcontract(tokenizer, tmp_path, field):
    tokenizer[field] = None
    with pytest.raises(ValueError):
        _load(tokenizer, tmp_path)


def test_rejects_an_added_token_in_a_base_merge(tokenizer, tmp_path):
    model = tokenizer["model"]
    model["vocab"]["<BOS_TOKEN>a"] = len(model["vocab"])
    model["merges"] = [["<BOS_TOKEN>", "a"]]
    with pytest.raises(ValueError, match="added token"):
        _load(tokenizer, tmp_path)


def test_rejects_token_above_native_byte_limit(tokenizer, tmp_path):
    vocab = tokenizer["model"]["vocab"]
    vocab["a" * 2049] = len(vocab)
    with pytest.raises(ValueError, match="2048"):
        _load(tokenizer, tmp_path)


def test_identical_added_token_duplicates_coalesce(tokenizer, tmp_path):
    tokenizer["added_tokens"].append(tokenizer["added_tokens"][-1].copy())
    compiled = json.loads(_load(tokenizer, tmp_path))
    assert len(compiled["added"]) == 2
    tokenizer["added_tokens"][-1]["special"] = False
    with pytest.raises(ValueError, match="conflicting"):
        _load(tokenizer, tmp_path)


def test_added_token_cannot_replace_a_base_byte(tokenizer, tmp_path):
    override = dict(tokenizer["added_tokens"][0], content="a", id=97)
    tokenizer["added_tokens"].append(override)
    with pytest.raises(ValueError, match="byte token"):
        _load(tokenizer, tmp_path)


def test_rejects_unsupported_tokenizer_version(tokenizer, tmp_path):
    tokenizer["version"] = "2.0"
    with pytest.raises(ValueError, match="version 1.0"):
        _load(tokenizer, tmp_path)


@pytest.mark.parametrize(
    ("split", "key", "value"),
    [(0, "invert", 0), (2, "add_prefix_space", 0), (2, "trim_offsets", 1), (2, "use_regex", 0)],
)
def test_rejects_numeric_pre_tokenizer_flags(tokenizer, tmp_path, split, key, value):
    tokenizer["pre_tokenizer"]["pretokenizers"][split][key] = value
    with pytest.raises(ValueError, match="preprocessing"):
        _load(tokenizer, tmp_path)


@pytest.mark.parametrize("field", ["type_id", "ids"])
def test_rejects_noninteger_bos_template_fields(tokenizer, tmp_path, field):
    post = tokenizer["post_processor"]
    if field == "type_id":
        post["single"][0]["SpecialToken"]["type_id"] = False
    else:
        post["special_tokens"]["<BOS_TOKEN>"]["ids"] = [256.0]
    with pytest.raises(ValueError, match="template"):
        _load(tokenizer, tmp_path)
