# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.latte.tokenizer_asset import tokenizer_json, validate_tokenizer


def _asset():
    return {
        "version": "1.0",
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "WhitespaceSplit"},
                {
                    "type": "Metaspace",
                    "replacement": "▁",
                    "prepend_scheme": "always",
                    "split": True,
                },
            ],
        },
        "model": {
            "type": "Unigram",
            "vocab": [["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0]],
            "unk_id": 2,
        },
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}},
            ],
            "special_tokens": {"</s>": {"id": "</s>", "ids": [1], "tokens": ["</s>"]}},
        },
        "added_tokens": [{"id": 3, "content": "<extra_id_0>", "single_word": True}],
    }


def test_accepts_word_bounded_t5_sentinel():
    validate_tokenizer(_asset(), 4)


@pytest.mark.parametrize("kind", ["vocab", "added"])
def test_rejects_token_longer_than_256_utf8_bytes(kind):
    asset = _asset()
    too_long = "é" * 129
    if kind == "vocab":
        asset["model"]["vocab"].append([too_long, 0.0])
        asset["added_tokens"][0]["id"] = 4
    else:
        asset["added_tokens"][0]["content"] = too_long
    with pytest.raises(ValueError, match="256 UTF-8 bytes"):
        validate_tokenizer(asset, 5)


@pytest.mark.parametrize("option,value", [("split_special_tokens", True), ("pad_token", "<unk>")])
def test_export_rejects_incompatible_local_tokenizer(tmp_path, option, value):
    from transformers import AutoTokenizer, T5Tokenizer

    config = {"pad_token": "<pad>", "split_special_tokens": False}
    config[option] = value
    tokenizer = T5Tokenizer(
        vocab=[("<pad>", 0.0), ("</s>", 0.0), ("<unk>", 0.0), ("▁", -2.0)],
        extra_ids=0,
        **config,
    )
    directory = tmp_path / "tokenizer"
    tokenizer.save_pretrained(directory)
    reference = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    if option == "pad_token":
        assert reference.pad_token_id == 2
    else:
        assert reference.split_special_tokens
    with pytest.raises(ValueError, match=option):
        tokenizer_json(tmp_path, 4)
