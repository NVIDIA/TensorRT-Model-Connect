# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys

import pytest

from families.mochi.tests.test_e2e import _one_payload
from families.mochi.tokenizer_asset import validate_tokenizer


def test_child_error_includes_stderr(tmp_path):
    with pytest.raises(AssertionError, match="frame contract mismatch"):
        _one_payload(
            [sys.executable, "-c", "raise SystemExit('frame contract mismatch')"], tmp_path
        )


def test_extra_token_cannot_alias_vocabulary_content():
    config = {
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
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}},
            ],
            "special_tokens": {"</s>": {"id": "</s>", "ids": [1], "tokens": ["</s>"]}},
        },
        "model": {
            "type": "Unigram",
            "unk_id": 2,
            "vocab": [["<pad>", 0], ["</s>", 0], ["<unk>", 0], ["a", 0]],
        },
        "added_tokens": [{"id": 4, "content": "a"}],
    }
    with pytest.raises(ValueError, match="already in the vocabulary"):
        validate_tokenizer(config, 8)
    config["added_tokens"][0]["content"] = "new"
    validate_tokenizer(config, 8)
