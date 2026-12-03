# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.longt5.tokenizer import validate_tokenizer_data


@pytest.fixture
def layout():
    vocab = [[f"piece_{i}", -1] for i in range(32100)]
    special = {0: "<pad>", 1: "</s>", 2: "<unk>"}
    special.update({32099 - index: f"<extra_id_{index}>" for index in range(100)})
    added = []
    for index, content in special.items():
        vocab[index][0] = content
        added.append({
            "id": index, "content": content, "single_word": False, "lstrip": False,
            "rstrip": False, "normalized": False, "special": True,
        })
    return {
        "model": {"vocab": vocab},
        "added_tokens": added,
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "</s>", "type_id": 0}},
            ],
            "special_tokens": {"</s>": {"ids": [1]}},
        },
    }


def test_accepts_runtime_tokenizer_layout(layout):
    validate_tokenizer_data(layout)


@pytest.mark.parametrize("field,value", [("id", 0.0), ("id", 1), ("lstrip", True), ("special", False)])
def test_rejects_unsupported_special_rules(layout, field, value):
    layout["added_tokens"][0][field] = value
    with pytest.raises(ValueError, match="special-token"):
        validate_tokenizer_data(layout)


@pytest.mark.parametrize("piece,score", [("x" * 257, 0.0), ("unique", 1.0), ("piece_10", -1.0)])
def test_rejects_unsupported_vocab_entries(layout, piece, score):
    layout["model"]["vocab"][4] = [piece, score]
    with pytest.raises(ValueError, match="vocabulary"):
        validate_tokenizer_data(layout)


def test_rejects_unsupported_eos_template(layout):
    layout["post_processor"]["single"].reverse()
    with pytest.raises(ValueError, match="trailing EOS"):
        validate_tokenizer_data(layout)
