# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.nystromformer.tokenizer import _validate_post_processor, _validate_vocab


@pytest.mark.parametrize("vocab", [[["", 0]], [["a", float("nan")]], [["a", 0], ["a", 1]]])
def test_reject_invalid_vocabulary_entries(vocab):
    with pytest.raises(ValueError, match="vocabulary entry"):
        _validate_vocab(vocab)


def test_framing_rejects_different_token_ids():
    processor = {
        "type": "TemplateProcessing",
        "single": [
            {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
            {"Sequence": {"id": "A", "type_id": 0}},
            {"SpecialToken": {"id": "[SEP]", "type_id": 0}},
        ],
        "special_tokens": {
            "[CLS]": {"id": "[CLS]", "ids": [2], "tokens": ["[CLS]"]},
            "[SEP]": {"id": "[SEP]", "ids": [3], "tokens": ["[SEP]"]},
        },
    }
    _validate_post_processor(processor, {"[CLS]": 2, "[SEP]": 3})
    processor["special_tokens"]["[SEP]"]["ids"] = [1]
    with pytest.raises(ValueError, match="framing IDs"):
        _validate_post_processor(processor, {"[CLS]": 2, "[SEP]": 3})
