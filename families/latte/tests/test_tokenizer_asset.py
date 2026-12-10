# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.latte.tokenizer_asset import validate_tokenizer


def test_accepts_word_bounded_t5_sentinel():
    validate_tokenizer(
        {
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
        },
        4,
    )
