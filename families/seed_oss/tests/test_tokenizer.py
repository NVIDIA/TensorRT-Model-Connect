# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import unittest

from families.seed_oss.model import _check_tokenizer_layout


def _tokenizer():
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    extra = list(range(256, 256 + 256 - len(visible)))
    vocab = {chr(point): index for index, point in enumerate(visible + extra)}
    vocab["ab"] = len(vocab)
    return {
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "end_of_word_suffix": None,
            "continuing_subword_prefix": None,
            "byte_fallback": False,
            "fuse_unk": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": [["a", "b"]],
        },
        "normalizer": {"type": "NFC"},
        "truncation": None,
        "padding": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "behavior": "Isolated",
                    "invert": False,
                    "pattern": {"Regex": "[a-z]+"},
                },
                {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False},
            ],
        },
        "post_processor": {"type": "ByteLevel"},
        "decoder": {"type": "ByteLevel"},
        "added_tokens": [],
    }


class SeedOssTokenizerContractTest(unittest.TestCase):
    def test_accepts_the_byte_alphabet_and_pair_merges(self):
        _check_tokenizer_layout(_tokenizer())

    def test_rejects_missing_byte_with_contiguous_ids(self):
        candidate = _tokenizer()
        vocab = candidate["model"]["vocab"]
        vocab["unused"] = vocab.pop("x")
        with self.assertRaisesRegex(ValueError, "cover all bytes"):
            _check_tokenizer_layout(candidate)

    def test_rejects_bad_merges_and_skipped_ids(self):
        valid = _tokenizer()
        for mutation in (
            lambda x: x.update(truncation={"max_length": 3}),
            lambda x: x.update(padding={"pad_id": 0}),
            lambda x: x["model"].update(merges=["a b"]),
            lambda x: x["model"].update(merges=[["b", "a"]]),
            lambda x: x["model"].update(merges=[["a", "b"], ["a", "b"]]),
            lambda x: x["model"]["vocab"].update(x=0),
            lambda x: x["added_tokens"].append(
                {
                    "content": "<new>",
                    "id": 258,
                    "special": True,
                    "single_word": False,
                    "lstrip": False,
                    "rstrip": False,
                    "normalized": False,
                }
            ),
        ):
            candidate = copy.deepcopy(valid)
            mutation(candidate)
            with self.assertRaises(ValueError):
                _check_tokenizer_layout(candidate)
