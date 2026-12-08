# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import unittest

from families.dbrx.model import _check_tokenizer_layout


def _tokenizer():
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    extra = list(range(256, 256 + 256 - len(visible)))
    vocab = {chr(point): index for index, point in enumerate(visible + extra)}
    vocab["ab"] = len(vocab)
    vocab["<|endoftext|>"] = len(vocab)
    return {
        "version": "1.0",
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "end_of_word_suffix": "",
            "continuing_subword_prefix": "",
            "byte_fallback": False,
            "fuse_unk": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": [["a", "b"]],
        },
        "normalizer": None,
        "truncation": None,
        "padding": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "behavior": "Removed",
                    "invert": True,
                    "pattern": {"Regex": "(?i:'s)|[a-z]+"},
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": True,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": True,
            "use_regex": True,
        },
        "added_tokens": [
            {
                "content": "<|endoftext|>",
                "id": 257,
                "special": True,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
            },
            {
                "content": "<|im_start|>",
                "id": 258,
                "special": True,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
            },
        ],
    }


class DbrxTokenizerContractTest(unittest.TestCase):
    def test_accepts_dbrx_bytelevel_split_and_added_tokens(self):
        _check_tokenizer_layout(_tokenizer())

    def test_rejects_missing_byte_with_contiguous_ids(self):
        candidate = _tokenizer()
        vocab = candidate["model"]["vocab"]
        vocab["unused"] = vocab.pop("x")
        with self.assertRaisesRegex(ValueError, "cover all bytes"):
            _check_tokenizer_layout(candidate)

    def test_rejects_invalid_version_merges_and_noncontiguous_ids(self):
        valid = _tokenizer()
        for mutation in (
            lambda x: x.update(version="2.0"),
            lambda x: x.pop("normalizer"),
            lambda x: x["model"].pop("dropout"),
            lambda x: x.update(normalizer={"type": "NFC"}),
            lambda x: x.update(truncation={"max_length": 3}),
            lambda x: x.update(padding={"pad_id": 0}),
            lambda x: x["pre_tokenizer"]["pretokenizers"][0].update(invert=False),
            lambda x: x["pre_tokenizer"]["pretokenizers"][0].update(behavior="Isolated"),
            lambda x: x["model"].update(merges=["a b"]),
            lambda x: x["model"].update(merges=[["b", "a"]]),
            lambda x: x["model"].update(merges=[["a", "b"], ["a", "b"]]),
            lambda x: x["model"]["vocab"].update(x=0),
            lambda x: x["added_tokens"].append(
                {
                    "content": "<|gap|>",
                    "id": 260,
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
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                _check_tokenizer_layout(candidate)
