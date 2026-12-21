# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate Zaya tokenizer.json contract compilation and rejection paths."""

import json

import pytest

from ..config import parse_config
from ..tokenizer_contract import SPACE_MARK, load_tokenizer


def _minimal_tokenizer_json():
    vocab = {
        "<pad>": 0,
        "<eos>": 1,
        "<bos>": 2,
        "<unk>": 3,
        "<|im_end|>": 4,
    }
    for byte in range(256):
        vocab[f"<0x{byte:02X}>"] = 5 + byte
    base = 261
    for i, ch in enumerate([SPACE_MARK, "a", "b", "ab", f"{SPACE_MARK}a", f"{SPACE_MARK}ab"]):
        vocab[ch] = base + i
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": 0,
                "content": "<pad>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
            {
                "id": 2,
                "content": "<bos>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
            {
                "id": 4,
                "content": "<|im_end|>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
            {
                "id": base + 6,
                "content": "<think>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": True,
                "special": False,
            },
        ],
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": SPACE_MARK},
        "pre_tokenizer": {
            "type": "Split",
            "pattern": {"String": " "},
            "behavior": "MergedWithPrevious",
            "invert": False,
        },
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
            ],
            "special_tokens": {
                "<bos>": {"id": "<bos>", "ids": [2], "tokens": ["<bos>"]},
            },
        },
        "decoder": {
            "type": "Sequence",
            "decoders": [
                {"type": "Replace", "pattern": {"String": SPACE_MARK}, "content": " "},
                {"type": "ByteFallback"},
                {"type": "Fuse"},
            ],
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": "<unk>",
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": True,
            "byte_fallback": True,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": [["a", "b"], [SPACE_MARK, "a"], [f"{SPACE_MARK}a", "b"]],
        },
    }


def _cfg():
    return parse_config(
        {
            "model_type": "zaya",
            "architectures": ["ZayaForCausalLM"],
            "vocab_size": 300,
            "bos_token_id": 2,
            "eos_token_id": 4,
            "pad_token_id": 0,
        }
    )


def test_load_tokenizer_compiles_extra_added_tokens_and_merges(tmp_path):
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps(_minimal_tokenizer_json()), encoding="utf-8")
    tables = json.loads(load_tokenizer(path, _cfg()).decode("utf-8"))
    assert tables["base_vocab_size"] == 267
    assert len(tables["tokens"]) == 268
    assert tables["tokens"][267] == "<think>"
    assert len(tables["bytes"]) == 256
    assert len(tables["merges"]) == 3
    assert len(tables["added"]) == 4


@pytest.mark.parametrize(
    ("mutator", "pattern"),
    [
        (lambda r: r.update(version="2.0"), "version"),
        (lambda r: r.update(normalizer=None), "normalizer"),
        (lambda r: r["model"].update(byte_fallback=False), "byte_fallback"),
        (lambda r: r["model"].update(ignore_merges=True), "ignore_merges"),
        (
            lambda r: r["model"]["vocab"].__setitem__(
                "<not_byte>", r["model"]["vocab"].pop("<0x00>")
            ),
            "byte-fallback",
        ),
        (lambda r: r["model"]["merges"].append(["a", "b"]), "repeated BPE merge"),
        (lambda r: r["model"]["merges"].append(["<bos>", "a"]), "special token"),
        (lambda r: r["added_tokens"][0].update(lstrip=True), "lstrip"),
        (lambda r: r["added_tokens"][-1].update(id=269), "contiguous"),
        (
            lambda r: r["post_processor"]["special_tokens"]["<bos>"].update(ids=[1]),
            "special_tokens",
        ),
        (lambda r: r.update(post_processor=None), "TemplateProcessing"),
        (
            lambda r: r["post_processor"].update(single=[{"Sequence": {"id": "A", "type_id": 0}}]),
            "single-sequence template",
        ),
        (
            lambda r: r["post_processor"].update(
                single=[
                    {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                    {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}},
                ]
            ),
            "single-sequence template",
        ),
        (
            lambda r: r["added_tokens"].append(dict(r["added_tokens"][0])),
            "duplicate added token",
        ),
        (
            lambda r: r["added_tokens"].append(
                {
                    "id": 268,
                    "content": " " * 683,
                    "single_word": False,
                    "lstrip": False,
                    "rstrip": False,
                    "normalized": True,
                    "special": False,
                }
            ),
            "normalized added token exceeds maximum byte length",
        ),
        (
            lambda r: r["added_tokens"].extend(
                [
                    {
                        "id": 268,
                        "content": "a b",
                        "single_word": False,
                        "lstrip": False,
                        "rstrip": False,
                        "normalized": True,
                        "special": False,
                    },
                    {
                        "id": 269,
                        "content": f"a{SPACE_MARK}b",
                        "single_word": False,
                        "lstrip": False,
                        "rstrip": False,
                        "normalized": True,
                        "special": False,
                    },
                ]
            ),
            "colliding added token key after normalization",
        ),
        (
            lambda r: r["post_processor"].update(pair=123),
            "post_processor.pair",
        ),
        (
            lambda r: r["post_processor"].update(pair=[{"Sequence": {"id": "C", "type_id": 0}}]),
            "sequence id",
        ),
        (
            lambda r: r["post_processor"]["special_tokens"].__setitem__(
                "<extra>", {"id": "<extra>", "ids": "not-a-list", "tokens": ["<extra>"]}
            ),
            "special_tokens",
        ),
    ],
)
def test_load_tokenizer_rejects_invalid_configurations(tmp_path, mutator, pattern):
    raw = _minimal_tokenizer_json()
    mutator(raw)
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match=pattern):
        load_tokenizer(path, _cfg())
