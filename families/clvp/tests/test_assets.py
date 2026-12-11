# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from itertools import islice, product
import json
import string

import pytest

from families.clvp.assets import read_tokenizer


@pytest.fixture
def tokenizer():
    alphabet = string.ascii_lowercase
    vocabulary = ["[STOP]", "[UNK]", "[SPACE]", *"!'(),-./:;?", *alphabet]
    pairs = list(islice(product(alphabet, repeat=2), 215))
    vocabulary.extend(left + right for left, right in pairs)
    return {
        "version": "1.0",
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": "[UNK]",
            "vocab": {piece: index for index, piece in enumerate(vocabulary)},
            "merges": [f"{left} {right}" for left, right in pairs],
        },
    }


def test_builder_preserves_valid_tokenizer_bytes(tmp_path, tokenizer):
    path = tmp_path / "tokenizer.json"
    raw = json.dumps(tokenizer).encode("utf-8")
    path.write_bytes(raw)
    assert read_tokenizer(path) == raw


@pytest.mark.parametrize(
    ("bad_value", "message"),
    [
        ("layout", "pinned BPE tokenizer layout"),
        ("fractional_id", "unexpected vocabulary or special IDs"),
        ("invalid_merge", "invalid BPE merge"),
        ("duplicate_key", "duplicate keys"),
        ("nonfinite", "nonfinite number"),
        ("overflow", "nonfinite number"),
        ("lone_surrogate", "lone Unicode surrogate"),
    ],
)
def test_builder_rejects_invalid_tokenizer(tmp_path, tokenizer, bad_value, message):
    if bad_value == "layout":
        tokenizer["pre_tokenizer"]["type"] = "ByteLevel"
    elif bad_value == "fractional_id":
        tokenizer["model"]["vocab"]["[STOP]"] = 0.5
    elif bad_value == "invalid_merge":
        tokenizer["model"]["merges"][0] = "missing piece"
    elif bad_value == "nonfinite":
        tokenizer["post_processor"] = float("nan")
    elif bad_value == "lone_surrogate":
        tokenizer["post_processor"] = "\ud800"
    raw = json.dumps(tokenizer)
    if bad_value == "duplicate_key":
        raw = raw.replace('"version": "1.0"', '"version": "1.0", "version": "1.0"', 1)
    elif bad_value == "overflow":
        raw = raw[:-1] + ', "post_processor": 1e500}'
    path = tmp_path / "tokenizer.json"
    path.write_text(raw)
    with pytest.raises(ValueError, match=message):
        read_tokenizer(path)
