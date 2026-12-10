# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.vaultgemma.tokenizer import _native_tables


@pytest.fixture
def tokenizer_data():
    pieces = ["<pad>", "<eos>", "<bos>", "a", "b", "ab"]
    pieces.extend(f"<0x{value:02X}>" for value in range(256))
    vocabulary = {piece: value for value, piece in enumerate(pieces)}
    added = {
        "id": 2,
        "content": "<bos>",
        "special": True,
        "lstrip": False,
        "rstrip": False,
        "single_word": False,
        "normalized": False,
    }
    return {"vocab": vocabulary, "merges": [["a", "b"]]}, added


def test_native_tables_convert_valid_vocabulary_and_merges(tokenizer_data):
    model, bos = tokenizer_data
    exported = _native_tables(model, [bos], 262, 2)
    assert exported["pieces"][6:8] == ["<0x00>", "<0x01>"]
    assert exported["merges"] == [[3, 4, 5]]
    assert exported["added"] == [(2, True)]


@pytest.mark.parametrize("piece", ["<0xFF>", "ab"])
def test_reject_missing_required_pieces(tokenizer_data, piece):
    model, bos = tokenizer_data
    model["vocab"]["replacement"] = model["vocab"].pop(piece)
    with pytest.raises(ValueError, match="byte fallback|missing piece"):
        _native_tables(model, [bos], 262, 2)


def test_reject_duplicate_merge(tokenizer_data):
    model, bos = tokenizer_data
    model["merges"].append(["a", "b"])
    with pytest.raises(ValueError, match="Duplicate"):
        _native_tables(model, [bos], 262, 2)


@pytest.mark.parametrize("problem", ["duplicate", "byte", "ordinary_bos"])
def test_reject_invalid_added_tokens(tokenizer_data, problem):
    model, bos = tokenizer_data
    added = {
        "duplicate": [bos, bos],
        "byte": [bos, {**bos, "content": "<0x00>", "id": 6}],
        "ordinary_bos": [{**bos, "special": False}],
    }[problem]
    with pytest.raises(ValueError, match="added token|special token"):
        _native_tables(model, added, 262, 2)
