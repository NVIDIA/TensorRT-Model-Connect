# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from families.fsmt.tokenizer import load_vocabulary, read_merges



def test_vocab_validates_special_tokens_and_unique_integer_ids(tmp_path):
    path = tmp_path / "vocab-src.json"
    tokens = ["<s>", "<pad>", "</s>", "<unk>", "x</w>"]
    path.write_text(json.dumps(dict(zip(tokens, range(len(tokens)), strict=True))))
    assert load_vocabulary(path, len(tokens)) == tokens
    for invalid in (False, 3, 4.0, 5):
        path.write_text(json.dumps({**dict(zip(tokens, range(len(tokens)), strict=True)), "x</w>": invalid}))
        with pytest.raises(ValueError, match="vocab-src.json"):
            load_vocabulary(path, len(tokens))


def test_reads_checkpoint_merge_pairs_without_dropping_any(tmp_path):
    path = tmp_path / "merges.txt"
    path.write_text("a b\nab c</w>\n", encoding="utf-8")
    assert read_merges(path) == [("a", "b"), ("ab", "c</w>")]
    for invalid in ("a b\na b\n", "a b c\n", "a b"):
        path.write_text(invalid, encoding="utf-8")
        with pytest.raises(ValueError, match="merge"):
            read_merges(path)


def test_rejects_nul_in_vocabulary_or_merge(tmp_path):
    vocab = tmp_path / "vocab-src.json"
    tokens = ["<s>", "<pad>", "</s>", "<unk>", "x\0</w>"]
    vocab.write_text(json.dumps(dict(zip(tokens, range(len(tokens)), strict=True))))
    with pytest.raises(ValueError, match=vocab.name):
        load_vocabulary(vocab, len(tokens))
    merges = tmp_path / "merges.txt"
    merges.write_text("x\0 y\n", encoding="utf-8")
    with pytest.raises(ValueError, match="merge"):
        read_merges(merges)
