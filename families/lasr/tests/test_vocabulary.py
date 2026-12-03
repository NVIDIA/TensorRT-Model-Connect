# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Vocabulary parsing and Metaspace CTC decoding tests for LASR."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from families.lasr.vocabulary import (
    DECODER,
    SKIP,
    SPACE_MARK,
    TEXT,
    collapse,
    decode,
    read_vocabulary,
)


def _write_unigram_tokenizer(root: Path, *, vocab=None, added_tokens=None, decoder=None,
                             added_tokens_json=None, tok_cfg=None, version="1.0") -> Path:
    if vocab is None:
        vocab = [
            ["<epsilon>", 0.0],
            ["<s>", 0.0],
            ["</s>", 0.0],
            ["<unk>", 0.0],
            [SPACE_MARK, -1.0],
            [SPACE_MARK + "hello", -2.0],
            [SPACE_MARK + "world", -2.0],
            ["s", -3.0],
            [",", -3.0],
        ]
    if added_tokens is None:
        added_tokens = [
            {"id": i, "content": vocab[i][0], "single_word": False, "lstrip": False,
             "rstrip": False, "normalized": False, "special": True}
            for i in range(4)
        ]
    tj = {
        "version": version,
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "WhitespaceSplit"},
                {"type": "Metaspace", "replacement": SPACE_MARK, "prepend_scheme": "always", "split": True},
            ],
        },
        "post_processor": None,
        "decoder": DECODER if decoder is None else decoder,
        "model": {"type": "Unigram", "unk_id": 3, "vocab": vocab, "byte_fallback": False},
    }
    (root / "tokenizer.json").write_text(json.dumps(tj), encoding="utf-8")
    if tok_cfg is not None:
        (root / "tokenizer_config.json").write_text(json.dumps(tok_cfg), encoding="utf-8")
    if added_tokens_json is not None:
        (root / "added_tokens.json").write_text(json.dumps(added_tokens_json), encoding="utf-8")
    return root


def test_read_vocabulary_and_decode_matches_tokenizers(tmp_path: Path):
    pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer

    root = _write_unigram_tokenizer(
        tmp_path,
        added_tokens_json={"<extra_id_0>": 9},
        tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", "eos_token": "</s>", "unk_token": "<unk>"},
    )
    vocab = read_vocabulary(root, vocab_size=9, blank_id=0)
    assert vocab.blank_id == 0
    assert [k for k, _ in vocab.entries[:4]] == [SKIP, SKIP, SKIP, SKIP]
    assert vocab.entries[5] == (TEXT, " hello")

    # CTC collapse + decode
    frames = [0, 5, 5, 0, 5, 7, 8, 0, 1, 2, 3, 6, 6, 0]
    collapsed = collapse(frames, blank_id=0)
    assert collapsed == [5, 5, 7, 8, 1, 2, 3, 6]
    lib = Tokenizer.from_file(str(root / "tokenizer.json"))
    assert decode(vocab, collapsed) == lib.decode(collapsed, skip_special_tokens=True)
    assert decode(vocab, collapsed) == "hello hellos, world"
    assert decode(vocab, [0, 1, 2, 3]) == ""
    assert decode(vocab, []) == ""


def test_rejects_bad_version_decoder_and_conflicting_added_tokens(tmp_path: Path):
    pytest.importorskip("tokenizers")
    d1 = tmp_path / "v2"
    d1.mkdir()
    _write_unigram_tokenizer(d1, version="2.0")
    with pytest.raises(NotImplementedError, match="version"):
        read_vocabulary(d1, vocab_size=9, blank_id=0)

    d2 = tmp_path / "dec"
    d2.mkdir()
    _write_unigram_tokenizer(d2, decoder={"type": "Fuse"})
    with pytest.raises(NotImplementedError, match="Metaspace"):
        read_vocabulary(d2, vocab_size=9, blank_id=0)

    d3 = tmp_path / "added_conflict"
    d3.mkdir()
    _write_unigram_tokenizer(d3, added_tokens_json={"<rogue>": 5})
    with pytest.raises(NotImplementedError, match="added_tokens.json"):
        read_vocabulary(d3, vocab_size=9, blank_id=0)

    d4 = tmp_path / "extra_special"
    d4.mkdir()
    _write_unigram_tokenizer(d4, tok_cfg={"extra_special_tokens": ["s"]})
    with pytest.raises(NotImplementedError, match="marks CTC tokens"):
        read_vocabulary(d4, vocab_size=9, blank_id=0)

    # Omitted eos_token / default extra_ids in tokenizer_config.json still apply LasrTokenizer defaults.
    d5 = tmp_path / "omitted_eos"
    d5.mkdir()
    vocab_with_nonspecial_eos = [
        ["<epsilon>", 0.0],
        ["<s>", 0.0],
        ["</s>", 0.0],
        ["<unk>", 0.0],
        ["<extra_id_0>", -1.0],
        [SPACE_MARK + "hello", -2.0],
    ]
    added_without_eos = [
        {"id": 0, "content": "<epsilon>", "single_word": False, "lstrip": False,
         "rstrip": False, "normalized": False, "special": True},
        {"id": 1, "content": "<s>", "single_word": False, "lstrip": False,
         "rstrip": False, "normalized": False, "special": True},
        {"id": 3, "content": "<unk>", "single_word": False, "lstrip": False,
         "rstrip": False, "normalized": False, "special": True},
    ]
    _write_unigram_tokenizer(
        d5,
        vocab=vocab_with_nonspecial_eos,
        added_tokens=added_without_eos,
        tok_cfg={"tokenizer_class": "LasrTokenizer", "pad_token": "<epsilon>", "extra_ids": 10**12},
    )
    with pytest.raises(NotImplementedError, match="marks CTC tokens"):
        read_vocabulary(d5, vocab_size=6, blank_id=0)

    # Out-of-range added_tokens_decoder entry colliding with CTC token content must be rejected.
    d6 = tmp_path / "decoder_collision"
    d6.mkdir()
    _write_unigram_tokenizer(
        d6,
        tok_cfg={
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "added_tokens_decoder": {
                "9": {
                    "content": SPACE_MARK + "hello",
                    "single_word": False,
                    "lstrip": False,
                    "rstrip": False,
                    "normalized": False,
                    "special": True,
                },
            },
        },
    )
    with pytest.raises(NotImplementedError, match="collides with CTC token"):
        read_vocabulary(d6, vocab_size=9, blank_id=0)

    # Empty or partial added_tokens_decoder omitting CTC special tokens from tokenizer.json must be rejected.
    d7 = tmp_path / "partial_decoder"
    d7.mkdir()
    _write_unigram_tokenizer(
        d7,
        tok_cfg={
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "added_tokens_decoder": {},
        },
    )
    with pytest.raises(NotImplementedError, match="omits CTC special tokens"):
        read_vocabulary(d7, vocab_size=9, blank_id=0)

    # Normal CTC token marked special via model_specific_special_tokens must be rejected.
    d8 = tmp_path / "model_specific"
    d8.mkdir()
    _write_unigram_tokenizer(
        d8,
        tok_cfg={
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "model_specific_special_tokens": {"medical_token": SPACE_MARK + "hello"},
        },
    )
    with pytest.raises(NotImplementedError, match="marks CTC tokens"):
        read_vocabulary(d8, vocab_size=9, blank_id=0)

    # Mismatched extra_ids vs declared <extra_id_*> tokens must be rejected like LasrTokenizer.
    d9 = tmp_path / "extra_ids_mismatch"
    d9.mkdir()
    _write_unigram_tokenizer(
        d9,
        tok_cfg={
            "tokenizer_class": "LasrTokenizer",
            "pad_token": "<epsilon>",
            "extra_ids": 2,
            "additional_special_tokens": ["<extra_id_0>"],
        },
    )
    with pytest.raises(ValueError, match="extra_ids=2"):
        read_vocabulary(d9, vocab_size=9, blank_id=0)
