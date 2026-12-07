# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for PLBART SentencePiece BPE protobuf parsing and tokenizer config."""

import json
import struct

import pytest

from families.plbart.config import Config
from families.plbart.tokenizer import parse_sentencepiece_model, tokenizer_config

from .test_config import MODEL


def _varint(val: int) -> bytes:
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _field_varint(fn: int, val: int) -> bytes:
    return _varint((fn << 3) | 0) + _varint(val)


def _field_bytes(fn: int, data: bytes) -> bytes:
    return _varint((fn << 3) | 2) + _varint(len(data)) + data


def _field_f32(fn: int, val: float) -> bytes:
    return _varint((fn << 3) | 5) + struct.pack("<f", val)


def _piece(text: str, score: float, ptype: int = 1) -> bytes:
    return _field_bytes(1, text.encode("utf-8")) + _field_f32(2, score) + _field_varint(3, ptype)


def _build_spm(
    pieces: list[tuple[str, float, int]],
    *,
    model_type: int = 2,
    byte_fallback: bool = False,
    treat_whitespace_as_suffix: bool = False,
    escape_whitespaces: bool = True,
    normalization_rule_tsv: bytes = b"",
    denormalizer_spec: bytes = b"",
) -> bytes:
    buf = bytearray()
    for text, score, ptype in pieces:
        buf.extend(_field_bytes(1, _piece(text, score, ptype)))
    trainer = (
        _field_varint(3, model_type)
        + _field_varint(4, len(pieces))
        + _field_varint(24, 1 if treat_whitespace_as_suffix else 0)
        + _field_varint(35, 1 if byte_fallback else 0)
    )
    buf.extend(_field_bytes(2, trainer))
    norm = (
        _field_varint(3, 1)
        + _field_varint(4, 1)
        + _field_varint(5, 1 if escape_whitespaces else 0)
    )
    if normalization_rule_tsv:
        norm += _field_bytes(6, normalization_rule_tsv)
    buf.extend(_field_bytes(3, norm))
    if denormalizer_spec:
        buf.extend(_field_bytes(5, denormalizer_spec))
    return bytes(buf)


_BASE_PIECES = [
    ("<unk>", 0.0, 2),
    ("<s>", 0.0, 3),
    ("</s>", 0.0, 3),
    ("\u2581a", -0.0, 1),
    ("b", -1.0, 1),
    ("\u2581ab", -2.0, 1),
]


def test_parses_base_and_multi_language_codes(tmp_path):
    spm_bytes = _build_spm(_BASE_PIECES)
    (tmp_path / "sentencepiece.bpe.model").write_bytes(spm_bytes)
    cfg = Config.parse({**MODEL, "vocab_size": 11}, None, None)

    tok_base = tokenizer_config(tmp_path, cfg)
    assert tok_base["vocab_size"] == 11
    special_map = {item["token"]: item["id"] for item in tok_base["special_tokens"]}
    assert special_map == {
        "<s>": 0,
        "<pad>": 1,
        "</s>": 2,
        "<unk>": 3,
        "__java__": 7,
        "__python__": 8,
        "__en_XX__": 9,
        "<mask>": 10,
    }
    assert tok_base["suffix_tokens"] == [2]

    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"language_codes": "multi", "src_lang": "python"}), encoding="utf-8"
    )
    cfg_multi = Config.parse({**MODEL, "vocab_size": 14}, None, None)
    tok_multi = tokenizer_config(tmp_path, cfg_multi)
    assert tok_multi["vocab_size"] == 14
    assert tok_multi["suffix_tokens"] == [2, 8]


def test_rejects_non_bpe_or_byte_fallback_or_duplicate_piece():
    with pytest.raises(ValueError, match="model_type=2"):
        parse_sentencepiece_model(_build_spm(_BASE_PIECES, model_type=1))
    with pytest.raises(ValueError, match="byte_fallback"):
        parse_sentencepiece_model(_build_spm(_BASE_PIECES, byte_fallback=True))
    with pytest.raises(ValueError, match="treat_whitespace_as_suffix"):
        parse_sentencepiece_model(_build_spm(_BASE_PIECES, treat_whitespace_as_suffix=True))
    with pytest.raises(ValueError, match="Duplicate"):
        parse_sentencepiece_model(_build_spm([*_BASE_PIECES, ("b", -3.0, 1)]))
    with pytest.raises(ValueError, match="Duplicate"):
        parse_sentencepiece_model(_build_spm([*_BASE_PIECES, ("<s>", -3.0, 1)]))
    with pytest.raises(ValueError, match="at least 4 pieces"):
        parse_sentencepiece_model(_build_spm(_BASE_PIECES[:3]))
    with pytest.raises(ValueError, match="Non-finite"):
        parse_sentencepiece_model(_build_spm([*_BASE_PIECES, ("c", float("nan"), 1)]))


def test_rejects_unmapped_model_vocab_ids(tmp_path):
    (tmp_path / "sentencepiece.bpe.model").write_bytes(_build_spm(_BASE_PIECES))
    cfg_extra = Config.parse({**MODEL, "vocab_size": 12}, None, None)
    with pytest.raises(ValueError, match="must equal model vocab_size"):
        tokenizer_config(tmp_path, cfg_extra)
    cfg_short = Config.parse({**MODEL, "vocab_size": 10}, None, None)
    with pytest.raises(ValueError, match="must equal model vocab_size"):
        tokenizer_config(tmp_path, cfg_short)


def test_parses_escape_whitespaces_field_5_and_rejects_unsupported_specs():
    parsed = parse_sentencepiece_model(_build_spm(_BASE_PIECES, escape_whitespaces=False))
    assert parsed["escape_whitespaces"] is False
    with pytest.raises(ValueError, match="normalization_rule_tsv"):
        parse_sentencepiece_model(_build_spm(_BASE_PIECES, normalization_rule_tsv=b"a\tb\n"))
    with pytest.raises(ValueError, match="denormalizer_spec"):
        parse_sentencepiece_model(_build_spm(_BASE_PIECES, denormalizer_spec=b"\x0a\x01x"))

    bad_cmap = struct.pack("<I", 1024) + (b"\x00" * 1024) + b"\x00"
    bad_norm = _field_bytes(2, bad_cmap) + _field_varint(3, 1)
    bad_spm = bytearray()
    for text, score, ptype in _BASE_PIECES:
        bad_spm.extend(_field_bytes(1, _piece(text, score, ptype)))
    bad_spm.extend(_field_bytes(2, _field_varint(3, 2) + _field_varint(4, len(_BASE_PIECES))))
    bad_spm.extend(_field_bytes(3, bad_norm))
    with pytest.raises(ValueError, match="precompiled_charsmap root"):
        parse_sentencepiece_model(bytes(bad_spm))
