# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parse PLBART SentencePiece BPE models into a self-contained bundle tokenizer JSON."""

from __future__ import annotations

import base64
import math
import struct
from pathlib import Path

from .config import Config, read_object


FAIRSEQ_LANGUAGE_CODES: dict[str, tuple[str, ...]] = {
    "base": ("__java__", "__python__", "__en_XX__"),
    "multi": (
        "__java__",
        "__python__",
        "__en_XX__",
        "__javascript__",
        "__php__",
        "__ruby__",
        "__go__",
    ),
}

FAIRSEQ_LANGUAGE_CODES_MAP: dict[str, str] = {
    "java": "__java__",
    "python": "__python__",
    "en_XX": "__en_XX__",
    "javascript": "__javascript__",
    "php": "__php__",
    "ruby": "__ruby__",
    "go": "__go__",
}

_TOKENIZER_CONFIG_FIELDS = frozenset(
    {
        "tokenizer_class",
        "model_max_length",
        "bos_token",
        "eos_token",
        "sep_token",
        "cls_token",
        "unk_token",
        "pad_token",
        "mask_token",
        "language_codes",
        "src_lang",
        "tgt_lang",
        "clean_up_tokenization_spaces",
        "additional_special_tokens",
        "sp_model_kwargs",
    }
)


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    value = 0
    shift = 0
    while True:
        if pos >= len(buf) or shift > 63:
            raise ValueError("Truncated or oversized varint in sentencepiece.bpe.model")
        byte = buf[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return value, pos
        shift += 7


def _parse_protobuf(buf: bytes) -> list[tuple[int, int, int | bytes]]:
    pos = 0
    fields: list[tuple[int, int, int | bytes]] = []
    while pos < len(buf):
        tag, pos = _read_varint(buf, pos)
        field_number = tag >> 3
        wire_type = tag & 7
        if field_number == 0:
            raise ValueError("Invalid protobuf field number 0 in sentencepiece.bpe.model")
        if wire_type == 0:
            val, pos = _read_varint(buf, pos)
            fields.append((field_number, wire_type, val))
        elif wire_type == 1:
            if pos + 8 > len(buf):
                raise ValueError("Truncated 64-bit field in sentencepiece.bpe.model")
            fields.append((field_number, wire_type, buf[pos : pos + 8]))
            pos += 8
        elif wire_type == 2:
            length, pos = _read_varint(buf, pos)
            if pos + length > len(buf):
                raise ValueError("Truncated length-delimited field in sentencepiece.bpe.model")
            fields.append((field_number, wire_type, buf[pos : pos + length]))
            pos += length
        elif wire_type == 5:
            if pos + 4 > len(buf):
                raise ValueError("Truncated 32-bit field in sentencepiece.bpe.model")
            fields.append((field_number, wire_type, buf[pos : pos + 4]))
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire_type}")
    return fields


def _validate_precompiled_charsmap(cmap: bytes) -> None:
    if not cmap:
        return
    if len(cmap) <= 4:
        raise ValueError("Invalid SentencePiece precompiled_charsmap header")
    trie_bytes = struct.unpack_from("<I", cmap, 0)[0]
    if trie_bytes < 1024 or trie_bytes % 1024 != 0 or trie_bytes >= len(cmap) - 4:
        raise ValueError("Invalid SentencePiece precompiled_charsmap trie size")
    replacements = cmap[4 + trie_bytes :]
    if not replacements or replacements[-1] != 0:
        raise ValueError("Invalid SentencePiece precompiled_charsmap string pool")
    units = struct.unpack_from(f"<{trie_bytes // 4}I", cmap, 4)
    n_units = len(units)
    n_repl = len(replacements)
    root = units[0]
    if (root & 0x800000FF) != 0 or (root & 256) != 0 or ((root >> 10) << ((root & 512) >> 6)) == 0:
        raise ValueError("Invalid SentencePiece precompiled_charsmap root")
    for idx, unit in enumerate(units):
        if (unit & 0x800000FF) <= 255:
            child = idx ^ ((unit >> 10) << ((unit & 512) >> 6))
            if (child | 255) >= n_units:
                raise ValueError("Invalid SentencePiece precompiled_charsmap trie offset")
            if (unit & 256) != 0 and (units[child] & 0x80000000) == 0:
                raise ValueError("Invalid SentencePiece precompiled_charsmap leaf")
        elif (unit & 0x7FFFFFFF) >= n_repl:
            raise ValueError("Invalid SentencePiece precompiled_charsmap replacement offset")


def parse_sentencepiece_model(data: bytes) -> dict[str, object]:
    top = _parse_protobuf(data)
    pieces_raw: list[bytes] = []
    trainer_raw: bytes | None = None
    normalizer_raw: bytes | None = None

    for field_number, wire_type, value in top:
        if wire_type != 2 or not isinstance(value, bytes):
            continue
        if field_number == 1:
            pieces_raw.append(value)
        elif field_number == 2:
            trainer_raw = value
        elif field_number == 3:
            normalizer_raw = value
        elif field_number == 5 and value:
            raise ValueError("PLBART SentencePiece denormalizer_spec is not supported")

    if len(pieces_raw) < 4 or trainer_raw is None:
        raise ValueError("PLBART sentencepiece.bpe.model requires trainer_spec and at least 4 pieces")

    model_type = 1
    declared_vocab_size = 0
    byte_fallback = False
    treat_whitespace_as_suffix = False
    for field_number, wire_type, value in _parse_protobuf(trainer_raw):
        if wire_type == 0 and isinstance(value, int):
            if field_number == 3:
                model_type = value
            elif field_number == 4:
                declared_vocab_size = value
            elif field_number == 24:
                treat_whitespace_as_suffix = bool(value)
            elif field_number == 35:
                byte_fallback = bool(value)
        elif wire_type == 2 and isinstance(value, bytes) and field_number == 53 and value:
            raise ValueError("PLBART SentencePiece pretokenization_delimiter is not supported")

    if model_type != 2:
        raise ValueError(f"PLBART requires SentencePiece BPE (model_type=2), got {model_type}")
    if byte_fallback:
        raise ValueError("PLBART SentencePiece byte_fallback is not supported")
    if treat_whitespace_as_suffix:
        raise ValueError("PLBART SentencePiece treat_whitespace_as_suffix is not supported")
    if declared_vocab_size not in (0, len(pieces_raw)):
        raise ValueError(
            f"SentencePiece vocab_size ({declared_vocab_size}) disagrees with piece count ({len(pieces_raw)})"
        )

    precompiled_charsmap = b""
    add_dummy_prefix = True
    remove_extra_whitespaces = True
    escape_whitespaces = True
    if normalizer_raw is not None:
        for field_number, wire_type, value in _parse_protobuf(normalizer_raw):
            if field_number == 2 and wire_type == 2 and isinstance(value, bytes):
                precompiled_charsmap = value
            elif field_number == 3 and wire_type == 0 and isinstance(value, int):
                add_dummy_prefix = bool(value)
            elif field_number == 4 and wire_type == 0 and isinstance(value, int):
                remove_extra_whitespaces = bool(value)
            elif field_number == 5 and wire_type == 0 and isinstance(value, int):
                escape_whitespaces = bool(value)
            elif field_number == 6 and wire_type == 2 and isinstance(value, bytes) and value:
                raise ValueError("PLBART SentencePiece normalization_rule_tsv is not supported")

    _validate_precompiled_charsmap(precompiled_charsmap)

    pieces: list[list[object]] = []
    seen_pieces: set[str] = {"<unk>", "<s>", "</s>"}
    for idx, piece_buf in enumerate(pieces_raw):
        text = ""
        score = 0.0
        piece_type = 1
        for field_number, wire_type, value in _parse_protobuf(piece_buf):
            if field_number == 1 and wire_type == 2 and isinstance(value, bytes):
                text = value.decode("utf-8")
            elif field_number == 2 and wire_type == 5 and isinstance(value, bytes):
                score = struct.unpack("<f", value)[0]
            elif field_number == 3 and wire_type == 0 and isinstance(value, int):
                piece_type = value
        if not math.isfinite(score):
            raise ValueError(f"Non-finite SentencePiece score at index {idx}")
        if idx == 0:
            if piece_type != 2 or text != "<unk>":
                raise ValueError("SentencePiece piece 0 must be UNKNOWN '<unk>'")
        elif idx == 1:
            if piece_type != 3 or text != "<s>":
                raise ValueError("SentencePiece piece 1 must be CONTROL '<s>'")
        elif idx == 2:
            if piece_type != 3 or text != "</s>":
                raise ValueError("SentencePiece piece 2 must be CONTROL '</s>'")
        else:
            if piece_type != 1 or not text:
                raise ValueError(f"Unsupported SentencePiece piece at index {idx}: type={piece_type}")
            if text in seen_pieces:
                raise ValueError(f"Duplicate SentencePiece normal piece: {text!r}")
            seen_pieces.add(text)
        pieces.append([text, float(score)])

    return {
        "pieces": pieces,
        "precompiled_charsmap": base64.b64encode(precompiled_charsmap).decode("ascii"),
        "add_dummy_prefix": add_dummy_prefix,
        "remove_extra_whitespaces": remove_extra_whitespaces,
        "escape_whitespaces": escape_whitespaces,
    }


def tokenizer_config(directory: Path, config: Config) -> dict[str, object]:
    spm_path = directory / "sentencepiece.bpe.model"
    if not spm_path.is_file():
        raise ValueError(f"PLBART checkpoint is missing sentencepiece.bpe.model in {directory}")

    language_codes = "base"
    src_lang: str | None = None
    clean_up = True

    tok_cfg_path = directory / "tokenizer_config.json"
    if tok_cfg_path.exists():
        tok_cfg = read_object(tok_cfg_path)
        unknown = set(tok_cfg.keys()) - _TOKENIZER_CONFIG_FIELDS
        if unknown:
            raise ValueError(f"Unsupported PLBART tokenizer_config.json fields: {sorted(unknown)}")
        if "language_codes" in tok_cfg:
            if tok_cfg["language_codes"] not in FAIRSEQ_LANGUAGE_CODES:
                raise ValueError("PLBART language_codes must be 'base' or 'multi'")
            language_codes = str(tok_cfg["language_codes"])
        if "src_lang" in tok_cfg and tok_cfg["src_lang"] is not None:
            if type(tok_cfg["src_lang"]) is not str:
                raise ValueError("PLBART src_lang must be a string or null")
            src_lang = FAIRSEQ_LANGUAGE_CODES_MAP.get(tok_cfg["src_lang"], tok_cfg["src_lang"])
        if "clean_up_tokenization_spaces" in tok_cfg:
            if type(tok_cfg["clean_up_tokenization_spaces"]) is not bool:
                raise ValueError("PLBART clean_up_tokenization_spaces must be a boolean")
            clean_up = bool(tok_cfg["clean_up_tokenization_spaces"])
        if "sp_model_kwargs" in tok_cfg and tok_cfg["sp_model_kwargs"] not in (None, {}):
            raise ValueError("PLBART sp_model_kwargs overrides are not supported")
        if "additional_special_tokens" in tok_cfg and tok_cfg["additional_special_tokens"] is not None:
            extras = tok_cfg["additional_special_tokens"]
            if not isinstance(extras, list) or tuple(extras) != FAIRSEQ_LANGUAGE_CODES[language_codes]:
                raise ValueError("PLBART additional_special_tokens must match language_codes")
        for key, expected in (
            ("bos_token", "<s>"),
            ("eos_token", "</s>"),
            ("sep_token", "</s>"),
            ("cls_token", "<s>"),
            ("unk_token", "<unk>"),
            ("pad_token", "<pad>"),
            ("mask_token", "<mask>"),
        ):
            if key in tok_cfg and tok_cfg[key] != expected:
                raise ValueError(f"PLBART {key} must be {expected!r}")

    spm = parse_sentencepiece_model(spm_path.read_bytes())
    pieces = spm["pieces"]
    assert isinstance(pieces, list)
    sp_size = len(pieces)
    fairseq_offset = 1
    lang_list = FAIRSEQ_LANGUAGE_CODES[language_codes]
    expected_vocab = sp_size + len(lang_list) + fairseq_offset + (1 if language_codes == "base" else 0)
    if expected_vocab != config.vocab_size:
        raise ValueError(
            f"PLBART tokenizer vocabulary ({expected_vocab}) must equal model vocab_size ({config.vocab_size})"
        )

    if (config.bos_token_id, config.pad_token_id, config.eos_token_id) != (0, 1, 2):
        raise ValueError("PLBART fairseq tokenizer requires bos=0, pad=1, eos=2")

    special_tokens: list[dict[str, object]] = [
        {"token": "<s>", "id": 0},
        {"token": "<pad>", "id": 1},
        {"token": "</s>", "id": 2},
        {"token": "<unk>", "id": 3},
    ]
    lang_code_to_id: dict[str, int] = {}
    for idx, code in enumerate(lang_list):
        token_id = sp_size + idx + fairseq_offset
        lang_code_to_id[code] = token_id
        special_tokens.append({"token": code, "id": token_id})
    if language_codes == "base":
        special_tokens.append({"token": "<mask>", "id": sp_size + len(lang_list) + fairseq_offset})

    if language_codes == "multi" and src_lang is None:
        src_lang = "__en_XX__"
    if src_lang is not None and src_lang not in lang_code_to_id:
        raise ValueError(f"PLBART src_lang {src_lang!r} is not in {language_codes} language codes")

    suffix_tokens = [config.eos_token_id]
    if src_lang is not None:
        suffix_tokens.append(lang_code_to_id[src_lang])

    return {
        "fairseq_offset": fairseq_offset,
        "vocab_size": expected_vocab,
        "bos_token_id": 0,
        "pad_token_id": 1,
        "eos_token_id": 2,
        "unk_token_id": 3,
        "special_tokens": special_tokens,
        "suffix_tokens": suffix_tokens,
        "clean_up_tokenization_spaces": clean_up,
        "precompiled_charsmap": spm["precompiled_charsmap"],
        "add_dummy_prefix": spm["add_dummy_prefix"],
        "remove_extra_whitespaces": spm["remove_extra_whitespaces"],
        "escape_whitespaces": spm["escape_whitespaces"],
        "pieces": pieces,
    }
