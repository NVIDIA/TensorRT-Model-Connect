# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the RoBERTa ByteLevel BPE tokenizer.json embedded in BridgeTower bundles."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import BridgeTowerConfig


def _byte_alphabet() -> set[str]:
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    extra = 256
    symbols: set[str] = set()
    for byte in range(256):
        if byte in direct:
            symbols.add(chr(byte))
        else:
            symbols.add(chr(extra))
            extra += 1
    return symbols


def _require_bool_field(obj: dict[str, Any], key: str, context: str) -> bool:
    if key not in obj or not isinstance(obj[key], bool):
        raise ValueError(f"bridgetower tokenizer {context} requires boolean {key!r}")
    return obj[key]


def _parse_special_pair(
    raw: Any, name: str, vocab_size: int
) -> tuple[str, int]:
    if not isinstance(raw, list) or len(raw) != 2:
        raise ValueError(f"bridgetower tokenizer post_processor.{name} must be [token, id]")
    token, token_id = raw
    if not isinstance(token, str) or not token:
        raise ValueError(f"bridgetower tokenizer post_processor.{name}[0] must be a non-empty string")
    if isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0 or token_id >= vocab_size:
        raise ValueError(f"bridgetower tokenizer post_processor.{name}[1] is out of vocabulary range")
    return token, token_id


def _parse_bytes_no_duplicates(raw: bytes, label: Path) -> dict[str, Any]:
    def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key {key!r} in {label}")
            result[key] = value
        return result

    data = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_dup_pairs)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {label}")
    return data


def validate_tokenizer_json(path: Path, cfg: BridgeTowerConfig) -> bytes:
    """Validate tokenizer.json against the exact C++ runtime contract and return raw bytes."""
    if not path.is_file():
        raise FileNotFoundError(f"Required JSON file is missing: {path}")
    raw_bytes = path.read_bytes()
    doc = _parse_bytes_no_duplicates(raw_bytes, path)
    if doc.get("version") != "1.0":
        raise ValueError(f"bridgetower tokenizer requires version '1.0', got {doc.get('version')!r}")
    if doc.get("normalizer") is not None:
        raise ValueError("bridgetower tokenizer requires normalizer=null")
    if doc.get("truncation") is not None or doc.get("padding") is not None:
        raise ValueError("bridgetower tokenizer requires truncation=null and padding=null")

    pre = doc.get("pre_tokenizer")
    if not isinstance(pre, dict) or pre.get("type") != "ByteLevel":
        raise ValueError("bridgetower tokenizer requires a ByteLevel pre_tokenizer")
    if _require_bool_field(pre, "add_prefix_space", "pre_tokenizer"):
        raise ValueError("bridgetower tokenizer requires add_prefix_space=false")
    if "use_regex" in pre and pre["use_regex"] is not True:
        raise ValueError("bridgetower tokenizer requires ByteLevel use_regex=true")

    decoder = doc.get("decoder")
    if not isinstance(decoder, dict) or decoder.get("type") != "ByteLevel":
        raise ValueError("bridgetower tokenizer requires a ByteLevel decoder")

    model = doc.get("model")
    if not isinstance(model, dict):
        raise ValueError("bridgetower tokenizer requires a model object")
    if "type" in model and model["type"] != "BPE":
        raise ValueError(f"bridgetower tokenizer requires BPE model, got {model['type']!r}")
    if model.get("dropout") is not None:
        raise ValueError("bridgetower tokenizer requires model.dropout=null")
    if model.get("continuing_subword_prefix") not in (None, ""):
        raise ValueError("bridgetower tokenizer requires empty or null continuing_subword_prefix")
    if model.get("end_of_word_suffix") not in (None, ""):
        raise ValueError("bridgetower tokenizer requires empty or null end_of_word_suffix")
    if model.get("fuse_unk", False) is not False:
        raise ValueError("bridgetower tokenizer requires fuse_unk=false")
    if model.get("byte_fallback", False) is not False:
        raise ValueError("bridgetower tokenizer requires byte_fallback=false")
    if model.get("ignore_merges", False) is not False:
        raise ValueError("bridgetower tokenizer requires ignore_merges=false")

    vocab = model.get("vocab")
    if not isinstance(vocab, dict) or not vocab:
        raise ValueError("bridgetower tokenizer requires a non-empty vocab object")
    vocab_size = len(vocab)
    if vocab_size > cfg.text.vocab_size:
        raise ValueError(
            f"bridgetower tokenizer vocab size ({vocab_size}) exceeds embedding table rows "
            f"({cfg.text.vocab_size})"
        )

    inverse: dict[int, str] = {}
    for token, raw_id in vocab.items():
        if not isinstance(token, str) or not token:
            raise ValueError("bridgetower tokenizer vocabulary contains an empty token")
        if isinstance(raw_id, bool) or not isinstance(raw_id, int) or raw_id < 0 or raw_id >= vocab_size:
            raise ValueError(f"bridgetower tokenizer token ID out of contiguous range: {raw_id!r}")
        if raw_id in inverse:
            raise ValueError(f"bridgetower tokenizer duplicate token ID: {raw_id}")
        inverse[raw_id] = token

    added_tokens = doc.get("added_tokens")
    if not isinstance(added_tokens, list) or len(added_tokens) > 256:
        raise ValueError("bridgetower tokenizer requires an added_tokens list of at most 256 items")
    special_ids: set[int] = set()
    seen_added_content: set[str] = set()
    for item in added_tokens:
        if not isinstance(item, dict):
            raise ValueError("bridgetower tokenizer added_tokens entries must be objects")
        content = item.get("content")
        if not isinstance(content, str) or not content or not content.strip():
            raise ValueError(
                "bridgetower tokenizer added token must have non-whitespace content"
            )
        if content in seen_added_content:
            raise ValueError(f"bridgetower tokenizer duplicate added token content: {content!r}")
        seen_added_content.add(content)
        raw_id = item.get("id")
        if isinstance(raw_id, bool) or not isinstance(raw_id, int) or raw_id < 0 or raw_id >= vocab_size:
            raise ValueError(f"bridgetower tokenizer added token ID out of range: {raw_id!r}")
        if inverse.get(raw_id) != content:
            raise ValueError(
                f"bridgetower tokenizer added token {content!r} disagrees with vocab[{raw_id}]"
            )
        if not _require_bool_field(item, "special", "added_token"):
            raise ValueError("bridgetower tokenizer supports only special added tokens")
        if _require_bool_field(item, "single_word", "added_token"):
            raise ValueError("bridgetower tokenizer does not support single_word added tokens")
        _require_bool_field(item, "lstrip", "added_token")
        _require_bool_field(item, "rstrip", "added_token")
        _require_bool_field(item, "normalized", "added_token")
        if raw_id in special_ids:
            raise ValueError(f"bridgetower tokenizer duplicate added token ID: {raw_id}")
        special_ids.add(raw_id)

    post = doc.get("post_processor")
    if not isinstance(post, dict) or post.get("type") != "RobertaProcessing":
        raise ValueError("bridgetower tokenizer requires RobertaProcessing post_processor")
    if _require_bool_field(post, "add_prefix_space", "post_processor"):
        raise ValueError("bridgetower tokenizer requires post_processor.add_prefix_space=false")
    cls_tok, cls_id = _parse_special_pair(post.get("cls"), "cls", vocab_size)
    sep_tok, sep_id = _parse_special_pair(post.get("sep"), "sep", vocab_size)
    if inverse.get(cls_id) != cls_tok or inverse.get(sep_id) != sep_tok:
        raise ValueError("bridgetower tokenizer post_processor cls/sep disagree with vocab")
    if cls_id != cfg.text.bos_token_id or sep_id != cfg.text.eos_token_id:
        raise ValueError(
            f"bridgetower tokenizer cls/sep ({cls_id}, {sep_id}) disagree with config "
            f"bos/eos ({cfg.text.bos_token_id}, {cfg.text.eos_token_id})"
        )
    if cfg.text.pad_token_id >= vocab_size:
        raise ValueError("bridgetower config pad_token_id is outside tokenizer vocabulary")

    alphabet = _byte_alphabet()
    for symbol in alphabet:
        token_id = vocab.get(symbol)
        if token_id is None or token_id in special_ids:
            raise ValueError("bridgetower tokenizer lacks a required ByteLevel byte symbol")

    for token_id, token_text in inverse.items():
        if token_id in special_ids:
            continue
        if any(ch not in alphabet for ch in token_text):
            raise ValueError(
                f"bridgetower tokenizer ordinary token {token_text!r} is outside the byte alphabet"
            )

    merges = model.get("merges")
    if not isinstance(merges, list):
        raise ValueError("bridgetower tokenizer requires a merges list")
    pair_mode: bool | None = None
    seen_merges: set[tuple[str, str]] = set()
    for entry in merges:
        if isinstance(entry, str) and entry.startswith("#version"):
            continue
        if isinstance(entry, list):
            if pair_mode is False:
                raise ValueError("bridgetower tokenizer mixes string and pair merges")
            pair_mode = True
            if len(entry) != 2 or not all(isinstance(part, str) and part for part in entry):
                raise ValueError(f"bridgetower tokenizer malformed pair merge: {entry!r}")
            left, right = entry[0], entry[1]
        elif isinstance(entry, str):
            if pair_mode is True:
                raise ValueError("bridgetower tokenizer mixes string and pair merges")
            pair_mode = False
            parts = entry.split(" ")
            if len(parts) != 2 or not parts[0] or not parts[1]:
                raise ValueError(f"bridgetower tokenizer malformed string merge: {entry!r}")
            left, right = parts[0], parts[1]
        else:
            raise ValueError(f"bridgetower tokenizer invalid merge entry: {entry!r}")
        for piece in (left, right, left + right):
            tid = vocab.get(piece)
            if tid is None or tid in special_ids:
                raise ValueError(f"bridgetower tokenizer merge piece outside ordinary vocab: {piece!r}")
        pair = (left, right)
        if pair in seen_merges:
            raise ValueError(f"bridgetower tokenizer duplicate BPE merge: {pair!r}")
        seen_merges.add(pair)

    return raw_bytes
