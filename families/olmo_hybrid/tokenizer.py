# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the Olmo Hybrid tokenizer subset implemented by the native runtime."""

from __future__ import annotations

import json
from pathlib import Path

from tokenizers import Tokenizer

from .config import read_json


_WORD_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| "
    r"?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def _require(obj: dict, **fields) -> None:
    for key, expected in fields.items():
        if key not in obj or type(obj[key]) is not type(expected) or obj[key] != expected:
            raise ValueError(f"Olmo Hybrid tokenizer.json has unsupported {key!r}")


def _object(parent: dict, key: str) -> dict:
    value = parent.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"Olmo Hybrid tokenizer.json {key!r} must be an object")
    return value


def byte_tokens() -> set[str]:
    tokens = set()
    extra = 256
    for value in range(256):
        if 33 <= value <= 126 or 161 <= value <= 172 or 174 <= value <= 255:
            tokens.add(chr(value))
        else:
            tokens.add(chr(extra))
            extra += 1
    return tokens


def _check_bpe(model: dict, vocab_size: int) -> dict[str, int]:
    _require(
        model, type="BPE", byte_fallback=False, fuse_unk=False, unk_token=None,
        ignore_merges=False, continuing_subword_prefix="", end_of_word_suffix="",
    )
    dropout = model.get("dropout")
    if dropout is not None and (type(dropout) not in (int, float) or dropout != 0):
        raise ValueError("Olmo Hybrid tokenizer.json requires deterministic BPE")
    vocab = _object(model, "vocab")
    if any(type(i) is not int or not 0 <= i < vocab_size for i in vocab.values()):
        raise ValueError("Olmo Hybrid tokenizer.json has an out-of-range BPE token ID")
    if len(set(vocab.values())) != len(vocab) or not byte_tokens() <= vocab.keys():
        raise ValueError("Olmo Hybrid tokenizer.json BPE IDs must be unique and include all byte tokens")
    merges = model.get("merges")
    if not isinstance(merges, list) or len(merges) >= 2**31:
        raise ValueError("Olmo Hybrid tokenizer.json has an invalid merge list")
    seen = set()
    for entry in merges:
        if not isinstance(entry, list) or len(entry) != 2 or any(type(token) is not str for token in entry):
            raise ValueError("Olmo Hybrid tokenizer.json merges must be string pairs")
        left, right = entry
        if (left, right) in seen or any(token not in vocab for token in (left, right, left + right)):
            raise ValueError("Olmo Hybrid tokenizer.json has a duplicate or invalid BPE merge")
        seen.add((left, right))
    return vocab


def _check_added(data: dict, vocab: dict[str, int], vocab_size: int) -> None:
    added = data.get("added_tokens")
    if not isinstance(added, list):
        raise ValueError("Olmo Hybrid tokenizer.json added_tokens must be a list")
    next_id = len(vocab)
    assignments = set(vocab.values())
    seen = set()
    for token in added:
        if not isinstance(token, dict):
            raise ValueError("Olmo Hybrid tokenizer.json added token must be an object")
        _require(token, lstrip=False, rstrip=False, single_word=False, normalized=False)
        content, token_id = token.get("content"), token.get("id")
        if type(content) is not str or not content or content in seen:
            raise ValueError("Olmo Hybrid tokenizer.json repeats or has an empty added token")
        if type(token.get("special")) is not bool or type(token_id) is not int:
            raise ValueError("Olmo Hybrid tokenizer.json has invalid added token fields")
        if token_id != vocab.get(content, next_id) or not 0 <= token_id < vocab_size:
            raise ValueError("Olmo Hybrid tokenizer.json has an invalid added token ID")
        if content not in vocab and token_id in assignments:
            raise ValueError("Olmo Hybrid tokenizer.json added token ID collides with a BPE token")
        seen.add(content)
        assignments.add(token_id)
        next_id = max(next_id, token_id + 1)


def validated_tokenizer(path: Path, vocab_size: int, eos_id: int) -> tuple[bytes, int]:
    data = read_json(path)
    _require(
        data, version="1.0", padding=None, truncation=None, normalizer=None, post_processor=None,
    )
    pre = _object(data, "pre_tokenizer")
    _require(pre, type="Sequence")
    steps = pre.get("pretokenizers")
    if not isinstance(steps, list) or len(steps) != 2 or any(not isinstance(x, dict) for x in steps):
        raise ValueError("Olmo Hybrid tokenizer.json requires Split followed by ByteLevel")
    _require(steps[0], type="Split", behavior="Removed", invert=True, pattern={"Regex": _WORD_REGEX})
    _require(steps[1], type="ByteLevel", add_prefix_space=False, use_regex=False)
    _require(_object(data, "decoder"), type="ByteLevel")
    vocab = _check_bpe(_object(data, "model"), vocab_size)
    _check_added(data, vocab, vocab_size)
    serialized = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    vocabulary = set(Tokenizer.from_str(serialized).get_vocab().values())
    count = len(vocabulary)
    if not vocabulary or min(vocabulary) != 0 or max(vocabulary) != count - 1 or count > vocab_size:
        raise ValueError("Olmo Hybrid tokenizer IDs must be a contiguous prefix of the embedding rows")
    if not any(token["id"] == eos_id and token["special"] for token in data["added_tokens"]):
        raise ValueError("Olmo Hybrid EOS must be a special token in tokenizer.json")
    return serialized.encode("utf-8"), count
