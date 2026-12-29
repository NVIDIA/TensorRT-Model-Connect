# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the Dory2.0 Tekken ByteLevel BPE tokenizer subset implemented by the native runtime."""

from __future__ import annotations

import json
from pathlib import Path

from tokenizers import Tokenizer

from .config import read_json


TEKKEN_REGEX = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
    r"\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def _require(obj: dict, **fields) -> None:
    for key, expected in fields.items():
        if key not in obj or type(obj[key]) is not type(expected) or obj[key] != expected:
            raise ValueError(f"Dory2 tokenizer.json has unsupported {key!r}")


def _object(parent: dict, key: str) -> dict:
    value = parent.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"Dory2 tokenizer.json {key!r} must be an object")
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
        model,
        type="BPE",
        dropout=None,
        unk_token=None,
        continuing_subword_prefix=None,
        end_of_word_suffix=None,
        fuse_unk=False,
        byte_fallback=False,
        ignore_merges=True,
    )
    vocab = _object(model, "vocab")
    if not vocab or any(type(i) is not int or not 0 <= i < vocab_size for i in vocab.values()):
        raise ValueError("Dory2 tokenizer.json has an empty or out-of-range BPE vocab")
    if len(set(vocab.values())) != len(vocab) or not byte_tokens() <= vocab.keys():
        raise ValueError("Dory2 tokenizer.json BPE IDs must be unique and include all 256 byte symbols")
    merges = model.get("merges")
    if not isinstance(merges, list) or len(merges) >= 2**31:
        raise ValueError("Dory2 tokenizer.json has an invalid merge list")
    seen = set()
    for entry in merges:
        if isinstance(entry, str):
            parts = entry.split(" ")
            if len(parts) != 2 or not parts[0] or not parts[1]:
                raise ValueError("Dory2 tokenizer.json merge strings must be space-separated pairs")
            left, right = parts
        elif isinstance(entry, list) and len(entry) == 2 and all(type(tok) is str for tok in entry):
            left, right = entry
        else:
            raise ValueError("Dory2 tokenizer.json merges must be string pairs")
        if (left, right) in seen or any(tok not in vocab for tok in (left, right, left + right)):
            raise ValueError("Dory2 tokenizer.json has a duplicate or invalid BPE merge")
        seen.add((left, right))
    return vocab


def _check_added(data: dict, vocab: dict[str, int], vocab_size: int) -> None:
    added = data.get("added_tokens")
    if not isinstance(added, list):
        raise ValueError("Dory2 tokenizer.json added_tokens must be a list")
    seen = set()
    for token in added:
        if not isinstance(token, dict):
            raise ValueError("Dory2 tokenizer.json added token must be an object")
        _require(token, lstrip=False, rstrip=False, single_word=False, normalized=False)
        content, token_id = token.get("content"), token.get("id")
        if type(content) is not str or not content or content in seen:
            raise ValueError("Dory2 tokenizer.json repeats or has an empty added token")
        if type(token.get("special")) is not bool or type(token_id) is not int:
            raise ValueError("Dory2 tokenizer.json has invalid added token fields")
        if not 0 <= token_id < vocab_size or vocab.get(content) != token_id:
            raise ValueError("Dory2 tokenizer.json added token must match its vocab entry")
        seen.add(content)


def validated_tokenizer(path: Path, vocab_size: int, eos_ids: tuple[int, ...]) -> tuple[bytes, int]:
    data = read_json(path)
    _require(data, version="1.0", padding=None, truncation=None, normalizer=None)
    pre = _object(data, "pre_tokenizer")
    _require(pre, type="Sequence")
    steps = pre.get("pretokenizers")
    if not isinstance(steps, list) or len(steps) != 2 or any(not isinstance(x, dict) for x in steps):
        raise ValueError("Dory2 tokenizer.json requires Split followed by ByteLevel")
    _require(steps[0], type="Split", behavior="Isolated", invert=False, pattern={"Regex": TEKKEN_REGEX})
    _require(steps[1], type="ByteLevel", add_prefix_space=False, trim_offsets=True, use_regex=False)

    post = data.get("post_processor")
    if post is not None:
        if not isinstance(post, dict) or post.get("type") != "ByteLevel":
            raise ValueError("Dory2 tokenizer.json post_processor must be null or ByteLevel")
    _require(_object(data, "decoder"), type="ByteLevel")

    vocab = _check_bpe(_object(data, "model"), vocab_size)
    _check_added(data, vocab, vocab_size)

    serialized = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    vocabulary = set(Tokenizer.from_str(serialized).get_vocab().values())
    count = len(vocabulary)
    if not vocabulary or min(vocabulary) != 0 or max(vocabulary) != count - 1 or count > vocab_size:
        raise ValueError("Dory2 tokenizer IDs must be a contiguous prefix of the embedding rows")
    special_ids = {token["id"] for token in data["added_tokens"] if token["special"]}
    if not eos_ids or any(eos_id not in special_ids for eos_id in eos_ids):
        raise ValueError("Dory2 EOS token IDs must all be special tokens in tokenizer.json")
    return serialized.encode("utf-8"), count
