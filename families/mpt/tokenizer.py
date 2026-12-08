# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the tokenizer dialect understood by the native MPT runtime."""

from pathlib import Path

from .config import parse_json, require


def byte_symbols():
    extra = 256
    for value in range(256):
        if 33 <= value <= 126 or 161 <= value <= 172 or 174 <= value <= 255:
            yield value, chr(value)
        else:
            yield value, chr(extra)
            extra += 1


def _validate_base(model, vocabulary):
    for key, value in {
        "type": "BPE",
        "byte_fallback": False,
        "unk_token": None,
        "fuse_unk": False,
        "continuing_subword_prefix": None,
        "end_of_word_suffix": None,
    }.items():
        require(model, key, value)
    if "ignore_merges" in model:
        require(model, "ignore_merges", False)
    dropout = model.get("dropout")
    if dropout is not None and not (type(dropout) in (int, float) and dropout == 0):
        raise ValueError("MPT requires deterministic BPE")

    vocab = model.get("vocab")
    if not isinstance(vocab, dict) or not 0 < len(vocab) <= vocabulary:
        raise ValueError("MPT requires a nonempty BPE vocabulary within the embedding rows")
    if any(not token or type(value) is not int for token, value in vocab.items()):
        raise ValueError("MPT vocabulary entries require nonempty strings and integer IDs")
    if set(vocab.values()) != set(range(len(vocab))):
        raise ValueError("MPT base vocabulary IDs must be contiguous")
    for value, symbol in byte_symbols():
        if value <= 0xF4 and value not in (0xC0, 0xC1) and symbol not in vocab:
            raise ValueError("MPT base vocabulary lacks a UTF-8 ByteLevel symbol")

    merges = model.get("merges")
    if not isinstance(merges, list):
        raise ValueError("MPT merges must be an array")
    string_rules = bool(merges) and isinstance(merges[0], str)
    seen = set()
    for merge in merges:
        parts = merge.split(" ") if string_rules and isinstance(merge, str) else merge
        if (
            not isinstance(parts, list)
            or len(parts) != 2
            or (string_rules and not isinstance(merge, str))
            or any(not isinstance(part, str) or part not in vocab for part in parts)
            or "".join(parts) not in vocab
            or tuple(parts) in seen
        ):
            raise ValueError("MPT merges must use one format and unique in-vocabulary pairs")
        seen.add(tuple(parts))
    return vocab


def _validate_added(tokens, vocab, vocabulary, normalize):
    if not isinstance(tokens, list):
        raise ValueError("MPT added_tokens must be an array")
    used = set()
    next_id = len(vocab)
    for token in tokens:
        for key in ("lstrip", "rstrip", "single_word"):
            require(token, key, False)
        content = token.get("content")
        if not isinstance(content, str) or not content or content in used:
            raise ValueError("MPT added token content must be nonempty and unique")
        used.add(content)
        for key in ("normalized", "special"):
            if type(token.get(key)) is not bool:
                raise ValueError(f"MPT added token {key} must be a boolean")
        if token["normalized"] and normalize(content) != content:
            raise ValueError("MPT normalized added token content must already be NFC")
        expected = vocab.get(content, next_id)
        ident = token.get("id")
        if type(ident) is not int or ident != expected or ident >= vocabulary:
            raise ValueError("MPT added token ID must match its vocabulary assignment")
        if ident == next_id:
            next_id += 1


def load_tokenizer(path: Path, vocabulary: int) -> bytes:
    from tokenizers import Tokenizer
    from tokenizers.normalizers import NFC

    raw = path.read_bytes()
    text = raw.decode("utf-8")
    metadata = parse_json(text, path.name)
    for key, value in (("version", "1.0"), ("truncation", None), ("padding", None)):
        require(metadata, key, value)
    for key, kind in {
        "normalizer": "NFC",
        "pre_tokenizer": "ByteLevel",
        "post_processor": "ByteLevel",
        "decoder": "ByteLevel",
    }.items():
        require(metadata.get(key), "type", kind)
    require(metadata["pre_tokenizer"], "add_prefix_space", False)
    require(metadata["pre_tokenizer"], "use_regex", True)
    vocab = _validate_base(metadata.get("model"), vocabulary)
    _validate_added(metadata.get("added_tokens"), vocab, vocabulary, NFC().normalize_str)
    Tokenizer.from_str(text)
    return raw
