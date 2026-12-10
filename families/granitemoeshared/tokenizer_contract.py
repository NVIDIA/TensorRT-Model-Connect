# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the ByteLevel BPE subset supported by the native runtime."""

from pathlib import Path

from .config import parse_object


def _expect(obj, key, expected):
    if not isinstance(obj, dict) or key not in obj:
        raise ValueError(f"GraniteMoEShared tokenizer.json is missing {key}")
    actual = obj[key]
    if type(actual) is not type(expected) or actual != expected:
        raise ValueError(f"GraniteMoEShared tokenizer.json requires {key}={expected!r}")


def _valid_id(value, vocab_size):
    return type(value) is int and 0 <= value < vocab_size


def _validate_merges(merges, vocab):
    if not isinstance(merges, list):
        raise ValueError("GraniteMoEShared tokenizer.json needs a list of BPE merges")
    seen = set()
    for rule in merges:
        if (
            not isinstance(rule, list)
            or len(rule) != 2
            or not all(isinstance(part, str) and part in vocab for part in rule)
            or "".join(rule) not in vocab
        ):
            raise ValueError(f"Invalid GraniteMoEShared BPE merge: {rule!r}")
        pair = tuple(rule)
        if pair in seen:
            raise ValueError(f"Repeated GraniteMoEShared BPE merge: {pair!r}")
        seen.add(pair)


def _validate_added(tokens, vocab, reverse, vocab_size):
    if not isinstance(tokens, list):
        raise ValueError("GraniteMoEShared added_tokens must be an array")
    largest_added = -1
    base_count = len(vocab)
    seen = set()
    for entry in tokens:
        if not isinstance(entry, dict):
            raise ValueError("GraniteMoEShared added token must be an object")
        text, index = entry.get("content"), entry.get("id")
        if not isinstance(text, str) or not text or text in seen:
            raise ValueError("GraniteMoEShared added token content is empty or repeated")
        for flag in ("lstrip", "rstrip", "single_word", "normalized"):
            _expect(entry, flag, False)
        if type(entry.get("special")) is not bool:
            raise ValueError("GraniteMoEShared added token needs a boolean special flag")
        assigned = vocab.get(text, max(largest_added + 1, base_count))
        if (
            not _valid_id(index, vocab_size)
            or index != assigned
            or reverse.get(index, text) != text
        ):
            raise ValueError(f"GraniteMoEShared added token has an invalid id: {text!r}")
        reverse[index] = text
        largest_added = max(largest_added, index)
        seen.add(text)


def validate_tokenizer(path: Path, vocab_size: int) -> bytes:
    """Return the validated original bytes to be embedded in the bundle."""
    source = path.read_bytes()
    root = parse_object(source.decode("utf-8"), path.name)
    for field, expected in (
        ("version", "1.0"),
        ("truncation", None),
        ("padding", None),
        ("normalizer", None),
    ):
        _expect(root, field, expected)
    pre = root.get("pre_tokenizer")
    _expect(pre, "type", "Sequence")
    parts = pre.get("pretokenizers")
    if not isinstance(parts, list) or len(parts) != 2:
        raise ValueError("GraniteMoEShared requires Digits and ByteLevel pre-tokenizers")
    _expect(parts[0], "type", "Digits")
    _expect(parts[0], "individual_digits", True)
    _expect(parts[1], "type", "ByteLevel")
    _expect(parts[1], "add_prefix_space", False)
    _expect(parts[1], "use_regex", True)
    _expect(root.get("decoder"), "type", "ByteLevel")
    _expect(root, "post_processor", None)

    model = root.get("model")
    for key, expected in (
        ("type", "BPE"),
        ("byte_fallback", False),
        ("ignore_merges", False),
        ("fuse_unk", False),
        ("unk_token", None),
        ("continuing_subword_prefix", None),
        ("end_of_word_suffix", None),
    ):
        _expect(model, key, expected)
    dropout = model.get("dropout")
    if dropout is not None and (type(dropout) not in (int, float) or dropout != 0):
        raise ValueError("GraniteMoEShared tokenizer.json requires deterministic BPE")
    vocab = model.get("vocab")
    if not isinstance(vocab, dict) or not vocab:
        raise ValueError("GraniteMoEShared BPE vocabulary must be a nonempty object")
    reverse = {}
    for text, index in vocab.items():
        if not text or not _valid_id(index, vocab_size) or index in reverse:
            raise ValueError(f"Invalid GraniteMoEShared BPE vocabulary entry: {text!r}")
        reverse[index] = text
    if len(reverse) > vocab_size or any(index >= len(reverse) for index in reverse):
        raise ValueError("GraniteMoEShared requires contiguous base tokenizer IDs")
    _validate_merges(model.get("merges"), vocab)
    _validate_added(root.get("added_tokens"), vocab, reverse, vocab_size)
    return source
