# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the layout understood by the family-owned native tokenizer."""

_SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_EOS = "<|endoftext|>"
_VOCABULARY = 151669


def _object(value, key):
    if not isinstance(value, dict):
        raise ValueError(f"invalid ACE-Step tokenizer {key}")
    return value


def _sequence(value, field):
    value = _object(value, field)
    if value.get("type") != "Sequence":
        raise ValueError(f"invalid ACE-Step tokenizer {field}")
    return value


def validate_layout(layout):
    layout = _object(layout, "root")
    if (
        layout.get("version") != "1.0"
        or layout.get("normalizer") != {"type": "NFC"}
        or layout.get("truncation") is not None
        or layout.get("padding") is not None
    ):
        raise ValueError("invalid ACE-Step tokenizer version, normalization, or padding")
    post = _sequence(layout.get("post_processor"), "post_processor").get("processors")
    if not isinstance(post, list) or len(post) != 2:
        raise ValueError("invalid ACE-Step tokenizer post_processor")
    first, template = (_object(item, "post_processor") for item in post)
    tokens = _object(template.get("special_tokens"), "special_tokens")
    eos = _object(tokens.get(_EOS), "end-of-text token")
    if (
        first.get("type") != "ByteLevel"
        or template.get("type") != "TemplateProcessing"
        or template.get("single")
        != [
            {"Sequence": {"id": "A", "type_id": 0}},
            {"SpecialToken": {"id": _EOS, "type_id": 0}},
        ]
        or eos.get("ids") != [151643]
    ):
        raise ValueError("invalid ACE-Step tokenizer template")

    pre = _sequence(layout.get("pre_tokenizer"), "pre_tokenizer").get("pretokenizers")
    if not isinstance(pre, list) or len(pre) != 2:
        raise ValueError("invalid ACE-Step tokenizer pre_tokenizer")
    split, byte = (_object(item, "pre_tokenizer") for item in pre)
    if (
        split.get("type") != "Split"
        or split.get("pattern") != {"Regex": _SPLIT}
        or split.get("behavior") != "Isolated"
        or (split.get("invert") is not None and split["invert"] is not False)
        or byte.get("type") != "ByteLevel"
        or byte.get("add_prefix_space") is not False
        or byte.get("use_regex") is not False
    ):
        raise ValueError("invalid ACE-Step tokenizer Split or ByteLevel settings")
    if _object(layout.get("decoder"), "decoder").get("type") != "ByteLevel":
        raise ValueError("invalid ACE-Step tokenizer decoder")

    model = _object(layout.get("model"), "BPE model")
    if (
        model.get("type") != "BPE"
        or any(
            model.get(key) is not None and model[key] is not False
            for key in ("byte_fallback", "ignore_merges", "fuse_unk")
        )
        or any(model.get(key) is not None for key in ("dropout", "unk_token"))
        or any(
            model.get(key) not in (None, "")
            for key in ("continuing_subword_prefix", "end_of_word_suffix")
        )
    ):
        raise ValueError("invalid ACE-Step tokenizer BPE options")
    _validate_tables(model, layout.get("added_tokens", []))


def _validate_tables(model, added):
    vocab = _object(model.get("vocab"), "vocabulary")
    if (
        len(vocab) > _VOCABULARY
        or any(type(i) is not int for i in vocab.values())
        or set(vocab.values()) != set(range(len(vocab)))
    ):
        raise ValueError("invalid ACE-Step tokenizer vocabulary IDs")
    preserved_bytes = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    raw_symbols = {chr(value) for value in preserved_bytes}
    raw_symbols.update(chr(256 + i) for i in range(256 - len(preserved_bytes)))
    if not raw_symbols.issubset(vocab):
        raise ValueError("missing ACE-Step tokenizer ByteLevel symbol")

    merges = model.get("merges")
    if not isinstance(merges, list):
        raise ValueError("invalid ACE-Step tokenizer BPE merges")
    strings = bool(merges and isinstance(merges[0], str))
    seen = set()
    for entry in merges:
        if strings and isinstance(entry, str):
            if entry.startswith("#version"):
                continue
            entry = entry.split(" ")
        elif strings or not isinstance(entry, list):
            raise ValueError("invalid ACE-Step tokenizer merge format")
        if len(entry) != 2 or any(not isinstance(part, str) for part in entry):
            raise ValueError("invalid ACE-Step tokenizer merge pair")
        first, second = entry
        pair = first, second
        if pair in seen or first not in vocab or second not in vocab or first + second not in vocab:
            raise ValueError("invalid ACE-Step tokenizer merge table")
        seen.add(pair)

    if not isinstance(added, list):
        raise ValueError("invalid ACE-Step tokenizer added_tokens")
    next_id = len(vocab)
    seen.clear()
    for record in added:
        token = _object(record, "added token")
        content, index = token.get("content"), token.get("id")
        if (
            not isinstance(content, str)
            or len(content) < 3
            or not (content.startswith("<") and content.endswith(">"))
            or content in seen
            or type(index) is not int
            or not 0 <= index < _VOCABULARY
            or any(
                token.get(key) is not None and token[key] is not False
                for key in ("lstrip", "rstrip", "single_word", "normalized")
            )
            or type(token.get("special", False)) is not bool
            or index != vocab.get(content, next_id)
        ):
            raise ValueError("invalid ACE-Step tokenizer added token")
        seen.add(content)
        if content not in vocab:
            next_id += 1
