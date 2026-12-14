# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the Qwen3 tokenizer.json layout understood by the native runtime."""

# Qwen3 pre-tokenizer Split regex (Qwen/Qwen3-Embedding-0.6B, Apache-2.0; see NOTICE).
_SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_EOS = "<|endoftext|>"
_VOCABULARY = 151669


def _object(value, key):
    if not isinstance(value, dict):
        raise ValueError(f"invalid ACE-Step 1.5 tokenizer {key}")
    return value


def _sequence(value, field):
    value = _object(value, field)
    if value.get("type") != "Sequence":
        raise ValueError(f"invalid ACE-Step 1.5 tokenizer {field}")
    return value


def _is_byte_level(value) -> bool:
    return (
        isinstance(value, dict)
        and value.get("type") == "ByteLevel"
        and value.get("add_prefix_space") is False
        and value.get("trim_offsets") is False
        and value.get("use_regex") is False
    )


def _matches_template_ops(actual, expected) -> bool:
    if not isinstance(actual, list) or len(actual) != len(expected):
        return False
    for item, target in zip(actual, expected):
        if not isinstance(item, dict) or item.keys() != target.keys():
            return False
        (key,) = target.keys()
        op = item[key]
        want = target[key]
        if (
            not isinstance(op, dict)
            or op.keys() != want.keys()
            or op["id"] != want["id"]
            or type(op["type_id"]) is not int
            or op["type_id"] != want["type_id"]
        ):
            return False
    return True


def validate_layout(layout):
    layout = _object(layout, "root")
    if (
        layout.get("version") != "1.0"
        or layout.get("normalizer") != {"type": "NFC"}
        or layout.get("truncation") is not None
        or layout.get("padding") is not None
    ):
        raise ValueError("invalid ACE-Step 1.5 tokenizer version, normalization, or padding")
    post = _sequence(layout.get("post_processor"), "post_processor").get("processors")
    if not isinstance(post, list) or len(post) != 2:
        raise ValueError("invalid ACE-Step 1.5 tokenizer post_processor")
    first, template = (_object(item, "post_processor") for item in post)
    tokens = _object(template.get("special_tokens"), "special_tokens")
    eos = _object(tokens.get(_EOS), "end-of-text token")
    eos_ids = eos.get("ids")
    if (
        not _is_byte_level(first)
        or template.get("type") != "TemplateProcessing"
        or not _matches_template_ops(
            template.get("single"),
            [
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": _EOS, "type_id": 0}},
            ],
        )
        or not _matches_template_ops(
            template.get("pair"),
            [
                {"Sequence": {"id": "A", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 0}},
                {"SpecialToken": {"id": _EOS, "type_id": 0}},
            ],
        )
        or not isinstance(eos_ids, list)
        or len(eos_ids) != 1
        or type(eos_ids[0]) is not int
        or not 0 <= eos_ids[0] < _VOCABULARY
        or eos != {"id": _EOS, "ids": eos_ids, "tokens": [_EOS]}
    ):
        raise ValueError("invalid ACE-Step 1.5 tokenizer template")
    eos_id = eos_ids[0]

    pre = _sequence(layout.get("pre_tokenizer"), "pre_tokenizer").get("pretokenizers")
    if not isinstance(pre, list) or len(pre) != 2:
        raise ValueError("invalid ACE-Step 1.5 tokenizer pre_tokenizer")
    split, byte = (_object(item, "pre_tokenizer") for item in pre)
    if (
        split.get("type") != "Split"
        or split.get("pattern") != {"Regex": _SPLIT}
        or split.get("behavior") != "Isolated"
        or split.get("invert") is not False
        or not _is_byte_level(byte)
    ):
        raise ValueError("invalid ACE-Step 1.5 tokenizer Split or ByteLevel settings")
    if not _is_byte_level(layout.get("decoder")):
        raise ValueError("invalid ACE-Step 1.5 tokenizer decoder")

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
        raise ValueError("invalid ACE-Step 1.5 tokenizer BPE options")
    _validate_tables(model, layout.get("added_tokens", []), eos_id)


def _validate_tables(model, added, eos_id: int):
    vocab = _object(model.get("vocab"), "vocabulary")
    if (
        len(vocab) > _VOCABULARY
        or any(type(i) is not int for i in vocab.values())
        or set(vocab.values()) != set(range(len(vocab)))
    ):
        raise ValueError("invalid ACE-Step 1.5 tokenizer vocabulary IDs")
    preserved_bytes = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    raw_symbols = {chr(value) for value in preserved_bytes}
    raw_symbols.update(chr(256 + i) for i in range(256 - len(preserved_bytes)))
    if not raw_symbols.issubset(vocab):
        raise ValueError("missing ACE-Step 1.5 tokenizer ByteLevel symbol")

    merges = model.get("merges")
    if not isinstance(merges, list):
        raise ValueError("invalid ACE-Step 1.5 tokenizer BPE merges")
    strings = bool(merges and isinstance(merges[0], str))
    seen = set()
    for entry in merges:
        if strings and isinstance(entry, str):
            if entry.startswith("#version"):
                continue
            entry = entry.split(" ")
        elif strings or not isinstance(entry, list):
            raise ValueError("invalid ACE-Step 1.5 tokenizer merge format")
        if len(entry) != 2 or any(not isinstance(part, str) for part in entry):
            raise ValueError("invalid ACE-Step 1.5 tokenizer merge pair")
        first, second = entry
        pair = first, second
        if pair in seen or first not in vocab or second not in vocab or first + second not in vocab:
            raise ValueError("invalid ACE-Step 1.5 tokenizer merge table")
        seen.add(pair)

    if not isinstance(added, list):
        raise ValueError("invalid ACE-Step 1.5 tokenizer added_tokens")
    next_id = len(vocab)
    seen.clear()
    eos_special = False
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
                token.get(key) is not False
                for key in ("lstrip", "rstrip", "single_word", "normalized")
            )
            or type(token.get("special")) is not bool
            or index != vocab.get(content, next_id)
        ):
            raise ValueError("invalid ACE-Step 1.5 tokenizer added token")
        if content == _EOS:
            if index != eos_id or token["special"] is not True:
                raise ValueError("invalid ACE-Step 1.5 end-of-text added token")
            eos_special = True
        seen.add(content)
        if content not in vocab:
            next_id += 1
    if not eos_special:
        raise ValueError("missing ACE-Step 1.5 special end-of-text added token")
