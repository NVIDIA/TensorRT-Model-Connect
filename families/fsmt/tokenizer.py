# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Package the FSMT vocabulary, merge ranks and Moses language data."""

import re

from .config import Config, read_object, require


SPECIAL = ["<s>", "<pad>", "</s>", "<unk>"]


def load_vocabulary(path, size):
    data = read_object(path)
    if len(data) != size:
        raise ValueError(f"Unexpected {path.name} vocabulary size")
    tokens = [""] * size
    for token, index in data.items():
        if not token or "\0" in token or type(index) is not int or not 0 <= index < size or tokens[index]:
            raise ValueError(f"Invalid entry in {path.name}: {token!r}")
        if len(token.encode("utf-8")) > 4096:
            raise ValueError(f"Token in {path.name} exceeds 4096 bytes")
        tokens[index] = token
    if tokens[: len(SPECIAL)] != SPECIAL:
        raise ValueError(f"Invalid special-token IDs in {path.name}")
    return tokens


def read_merges(path):
    text = path.read_text(encoding="utf-8")
    if not text.endswith("\n") or "\0" in text or len(text) > 2_000_000:
        raise ValueError("Invalid FSMT merge file size or final newline")
    merges = [tuple(row.split()) for row in text.splitlines()]
    if any(len(pair) != 2 or any(len(symbol.encode("utf-8")) > 4096 for symbol in pair) for pair in merges) or len(set(merges)) != len(merges) or len(merges) > 100_000:
        raise ValueError("Invalid or duplicate FSMT merge pair")
    return merges


def _rules(entries):
    def replacement(value):
        return re.sub(r"\\(?:g<(\d+)>|(\d+))", lambda m: "$" + (m[1] or m[2]), value)

    return [
        (pattern if isinstance(pattern, str) else pattern.pattern, replacement(output))
        for pattern, output in entries
    ]


def _moses_tables():
    from sacremoses import MosesDetokenizer, MosesPunctNormalizer, MosesTokenizer

    from sacremoses.util import CJKChars

    normalize = MosesPunctNormalizer(lang="en")
    source = MosesTokenizer(lang="en")
    target = MosesDetokenizer(lang="de")
    return {
        "normalize": _rules([*normalize.REPLACE_UNICODE_PUNCTUATION, *normalize.substitutions]),
        "split": _rules([
            source.DEDUPLICATE_SPACE, source.ASCII_JUNK, source.PAD_NOT_ISALNUM,
            source.AGGRESSIVE_HYPHEN_SPLIT,
        ]),
        "apostrophe": _rules([
            source.COMMA_SEPARATE_1, source.COMMA_SEPARATE_2, source.COMMA_SEPARATE_3,
            *source.ENGLISH_SPECIFIC_APOSTROPHE,
        ]),
        "escape": _rules([source.TRAILING_DOT_APOSTROPHE, *source.MOSES_ESCAPE_XML_REGEXES]),
        "unescape": _rules([target.AGGRESSIVE_HYPHEN_SPLIT, *target.MOSES_UNESCAPE_XML_REGEXES]),
        "dots": _rules([
            (source.REPLACE_DOT_WITH_LITERALSTRING_1[0], r" DOTMULTI\1"),
            (source.REPLACE_DOT_WITH_LITERALSTRING_2[0], r"DOTDOTMULTI \1"),
            source.REPLACE_DOT_WITH_LITERALSTRING_3,
        ]),
        "cjk": CJKChars().ranges,
        "alpha": source.IsAlpha,
        "lower": source.IsLower,
        "prefixes": source.NONBREAKING_PREFIXES,
        "numeric_prefixes": source.NUMERIC_ONLY_PREFIXES,
        "currency": target.IS_CURRENCY_SYMBOL.pattern,
        "punctuation": target.IS_PUNCT.pattern,
        "quotes": target.IS_OPEN_QUOTE.pattern,
    }


def tokenizer_config(directory, config: Config):
    settings = read_object(directory / "tokenizer_config.json")
    require(settings, "langs", ["en", "de"], ["en", "de"])
    require(settings, "do_lower_case", False, False)
    source = load_vocabulary(directory / "vocab-src.json", config.source_vocab)
    target = load_vocabulary(directory / "vocab-tgt.json", config.target_vocab)
    return {
        "source": source,
        "target": target,
        "merges": read_merges(directory / "merges.txt"),
        "moses": _moses_tables(),
    }
