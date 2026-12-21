# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Materialize the host Unicode data used by unaccented BERT WordPiece."""

import unicodedata

SPECIAL_TOKENS = ("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "[EMPTY]")
SPACE, CONTROL, PUNCT, CASED, IGNORABLE = 1, 2, 4, 8, 16


def _properties(codepoint: int, char: str, category: str) -> int:
    if char in "\t\r\n":
        return SPACE
    if category.startswith("C") or char == "\ufffd":
        return CONTROL
    if char.isspace():
        return SPACE
    flags = 0
    if (
        33 <= codepoint <= 47
        or 58 <= codepoint <= 64
        or 91 <= codepoint <= 96
        or 123 <= codepoint <= 126
        or category.startswith("P")
    ):
        flags |= PUNCT
    # Ask Python's lowercase implementation about the left context for final
    # sigma. This includes case-ignorable characters outside the Mn category.
    if (char + "Σ").lower().endswith("ς"):
        flags |= CASED
    elif ("A" + char + "Σ").lower().endswith("ς"):
        flags |= IGNORABLE
    return flags


def unicode_normalizer() -> dict:
    ranges = []
    mappings = []
    for codepoint in range(0x110000):
        char = chr(codepoint)
        category = unicodedata.category(char)
        flags = _properties(codepoint, char, category)
        if flags:
            if ranges and ranges[-1][1] + 1 == codepoint and ranges[-1][2] == flags:
                ranges[-1][1] = codepoint
            else:
                ranges.append([codepoint, codepoint, flags])
        if flags == CONTROL:
            continue
        mapped = "".join(
            item
            for item in unicodedata.normalize("NFD", char.lower())
            if unicodedata.category(item) != "Mn"
        )
        if mapped != char:
            mappings.append([codepoint, mapped])
    return {"ranges": ranges, "mappings": mappings}
