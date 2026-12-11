# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bundle the provider's character data for a Python-free prompt runtime."""

import html
from html.entities import html5

from ftfy import fixes
from ftfy.badness import BADNESS_RE
from ftfy.chardata import CONTROL_CHARS, HTML_ENTITIES, LIGATURES, WIDTH_MAP


def _icu_pattern(pattern: str) -> str:
    # ICU's comment mode discards spaces inside character classes, unlike Python's.
    result = []
    in_class = escaped = comment = False
    for char in pattern:
        if comment:
            comment = char != "\n"
            continue
        if escaped:
            if not in_class and char in ("w", "s"):
                result[-1] = {"w": r"[\p{L}\p{N}_]", "s": r"[\p{White_Space}\u001c-\u001f]"}[char]
            else:
                result.append(char)
            escaped = False
            continue
        if char == "\\":
            result.append(char)
            escaped = True
        elif char == "[":
            result.append("\\[" if in_class else char)
            in_class = True
        elif char == "]":
            result.append(char)
            in_class = False
        elif not in_class and char == "#":
            comment = True
        elif in_class or not char.isspace():
            result.append(char)
    return "".join(result)


def prompt_tables() -> dict:
    candidates = (
        set(CONTROL_CHARS)
        | set(LIGATURES)
        | set(WIDTH_MAP)
        | set(range(0x80, 0xA0))
        | set(range(0x2018, 0x2020))
        | {0x02BC, 0x0D, 0x2028, 0x2029}
    )
    character_fixes = {}
    for codepoint in sorted(candidates):
        before = chr(codepoint)
        after = fixes.fix_c1_controls(before)
        after = fixes.fix_latin_ligatures(after)
        after = fixes.fix_character_width(after)
        after = fixes.uncurl_quotes(after)
        after = fixes.fix_line_breaks(after)
        after = fixes.remove_control_chars(after)
        if after != before:
            character_fixes[str(codepoint)] = after
    return {
        "characters": character_fixes,
        "ftfy_entities": HTML_ENTITIES,
        "html_entities": html5,
        "numeric_controls": [html.unescape(f"&#{i};") for i in range(160)],
        "encoding_badness": _icu_pattern(BADNESS_RE.pattern),
    }
