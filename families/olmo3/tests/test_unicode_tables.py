# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate the native tokenizer tables from an unpacked Unicode 16.0.0 UCD."""

from pathlib import Path
import re
import sys


_HEADER = Path(__file__).resolve().parents[1] / "runtime" / "unicode_tables.h"
_CONTRACTION_LETTERS = set(map(ord, "strevmld"))


def _ranges(unicode_data: str) -> dict[str, list[tuple[int, int]]]:
    groups = {"L": [], "N": []}
    first = None
    for line in unicode_data.splitlines():
        code, name, category, *_ = line.split(";")
        point = int(code, 16)
        if name.endswith(", First>"):
            first = point
            continue
        start = point
        if name.endswith(", Last>"):
            if first is None:
                raise ValueError("UnicodeData Last without First")
            start, first = first, None
        group = groups.get(category[0])
        if group is not None:
            if group and group[-1][1] + 1 == start:
                group[-1] = (group[-1][0], point)
            else:
                group.append((start, point))
    if first is not None:
        raise ValueError("UnicodeData First without Last")
    return groups


def _folds(case_folding: str) -> list[tuple[int, int]]:
    if not case_folding.startswith("# CaseFolding-16.0.0.txt"):
        raise ValueError("Expected Unicode 16.0.0 CaseFolding.txt")
    pairs = []
    for line in case_folding.splitlines():
        fields = line.partition("#")[0].strip()
        if not fields:
            continue
        source, status, target, _ = (part.strip() for part in fields.split(";"))
        if status in {"C", "S"} and int(target, 16) in _CONTRACTION_LETTERS:
            pairs.append((int(source, 16), int(target, 16)))
    return pairs


def generate(directory: Path) -> str:
    values = _ranges((directory / "UnicodeData.txt").read_text(encoding="utf-8"))
    folds = _folds((directory / "CaseFolding.txt").read_text(encoding="utf-8"))

    def array(typename, name, pairs):
        entries = "".join(f"    {{0x{left:X}, 0x{right:X}}},\n" for left, right in pairs)
        return f"inline constexpr {typename} {name}[] = {{\n{entries}}};\n"

    spdx = Path(__file__).read_text(encoding="utf-8").splitlines()[:2]
    header = "/*\n" + "".join(f" * {line.removeprefix('# ')}\n" for line in spdx) + " */\n\n"
    return (
        header
        + """#pragma once

// Generated from Unicode 16.0.0 UnicodeData.txt and CaseFolding.txt.
// Regeneration and license details are in the Olmo 3 README.

namespace trtmc::olmo3 {

struct CodePointRange {
    char32_t lo;
    char32_t hi;
};

struct ContractionFold {
    char32_t source;
    char32_t target;
};

"""
        + array("CodePointRange", "kLetterRanges", values["L"])
        + "\n"
        + array("CodePointRange", "kNumberRanges", values["N"])
        + "\n"
        + array("ContractionFold", "kContractionFolds", folds)
        + "\n} // namespace trtmc::olmo3\n"
    )


def test_unicode_ranges_and_simple_folds(tmp_path):
    characters = "0041;A;Lu\n0042;B;Lu\n0030;ZERO;Nd\n3400;<CJK, First>;Lo\n4DBF;<CJK, Last>;Lo"
    assert _ranges(characters) == {"L": [(0x41, 0x42), (0x3400, 0x4DBF)], "N": [(0x30, 0x30)]}
    casefold = "# CaseFolding-16.0.0.txt\n017F; C; 0073;\nFB06; F; 0073 0074;\n"
    assert _folds(casefold) == [(0x17F, ord("s"))]
    (tmp_path / "UnicodeData.txt").write_text(characters, encoding="utf-8")
    (tmp_path / "CaseFolding.txt").write_text(casefold, encoding="utf-8")
    generated = generate(tmp_path)
    assert "kLetterRanges[] = {\n    {0x41, 0x42},\n    {0x3400, 0x4DBF},\n};" in generated
    assert "kNumberRanges[] = {\n    {0x30, 0x30},\n};" in generated
    assert "kContractionFolds[] = {\n    {0x17F, 0x73},\n};" in generated
    table = _HEADER.read_text(encoding="utf-8")
    pairs = re.findall(r"\{0x([0-9A-F]+), 0x([0-9A-F]+)\}", table.split("kContractionFolds", 1)[1])
    expected = [(ord(letter.upper()), ord(letter)) for letter in "delmrstv"]
    expected.append((0x17F, ord("s")))
    assert [(int(src, 16), int(dst, 16)) for src, dst in pairs] == expected


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(generate(Path(sys.argv[1])), encoding="utf-8")
