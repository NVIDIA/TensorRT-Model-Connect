# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate C++ preprocessing and decoding goldens from Pillow 13 and numpy."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent


def pattern(height: int, width: int) -> np.ndarray:
    arr = np.empty((height, width, 3), dtype=np.uint8)
    for y in range(height):
        for x in range(width):
            for c in range(3):
                arr[y, x, c] = (y * 31 + x * 17 + c * 7 + (x * y) % 13) % 256
    return arr


def checksum(values: bytes) -> int:
    total = 0
    for b in values:
        total = (total * 1000003 + b) % (1 << 32)
    return total


def c_hex_bytes(data: bytes) -> str:
    return "".join(f"\\x{b:02x}" for b in data)


def main() -> None:
    shapes = [
        (32, 128, 32, 128, 3),
        (16, 40, 32, 128, 3),
        (45, 210, 32, 128, 3),
        (120, 60, 32, 128, 3),
        (32, 200, 32, 128, 3),
        (80, 128, 32, 128, 3),
        (1, 1, 4, 8, 3),
        (7, 513, 32, 128, 3),
        (45, 210, 32, 128, 2),
    ]

    lines = [
        "/*",
        " * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.",
        " * SPDX-License-Identifier: Apache-2.0",
        " */",
        "",
        "#pragma once",
        "",
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <vector>",
        "",
        "namespace mgp_str_goldens {",
        "",
        "struct ResizeCase {",
        "    int height;",
        "    int width;",
        "    int output_height;",
        "    int output_width;",
        "    int resample;",
        "    std::uint32_t checksum;",
        "    std::vector<std::uint8_t> values;",
        "};",
        "",
        "inline std::vector<ResizeCase> resize_cases() {",
        "    return {",
    ]
    for h, w, oh, ow, resample in shapes:
        pil_filter = Image.Resampling.BICUBIC if resample == 3 else Image.Resampling.BILINEAR
        resized = np.asarray(Image.fromarray(pattern(h, w), "RGB").resize((ow, oh), pil_filter))
        raw = resized.tobytes()
        csum = checksum(raw)
        keep_values = ", ".join(str(b) for b in raw) if len(raw) <= 256 else ""
        lines.append(f"        {{{h}, {w}, {oh}, {ow}, {resample}, {csum}U, {{{keep_values}}}}},")
    lines += [
        "    };",
        "}",
        "",
    ]

    scale = 1.0 / 255.0
    rescaled_f32 = (np.arange(256, dtype=np.float64) * scale).astype(np.float32)
    normed_f32 = (rescaled_f32 - np.float32(0.5)) / np.float32(0.5)

    def bits_array(name: str, arr: np.ndarray) -> list[str]:
        vals = [f"0x{struct.unpack('<I', struct.pack('<f', float(v)))[0]:08x}U" for v in arr]
        rows = ["    " + ", ".join(vals[i : i + 8]) + "," for i in range(0, 256, 8)]
        return [f"inline constexpr std::uint32_t {name}[256] = {{", *rows, "};", ""]

    lines += bits_array("rescaled_bits", rescaled_f32)
    lines += bits_array("normalized_bits", normed_f32)

    utf8_inputs = [
        b"HOUSE 2026",
        "café € 𝄞".encode("utf-8"),
        b"\x80",
        b"\xc0\xaf",
        b"\xe0\x80\x80",
        b"\xe2\x82",
        b"\xed\xa0\x80",
        b"\xf0\x80\x80\x80",
        b"\xf4\x90\x80\x80",
        b"A\xf0\x9f\x98B",
    ]
    lines += [
        "struct Utf8Case {",
        "    const char* bytes;",
        "    std::size_t size;",
        "    const char* expected;",
        "};",
        "",
        "inline constexpr Utf8Case utf8_cases[] = {",
    ]
    for raw in utf8_inputs:
        decoded = raw.decode("utf-8", errors="replace").encode("utf-8")
        lines.append(f'    {{"{c_hex_bytes(raw)}", {len(raw)}, "{c_hex_bytes(decoded)}"}},')
    lines += [
        "};",
        "",
        "} // namespace mgp_str_goldens",
        "",
    ]

    (HERE / "goldens.h").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
