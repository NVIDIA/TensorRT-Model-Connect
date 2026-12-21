# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test pictures drawn from geometric primitives at test time (no fonts, no stored media).

A record fixture names its pictures; `stage_record` writes the record and the pictures it names
into one directory, where the native CLI and the reference both read them.
"""

import json
from pathlib import Path


def _shapes(path):
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (640, 480), "white")
    draw = ImageDraw.Draw(image)
    draw.ellipse((60, 140, 260, 340), fill=(220, 30, 30))
    draw.rectangle((360, 160, 540, 340), fill=(30, 60, 220))
    draw.line((0, 420, 640, 420), fill=(0, 0, 0), width=6)
    image.save(path)


def _tiles(path):
    """1600 x 1200: over the release's 1 MP cap and the processor's single-tile budget."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (1600, 1200), (240, 240, 240))
    draw = ImageDraw.Draw(image)
    colors = [(200, 40, 40), (40, 160, 60), (40, 70, 200), (230, 200, 40)]
    for row in range(3):
        for column in range(4):
            x, y = 40 + column * 390, 40 + row * 385
            draw.rectangle((x, y, x + 330, y + 320), fill=colors[(row + column) % 4])
    draw.ellipse((700, 500, 900, 700), fill=(255, 255, 255), outline=(0, 0, 0), width=8)
    image.save(path)


PICTURES = {"shapes.png": _shapes, "tiles.png": _tiles}


def stage_record(fixture: Path, directory: Path) -> Path:
    """Copy a record fixture into `directory` and draw the pictures it names next to it."""
    record = json.loads(fixture.read_text(encoding="utf-8"))
    directory.mkdir(parents=True, exist_ok=True)
    for name in record.get("images", []):
        if name not in PICTURES:
            raise ValueError(f"{fixture.name} names an unknown test picture {name!r}")
        PICTURES[name](directory / name)
    staged = directory / fixture.name
    staged.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return staged
