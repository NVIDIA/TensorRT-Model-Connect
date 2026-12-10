# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regenerate the synthetic scene-text word images used by the MGP-STR E2E cases."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent

WORDS = {
    "word_house.png": ("HOUSE", 36, 10, "black", "white"),
    "word_ticket.png": ("TICKET", 36, 10, "black", "white"),
    "word_kingdom.png": ("KINGDOM", 34, 8, (32, 32, 32), (245, 245, 245)),
    "word_small.png": ("OPEN", 18, 4, "black", "white"),
}
TALL = {
    "word_tall.png": ("2026", 32, 110, 96),
}


def _render_word(text: str, size: int, margin: int, fill, background) -> Image.Image:
    font = ImageFont.load_default(size=size)
    left, top, right, bottom = font.getbbox(text)
    image = Image.new("RGB", (right - left + 2 * margin, bottom - top + 2 * margin), background)
    ImageDraw.Draw(image).text((margin - left, margin - top), text, fill=fill, font=font)
    return image


def main() -> None:
    for name, (text, size, margin, fill, background) in WORDS.items():
        _render_word(text, size, margin, fill, background).save(HERE / name)
    for name, (text, size, width, height) in TALL.items():
        rendered = _render_word(text, size, 6, "black", "white")
        canvas = Image.new("RGB", (width, height), "white")
        canvas.paste(rendered, ((width - rendered.width) // 2, (height - rendered.height) // 2))
        canvas.save(HERE / name)


if __name__ == "__main__":
    main()
