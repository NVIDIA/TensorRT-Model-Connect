# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic document QA inputs with rendered images and normalized [0, 1000] OCR word boxes for UDOP."""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

CASES = (
    ("udop-invoice-total", "Question answering. What is the total?", ["Invoice", "Total", "420", "USD"]),
    ("udop-city", "Question answering. Which city is listed?", ["Branch", "Office", "Austin", "Texas"]),
    ("udop-year", "Question answering. What year is shown?", ["Annual", "Report", "2026", "Final"]),
    ("udop-author", "Question answering. Who wrote the memo?", ["Author", "Elena", "Vance", "Lead"]),
    ("udop-code", "Question answering. What is the order code?", ["Order", "Code", "NX74", "Ready"]),
    ("udop-department", "Question answering. Which department issued this?", ["Dept", "Robotics", "Lab", "Unit"]),
    ("udop-status", "Question answering. What is the status?", ["Review", "Status", "Approved", "Today"]),
    ("udop-project", "Question answering. What is the project name?", ["Project", "Helios", "Phase", "Two"]),
)


def _render_document(words: list[str]) -> tuple[bytes, list[list]]:
    from PIL import Image, ImageDraw, ImageFont

    with Image.new("RGB", (512, 224), "white") as image:
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default(size=26)
        x, y = 24, 70
        entries: list[list] = []
        for word in words:
            box = draw.textbbox((x, y), word, font=font)
            draw.text((x, y), word, font=font, fill="black")
            entries.append([
                word,
                [
                    int(box[0] * 1000 // image.width),
                    int(box[1] * 1000 // image.height),
                    int(box[2] * 1000 // image.width),
                    int(box[3] * 1000 // image.height),
                ],
            ])
            x = box[2] + 14
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return buf.getvalue(), entries


def records(count: int) -> list[dict]:
    result = []
    for sample_id, prompt, words in CASES[:count]:
        png_bytes, entries = _render_document(list(words))
        result.append({
            "id": sample_id,
            "request": {
                "image_path": {"$file": {"suffix": ".png", "b64": base64.b64encode(png_bytes).decode()}},
                "prompt": prompt,
                "ocr_words_json": json.dumps(entries),
                "max_new_tokens": 16,
            },
        })
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(records(parser.parse_args().count)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
