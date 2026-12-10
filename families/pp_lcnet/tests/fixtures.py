# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Create the same readable document and its rotations for the CPU oracle and native tests."""

from PIL import Image, ImageDraw, ImageFont

ROTATIONS = {
    "upright": None,
    "clockwise": Image.Transpose.ROTATE_270,
    "upside-down": Image.Transpose.ROTATE_180,
    "counterclockwise": Image.Transpose.ROTATE_90,
}


def document_image(orientation):
    image = Image.new("RGB", (448, 576), (253, 251, 245))
    draw = ImageDraw.Draw(image)
    title = ImageFont.load_default(size=31)
    body = ImageFont.load_default(size=19)
    navy = (14, 34, 68)
    draw.text((28, 42), "Harbor Field Notes", font=title, fill=navy)
    draw.line((28, 89, 418, 89), fill=navy, width=3)
    lines = (
        "Survey of the northern pier",
        "Tuesday, 12 May 2026",
        "",
        "The tide was low at dawn.",
        "Two fishing boats entered",
        "the harbor before eight.",
        "",
        "First reading: clear sky.",
        "Second reading: light wind.",
        "Third reading: calm water.",
        "",
        "Please file this copy with",
        "the morning inspection log.",
        "",
        "End of field notes.",
    )
    for index, line in enumerate(lines):
        draw.text((29, 112 + 26 * index), line, font=body, fill=navy)
    draw.line((28, 526, 418, 526), fill=navy, width=2)
    draw.text((29, 536), "Harbor survey / page 1", font=body, fill=navy)
    rotation = ROTATIONS[orientation]
    return image if rotation is None else image.transpose(rotation)
