# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate original text documents for object-detection and layout validation."""

from PIL import Image, ImageDraw, ImageFont


def make_document(path, *, two_columns):
    size = (1000, 1300) if two_columns else (820, 1060)
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    title = ImageFont.load_default(size=45)
    subtitle = ImageFont.load_default(size=27)
    body = ImageFont.load_default(size=19)
    draw.text(
        (85, 70),
        "Orchard Field Notes" if two_columns else "Harbor Field Notes",
        font=title,
        fill="#17262a",
    )
    draw.text(
        (87, 145),
        "Observations and measurements from a morning survey",
        font=subtitle,
        fill="#17262a",
    )
    draw.line((85, 200, image.width - 85, 200), fill="#17262a", width=3)
    columns = (85, 520) if two_columns else (85,)
    for column, x in enumerate(columns):
        for section in range(3):
            y = 245 + section * (288 if two_columns else 233)
            draw.text(
                (x, y),
                f"{column * 3 + section + 1}. Survey observations",
                font=subtitle,
                fill="black",
            )
            lines = (
                "The team measured the orchard site."
                if two_columns
                else "The team measured temperature and water depth at the harbor.",
                "The record includes water level,",
                "wind speed and local temperature.",
                "Readings were taken at intervals",
                "and verified before each entry.",
                "Both sets followed this routine.",
            )
            for line, text in enumerate(lines):
                draw.text(
                    (x, y + 45 + (32 if two_columns else 25) * line), text, font=body, fill="black"
                )
    draw.text(
        (85, image.height - 100),
        "Field notebook  /  Document layout sample",
        font=body,
        fill="#17262a",
    )
    image.save(path)
