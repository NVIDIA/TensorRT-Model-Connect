# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Create the synthetic invoice and fruit-sales chart fixtures."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def render_invoice(path):
    image = Image.new("RGB", (1024, 600), "white")
    draw = ImageDraw.Draw(image)
    title = ImageFont.load_default(size=76)
    body = ImageFont.load_default(size=58)
    draw.text((94, 98), "INVOICE 1042", font=title, fill="black")
    draw.line((94, 218, 930, 218), fill="black", width=3)
    draw.text((94, 287), "TOTAL DUE 42.00", font=body, fill="black")
    image.save(path, "PNG")


def render_chart(path):
    image = Image.new("RGB", (768, 768), "white")
    draw = ImageDraw.Draw(image)
    ink = "#192b40"
    labels = ImageFont.load_default(size=34)
    draw.text((384, 67), "Fruit sales", font=ImageFont.load_default(size=52), anchor="mm", fill=ink)
    for value in range(0, 31, 10):
        y = 630 - 14 * value
        draw.line((112, y, 704, y), "#d5dce3", 2)
        draw.text((99, y), str(value), font=labels, anchor="rm", fill=ink)
    for index, (name, value) in enumerate((("Apples", 10), ("Bananas", 20), ("Oranges", 30))):
        x, y = 218 + 200 * index, 630 - 14 * value
        draw.rectangle((x - 56, y, x + 56, 629), fill="#337ac5")
        draw.text((x, y - 14), str(value), font=labels, anchor="mb", fill=ink)
        draw.text((x, 644), name, font=labels, anchor="mt", fill=ink)
    draw.line((112, 171, 112, 630, 704, 630), ink, 3)
    image.save(path, "PNG")


if __name__ == "__main__":
    data = Path(__file__).parent / "data"
    render_invoice(data / "invoice.png")
    render_chart(data / "fruit-sales.png")
