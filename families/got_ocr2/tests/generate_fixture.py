# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Create a synthetic invoice with no real customer data."""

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


if __name__ == "__main__":
    render_invoice(Path(__file__).parent / "data/invoice.png")
