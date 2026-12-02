# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate the two fictional document fixtures from Pillow's default font."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def _text(draw, position, value, size=23):
    draw.text(position, value, fill="black", font=ImageFont.load_default(size=size), spacing=11)


def invoice(path):
    image = Image.new("RGB", (720, 900), "white")
    draw = ImageDraw.Draw(image)
    _text(draw, (60, 50), "CEDAR OFFICE SUPPLY", 26)
    _text(draw, (60, 111), "INVOICE", 55)
    _text(draw, (405, 123), "Invoice no. 0184\nDate: June 15, 2026")
    _text(draw, (60, 240), "BILL TO\nNorth Garden Library\n16 Maple Lane")
    _text(draw, (60, 404), "DESCRIPTION")
    _text(draw, (435, 404), "QTY")
    _text(draw, (543, 404), "AMOUNT")
    draw.line((60, 444, 657, 444), fill="black", width=3)
    for index, (item, quantity, amount) in enumerate(
        [
            ("Reading lamps", "4", "$160.00"),
            ("Desk organizers", "2", "$44.00"),
            ("Shipping", "1", "$12.00"),
        ]
    ):
        y = 469 + index * 57
        _text(draw, (60, y), item)
        _text(draw, (450, y), quantity)
        _text(draw, (554, y), amount)
    draw.line((60, 643, 657, 643), fill="black", width=3)
    _text(draw, (325, 679), "TOTAL DUE   $216.00", 29)
    _text(draw, (60, 795), "Payment due within 30 days.")
    image.save(path, optimize=True)


def letter(path):
    image = Image.new("RGB", (720, 900), "white")
    draw = ImageDraw.Draw(image)
    _text(draw, (76, 59), "NORTH GARDEN LIBRARY", 31)
    _text(draw, (76, 103), "16 Maple Lane  |  North Garden")
    draw.line((76, 142, 644, 142), fill="black", width=2)
    _text(draw, (76, 192), "July 8, 2026")
    _text(draw, (76, 264), "Taylor Green\nCedar Office Supply\n40 Pine Road")
    _text(draw, (76, 388), "Dear Taylor,")
    _text(
        draw,
        (76, 463),
        "Thank you for helping us furnish our reading room.\n"
        "We would like to invite you to its opening on\n"
        "July 22. The ceremony begins at ten in the morning.\n\n"
        "Please let us know if you will be able to join us.",
    )
    _text(draw, (76, 689), "Sincerely,\n\nRobin Bell\nLibrary Director")
    image.save(path, optimize=True)


if __name__ == "__main__":
    directory = Path(__file__).with_name("data")
    directory.mkdir(exist_ok=True)
    invoice(directory / "invoice.png")
    letter(directory / "letter.png")
