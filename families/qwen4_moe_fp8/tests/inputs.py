# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare the exact RGB input shared by both OCR implementations."""

from pathlib import Path
import shutil
from zlib import crc32


def make_image(directory, case):
    if "image" not in case:
        return None
    if case["image"] != "tensor":
        raise ValueError("Unrecognized OCR input")
    source = Path(__file__).with_name("data") / "printed-tensor.png"
    path = directory / source.name
    shutil.copyfile(source, path)
    return path


def pixel_digest(path):
    if path is None:
        return None
    from PIL import Image

    with Image.open(path) as image:
        return f"{crc32(image.convert('RGB').tobytes()):08x}"
