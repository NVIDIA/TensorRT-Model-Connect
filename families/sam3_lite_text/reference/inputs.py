# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Text-mask comparisons on the family E2E photograph."""

import argparse
import base64
import io
import json
from pathlib import Path

from PIL import Image


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with Image.open(Path(__file__).resolve().parents[1] / "tests/data/car.jpeg") as image:
        buffer = io.BytesIO()
        image.convert("RGB").resize((1008, 1008), Image.Resampling.BILINEAR).save(buffer, format="PNG")
    asset = {"$file": {"suffix": ".png", "b64": base64.b64encode(buffer.getvalue()).decode()}}
    print(json.dumps([{"id": prompt, "request": {"image_path": asset, "prompt": prompt}}
                      for prompt in ("car", "sky")[:args.count]]))
