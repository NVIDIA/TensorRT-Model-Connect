# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The original two queries and two 224-pixel documents used for retrieval parity."""

import argparse
import json
from pathlib import Path

import numpy as np


def fixtures():
    from PIL import Image

    image = np.asarray(
        Image.open(Path(__file__).resolve().parents[1] / "tests/data/test_img.jpeg").convert("RGB").resize((224, 224))
    ).copy()
    y, x = np.meshgrid(np.arange(224), np.arange(224), indexing="ij")
    checker = np.stack(
        [((x // 17 + y // 17) % 2) * 220 + 16, (x * 3) % 256, (y * 5) % 256], -1
    ).astype(np.uint8)
    return ["What is shown in the picture?", "Café café 中文 한국어 K"], [image, checker]


if __name__ == "__main__":
    from PIL import Image

    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    queries, images = fixtures()
    records = []
    for i, image in enumerate(images):
        path = args.output / f"document-{i}.png"
        Image.fromarray(image).save(path)
        records.append({"id": f"document-{i}", "request": {"image_path": str(path)}})
    records.extend({"id": f"query-{i}", "request": {"query": q}} for i, q in enumerate(queries))
    print(json.dumps(records[:args.count], ensure_ascii=False))
