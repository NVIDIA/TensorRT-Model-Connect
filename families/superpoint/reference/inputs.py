# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SuperPoint qualification inputs: 480x640 grayscale RGB PNGs from pinned COCO val2017."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import tempfile

HEIGHT = 480
WIDTH = 640
DATASET_REPO = "detection-datasets/coco"
DATASET_REVISION = "cf0b22332314a937e9dc8a1957b21725430bb41d"


def _atomic_save_png(image, path: Path) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
        tmp = Path(handle.name)
    try:
        image.save(tmp, format="PNG")
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def main() -> int:
    import datasets
    from PIL import Image

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)

    dataset = datasets.load_dataset(
        DATASET_REPO,
        data_files={"val": "data/val-*.parquet"},
        split="val",
        revision=DATASET_REVISION,
    )
    dataset = dataset.cast_column("image", datasets.Image(decode=False))
    records = []
    for index, row in enumerate(dataset):
        if len(records) >= arguments.count:
            break
        raw = row["image"]
        if isinstance(raw, Image.Image):
            img = raw
        elif isinstance(raw, dict) and raw.get("bytes") is not None:
            img = Image.open(io.BytesIO(raw["bytes"]))
        elif isinstance(raw, dict) and raw.get("path"):
            img = Image.open(raw["path"])
        else:
            continue
        gray = img.convert("L").resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR).convert("RGB")
        path = arguments.output / f"superpoint-gray-{index:05d}.png"
        if not path.is_file():
            _atomic_save_png(gray, path)
        records.append({
            "id": f"coco-superpoint/{index}",
            "cluster": f"coco-superpoint/{index}",
            "request": {"image_path": str(path)},
        })
    if len(records) < arguments.count:
        raise RuntimeError(f"SuperPoint inputs yielded {len(records)} images, expected {arguments.count}")
    print(json.dumps(records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
