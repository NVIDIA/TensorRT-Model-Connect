# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for an RF-DETR checkpoint.

Not used when building an engine. Calibrate each supported checkpoint and commit the
updated ``fp8_activation_scales.json``::

    python -m families.rf_detr.calibrate_fp8_scales --model-dir <original checkpoint>

The tool reads COCO 2017 validation images from the first parquet shard of the ungated
``detection-datasets/coco`` dataset, skipping every ``EVAL_STRIDE``-th row (those rows are
left for evaluation), preprocesses them with the checkpoint's image processor (560x560), runs the
Transformers detector over them and stores ``amax / 448``, where ``amax`` is the largest
absolute input value seen by the projection (the max calibration of ModelOpt
``FP8_DEFAULT_CFG``, taken with forward pre-hooks on the backbone projections only) of every DINOv2 backbone projection under the model config key (see
``quantization.scale_key``). A projection whose scale is more than ``OUTLIER_RATIO`` times
the median of its kind is stored as ``null`` and stays unquantized. Needs a GPU and network
access (or the dataset in the Hugging Face cache).
"""

from __future__ import annotations

import argparse
import io
import json
import re
import statistics
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    LAYER_PROJECTIONS,
    OUTLIER_RATIO,
    projections,
    scale_key,
)

DATASET = "detection-datasets/coco"
DATASET_REVISION = "cf0b22332314a937e9dc8a1957b21725430bb41d"
DATASET_FILE = "data/val-00000-of-00002-c4f2e391ee4aba11.parquet"
EVAL_STRIDE = 12
_PROJECTION_NAME = re.compile(
    r"^model\.backbone\.backbone\.(encoder\.layer\.\d+\."
    r"(?:attention\.attention\.(?:query|key|value)|attention\.output\.dense|mlp\.fc[12]))$"
)


def projection_name(module_name: str) -> str | None:
    """Backbone weight name of a Transformers module path, or None when it is not quantized."""
    match = _PROJECTION_NAME.match(module_name)
    return match.group(1) if match else None


def is_calibration_row(row: int) -> bool:
    """Rows used for calibration; every ``EVAL_STRIDE``-th row is kept for evaluation."""
    return row % EVAL_STRIDE != 0


def load_images(count: int):
    """The first ``count`` calibration images as RGB PIL images."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from PIL import Image

    path = hf_hub_download(DATASET, DATASET_FILE, repo_type="dataset", revision=DATASET_REVISION)
    pictures, row = [], 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=16, columns=["image"]):
        for record in batch.to_pylist():
            if is_calibration_row(row):
                pictures.append(Image.open(io.BytesIO(record["image"]["bytes"])).convert("RGB"))
                if len(pictures) == count:
                    return pictures
            row += 1
    return pictures


def mark_outliers(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace the scale of every outlier projection (> OUTLIER_RATIO x median of its kind)."""
    marked: dict[str, float | None] = dict(scales)
    for stem in LAYER_PROJECTIONS:
        kind = {name: v for name, v in scales.items() if name.endswith(f".{stem}")}
        median = statistics.median(kind.values())
        for name, value in kind.items():
            if value > OUTLIER_RATIO * median:
                marked[name] = None
    return marked


def calibrate(model_dir: Path, count: int) -> None:
    """Record the input amax of every projection and store the scales under the model config key."""
    import torch
    from transformers import AutoImageProcessor, RfDetrForObjectDetection

    from .model import resolve

    config, _ = resolve(model_dir)
    key = scale_key(config)
    processor = AutoImageProcessor.from_pretrained(str(model_dir))
    model = RfDetrForObjectDetection.from_pretrained(
        str(model_dir), dtype=torch.float32, attn_implementation="eager"
    )
    model = model.cuda().eval()
    pictures = load_images(count)

    amax: dict[str, float] = {}
    handles = []
    for name, module in model.named_modules():
        internal = projection_name(name)
        if internal is None:
            continue

        def record(_module, args, internal=internal):
            value = float(args[0].detach().abs().amax())
            if not value == value or value == float("inf"):
                raise RuntimeError(f"non-finite calibration input at {internal}")
            amax[internal] = max(amax.get(internal, 0.0), value)

        handles.append(module.register_forward_pre_hook(record))
    with torch.no_grad():
        for start in range(0, len(pictures), 8):
            pixels = processor(images=pictures[start : start + 8], return_tensors="pt")
            model(pixel_values=pixels["pixel_values"].cuda())
    for handle in handles:
        handle.remove()
    scales = {name: value / FP8_E4M3_MAX for name, value in amax.items() if value > 0}
    # A partial table would build a half-quantized engine without any error.
    expected = set(projections(config))
    if set(scales) != expected:
        raise RuntimeError(f"calibration missed {sorted(expected - set(scales))[:3]}")
    marked = mark_outliers(scales)
    print("outliers:", sorted(name for name, value in marked.items() if value is None))
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = dict(sorted(marked.items()))
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(marked)} entries for {key!r} from {len(pictures)} images to {path}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--images", type=int, default=512)
    args = parser.parse_args(argv)
    calibrate(args.model_dir, args.images)


if __name__ == "__main__":
    main()
