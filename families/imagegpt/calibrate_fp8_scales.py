# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for an ImageGPT checkpoint.

Not used when building an engine. Calibrate each supported checkpoint and commit the
updated ``fp8_activation_scales.json``::

    python -m families.imagegpt.calibrate_fp8_scales --model-dir <original checkpoint>

The tool reads COCO 2017 validation images from the first parquet shard of the ungated
``detection-datasets/coco`` dataset, skipping every ``EVAL_STRIDE``-th row (those rows are
left for evaluation), turns them into color IDs with the checkpoint's image processor (the
same 32x32 color clusters as the native path), runs them through the float32 Transformers
model and stores ``amax / 448``, where ``amax`` is the largest absolute input value seen by
the projection (the statistic of the ModelOpt ``FP8_DEFAULT_CFG`` max calibration). A
projection whose amax is more than ``OUTLIER_RATIO`` times the median of its kind, or whose
input is all zeros, is stored as ``null`` and stays fp16. Needs ``transformers``,
``pyarrow`` and network access (or the dataset in the Hugging Face cache); a GPU is used
when present.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import re
import statistics

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    OUTLIER_RATIO,
    projection_names,
    scale_key,
)

DATASET = "detection-datasets/coco"
DATASET_REVISION = "cf0b22332314a937e9dc8a1957b21725430bb41d"
DATASET_FILE = "data/val-00000-of-00002-c4f2e391ee4aba11.parquet"
EVAL_STRIDE = 12
_LAYER_INDEX = re.compile(r"\.h\.\d+\.")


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


def kind_of(name: str) -> str:
    """The projection kind shared by all layers: ``transformer.h.3.mlp.c_fc`` -> ``mlp.c_fc``."""
    return _LAYER_INDEX.split(name, maxsplit=1)[-1]


def mark_outliers(amax: dict[str, float]) -> dict[str, float | None]:
    """Scales ``amax / 448``; ``None`` for an all-zero input or an outlier of its kind."""
    by_kind: dict[str, list[float]] = {}
    for name, value in amax.items():
        if value > 0:
            by_kind.setdefault(kind_of(name), []).append(value)
    median = {kind: statistics.median(values) for kind, values in by_kind.items()}
    table: dict[str, float | None] = {}
    for name, value in amax.items():
        outlier = value > OUTLIER_RATIO * median.get(kind_of(name), value)
        table[name] = None if value <= 0 or outlier else value / FP8_E4M3_MAX
    return table


def calibrate(model_dir: Path, images) -> tuple[str, dict[str, float | None]]:
    """Return the scale-file key and the scales of ``model_dir`` over ``images``."""
    import math

    import torch
    from transformers import ImageGPTImageProcessor, ImageGPTModel

    from .model import resolve

    cfg, _ = resolve(model_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ImageGPTModel.from_pretrained(model_dir).float().eval().to(device)
    processor = ImageGPTImageProcessor.from_pretrained(model_dir)
    names = projection_names(cfg)
    amax = dict.fromkeys(names, 0.0)
    hooks = []
    for name in names:
        module = model.get_submodule(name.removeprefix("transformer."))

        def record(_module, inputs, name=name):
            amax[name] = max(amax[name], float(inputs[0].detach().abs().max()))

        hooks.append(module.register_forward_pre_hook(record))
    with torch.inference_mode():
        for image in images:
            ids = processor(images=image, return_tensors="pt")["input_ids"].to(device)
            model(input_ids=ids, use_cache=False)
    for hook in hooks:
        hook.remove()
    if not all(math.isfinite(value) for value in amax.values()):
        raise RuntimeError("calibration saw a non-finite projection input")
    weights = {
        key if key.startswith("transformer.") else f"transformer.{key}": value.float().cpu().numpy()
        for key, value in model.state_dict().items()
    }
    return scale_key(cfg, weights), mark_outliers(amax)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=512, help="calibration images")
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    )
    args = parser.parse_args(argv)
    key, table = calibrate(args.model_dir, load_images(args.count))
    current = json.loads(args.out.read_text(encoding="utf-8")) if args.out.is_file() else {}
    current[key] = table
    args.out.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    skipped = sorted(name for name, value in table.items() if value is None)
    print(f"{key}: {len(table)} projections, unquantized: {skipped}")


if __name__ == "__main__":
    main()
