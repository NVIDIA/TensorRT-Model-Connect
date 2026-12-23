# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Developer tool: calibrate the static FP8 activation scales of a Sapiens2 pose model.

Not used when building an engine. Run once per supported model config on a GPU and commit the
updated ``fp8_activation_scales.json``::

    python -m families.sapiens2.calibrate_fp8_scales --model-dir <original checkpoint>

The tool loads the checkpoint with Transformers in FP32, runs ModelOpt ``FP8_DEFAULT_CFG`` (max
calibration) over the calibration crops and stores ``input_quantizer.amax / 448`` of every
transformer projection under the model-config key (``quantization.scale_key``).

Calibration crops (pinned dataset revision): COCO 2017 validation images of the first parquet
file of ``detection-datasets/coco``, in file order, whose largest person box covers at least
12% of the image and is at least 200 pixels high; the first 64 such images, each cropped to
that box by the image processor. Quality is measured on later images of the same list.

A projection whose scale is more than 20 times the median of the same projection in the other
layers sees a massive activation: it is stored as ``null`` and its GEMM stays fp16.
"""

import argparse
import io
import json
import re
import statistics
from pathlib import Path

from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, PROJECTIONS, scale_key

COCO = ("detection-datasets/coco", "cf0b22332314a937e9dc8a1957b21725430bb41d")
COCO_FILE = "data/val-00000-of-00002-c4f2e391ee4aba11.parquet"
PERSON = 0
MIN_BOX_SHARE, MIN_BOX_HEIGHT = 0.12, 200
IMAGES = 64
OUTLIER_RATIO = 20.0
_PROJECTION_NAME = re.compile(
    r"(?:^|\.)layer\.(\d+)\.(" + "|".join(re.escape(p) for p in PROJECTIONS) + r")$"
)


def module_projection(module_name):
    """Scale-file name (``layers.N.<projection>``) of a Transformers module, or ``None``."""
    match = _PROJECTION_NAME.search(module_name)
    return None if match is None else f"layers.{match.group(1)}.{match.group(2)}"


def person_box(row):
    """``[left, top, width, height]`` of the largest person box of a COCO row, or ``None``.

    Boxes are ``[x0, y0, x1, y1]``; the box must cover ``MIN_BOX_SHARE`` of the image and be
    ``MIN_BOX_HEIGHT`` pixels high.
    """
    width, height = row["width"], row["height"]
    best = None
    for box, category in zip(row["objects"]["bbox"], row["objects"]["category"]):
        x0, y0, x1, y1 = box
        if category != PERSON or x1 <= x0 or y1 <= y0 or x1 > width + 1 or y1 > height + 1:
            continue
        if best is None or (x1 - x0) * (y1 - y0) > best[2] * best[3]:
            best = (x0, y0, x1 - x0, y1 - y0)
    if best is None or best[2] * best[3] < MIN_BOX_SHARE * width * height:
        return None
    if best[3] < MIN_BOX_HEIGHT:
        return None
    left, top = max(0, int(best[0])), max(0, int(best[1]))
    return [
        left,
        top,
        min(int(round(best[2])), width - left),
        min(int(round(best[3])), height - top),
    ]


def calibration_crops(count=IMAGES):
    """``(RGB array, box)`` of the first ``count`` qualifying COCO validation images."""
    import numpy as np
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from PIL import Image

    path = hf_hub_download(COCO[0], COCO_FILE, revision=COCO[1], repo_type="dataset")
    crops = []
    for row in pq.read_table(path).to_pylist():
        box = person_box(row)
        if box is None:
            continue
        image = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
        crops.append((np.array(image), box))
        if len(crops) == count:
            return crops
    raise RuntimeError(f"found {len(crops)} calibration images, expected {count}")


def split_outlier_scales(scales):
    """Split off the projections whose scale is above 20 times the median of their kind."""
    by_kind = {}
    for name, value in scales.items():
        by_kind.setdefault(name.split(".", 2)[2], []).append(value)
    median = {kind: statistics.median(values) for kind, values in by_kind.items()}
    kept, excluded = {}, []
    for name, value in scales.items():
        if value > OUTLIER_RATIO * median[name.split(".", 2)[2]]:
            excluded.append(name)
        else:
            kept[name] = value
    return kept, sorted(excluded)


def _order(item):
    _, layer, projection = item[0].split(".", 2)
    return int(layer), PROJECTIONS.index(projection)


def calibrate(model_dir, output=None):
    """Run ModelOpt FP8 calibration and store the scales under the model-config key."""
    import modelopt.torch.quantization as mtq
    import torch
    from transformers import Sapiens2Config, Sapiens2ForPoseEstimation, Sapiens2ImageProcessor

    model_dir = Path(model_dir)
    config = Sapiens2Config.from_pretrained(model_dir).to_dict()
    processor = Sapiens2ImageProcessor.from_pretrained(model_dir)
    model = Sapiens2ForPoseEstimation.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager"
    )
    model = model.cuda().eval()
    crops = calibration_crops()

    def forward_loop(calibration_model):
        with torch.no_grad():
            for image, box in crops:
                pixels = processor(image, boxes=[[box]], return_tensors="pt")["pixel_values"]
                calibration_model(pixel_values=pixels.cuda())

    saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        model = mtq.quantize(model, mtq.FP8_DEFAULT_CFG, forward_loop)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved
    scales = {}
    for module_name, module in model.named_modules():
        name = module_projection(module_name)
        if name is None:
            continue
        quantizer = getattr(module, "input_quantizer", None)
        amax = None if quantizer is None else quantizer.amax
        if amax is None or not float(amax) > 0.0:
            raise RuntimeError(f"{module_name} has no calibrated activation amax")
        scales[name] = float(amax) / FP8_E4M3_MAX
    expected = config["num_hidden_layers"] * len(PROJECTIONS)
    if len(scales) != expected:
        raise RuntimeError(f"calibrated {len(scales)} projections, expected {expected}")
    kept, excluded = split_outlier_scales(scales)
    for name in excluded:
        print(f"leaving {name} in fp16: input scale {scales[name]:.4g} is a massive activation")
    entries = dict(sorted({**kept, **dict.fromkeys(excluded)}.items(), key=_order))
    path = Path(output) if output else Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text()) if path.is_file() else {}
    table[scale_key(config)] = entries
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n")
    print(f"wrote {len(kept)} scales and {len(excluded)} fp16 entries for {scale_key(config)!r}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="scale file to update (default: the family's)")
    args = parser.parse_args(argv)
    calibrate(args.model_dir, args.output)


if __name__ == "__main__":
    main()
