# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for a ViTPose model config.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.vitpose.calibrate_fp8_scales fetch --out persons
    python -m families.vitpose.calibrate_fp8_scales calibrate \
        --model-dir <original ViTPose checkpoint> --data persons

``fetch`` reads the COCO 2017 person-keypoint annotations of the train split and downloads
the images of the first ``--count`` annotated persons (ascending image id, at least 5 labelled
keypoints), writing them with their person boxes to ``boxes.json``. The evaluation of the
family uses the val split, so the calibration crops are disjoint from it. ``calibrate``
loads the model in PyTorch, runs ModelOpt ``FP8_DEFAULT_CFG`` (max calibration) over the
crops the checkpoint's processor makes from those boxes, and stores
``input_quantizer.amax / 448`` of every encoder projection under the model-config key (see
``quantization.scale_key``). A projection whose scale is more than ``OUTLIER_RATIO`` times
the median of its kind is stored as ``null`` and is not quantized. ``fetch`` needs network
access; ``calibrate`` needs a GPU.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import statistics
import urllib.request
import zipfile
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    LAYER_PROJECTIONS,
    OUTLIER_RATIO,
    projections,
    scale_key,
)

_ANNOTATIONS = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
_IMAGES = "http://images.cocodataset.org/train2017/{:012d}.jpg"
_MEMBER = "annotations/person_keypoints_train2017.json"
_PROJECTION_NAME = re.compile(
    r"^backbone\.encoder\.layer\.\d+\."
    r"(?:attention\.attention\.(?:query|key|value)|attention\.output\.dense|mlp\.fc[12])$"
)


def projection_name(module_name: str) -> str | None:
    """Checkpoint name of an HF module path, or None when it is not a quantized projection."""
    return module_name if _PROJECTION_NAME.match(module_name) else None


def select_persons(annotations: dict, count: int) -> list[dict]:
    """The first ``count`` persons with at least 5 labelled keypoints, by image and then annotation id."""
    persons = sorted(
        (
            item
            for item in annotations["annotations"]
            if item.get("num_keypoints", 0) >= 5 and not item.get("iscrowd", 0)
        ),
        key=lambda item: (item["image_id"], item["id"]),
    )
    return persons[:count]


def fetch_persons(out: Path, count: int) -> None:
    """Write ``count`` train-split person images and their boxes to ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(_ANNOTATIONS) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    annotations = json.loads(archive.read(_MEMBER))
    rows = []
    for person in select_persons(annotations, count):
        name = f"{person['image_id']:012d}.jpg"
        if not (out / name).is_file():
            with urllib.request.urlopen(_IMAGES.format(person["image_id"])) as response:
                (out / name).write_bytes(response.read())
        rows.append({"file": name, "box": [float(v) for v in person["bbox"]]})
    (out / "boxes.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} persons to {out}")


def mark_outliers(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace the scale of every outlier projection by None.

    An outlier is a scale more than ``OUTLIER_RATIO`` times the median of its kind (the same
    projection in every layer): one 8-bit scale over such an input loses the other values.
    """
    marked: dict[str, float | None] = dict(scales)
    for stem in LAYER_PROJECTIONS:
        kind = {name: v for name, v in scales.items() if name.endswith(f".{stem}")}
        median = statistics.median(kind.values())
        for name, value in kind.items():
            if value > OUTLIER_RATIO * median:
                marked[name] = None
    return marked


def calibrate(model_dir: Path, data: Path) -> None:
    """Run ModelOpt FP8 calibration and store the activation scales under the config key."""
    import modelopt.torch.quantization as mtq
    import torch
    from PIL import Image
    from transformers import AutoProcessor, VitPoseForPoseEstimation

    from . import config as config_module
    from . import weights as weights_module

    cfg = config_module.resolve(model_dir, weights_module.read_header(model_dir))
    key = scale_key(cfg)
    rows = json.loads((data / "boxes.json").read_text(encoding="utf-8"))
    if not rows:
        raise RuntimeError(f"no persons in {data}; run the fetch command first")
    processor = AutoProcessor.from_pretrained(str(model_dir))
    crops = [
        processor(
            Image.open(data / row["file"]).convert("RGB"), boxes=[[row["box"]]], return_tensors="pt"
        )["pixel_values"]
        for row in rows
    ]
    model = VitPoseForPoseEstimation.from_pretrained(str(model_dir), dtype=torch.float32)
    model = model.cuda().eval()

    def forward_loop(calibration_model) -> None:
        """Run every calibration crop through the model once."""
        with torch.no_grad():
            for start in range(0, len(crops), 16):
                calibration_model(pixel_values=torch.cat(crops[start : start + 16]).cuda())

    model = mtq.quantize(model, mtq.FP8_DEFAULT_CFG, forward_loop)

    scales: dict[str, float] = {}
    for name, module in model.named_modules():
        internal = projection_name(name)
        if internal is None or not hasattr(module, "input_quantizer"):
            continue
        amax = module.input_quantizer.amax
        if amax is not None and float(amax) > 0:
            scales[internal] = float(amax) / FP8_E4M3_MAX
    # Every projection must be calibrated: a partial table would build a half-quantized
    # engine without any error.
    expected = set(projections(cfg))
    if set(scales) != expected:
        raise RuntimeError(f"calibration missed {len(expected - set(scales))} projections")

    marked = mark_outliers(scales)
    outliers = sorted(name for name, value in marked.items() if value is None)
    print(f"outliers left unquantized (> {OUTLIER_RATIO}x median of their kind): {outliers}")

    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = dict(sorted(marked.items()))
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(marked)} entries for {key!r} to {path}")


def main() -> None:
    """Parse the command line and run the fetch or calibrate command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch")
    fetch.add_argument("--out", type=Path, required=True)
    fetch.add_argument("--count", type=int, default=256)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch_persons(args.out, args.count)
    else:
        calibrate(args.model_dir, args.data)


if __name__ == "__main__":
    main()
