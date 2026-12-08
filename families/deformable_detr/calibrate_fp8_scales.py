# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for a Deformable DETR model config.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.deformable_detr.calibrate_fp8_scales fetch --out images
    python -m families.deformable_detr.calibrate_fp8_scales calibrate \
        --model-dir <original Deformable DETR checkpoint> --images images

``fetch`` downloads a fixed-stride subset of the COCO 2017 validation images from the
``detection-datasets/coco`` dataset (jpg files named ``img_<index>.jpg``, ``images.json``
and the ground truth ``instances_val2017.json`` of those images).
``calibrate`` loads the model in PyTorch (transformers, float32), runs ModelOpt
``FP8_DEFAULT_CFG`` (max calibration) over ``--calib-images`` images, one image per forward
(like the engine: no padding), with the checkpoint's own preprocessing, and stores
``input_quantizer.amax / 448`` of every candidate linear under the model-config key (see
``quantization.scale_key`` and ``quantization.candidate_names``). The other images
(``split_indices``) are left for evaluation. ``fetch`` needs network access; ``calibrate``
needs a GPU, ``transformers`` and ``nvidia-modelopt``.

A projection whose input scale is more than 20 times the median of the same projection in
the other layers has a massive activation and is not quantized: its entry is stored as
``null``, so the build leaves it in fp16 on purpose, while a projection that is missing from
the file is an error.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

from .checkpoint import canonical_name
from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    candidate_names,
    scale_key,
)

_DATASET = "detection-datasets/coco"
_VALIDATION_FILES = (
    "data/val-00000-of-00002-c4f2e391ee4aba11.parquet",
    "data/val-00001-of-00002-7af5414a3b178949.parquet",
)
ANNOTATION_FILE = "instances_val2017.json"
# The 80 COCO classes in the order of the dataset's ``category`` column, as COCO category ids
# (the model's 91 logits are indexed by the id).
_COCO_IDS = (
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    27,
    28,
    31,
    32,
    33,
    34,
    35,
    36,
    37,
    38,
    39,
    40,
    41,
    42,
    43,
    44,
    46,
    47,
    48,
    49,
    50,
    51,
    52,
    53,
    54,
    55,
    56,
    57,
    58,
    59,
    60,
    61,
    62,
    63,
    64,
    65,
    67,
    70,
    72,
    73,
    74,
    75,
    76,
    77,
    78,
    79,
    80,
    81,
    82,
    84,
    85,
    86,
    87,
    88,
    89,
    90,
)
_OUTLIER_RATIO = 20.0
_LAYER_INDEX = re.compile(r"^(model\.(?:encoder|decoder)\.layers)\.\d+\.")


def stem_of(name: str) -> str:
    """The kind of a projection: its name without the layer index (heads keep their name)."""
    return _LAYER_INDEX.sub(r"\1.#.", name)


def split_outlier_scales(scales: dict[str, float]) -> tuple[dict[str, float | None], list[str]]:
    """Replace the scale of a projection far above the median of its kind by ``None``.

    Returns the table (``None`` marks an unquantized projection) and the sorted names of
    the projections left unquantized.
    """
    by_stem: dict[str, list[float]] = {}
    for name, value in scales.items():
        by_stem.setdefault(stem_of(name), []).append(value)
    median = {stem: statistics.median(values) for stem, values in by_stem.items()}
    table: dict[str, float | None] = {}
    excluded = []
    for name, value in scales.items():
        if value > _OUTLIER_RATIO * median[stem_of(name)]:
            table[name] = None
            excluded.append(name)
        else:
            table[name] = value
    return table, sorted(excluded)


def module_to_name(module_name: str) -> str:
    """Builder name of a transformers module path (the checkpoint renames are applied)."""
    return canonical_name(module_name + ".weight")[: -len(".weight")]


def split_indices(total: int, calib_images: int) -> tuple[list[int], list[int]]:
    """Calibration and held-out image indices, both spread over the whole set."""
    step = max(total // calib_images, 2)
    calibration = list(range(0, total, step))[:calib_images]
    chosen = set(calibration)
    return calibration, [index for index in range(total) if index not in chosen]


def fetch_images(out: Path, count: int) -> None:
    """Write ``count`` validation images spread over the 5000, and their ground truth.

    Source: the ``detection-datasets/coco`` validation parquet files (the same 5000 images
    as COCO val2017). ``img_<index>.jpg`` is the image at position ``index`` of the
    id-sorted list, ``images.json`` maps the index to the COCO image id, and
    ``instances_val2017.json`` holds the boxes of the written images in COCO format (the
    dataset has no ``iscrowd`` flag, so every box counts as a normal object).
    """
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in _VALIDATION_FILES:
        path = hf_hub_download(_DATASET, name, repo_type="dataset")
        rows += pq.read_table(path).to_pylist()
    rows.sort(key=lambda row: row["image_id"])
    stride = max(len(rows) // count, 1)
    chosen, images, annotations = {}, [], []
    for index in range(0, len(rows), stride):
        if len(chosen) >= count:
            break
        row = rows[index]
        (out / f"img_{index:05d}.jpg").write_bytes(row["image"]["bytes"])
        chosen[index] = row["image_id"]
        images.append({"id": row["image_id"], "width": row["width"], "height": row["height"]})
        objects = row["objects"]
        for box, category, area in zip(objects["bbox"], objects["category"], objects["area"]):
            x0, y0, x1, y1 = (float(v) for v in box)
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": row["image_id"],
                    "category_id": _COCO_IDS[int(category)],
                    "bbox": [x0, y0, x1 - x0, y1 - y0],
                    "area": float(area),
                    "iscrowd": 0,
                }
            )
    categories = [{"id": value} for value in _COCO_IDS]
    ground_truth = {"images": images, "annotations": annotations, "categories": categories}
    (out / ANNOTATION_FILE).write_text(json.dumps(ground_truth), encoding="utf-8")
    (out / "images.json").write_text(json.dumps(chosen), encoding="utf-8")
    print(f"wrote {len(chosen)} images to {out}")


def load_images(images: Path, indices: list[int]):
    """RGB PIL images of the given indices of the fetched set."""
    from PIL import Image

    pictures = []
    for index in indices:
        path = images / f"img_{index:05d}.jpg"
        if path.is_file():
            pictures.append(Image.open(path).convert("RGB"))
    return pictures


def calibrate(model_dir: Path, images: Path, calib_images: int) -> None:
    """Run ModelOpt FP8 calibration and store the activation scales under the config key."""
    import modelopt.torch.quantization as mtq
    import torch
    from transformers import AutoImageProcessor, DeformableDetrForObjectDetection

    from . import config as config_module, model as model_module

    cfg = config_module.resolve(model_dir, image_size=800)
    # The loader the build uses, so the key (config and weight sums) matches at build time.
    weights = model_module._load_weights(model_dir)
    key = scale_key(cfg, weights)

    chosen = json.loads((images / "images.json").read_text(encoding="utf-8"))
    indices = sorted(int(index) for index in chosen)
    calibration, _ = split_indices(len(indices), calib_images)
    pictures = load_images(images, [indices[position] for position in calibration])
    if not pictures:
        raise RuntimeError(f"no images in {images}; run the fetch command first")
    processor = AutoImageProcessor.from_pretrained(str(model_dir))
    model = DeformableDetrForObjectDetection.from_pretrained(str(model_dir))
    model = model.to(torch.float32).eval().cuda()

    def forward_loop(calibration_model) -> None:
        """Feed every calibration image through the model, one at a time."""
        with torch.no_grad():
            for picture in pictures:
                batch = processor(images=picture, return_tensors="pt")
                calibration_model(
                    pixel_values=batch["pixel_values"].cuda(),
                    pixel_mask=batch["pixel_mask"].cuda(),
                )

    model = mtq.quantize(model, mtq.FP8_DEFAULT_CFG, forward_loop)

    expected = set(candidate_names(cfg))
    scales: dict[str, float] = {}
    for module_name, module in model.named_modules():
        name = module_to_name(module_name)
        if name not in expected or not hasattr(module, "input_quantizer"):
            continue
        amax = module.input_quantizer.amax
        if amax is not None and float(amax) > 0:
            scales[name] = float(amax) / FP8_E4M3_MAX
    # Every candidate must be calibrated: a partial table would build a half-quantized
    # engine without any error.
    if set(scales) != expected:
        raise RuntimeError(f"calibration missed {len(expected - set(scales))} projections")
    table, excluded = split_outlier_scales(scales)
    if excluded:
        print(f"massive activations, left in fp16 (null): {excluded}")

    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    stored = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    stored[key] = dict(sorted(table.items()))
    path.write_text(json.dumps(dict(sorted(stored.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(table)} scales ({len(excluded)} null) for {key!r} to {path}")


def main() -> None:
    """Parse the command line and run the fetch or calibrate command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch")
    fetch.add_argument("--out", type=Path, required=True)
    fetch.add_argument("--count", type=int, default=800)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--images", type=Path, required=True)
    run.add_argument("--calib-images", type=int, default=256)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch_images(args.out, args.count)
    else:
        calibrate(args.model_dir, args.images, args.calib_images)


if __name__ == "__main__":
    main()
