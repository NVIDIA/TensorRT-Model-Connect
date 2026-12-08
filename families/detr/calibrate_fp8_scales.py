# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for a DETR model config.

Not used when building an engine. Calibrate each supported model config and
commit the updated ``fp8_activation_scales.json``::

    python -m families.detr.calibrate_fp8_scales fetch --out images
    python -m families.detr.calibrate_fp8_scales calibrate \
        --model-dir <facebook/detr-resnet-50 checkpoint> --images images

``fetch`` writes the first ``--count`` COCO 2017 validation images of the public
``detection-datasets/coco`` dataset as jpg files, plus ``annotations.json`` with their
ground truth (COCO format with DETR's category ids, for AP evaluation). ``calibrate`` loads
the model in PyTorch (transformers, with the timm backbone), runs ModelOpt ``FP8_DEFAULT_CFG`` (max calibration) over ``--calib-images``
images at their native size (batch one, the shape the engine runs) and stores
``input_quantizer.amax / 448`` of every transformer linear under the model-config key (see
``quantization.scale_key``). The other images (``split_indices``) are left for evaluation.
``fetch`` needs network access; ``calibrate`` needs a GPU, ``transformers`` and ``timm``.

A projection whose input scale is more than 20 times the median of the same projection in
the other layers has a massive activation and is not quantized: its entry is stored as
``null``, so the build leaves it in fp16 on purpose, while a projection that is missing from
the file is an error. A projection whose calibrated input is all zeros (the value projection
of the first decoder self-attention, whose queries start as zeros) is stored as ``null`` too.
The quantized modules are listed by ``quantization.projection_names``.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    projection_names,
    scale_key,
)

_DATASET = "detection-datasets/coco"
# COCO category ids of the 80 classes, in the contiguous class order of the dataset (the
# 91-id space DETR predicts in has 11 unused ids).
COCO_CATEGORY_IDS = (
    *range(1, 12),
    *range(13, 26),
    27,
    28,
    *range(31, 45),
    *range(46, 66),
    67,
    70,
    *range(72, 83),
    *range(84, 91),
)
_OUTLIER_RATIO = 20.0
_LAYER_INDEX = re.compile(r"layers\.\d+\.")
_MODULE_RENAMES = (re.compile(r"\.o_proj$"), re.compile(r"\.mlp\.(fc[12])$"))


def checkpoint_name(module_name: str) -> str:
    """Checkpoint name of a transformers module path.

    Recent transformers versions call the attention output projection ``o_proj`` and put the
    feed-forward linears under ``mlp``; the checkpoint (and the engine builder) use
    ``out_proj``, ``fc1`` and ``fc2`` directly on the layer.
    """
    return _MODULE_RENAMES[1].sub(r".\1", _MODULE_RENAMES[0].sub(".out_proj", module_name))


def kind_of(name: str) -> str:
    """The projection kind shared by all layers: ``model.encoder.layers.3.fc1`` -> ``...layers.fc1``."""
    return _LAYER_INDEX.sub("layers.", name)


def split_outlier_scales(scales: dict[str, float]) -> tuple[dict[str, float | None], list[str]]:
    """Replace the scale of a projection far above the median of its kind by ``None``.

    Returns the table (``None`` marks an unquantized projection) and the sorted names of
    the projections left unquantized. A projection that has no sibling in other layers
    (the heads) is never an outlier.
    """
    by_kind: dict[str, list[float]] = {}
    for name, value in scales.items():
        by_kind.setdefault(kind_of(name), []).append(value)
    median = {kind: statistics.median(values) for kind, values in by_kind.items()}
    table: dict[str, float | None] = {}
    excluded = []
    for name, value in scales.items():
        kind = kind_of(name)
        if len(by_kind[kind]) > 1 and value > _OUTLIER_RATIO * median[kind]:
            table[name] = None
            excluded.append(name)
        else:
            table[name] = value
    return table, sorted(excluded)


def coco_ground_truth(rows: list[dict]) -> dict:
    """COCO-format ground truth (xywh boxes, DETR category ids) of fetched rows.

    Each row holds ``width``, ``height``, ``boxes`` (xyxy pixels) and ``labels`` (class
    indices 0 to 79); image ``i`` is the file ``img_{i:05d}.jpg``.
    """
    images, annotations = [], []
    for index, row in enumerate(rows):
        images.append(
            {
                "id": index + 1,
                "file_name": f"img_{index:05d}.jpg",
                "width": row["width"],
                "height": row["height"],
            }
        )
        for (x0, y0, x1, y1), label in zip(row["boxes"], row["labels"], strict=True):
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": index + 1,
                    "category_id": COCO_CATEGORY_IDS[label],
                    "bbox": [x0, y0, x1 - x0, y1 - y0],
                    "area": (x1 - x0) * (y1 - y0),
                    "iscrowd": 0,
                }
            )
    return {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": identifier} for identifier in COCO_CATEGORY_IDS],
    }


def fetch_images(out: Path, count: int) -> None:
    """Write the first ``count`` COCO validation images and their ground truth to ``out``."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    out.mkdir(parents=True, exist_ok=True)
    files = sorted(
        name
        for name in HfApi().list_repo_files(_DATASET, repo_type="dataset")
        if name.startswith("data/val") and name.endswith(".parquet")
    )
    if not files:
        raise RuntimeError(f"{_DATASET} lists no validation parquet file")
    rows: list[dict] = []
    for name in files:
        parquet = pq.ParquetFile(hf_hub_download(_DATASET, name, repo_type="dataset"))
        for batch in parquet.iter_batches(batch_size=64):
            for row in batch.to_pylist():
                if len(rows) >= count:
                    break
                (out / f"img_{len(rows):05d}.jpg").write_bytes(row["image"]["bytes"])
                objects = row["objects"]
                rows.append(
                    {
                        "width": row["width"],
                        "height": row["height"],
                        "boxes": objects["bbox"],
                        "labels": [int(index) for index in objects["category"]],
                    }
                )
            if len(rows) >= count:
                break
        if len(rows) >= count:
            break
    (out / "annotations.json").write_text(json.dumps(coco_ground_truth(rows)), encoding="utf-8")
    print(f"wrote {len(rows)} images and annotations.json to {out}")


def split_indices(total: int, calib_images: int) -> tuple[list[int], list[int]]:
    """Calibration images (every ``step``-th, at least every second one) and the held-out rest."""
    step = max(total // calib_images, 2)
    calibration = list(range(0, total, step))[:calib_images]
    chosen = set(calibration)
    return calibration, [index for index in range(total) if index not in chosen]


def load_images(images: Path, indices: list[int]):
    """RGB PIL images of the given indices of the fetched set."""
    from PIL import Image

    pictures = []
    for index in indices:
        path = images / f"img_{index:05d}.jpg"
        if not path.is_file():
            break
        pictures.append(Image.open(path).convert("RGB"))
    return pictures


def load_detr_model(model_dir: Path):
    """The checkpoint as a transformers DETR model in float32 and its image processor."""
    import torch
    from transformers import DetrConfig, DetrForObjectDetection, DetrImageProcessor

    config = DetrConfig.from_pretrained(str(model_dir))
    config.use_pretrained_backbone = False  # the checkpoint holds the backbone weights
    model = DetrForObjectDetection.from_pretrained(
        str(model_dir), config=config, dtype=torch.float32
    )
    return model.eval(), DetrImageProcessor.from_pretrained(str(model_dir))


def calibrate(model_dir: Path, images: Path, calib_images: int) -> None:
    """Run ModelOpt FP8 calibration and store the activation scales under the config key."""
    import modelopt.torch.quantization as mtq
    import torch

    from .config import ModelConfig
    from .model import _DetrModel

    config = ModelConfig.from_dir(model_dir)
    # The loader the build uses, so the key (config and weight sums) matches at build time.
    weights = _DetrModel().load_weights(str(model_dir), config, precision="fp16")
    detr_cfg = config.raw["_detr_config"]
    key = scale_key(detr_cfg, weights)

    total = len(list(images.glob("img_*.jpg")))
    calibration, _ = split_indices(total, calib_images)
    pictures = load_images(images, calibration)
    if not pictures:
        raise RuntimeError(f"no images in {images}; run the fetch command first")
    model, processor = load_detr_model(model_dir)
    model = model.cuda()

    def forward_loop(calibration_model) -> None:
        """Feed every calibration image through the model once, at its own size."""
        with torch.no_grad():
            for picture in pictures:
                pixels = processor(images=picture, return_tensors="pt")["pixel_values"]
                calibration_model(pixel_values=pixels.cuda())

    model = mtq.quantize(model, mtq.FP8_DEFAULT_CFG, forward_loop)

    expected = set(projection_names(detr_cfg))
    scales: dict[str, float] = {}
    zero_input: list[str] = []
    for module_name, module in model.named_modules():
        name = checkpoint_name(module_name)
        if name not in expected or not hasattr(module, "input_quantizer"):
            continue
        amax = module.input_quantizer.amax
        if amax is None:
            continue
        if float(amax) > 0:
            scales[name] = float(amax) / FP8_E4M3_MAX
        else:
            zero_input.append(name)
    # Every projection must be calibrated: a partial table would build a half-quantized
    # engine without any error.
    if set(scales) | set(zero_input) != expected:
        missed = sorted(expected - set(scales) - set(zero_input))
        raise RuntimeError(
            f"calibration missed {len(missed)} projections, for example {missed[:3]}"
        )
    table, excluded = split_outlier_scales(scales)
    if excluded:
        print(f"massive activations, left in fp16 (null): {excluded}")
    if zero_input:
        # The first decoder layer starts from all-zero queries, so its self-attention value
        # projection sees only zeros: there is no range to scale, and it stays fp16 (null).
        print(f"all-zero input, left in fp16 (null): {sorted(zero_input)}")
        table.update(dict.fromkeys(zero_input))

    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    stored = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    stored[key] = dict(sorted(table.items()))
    path.write_text(json.dumps(dict(sorted(stored.items())), indent=2) + "\n", encoding="utf-8")
    nulls = sum(value is None for value in table.values())
    print(f"wrote {len(table)} scales ({nulls} null) for {key!r} to {path}")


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
    run.add_argument("--calib-images", type=int, default=300)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch_images(args.out, args.count)
    else:
        calibrate(args.model_dir, args.images, args.calib_images)


if __name__ == "__main__":
    main()
