# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the FP8 activation scales of the YOLOv10 convolutions.

Not used when building an engine. Fetch the images once, calibrate each supported model
config and commit the updated ``fp8_activation_scales.json``::

    python -m families.yolov10.calibrate_fp8_scales fetch --out <dir>
    python -m families.yolov10.calibrate_fp8_scales calibrate --model-dir <checkpoint> --images <dir>

``fetch`` writes the first COCO 2017 validation images of ``detection-datasets/coco``.
``calibrate`` letterboxes the first ``--count`` of them (256 by default) to the model input as
the runtime does (aspect kept, grey 114 padding, centred, [0, 1], no mean subtraction), runs
the family's eager PyTorch reference under ModelOpt ``FP8_DEFAULT_CFG`` (max calibration),
and stores ``input_quantizer.amax / 448`` of every convolution ``quantization.is_quantized``
selects, under the key of the model config (``quantization.scale_key``). Images after the
calibration count are left for evaluation. A scale above 20 times the median of its kind
(1x1 or larger kernel) is stored as ``null`` and that convolution stays fp16. A table that
misses a selected convolution is refused. Needs a GPU, ``modelopt`` and the reference
requirements in ``tests/requirements.txt``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import quantization
from .checkpoint import Checkpoint

_DATASET = "detection-datasets/coco"
_CALIBRATION_COUNT = 256
_OUTLIER_RATIO = 20.0
_PAD = 114


def fetch_images(out: Path, count: int) -> None:
    """Write the first ``count`` COCO validation images as ``img_00000.jpg`` and so on."""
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
    written = 0
    for name in files:
        parquet = pq.ParquetFile(hf_hub_download(_DATASET, name, repo_type="dataset"))
        for batch in parquet.iter_batches(batch_size=64, columns=["image"]):
            for row in batch.to_pylist():
                if written >= count:
                    break
                (out / f"img_{written:05d}.jpg").write_bytes(row["image"]["bytes"])
                written += 1
            if written >= count:
                break
        if written >= count:
            break
    print(f"wrote {written} images to {out}")


def letterbox(path: Path, height: int, width: int) -> np.ndarray:
    """The ``[1, 3, height, width]`` model input of one image, as the runtime makes it."""
    from PIL import Image

    source = Image.open(path).convert("RGB")
    scale = min(height / source.height, width / source.width)
    resized = source.resize(
        (round(source.width * scale), round(source.height * scale)), Image.Resampling.BILINEAR
    )
    canvas = Image.new("RGB", (width, height), (_PAD, _PAD, _PAD))
    canvas.paste(resized, ((width - resized.width) // 2, (height - resized.height) // 2))
    return np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None].copy() / 255.0


def checkpoint_name(key: str) -> str:
    """The convolution name the builder uses for the checkpoint weight ``key``.

    ``model.model.2.cv1.conv.weight`` (a Conv + norm block) and ``...one2one_cv3.0.2.weight``
    (a bare head convolution) become ``model.model.2.cv1`` and ``...one2one_cv3.0.2``. The two
    branches of a reparameterised depthwise pair (``...cv1.2.conv`` and ``...cv1.2.conv1``)
    both become the block, ``...cv1.2``.
    """
    name = key.removesuffix(".weight")
    name = name.removesuffix(".conv")
    for branch in (".conv1", ".conv"):
        if name.endswith(branch):
            return name[: -len(branch)]
    return name


def kind(weight_shape: tuple[int, ...]) -> str:
    """Outlier group of a convolution: pointwise (1x1) or spatial."""
    return "pointwise" if tuple(weight_shape[2:]) == (1, 1) else "spatial"


def split_outliers(
    amax: dict[str, float], shapes: dict[str, tuple[int, ...]]
) -> tuple[dict[str, float | None], list[str]]:
    """Scales ``amax / 448``, with ``None`` for an input above 20x the median of its kind."""
    groups: dict[str, list[float]] = {}
    for name, value in amax.items():
        groups.setdefault(kind(shapes[name]), []).append(value)
    median = {group: float(np.median(values)) for group, values in groups.items()}
    table: dict[str, float | None] = {}
    excluded = []
    for name in sorted(amax):
        value = float(amax[name])
        if not np.isfinite(value) or value <= 0:
            raise RuntimeError(f"calibration gave {name} a non-positive or non-finite amax")
        if value > _OUTLIER_RATIO * median[kind(shapes[name])]:
            table[name] = None
            excluded.append(name)
        else:
            table[name] = value / quantization.FP8_E4M3_MAX
    return table, excluded


def calibrate(model_dir: Path, images: Path, count: int) -> None:
    """Record the convolution input maxima and store the scales under the model key."""
    import modelopt.torch.quantization as mtq
    import torch

    from .model import _preprocess_config, _read_config
    from .tests.reference.model import load_model, load_tensors

    raw = _read_config(model_dir)
    config = _preprocess_config(raw)
    checkpoint = Checkpoint.open(model_dir)
    key = quantization.scale_key(raw, checkpoint)
    paths = sorted(images.glob("img_*.jpg"))[:count]
    if len(paths) < count:
        raise RuntimeError(f"{images} has {len(paths)} images, {count} needed; run fetch first")

    # The reference builds its layers from the same tensors; match each convolution to its
    # checkpoint weight by exact value, among the weights of the same shape.
    candidates: dict[tuple[int, ...], list[tuple[str, torch.Tensor]]] = {}
    for key_name, tensor in load_tensors(model_dir).items():
        if key_name.endswith(".weight") and tensor.dim() == 4:
            candidates.setdefault(tuple(tensor.shape), []).append((key_name, tensor.float()))

    def weight_key(weight) -> str | None:
        values = weight.detach().float().cpu()
        for key_name, tensor in candidates.get(tuple(values.shape), []):
            if torch.equal(values, tensor):
                return key_name
        return None

    model = load_model(model_dir).cuda().float().eval()
    convolutions: dict[str, str] = {}
    shapes: dict[str, tuple[int, ...]] = {}
    for module_name, module in model.named_modules():
        if not isinstance(module, torch.nn.Conv2d):
            continue
        found = weight_key(module.weight)
        if found is None:
            raise RuntimeError(f"reference convolution {module_name} matches no checkpoint weight")
        if quantization.is_quantized(tuple(module.weight.shape), module.groups):
            convolutions[module_name] = checkpoint_name(found)
            shapes[checkpoint_name(found)] = tuple(module.weight.shape)

    def forward_loop(network) -> None:
        with torch.no_grad():
            for index, path in enumerate(paths):
                pixels = letterbox(path, config["image_height"], config["image_width"])
                network(torch.from_numpy(pixels).cuda())
                if index % 64 == 0:
                    print(f"calibrated image {index + 1}/{len(paths)}", flush=True)

    model = mtq.quantize(model, mtq.FP8_DEFAULT_CFG, forward_loop)
    amax: dict[str, float] = {}
    for module_name, module in model.named_modules():
        if module_name not in convolutions:
            continue
        quantizer = getattr(module, "input_quantizer", None)
        value = None if quantizer is None else getattr(quantizer, "amax", None)
        if value is None:
            raise RuntimeError(f"ModelOpt recorded no input amax for {module_name}")
        amax[convolutions[module_name]] = float(value.float().max())
    table, excluded = split_outliers(amax, shapes)

    path = Path(__file__).parent / quantization.ACTIVATION_SCALES_FILENAME
    stored = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    stored[key] = table
    path.write_text(json.dumps(dict(sorted(stored.items())), indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(table)} scales for {key!r} to {path}; outliers kept fp16: {excluded}")


def main(argv: list[str] | None = None) -> None:
    """Parse the command line and run ``fetch`` or ``calibrate``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch", help="write COCO validation images")
    fetch.add_argument("--out", type=Path, required=True)
    fetch.add_argument("--count", type=int, default=800)
    run = commands.add_parser("calibrate", help="calibrate one model config")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--images", type=Path, required=True)
    run.add_argument("--count", type=int, default=_CALIBRATION_COUNT)
    args = parser.parse_args(argv)
    if args.command == "fetch":
        fetch_images(args.out, args.count)
    else:
        calibrate(args.model_dir, args.images, args.count)


if __name__ == "__main__":
    main()
