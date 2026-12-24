# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the FP8 activation scales of a DiT (BEiT) checkpoint.

Not used when building an engine. Calibrate each supported checkpoint and commit the
updated ``fp8_activation_scales.json``::

    python -m families.beit.calibrate_fp8_scales fetch --out documents
    python -m families.beit.calibrate_fp8_scales calibrate \\
        --model-dir <original DiT checkpoint> --images documents/validation

``fetch`` downloads the ``validation`` and ``test`` splits (400 document images each, 25 per
RVL-CDIP class) of the ungated ``jordyvl/rvl_cdip_100_examples_per_class`` dataset at a
pinned revision and writes them as png files with a ``.cls`` label file each. ``validation``
calibrates; ``test`` is left for evaluation.
``calibrate`` runs the images through the Transformers fp32 model with forward pre-hooks
on the quantized projections and stores ``max(abs(input)) / 448`` per projection (the
statistic of ModelOpt max calibration) under the checkpoint key (see
``quantization.scale_key``). A partial table is refused. ``fetch`` needs network access.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, projections, scale_key

DATASET = "jordyvl/rvl_cdip_100_examples_per_class"
DATASET_REVISION = "23c07577ae7d98d696806b794289926673929de6"
SPLITS = ("validation", "test")


def fetch(out: Path) -> None:
    """Write every image of the two splits with its class index."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    files = HfApi().list_repo_files(DATASET, repo_type="dataset", revision=DATASET_REVISION)
    for split in SPLITS:
        directory = out / split
        directory.mkdir(parents=True, exist_ok=True)
        (name,) = [path for path in files if path.startswith(f"data/{split}-")]
        local = hf_hub_download(DATASET, name, repo_type="dataset", revision=DATASET_REVISION)
        table = pq.read_table(local).to_pylist()
        for index, row in enumerate(table):
            (directory / f"doc_{index:04d}.png").write_bytes(_png(row["image"]["bytes"]))
            (directory / f"doc_{index:04d}.cls").write_text(str(int(row["label"])))
        print(f"wrote {len(table)} {split} images to {directory}")


def _png(data: bytes) -> bytes:
    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
    return buffer.getvalue()


def load_images(directory: Path, limit: int | None = None):
    """RGB PIL images of a fetched split, in file order, and their class indices."""
    from PIL import Image

    pictures, labels = [], []
    for path in sorted(directory.glob("doc_*.png"))[:limit]:
        with Image.open(path) as image:
            pictures.append(image.convert("RGB"))
        labels.append(int(path.with_suffix(".cls").read_text()))
    return pictures, labels


def collect_amax(model, processor, pictures, names) -> dict[str, float]:
    """``max(abs(input))`` of the Linear modules ``names`` over every picture."""
    import torch

    modules = dict(model.named_modules())
    amax = dict.fromkeys(names, 0.0)

    def hook(name):
        def record(_module, inputs):
            amax[name] = max(amax[name], float(inputs[0].detach().abs().max()))

        return record

    handles = [modules[name].register_forward_pre_hook(hook(name)) for name in names]
    try:
        with torch.inference_mode():
            for start in range(0, len(pictures), 16):
                pixels = processor(images=pictures[start : start + 16], return_tensors="pt")
                model(pixel_values=pixels["pixel_values"].to(model.device))
    finally:
        for handle in handles:
            handle.remove()
    return amax


def calibrate(model_dir: Path, images: Path, limit: int | None) -> None:
    """Store the activation scales of the quantized projections under the checkpoint key."""
    import torch
    from transformers import AutoImageProcessor, BeitForImageClassification

    from .checkpoint import load_weights
    from .config import load_config

    weights = load_weights(model_dir, load_config(model_dir))
    key = scale_key(weights)
    processor = AutoImageProcessor.from_pretrained(model_dir, use_fast=False)
    model = BeitForImageClassification.from_pretrained(model_dir, use_safetensors=False)
    model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    pictures, _ = load_images(images, limit)
    if not pictures:
        raise RuntimeError(f"no images in {images}; run the fetch command first")
    amax = collect_amax(model, processor, pictures, projections())
    missing = sorted(name for name, value in amax.items() if not value > 0)
    if missing:
        raise RuntimeError(f"calibration saw no input for {len(missing)} projections: {missing}")
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = {name: amax[name] / FP8_E4M3_MAX for name in sorted(amax)}
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(amax)} scales from {len(pictures)} images for {key!r} to {path}")


def main(argv=None) -> None:
    """Parse the command line and run the fetch or calibrate command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fetch_parser = commands.add_parser("fetch")
    fetch_parser.add_argument("--out", type=Path, required=True)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--images", type=Path, required=True)
    run.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)
    if args.command == "fetch":
        fetch(args.out)
    else:
        calibrate(args.model_dir, args.images, args.limit)


if __name__ == "__main__":
    main()
