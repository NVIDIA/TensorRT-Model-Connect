# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the FP8 activation scales of a FLAVA image encoder.

Not used when building an engine. Calibrate each supported checkpoint and commit the
updated ``fp8_activation_scales.json``::

    python -m families.flava.calibrate_fp8_scales fetch --out images
    python -m families.flava.calibrate_fp8_scales calibrate \\
        --model-dir <original FLAVA checkpoint> --images images

``fetch`` streams ImageNet validation images (with their class index) from the ungated
``clip-benchmark/wds_imagenet1k`` dataset at a pinned revision and writes them as jpg
files with a ``.cls`` label each, plus the class names. The dataset is sorted by class, so
``fetch`` keeps every ``stride``-th image of every shard and shuffles them with a fixed
seed: the first ``--calib-images`` files calibrate and the rest are left for evaluation.
``calibrate`` runs the first ``--calib-images`` images through the Transformers fp32
image encoder with forward pre-hooks on the quantized projections and stores
``max(abs(input)) / 448`` per projection (the statistic of ModelOpt max calibration)
under the checkpoint key (see ``quantization.scale_key``). A partial table is refused.
``fetch`` needs network access.
"""

from __future__ import annotations

import argparse
import json
import random
import tarfile
from pathlib import Path

from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, projections, scale_key

DATASET = "clip-benchmark/wds_imagenet1k"
DATASET_REVISION = "b24c7a5a3ef12df09089055d1795e2ce7c7e7397"
_VALIDATION_IMAGES = 50000
CALIBRATION_IMAGES = 500


def fetch(out: Path, count: int) -> None:
    """Write about ``count`` validation images spread over every class, and their labels."""
    from huggingface_hub import HfFileSystem

    out.mkdir(parents=True, exist_ok=True)
    fs = HfFileSystem()
    root = f"datasets/{DATASET}@{DATASET_REVISION}"
    (out / "classnames.txt").write_bytes(fs.read_bytes(f"{root}/classnames.txt"))
    stride = max(1, _VALIDATION_IMAGES // count)
    shards = sorted(
        (path for path in fs.ls(f"{root}/test", detail=False) if path.endswith(".tar")),
        key=lambda path: int(Path(path).stem),
    )
    kept: list[tuple[bytes, int]] = []
    for shard in shards:
        samples: dict[str, dict[str, bytes]] = {}
        with fs.open(shard, "rb") as handle, tarfile.open(fileobj=handle, mode="r|") as archive:
            for member in archive:
                stem, suffix = Path(member.name).stem, Path(member.name).suffix
                if suffix in (".jpg", ".cls"):
                    samples.setdefault(stem, {})[suffix] = archive.extractfile(member).read()
        for position, stem in enumerate(sorted(samples)):
            if position % stride == 0 and {".jpg", ".cls"} <= set(samples[stem]):
                kept.append((samples[stem][".jpg"], int(samples[stem][".cls"])))
    random.Random(0).shuffle(kept)
    for index, (jpg, label) in enumerate(kept[:count]):
        (out / f"img_{index:04d}.jpg").write_bytes(jpg)
        (out / f"img_{index:04d}.cls").write_text(str(label))
    print(f"wrote {min(count, len(kept))} images to {out}")


def load_images(images: Path, start: int, stop: int):
    """RGB PIL images ``start..stop`` of the fetched set and their class indices."""
    from PIL import Image

    pictures, labels = [], []
    for index in range(start, stop):
        path = images / f"img_{index:04d}.jpg"
        if not path.is_file():
            break
        with Image.open(path) as image:
            pictures.append(image.convert("RGB"))
        labels.append(int(path.with_suffix(".cls").read_text()))
    return pictures, labels


def module_name(name: str) -> str:
    """``FlavaModel`` module path of a checkpoint projection name (``flava.`` dropped)."""
    return name.removeprefix("flava.")


def collect_amax(model, processor, pictures, names) -> dict[str, float]:
    """``max(abs(input))`` of the projections ``names`` over every picture."""
    import torch

    modules = dict(model.named_modules())
    amax = dict.fromkeys(names, 0.0)

    def hook(name):
        def record(_module, inputs):
            amax[name] = max(amax[name], float(inputs[0].detach().abs().max()))

        return record

    handles = [modules[module_name(name)].register_forward_pre_hook(hook(name)) for name in names]
    try:
        with torch.inference_mode():
            for start in range(0, len(pictures), 16):
                pixels = processor(images=pictures[start : start + 16], return_tensors="pt")
                model.get_image_features(pixel_values=pixels["pixel_values"].to(model.device))
    finally:
        for handle in handles:
            handle.remove()
    return amax


def calibrate(model_dir: Path, images: Path, count: int) -> None:
    """Store the activation scales of the quantized projections under the checkpoint key."""
    import torch
    from transformers import FlavaImageProcessor, FlavaModel

    from .model import resolve

    cfg, _ = resolve(model_dir)
    weights = torch.load(model_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
    key = scale_key(cfg, {name: value.float().numpy() for name, value in weights.items()})
    del weights
    processor = FlavaImageProcessor.from_pretrained(model_dir)
    model = FlavaModel.from_pretrained(model_dir, dtype=torch.float32)
    model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    pictures, _ = load_images(images, 0, count)
    if not pictures:
        raise RuntimeError(f"no images in {images}; run the fetch command first")
    names = projections(cfg)
    amax = collect_amax(model, processor, pictures, names)
    missing = sorted(name for name, value in amax.items() if not value > 0)
    if missing:
        raise RuntimeError(f"calibration saw no input for {len(missing)} projections: {missing}")
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = {name: amax[name] / FP8_E4M3_MAX for name in names}
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(amax)} scales from {len(pictures)} images for {key!r} to {path}")


def main(argv=None) -> None:
    """Parse the command line and run the fetch or calibrate command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fetch_parser = commands.add_parser("fetch")
    fetch_parser.add_argument("--out", type=Path, required=True)
    fetch_parser.add_argument("--count", type=int, default=1500)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--images", type=Path, required=True)
    run.add_argument("--calib-images", type=int, default=CALIBRATION_IMAGES)
    args = parser.parse_args(argv)
    if args.command == "fetch":
        fetch(args.out, args.count)
    else:
        calibrate(args.model_dir, args.images, args.calib_images)


if __name__ == "__main__":
    main()
