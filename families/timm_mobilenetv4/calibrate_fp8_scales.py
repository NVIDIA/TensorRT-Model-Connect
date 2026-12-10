# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for a timm MobileNetV4 model config.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.timm_mobilenetv4.calibrate_fp8_scales fetch --out images
    python -m families.timm_mobilenetv4.calibrate_fp8_scales calibrate \
        --model-dir <original timm MobileNetV4 checkpoint> --images images

``fetch`` streams ImageNet validation images (with their class index) from the ungated
``clip-benchmark/wds_imagenet1k`` dataset: every 25th image of each shard, shuffled with a
fixed seed, written as ``img_NNNN.jpg`` with a ``.cls`` label each. ``calibrate`` loads the
model in PyTorch (timm, float32), runs ModelOpt ``FP8_DEFAULT_CFG`` (max calibration) over the
first ``--calib-images`` images with the checkpoint's own preprocessing, and stores
``input_quantizer.amax / 448`` of every quantized convolution under the model-config key (see
``quantization.scale_key``). The other images are left for evaluation. ``fetch`` needs
network access; ``calibrate`` needs a GPU, ``timm`` and ``nvidia-modelopt``.

A convolution whose input scale is more than 20 times the median of all quantized
convolutions has a massive activation and is not quantized: its entry is stored as ``null``,
so the build leaves it in fp16 on purpose, while a convolution that is missing from the file
is an error. The quantized convolutions are listed by ``quantization.pointwise_convolutions``.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import tarfile
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    pointwise_convolutions,
    scale_key,
)

_DATASET = "datasets/clip-benchmark/wds_imagenet1k"
_OUTLIER_RATIO = 20.0
_VALIDATION_IMAGES = 50_000


def split_outlier_scales(scales: dict[str, float]) -> tuple[dict[str, float | None], list[str]]:
    """Replace a scale far above the median of all scales by ``None``.

    Returns the table (``None`` marks an unquantized convolution) and the sorted names of the
    convolutions left unquantized.
    """
    median = statistics.median(scales.values())
    table: dict[str, float | None] = {}
    excluded = []
    for name, value in scales.items():
        if value > _OUTLIER_RATIO * median:
            table[name] = None
            excluded.append(name)
        else:
            table[name] = value
    return table, sorted(excluded)


def fetch_images(out: Path, count: int) -> None:
    """Write about ``count`` validation images spread over every class, and their labels."""
    from huggingface_hub import HfFileSystem

    out.mkdir(parents=True, exist_ok=True)
    fs = HfFileSystem()
    stride = max(1, _VALIDATION_IMAGES // count)
    shards = sorted(
        (path for path in fs.ls(f"{_DATASET}/test", detail=False) if path.endswith(".tar")),
        key=lambda path: int(Path(path).stem),
    )
    kept: list[tuple[bytes, int]] = []
    for shard in shards:
        samples: dict[str, dict[str, bytes]] = {}
        with fs.open(shard, "rb") as handle:
            with tarfile.open(fileobj=handle, mode="r|") as archive:
                for member in archive:
                    stem, suffix = Path(member.name).stem, Path(member.name).suffix
                    if suffix not in (".jpg", ".cls"):
                        continue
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
        pictures.append(Image.open(path).convert("RGB"))
        labels.append(int((images / f"img_{index:04d}.cls").read_text()))
    return pictures, labels


def load_timm_model(model_dir: Path):
    """The checkpoint as a timm model in float32 and the family's evaluation transform."""
    import timm
    import torch

    raw = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    model = timm.create_model(
        raw["architecture"],
        pretrained=True,
        pretrained_cfg_overlay={"file": str(Path(model_dir) / "model.safetensors")},
    )
    model = model.to(torch.float32).eval()
    # The checkpoint's pretrained_cfg, as the family builds from it (resolving the data
    # config from the model alone can pick another input size).
    pretrained = raw["pretrained_cfg"]
    transform = timm.data.create_transform(
        input_size=tuple(pretrained["input_size"]),
        interpolation=pretrained["interpolation"],
        mean=tuple(pretrained["mean"]),
        std=tuple(pretrained["std"]),
        crop_pct=float(pretrained["crop_pct"]),
        crop_mode=pretrained["crop_mode"],
    )
    return model, transform


def calibrate(model_dir: Path, images: Path, calib_images: int) -> None:
    """Run ModelOpt FP8 calibration and store the activation scales under the config key."""
    import modelopt.torch.quantization as mtq
    import torch

    from .config import ModelConfig
    from .model import _TimmMobilenetv4Model

    config = ModelConfig.from_dir(Path(model_dir))
    # The loader the build uses, so the key (config and weight sums) matches at build time.
    weights = _TimmMobilenetv4Model().load_weights(str(model_dir), config, precision="fp16")
    resolved = config.raw["_timm_mobilenetv4_config"]
    blocks = resolved["blocks"]
    key = scale_key(
        config.architecture,
        (resolved["image_size_h"], resolved["image_size_w"]),
        blocks,
        weights,
    )
    expected = set(pointwise_convolutions(blocks, weights))

    pictures, _ = load_images(images, 0, calib_images)
    if not pictures:
        raise RuntimeError(f"no images in {images}; run the fetch command first")
    model, transform = load_timm_model(model_dir)
    model = model.cuda()

    def forward_loop(calibration_model) -> None:
        """Feed every calibration image through the model once."""
        with torch.no_grad():
            for start in range(0, len(pictures), 16):
                batch = torch.stack([transform(p) for p in pictures[start : start + 16]])
                calibration_model(batch.cuda())

    model = mtq.quantize(model, mtq.FP8_DEFAULT_CFG, forward_loop)

    scales: dict[str, float] = {}
    for name, module in model.named_modules():
        if name not in expected or not hasattr(module, "input_quantizer"):
            continue
        amax = module.input_quantizer.amax
        if amax is not None and float(amax) > 0:
            scales[name] = float(amax) / FP8_E4M3_MAX
    # Every convolution must be calibrated: a partial table would build a half-quantized
    # engine without any error.
    if set(scales) != expected:
        raise RuntimeError(f"calibration missed {sorted(expected - set(scales))}")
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
    fetch.add_argument("--count", type=int, default=2000)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--images", type=Path, required=True)
    run.add_argument("--calib-images", type=int, default=500)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch_images(args.out, args.count)
    else:
        calibrate(args.model_dir, args.images, args.calib_images)


if __name__ == "__main__":
    main()
