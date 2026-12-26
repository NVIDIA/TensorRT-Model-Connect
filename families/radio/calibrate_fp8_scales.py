# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for a C-RADIO model config.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.radio.calibrate_fp8_scales fetch --out images
    python -m families.radio.calibrate_fp8_scales calibrate \\
        --model-dir <original C-RADIO checkpoint> --images images

``fetch`` writes the first COCO val2017 images of the ungated ``detection-datasets/coco``
dataset (first parquet file, pinned revision) as jpg files; it needs ``pyarrow``. ``calibrate`` loads
the official PyTorch model of the checkpoint, runs ModelOpt ``FP8_DEFAULT_CFG`` (max
calibration) over the first ``--calib-images`` images (shortest edge resized to 432 with
bicubic resampling, centre crop to 432 x 432, RGB in [0, 1], the engine input), and stores
``input_quantizer.amax / 448`` of every block projection under the model-config key (see
``quantization.scale_key``). A projection whose scale is more than ``OUTLIER_RATIO`` times
the median of its kind, and every projection of the model config's ``UNQUANTIZED_BLOCKS``,
is stored as ``null`` and stays unquantized. The images after the
first ``--calib-images`` are left for evaluation. ``fetch`` needs network access;
``calibrate`` needs a GPU.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    BLOCK_PROJECTIONS,
    FP8_E4M3_MAX,
    OUTLIER_RATIO,
    UNQUANTIZED_BLOCKS,
    projections,
    scale_key,
)

_DATASET = "detection-datasets/coco"
_DATASET_REVISION = "cf0b22332314a937e9dc8a1957b21725430bb41d"
_PROJECTION_NAME = re.compile(
    r"^radio_model\.(model\.blocks\.\d+\.(?:attn\.(?:qkv|proj)|mlp\.fc[12]))$"
)


def projection_name(module_name: str) -> str | None:
    """Checkpoint name of a PyTorch module path, or None when it is not a quantized projection."""
    match = _PROJECTION_NAME.match(module_name)
    return match.group(1) if match else None


def fetch_images(out: Path, count: int) -> None:
    """Write the first ``count`` COCO validation images to ``out``."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files

    out.mkdir(parents=True, exist_ok=True)
    files = sorted(
        name
        for name in list_repo_files(_DATASET, repo_type="dataset", revision=_DATASET_REVISION)
        if name.startswith("data/val-") and name.endswith(".parquet")
    )
    written = 0
    for name in files:
        path = hf_hub_download(_DATASET, name, repo_type="dataset", revision=_DATASET_REVISION)
        for row in pq.read_table(path, columns=["image"]).to_pylist():
            (out / f"img_{written:04d}.jpg").write_bytes(row["image"]["bytes"])
            written += 1
            if written >= count:
                print(f"wrote {written} images to {out}")
                return
    print(f"wrote {written} images to {out}")


def load_pixels(path: Path, size: int):
    """Shortest edge to ``size`` (bicubic), centre crop, HWC float32 RGB in [0, 1]."""
    import numpy as np
    from PIL import Image

    image = Image.open(path).convert("RGB")
    width, height = image.size
    ratio = size / min(width, height)
    image = image.resize(
        (max(size, round(width * ratio)), max(size, round(height * ratio))), Image.BICUBIC
    )
    width, height = image.size
    left, top = (width - size) // 2, (height - size) // 2
    image = image.crop((left, top, left + size, top + size))
    return np.asarray(image, dtype=np.float32) / np.float32(255)


def mark_outliers(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace the scale of every outlier projection by None.

    An outlier is a scale more than ``OUTLIER_RATIO`` times the median of its kind (the same
    projection in every block): one 8-bit scale over such an input loses the other values.
    """
    marked: dict[str, float | None] = dict(scales)
    for stem in BLOCK_PROJECTIONS:
        kind = {name: v for name, v in scales.items() if name.endswith(f".{stem}")}
        median = statistics.median(kind.values())
        for name, value in kind.items():
            if value > OUTLIER_RATIO * median:
                marked[name] = None
    return marked


def drop_blocks(scales: dict[str, float | None], blocks) -> dict[str, float | None]:
    """Store ``None`` for every projection of ``blocks``; they stay unquantized."""
    return {
        name: None if int(name.split(".")[2]) in blocks else value for name, value in scales.items()
    }


def calibrate(model_dir: Path, images: Path, calib_images: int) -> None:
    """Run ModelOpt FP8 calibration and store the activation scales under the config key."""
    import modelopt.torch.quantization as mtq
    import torch
    from safetensors.torch import load_file
    from transformers import AutoConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    from . import checkpoint as ckpt

    ckpt.load_checkpoint(model_dir)  # refuses any other model config
    key = scale_key(ckpt.HIDDEN, ckpt.LAYERS, ckpt.MLP_WIDTH, ckpt.HEADS, ckpt.IMAGE_SIZE)
    config = AutoConfig.from_pretrained(
        str(model_dir), local_files_only=True, trust_remote_code=True
    )
    reference_class = get_class_from_dynamic_module(
        config.auto_map["AutoModel"], str(model_dir), local_files_only=True
    )
    model = reference_class(config)
    model.load_state_dict(load_file(Path(model_dir) / "model.safetensors"), strict=True)
    model = model.cuda().eval()
    paths = [images / f"img_{index:04d}.jpg" for index in range(calib_images)]
    paths = [path for path in paths if path.is_file()]
    if not paths:
        raise RuntimeError(f"no images in {images}; run the fetch command first")

    def forward_loop(calibration_model) -> None:
        """Run every calibration image through the model once."""
        with torch.no_grad():
            for path in paths:
                pixels = load_pixels(path, ckpt.IMAGE_SIZE).transpose(2, 0, 1).copy()
                calibration_model(torch.from_numpy(pixels).unsqueeze(0).cuda())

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
    expected = set(projections(ckpt.LAYERS))
    if set(scales) != expected:
        raise RuntimeError(f"calibration missed {sorted(expected - set(scales))[:4]}")

    marked = mark_outliers(scales)
    outliers = sorted(name for name, value in marked.items() if value is None)
    print(f"{len(paths)} images; outliers left unquantized (> {OUTLIER_RATIO}x median): {outliers}")
    marked = drop_blocks(marked, UNQUANTIZED_BLOCKS.get(key, ()))

    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = dict(sorted(marked.items(), key=lambda item: _order(item[0])))
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(marked)} entries for {key!r} to {path}")


def _order(name: str) -> tuple[int, int]:
    """Block index, then the projection's position in ``BLOCK_PROJECTIONS``."""
    _, _, index, rest = name.split(".", 3)
    return int(index), BLOCK_PROJECTIONS.index(rest)


def main() -> None:
    """Parse the command line and run the fetch or calibrate command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch")
    fetch.add_argument("--out", type=Path, required=True)
    fetch.add_argument("--count", type=int, default=640)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--images", type=Path, required=True)
    run.add_argument("--calib-images", type=int, default=512)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch_images(args.out, args.count)
    else:
        calibrate(args.model_dir, args.images, args.calib_images)


if __name__ == "__main__":
    main()
