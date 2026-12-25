# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for an UperNet Swin model config.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.upernet.calibrate_fp8_scales fetch --out images
    python -m families.upernet.calibrate_fp8_scales calibrate \
        --model-dir <original UperNet checkpoint> --images images

``fetch`` downloads the ADE20K validation set (scene parsing, 2000 images with their label
maps) from the ``zhoubolei/scene_parse_150`` dataset and writes ``img_XXXXX.jpg`` and
``ann_XXXXX.png`` files. ``calibrate`` loads the model in PyTorch (transformers, float32,
TF32 off), runs ModelOpt ``FP8_DEFAULT_CFG`` (max calibration) over ``--calib-images``
images resized to the checkpoint's input size, and stores ``input_quantizer.amax / 448`` of
every quantized layer under the model-config key (see ``quantization.scale_key``). The other
images (``split_indices``) are left for evaluation. ``fetch`` needs network access;
``calibrate`` needs a GPU, ``transformers`` and ``nvidia-modelopt``.

A layer whose input scale is more than 20 times the median of the same layer kind has a
massive activation and is not quantized: its entry is stored as ``null``, so the build
leaves it in fp16 on purpose, while a layer that is missing from the file is an error. The
quantized layers are listed by ``quantization.layer_names``.
"""

from __future__ import annotations

import argparse
import io
import json
import statistics
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    layer_kind,
    layer_names,
    scale_key,
)

_DATASET = "zhoubolei/scene_parse_150"
_PARQUET = "scene_parsing/validation/0000.parquet"
_OUTLIER_RATIO = 20.0


def split_outlier_scales(scales: dict[str, float]) -> tuple[dict[str, float | None], list[str]]:
    """Replace the scale of a layer far above the median of its kind by ``None``.

    Returns the table (``None`` marks an unquantized layer) and the sorted names of the
    layers left unquantized.
    """
    by_kind: dict[str, list[float]] = {}
    for name, value in scales.items():
        by_kind.setdefault(layer_kind(name), []).append(value)
    median = {kind: statistics.median(values) for kind, values in by_kind.items()}
    table: dict[str, float | None] = {}
    excluded = []
    for name, value in scales.items():
        if value > _OUTLIER_RATIO * median[layer_kind(name)]:
            table[name] = None
            excluded.append(name)
        else:
            table[name] = value
    return table, sorted(excluded)


def fetch_images(out: Path, count: int) -> None:
    """Write ``count`` ADE20K validation images and label maps, spread evenly over the set."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(_DATASET, _PARQUET, repo_type="dataset", revision="refs/convert/parquet")
    parquet = pq.ParquetFile(path)
    total = parquet.metadata.num_rows
    out.mkdir(parents=True, exist_ok=True)
    stride = max(total // count, 1)
    position = written = 0
    for batch in parquet.iter_batches(batch_size=32):
        for row in batch.to_pylist():
            if position % stride == 0 and written < count:
                (out / f"img_{written:05d}.jpg").write_bytes(row["image"]["bytes"])
                (out / f"ann_{written:05d}.png").write_bytes(row["annotation"]["bytes"])
                written += 1
            position += 1
    print(f"wrote {written} images to {out}")


def split_indices(total: int, calib_images: int) -> tuple[list[int], list[int]]:
    """Calibration and held-out image indices, both spread over the set."""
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
        pictures.append(Image.open(io.BytesIO(path.read_bytes())).convert("RGB"))
    return pictures


def preprocess(picture, height: int, width: int, mean, std):
    """Resize to the engine input and normalize, like the native runtime: float32 CHW array."""
    import numpy as np
    from PIL import Image

    resized = picture.resize((width, height), Image.BILINEAR)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    array = (array - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return np.ascontiguousarray(array.transpose(2, 0, 1))


def calibrate(model_dir: Path, images: Path, calib_images: int) -> None:
    """Run ModelOpt FP8 calibration and store the activation scales under the config key."""
    import modelopt.torch.quantization as mtq
    import numpy as np
    import torch
    from safetensors import safe_open
    from transformers import UperNetForSemanticSegmentation

    from .model import preprocessing

    config = json.loads((model_dir / "config.json").read_text())
    processor = json.loads((model_dir / "preprocessor_config.json").read_text())
    height, width = preprocessing(processor)
    # The tensors the build reads, so the key (config and weight sums) matches at build time.
    with safe_open(str(model_dir / "model.safetensors"), framework="numpy") as source:
        weights = {name: source.get_tensor(name) for name in source.keys()
                   if name.startswith(("backbone.", "decode_head."))}
    key = scale_key(config, weights, height, width)

    total = len(list(images.glob("img_*.jpg")))
    calibration, _ = split_indices(total, calib_images)
    pictures = load_images(images, calibration)
    if not pictures:
        raise RuntimeError(f"no images in {images}; run the fetch command first")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = UperNetForSemanticSegmentation.from_pretrained(
        str(model_dir), dtype=torch.float32, attn_implementation="eager").eval().cuda()
    mean, std = processor["image_mean"], processor["image_std"]

    def forward_loop(calibration_model) -> None:
        """Feed every calibration image through the model once."""
        with torch.no_grad():
            for start in range(0, len(pictures), 8):
                batch = np.stack([preprocess(p, height, width, mean, std)
                                  for p in pictures[start:start + 8]])
                calibration_model(pixel_values=torch.from_numpy(batch).cuda())

    model = mtq.quantize(model, mtq.FP8_DEFAULT_CFG, forward_loop)
    expected = set(layer_names(config, weights))
    scales: dict[str, float] = {}
    for name, module in model.named_modules():
        if name not in expected or not hasattr(module, "input_quantizer"):
            continue
        amax = module.input_quantizer.amax
        if amax is None or not float(amax) > 0:
            continue
        scales[name] = float(amax) / FP8_E4M3_MAX
    # Every layer must be calibrated: a partial table would build a half-quantized engine
    # without any error.
    if set(scales) != expected:
        raise RuntimeError(f"calibration missed {sorted(expected - set(scales))[:5]}")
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
    run.add_argument("--calib-images", type=int, default=128)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch_images(args.out, args.count)
    else:
        calibrate(args.model_dir, args.images, args.calib_images)


if __name__ == "__main__":
    main()
