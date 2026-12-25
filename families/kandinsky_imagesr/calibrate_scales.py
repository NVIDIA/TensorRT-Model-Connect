# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer script: calibrate the static FP8 activation scales of the Kandinsky ImageSR DiT.

Runs the upstream ``KandinskyImageSRPipeline`` (the reference package of
``tests/reference-source.json``) in BF16 over real photos and records the absolute maximum of
the input of every quantizable DiT projection. The photos are COCO 2017 validation images from
the first parquet shard of the ungated ``detection-datasets/coco`` dataset (every
``EVAL_STRIDE``-th row is skipped and left for evaluation), center-cropped to a square and
resized to one low-resolution tile; the upscale factor cycles through ``FACTORS`` and the
creativity preset is drawn from 0 to 8 with a fixed seed. The scale is ``amax / 448`` (max
calibration, the statistic of ModelOpt ``FP8_DEFAULT_CFG``). A projection whose amax is above 20x the median of its kind is written as ``null`` and
stays BF16. Users never run this script: ``--quantization fp8`` reads the packaged JSON. Needs a GPU, ``pyarrow`` and the reference source checkout::

    python -m families.kandinsky_imagesr.calibrate_scales /path/to/Kandinsky-ImageSR-2.0 \
        --reference-source /path/to/kandinsky-image-sr --count 64
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import sys

from .quantization import (
    FP8_E4M3_MAX,
    OUTLIER_FACTOR,
    SCALES_PATH,
    model_key,
    projection_kind,
    projection_names,
    weight_sums,
)

DATASET = "detection-datasets/coco"
DATASET_REVISION = "cf0b22332314a937e9dc8a1957b21725430bb41d"
DATASET_FILE = "data/val-00000-of-00002-c4f2e391ee4aba11.parquet"
EVAL_STRIDE = 12
FACTORS = (4, 2, 4, 2, 1)


def is_calibration_row(row: int) -> bool:
    """Rows used for calibration; every ``EVAL_STRIDE``-th row is kept for evaluation."""
    return row % EVAL_STRIDE != 0


def load_images(count: int, calibration: bool = True):
    """The first ``count`` calibration (or evaluation) images as RGB PIL images."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from PIL import Image

    path = hf_hub_download(DATASET, DATASET_FILE, repo_type="dataset", revision=DATASET_REVISION)
    pictures, row = [], 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=16, columns=["image"]):
        for record in batch.to_pylist():
            if is_calibration_row(row) == calibration:
                pictures.append(Image.open(io.BytesIO(record["image"]["bytes"])).convert("RGB"))
                if len(pictures) == count:
                    return pictures
            row += 1
    return pictures


def low_resolution_tile(image, factor: int, tile_size: int = 1024):
    """Center square of ``image`` resized to the low-resolution side of one output tile."""
    from PIL import Image

    side = min(image.size)
    left, top = (image.size[0] - side) // 2, (image.size[1] - side) // 2
    square = image.crop((left, top, left + side, top + side))
    return square.resize((tile_size // factor, tile_size // factor), Image.BICUBIC)


def scales_from_amax(amax: dict[str, float]) -> dict[str, float | None]:
    """FP8 activation scales; ``None`` for a projection above ``OUTLIER_FACTOR`` x the median of its kind."""
    import numpy as np

    kinds: dict[str, list[float]] = {}
    for name, value in amax.items():
        kinds.setdefault(projection_kind(name), []).append(value)
    medians = {kind: float(np.median(values)) for kind, values in kinds.items()}
    result: dict[str, float | None] = {}
    for name, value in amax.items():
        if not value > 0 or value > OUTLIER_FACTOR * medians[projection_kind(name)]:
            result[name] = None
        else:
            result[name] = float(value) / FP8_E4M3_MAX
    return result


def calibrate(model_dir: Path, reference_source: Path, images) -> dict[str, float]:
    """``{projection: amax}`` of the DiT projection inputs over ``images``."""
    import numpy as np
    import torch

    sys.path.insert(0, str(Path(reference_source) / "src"))
    from kandinsky_image_sr.pipeline import KandinskyImageSRPipeline

    pipe = KandinskyImageSRPipeline.from_pretrained(
        str(model_dir), torch_dtype=torch.bfloat16, local_files_only=True, use_safetensors=True
    ).to("cuda")
    names = projection_names(len(pipe.transformer.visual_transformer_blocks))
    amax = dict.fromkeys(names, 0.0)

    def hook(name: str):
        def record(_module, args):
            amax[name] = max(amax[name], float(args[0].detach().abs().amax().float()))

        return record

    handles = [
        pipe.transformer.get_submodule(name).register_forward_pre_hook(hook(name)) for name in names
    ]
    rng = np.random.default_rng(0)
    try:
        with torch.inference_mode():
            for index, image in enumerate(images):
                factor = FACTORS[index % len(FACTORS)]
                pipe(
                    low_resolution_tile(image, factor),
                    upscale_factor=factor,
                    creativity=int(rng.integers(0, 9)),
                    output_type="np",
                )
    finally:
        for handle in handles:
            handle.remove()
    return amax


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--reference-source", type=Path, required=True)
    parser.add_argument("--count", type=int, default=64, help="calibration images (one tile each)")
    parser.add_argument("-o", "--output", type=Path, default=SCALES_PATH)
    args = parser.parse_args(argv)

    from .checkpoint import SafetensorsStore, expected_transformer_tensors, parse_pipeline_config

    cfg = parse_pipeline_config(args.model_dir)
    store = SafetensorsStore(
        args.model_dir / "transformer", expected_transformer_tensors(cfg.transformer)
    )
    amax = calibrate(args.model_dir, args.reference_source, load_images(args.count))
    scales = scales_from_amax(amax)
    payload = {
        "model": model_key(cfg.transformer),
        "weight_abs_sums": weight_sums(store),
        "calibration": f"{args.count} COCO val2017 tiles, upscale factors {list(FACTORS)}",
        "scales": scales,
    }
    args.output.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    skipped = sorted(name for name, value in scales.items() if value is None)
    print(f"{payload['model']}: {len(scales)} projections, BF16: {skipped}")


if __name__ == "__main__":
    main()
