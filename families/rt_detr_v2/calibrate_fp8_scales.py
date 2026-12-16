# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for an RT-DETR v2 model config.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.rt_detr_v2.calibrate_fp8_scales fetch --out images
    python -m families.rt_detr_v2.calibrate_fp8_scales calibrate \
        --model-dir <original RT-DETR v2 checkpoint> --images images

``fetch`` downloads COCO validation images and their boxes (ungated dataset
``detection-datasets/coco``) and writes them as ``img_NNNN.jpg`` plus ``ann.json`` (boxes as
``[x1, y1, x2, y2]`` pixels, labels as the 80-class COCO index the model predicts).
``calibrate`` loads the model in PyTorch (float32) and runs ModelOpt ``FP8_DEFAULT_CFG``
(max calibration) over the first ``--calib-images`` images, resized to the engine input size
the way the runtime does (no normalization), and stores ``input_quantizer.amax / 448`` of
every linear in ``quantization.PARTS`` (named as in the checkpoint) under the model-config key (see
``quantization.scale_key``). The images after the first ``--calib-images`` are left for
evaluation. A projection whose scale is above 20 times the median of its kind (the same
projection in the other decoder layers) is stored as ``null`` and stays in fp16.
``fetch`` needs network access; ``calibrate`` needs a GPU.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, scale_key

_DATASET = "detection-datasets/coco"
_OUTLIER_RATIO = 20.0
_LAYER_INDEX = re.compile(r"(?<=decoder\.layers\.)\d+|(?<=bbox_embed\.)\d+|(?<=class_embed\.)\d+")
# Linear modules the build can quantize, as they are named in the PyTorch model.
_PROJECTION_NAME = re.compile(
    r"^model\.(?:"
    r"encoder\.encoder\.\d+\.layers\.0\.(?:self_attn\.(?:q|k|v|out)_proj|fc1|fc2)"
    r"|decoder\.layers\.\d+\.(?:self_attn\.(?:q|k|v|out)_proj"
    r"|encoder_attn\.(?:value_proj|output_proj|sampling_offsets|attention_weights)|fc1|fc2)"
    r"|enc_output\.0|enc_score_head|enc_bbox_head\.layers\.\d+"
    r"|decoder\.query_pos_head\.layers\.\d+|decoder\.bbox_embed\.\d+\.layers\.\d+"
    r"|decoder\.class_embed\.\d+)$"
)


_MODULE_RENAMES = (
    # transformers 5 names the AIFI stack, the attention output projection and the
    # feed-forward differently from the checkpoint (and from the engine builder).
    (re.compile(r"^model\.encoder\.aifi\."), "model.encoder.encoder."),
    (re.compile(r"\.self_attn\.o_proj$"), ".self_attn.out_proj"),
    (re.compile(r"\.mlp\.(fc[12])$"), r".\1"),
)


def projection_name(module_name: str) -> str | None:
    """Checkpoint name of a PyTorch module path, or None when it is not a quantizable linear."""
    for pattern, replacement in _MODULE_RENAMES:
        module_name = pattern.sub(replacement, module_name)
    return module_name if _PROJECTION_NAME.match(module_name) else None


def projection_kind(name: str) -> str:
    """The name with the decoder-layer index removed, so the same projection of all layers groups."""
    return _LAYER_INDEX.sub("N", name)


def split_outlier_scales(scales: dict[str, float]) -> tuple[dict[str, float | None], list[str]]:
    """Replace the scale of a projection far above the median of its kind by ``None``.

    Returns the table (``None`` marks an unquantized projection) and the sorted names of the
    projections left unquantized.
    """
    by_kind: dict[str, list[float]] = {}
    for name, value in scales.items():
        by_kind.setdefault(projection_kind(name), []).append(value)
    median = {kind: statistics.median(values) for kind, values in by_kind.items()}
    table: dict[str, float | None] = {}
    excluded = []
    for name, value in scales.items():
        if value > _OUTLIER_RATIO * median[projection_kind(name)]:
            table[name] = None
            excluded.append(name)
        else:
            table[name] = value
    return table, sorted(excluded)


def fetch_images(out: Path, count: int) -> None:
    """Write the first ``count`` COCO validation images, and their boxes as ``ann.json``."""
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
    annotations = []
    for name in files:
        parquet = pq.ParquetFile(hf_hub_download(_DATASET, name, repo_type="dataset"))
        for batch in parquet.iter_batches(batch_size=64):
            for row in batch.to_pylist():
                if len(annotations) >= count:
                    break
                path = out / f"img_{len(annotations):04d}.jpg"
                path.write_bytes(row["image"]["bytes"])
                objects = row["objects"]
                annotations.append(
                    {
                        "file": path.name,
                        "width": row["width"],
                        "height": row["height"],
                        "boxes": objects["bbox"],
                        "labels": [int(index) for index in objects["category"]],
                    }
                )
            if len(annotations) >= count:
                break
        if len(annotations) >= count:
            break
    (out / "ann.json").write_text(json.dumps(annotations), encoding="utf-8")
    print(f"wrote {len(annotations)} images to {out}")


def load_image(path: Path, size: int):
    """The engine input of one image: bilinear resize to size x size, scaled to [0, 1]."""
    import numpy as np
    import torch
    from PIL import Image

    picture = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    array = np.asarray(picture, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def calibrate(model_dir: Path, images: Path, calib_images: int) -> None:
    """Run ModelOpt FP8 calibration and store the activation scales under the config key."""
    import modelopt.torch.quantization as mtq
    import torch
    from transformers import RTDetrV2ForObjectDetection

    from . import config as config_module
    from .model import _DEFAULT_IMAGE_SIZE, _load_weights
    from .quantization import projection_names

    cfg = config_module.resolve(model_dir, image_size=_DEFAULT_IMAGE_SIZE)
    # The loader the build uses, so the key (config and weight sums) matches at build time.
    key = scale_key(cfg, _load_weights(Path(model_dir)))

    paths = sorted(images.glob("img_*.jpg"))[:calib_images]
    if not paths:
        raise RuntimeError(f"no images in {images}; run the fetch command first")
    pictures = [load_image(path, cfg["image_size"]) for path in paths]
    model = RTDetrV2ForObjectDetection.from_pretrained(str(model_dir), dtype=torch.float32)
    model = model.cuda().eval()

    def forward_loop(calibration_model) -> None:
        """Feed every calibration image through the model once."""
        with torch.no_grad():
            for start in range(0, len(pictures), 8):
                calibration_model(pixel_values=torch.stack(pictures[start : start + 8]).cuda())

    model = mtq.quantize(model, mtq.FP8_DEFAULT_CFG, forward_loop)

    scales: dict[str, float] = {}
    for name, module in model.named_modules():
        checkpoint_name = projection_name(name)
        if checkpoint_name is None or not hasattr(module, "input_quantizer"):
            continue
        amax = module.input_quantizer.amax
        if amax is not None and float(amax) > 0:
            scales[checkpoint_name] = float(amax) / FP8_E4M3_MAX
    # Every projection must be calibrated: a partial table would build a half-quantized
    # engine without any error.
    expected = set(projection_names(cfg))
    if set(scales) != expected:
        raise RuntimeError(
            f"calibration missed {len(expected - set(scales))} projections, "
            f"for example {sorted(expected - set(scales))[:3]}"
        )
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
    fetch.add_argument("--count", type=int, default=600)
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
