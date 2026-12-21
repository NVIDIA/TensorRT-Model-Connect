# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for an X-CLIP model config.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.x_clip.calibrate_fp8_scales fetch --out images
    python -m families.x_clip.calibrate_fp8_scales calibrate \
        --model-dir <original X-CLIP checkpoint> --images images

``fetch`` downloads the first ``--count`` COCO validation images and the 80 COCO class
names (ungated dataset ``detection-datasets/coco``) and writes them as ``img_NNNN.jpg``
plus ``classnames.txt``. ``calibrate`` turns each of the first ``--calib-images`` images
into a 32-frame camera pan (``pan_clip``: shortest side resized to 256, then 32 crops of
224 x 224 moving one pixel down and right per frame, the motion of the E2E clips), loads
the model in PyTorch and runs ModelOpt ``FP8_DEFAULT_CFG`` (max calibration) while the
full model scores each clip against ``--prompts-per-clip`` class prompts (``a video of
<class>``, taken round-robin over the 80 classes). It stores ``input_quantizer.amax / 448``
for every quantized projection under the model config key (see
``quantization.scale_key``). A projection whose scale is above 20 times the median of its
kind in its tower is stored as ``null`` and stays in the work precision. The images after
the first ``--calib-images`` are left for evaluation. ``fetch`` needs network access;
``calibrate`` needs a GPU.
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import re
import statistics
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    LAYER_PROJECTIONS,
    OUTLIER_RATIO,
    TOWERS,
    projections,
    scale_key,
)

_DATASET = "detection-datasets/coco"
_PROJECTION_NAME = re.compile(
    r"^(?:vision_model|text_model)\.encoder\.layers\.\d+\.(?:"
    + "|".join(re.escape(stem) for stem in LAYER_PROJECTIONS)
    + r")$"
)
_FRAMES, _SIZE, _SHORT_SIDE = 32, 224, 256
_MEAN, _STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def projection_name(module_name: str) -> str | None:
    """Checkpoint name of an HF module path, or None when it is not a quantizable projection."""
    return module_name if _PROJECTION_NAME.match(module_name) else None


def pan_clip(picture):
    """A ``[32, 224, 224, 3]`` uint8 camera pan over one RGB PIL image."""
    import numpy as np
    from PIL import Image

    width, height = picture.size
    scale = _SHORT_SIDE / min(width, height)
    resized = picture.resize(
        (max(_SHORT_SIDE, round(width * scale)), max(_SHORT_SIDE, round(height * scale))),
        Image.Resampling.BILINEAR,
    )
    array = np.asarray(resized)
    return np.stack([array[i : i + _SIZE, i : i + _SIZE] for i in range(_FRAMES)])


def clip_pixels(clip):
    """Normalized ``[1, 32, 3, 224, 224]`` float32 pixels of a uint8 clip."""
    import torch

    mean, std = torch.tensor(_MEAN), torch.tensor(_STD)
    pixels = (torch.from_numpy(clip).to(torch.float32) / 255 - mean) / std
    return pixels.permute(0, 3, 1, 2).unsqueeze(0)


def fetch_images(out: Path, count: int) -> None:
    """Write the first ``count`` COCO validation images and the class names."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    from PIL import Image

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
        path = hf_hub_download(_DATASET, name, repo_type="dataset")
        table = pq.read_table(path)
        for row in table.to_pylist():
            if written < count:
                picture = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
                picture.save(out / f"img_{written:04d}.jpg", quality=95)
                written += 1
        if written >= count:
            break
    (out / "classnames.txt").write_text("\n".join(_COCO_CLASSES) + "\n", encoding="utf-8")
    print(f"wrote {written} images to {out}")


_COCO_CLASSES = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
)


def _fp8_config(mtq) -> dict:
    """``FP8_DEFAULT_CFG`` with the encoder projections of both towers switched on.

    ModelOpt's default config leaves modules named ``*vision_model*`` unquantized, which
    would drop the whole image tower. Later entries override earlier ones, so the enable
    entries go last. Newer ModelOpt versions keep the entries in a list, older ones in a
    dict keyed by quantizer pattern.
    """
    config = copy.deepcopy(mtq.FP8_DEFAULT_CFG)
    for _, prefix in TOWERS:
        for kind in ("input_quantizer", "weight_quantizer"):
            pattern = f"*{prefix}.*.{kind}"
            if isinstance(config["quant_cfg"], list):
                config["quant_cfg"].append({"quantizer_name": pattern, "enable": True})
            else:
                config["quant_cfg"][pattern] = {"enable": True}
    return config


def load_images(images: Path, start: int, stop: int):
    """RGB PIL images ``start..stop`` of the fetched set."""
    from PIL import Image

    pictures = []
    for index in range(start, stop):
        path = images / f"img_{index:04d}.jpg"
        if not path.is_file():
            break
        pictures.append(Image.open(path).convert("RGB"))
    return pictures


def mark_outliers(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace scales above ``OUTLIER_RATIO`` x the median of their kind (tower and stem) by None."""
    result: dict[str, float | None] = dict(scales)
    for _, prefix in TOWERS:
        for stem in LAYER_PROJECTIONS:
            kind = {
                name: value
                for name, value in scales.items()
                if name.startswith(f"{prefix}.") and name.endswith(f".{stem}")
            }
            if not kind:
                continue
            median = statistics.median(kind.values())
            for name, value in kind.items():
                if value > OUTLIER_RATIO * median:
                    result[name] = None
    return result


def calibrate(model_dir: Path, images: Path, calib_images: int, prompts_per_clip: int) -> None:
    """Run ModelOpt FP8 calibration and store the activation scales under the config key."""
    import modelopt.torch.quantization as mtq
    import torch
    from transformers import AutoTokenizer, XCLIPModel

    cfg = json.loads((Path(model_dir) / "config.json").read_text())
    key = scale_key(cfg)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = XCLIPModel.from_pretrained(str(model_dir), dtype=torch.float32).cuda().eval()
    pictures = load_images(images, 0, calib_images)
    if not pictures:
        raise RuntimeError(f"no images in {images}; run the fetch command first")
    names = (images / "classnames.txt").read_text().splitlines()

    def forward_loop(calibration_model) -> None:
        """Score every calibration clip against its class prompts."""
        with torch.no_grad():
            for index, picture in enumerate(pictures):
                prompts = [
                    f"a video of {names[(index * prompts_per_clip + k) % len(names)]}"
                    for k in range(prompts_per_clip)
                ]
                tokens = tokenizer(
                    prompts,
                    padding="max_length",
                    max_length=77,
                    truncation=True,
                    return_tensors="pt",
                )
                calibration_model(
                    pixel_values=clip_pixels(pan_clip(picture)).cuda(),
                    input_ids=tokens["input_ids"].cuda(),
                    attention_mask=tokens["attention_mask"].cuda(),
                )

    model = mtq.quantize(model, _fp8_config(mtq), forward_loop)

    scales: dict[str, float] = {}
    for name, module in model.named_modules():
        internal = projection_name(name)
        if internal is None or not hasattr(module, "input_quantizer"):
            continue
        amax = module.input_quantizer.amax
        if amax is not None and float(amax) > 0:
            scales[internal] = float(amax) / FP8_E4M3_MAX
    # Every projection of both towers must be calibrated: a partial table would build a
    # half-quantized engine without any error.
    expected = set(projections(cfg))
    if set(scales) != expected:
        raise RuntimeError(
            f"calibration missed {len(expected - set(scales))} projections "
            f"(first: {sorted(expected - set(scales))[:3]})"
        )
    table_scales = mark_outliers(scales)
    outliers = sorted(name for name, value in table_scales.items() if value is None)
    print(f"outlier projections stored as null ({len(outliers)}): {outliers}")

    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = dict(sorted(table_scales.items()))
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(table_scales)} scales for {key!r} to {path}")


def main() -> None:
    """Parse the command line and run the fetch or calibrate command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch")
    fetch.add_argument("--out", type=Path, required=True)
    fetch.add_argument("--count", type=int, default=400)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--images", type=Path, required=True)
    run.add_argument("--calib-images", type=int, default=128)
    run.add_argument("--prompts-per-clip", type=int, default=8)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch_images(args.out, args.count)
    else:
        calibrate(args.model_dir, args.images, args.calib_images, args.prompts_per_clip)


if __name__ == "__main__":
    main()
