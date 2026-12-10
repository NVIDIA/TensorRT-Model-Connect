# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for a MM Grounding DINO model config.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.mm_grounding_dino.calibrate_fp8_scales fetch --out images
    python -m families.mm_grounding_dino.calibrate_fp8_scales calibrate \
        --model-dir <original MM Grounding DINO checkpoint> --images images

``fetch`` downloads the first ``--count`` COCO validation images and the 80 COCO class
names (ungated dataset ``detection-datasets/coco``) and writes them as ``img_NNNN.jpg``
plus ``classnames.txt``. ``calibrate`` loads the model in PyTorch and runs ModelOpt
``FP8_DEFAULT_CFG`` (max calibration) while the full detector sees each of the first
``--calib-images`` images, resized to the engine's square input, with a prompt of
``--classes-per-prompt`` class names (taken round-robin over the 80 classes, ``a cat. a
dog.`` style), and stores ``input_quantizer.amax / 448`` for every projection of the
BERT text tower under the model config key (see ``quantization.scale_key``). A projection
whose scale is above 20 times the median of its kind is stored as ``null`` and stays in
the work precision. The images after the first ``--calib-images`` are left for
evaluation. ``fetch`` needs network access; ``calibrate`` needs a GPU.
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import re
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    LAYER_PROJECTIONS,
    TEXT_PREFIX,
    projections,
    scale_key,
    split_outlier_scales,
)

_DATASET = "detection-datasets/coco"
_PROJECTION_NAME = re.compile(
    r"^model\.text_backbone\.encoder\.layer\.\d+\.(?:"
    + "|".join(re.escape(stem) for stem in LAYER_PROJECTIONS)
    + r")$"
)


def projection_name(module_name: str) -> str | None:
    """Checkpoint name of an HF module path, or None when it is not a quantized projection."""
    return module_name if _PROJECTION_NAME.match(module_name) else None


def prompt_for(index: int, names: list[str], classes_per_prompt: int) -> str:
    """The calibration prompt of image ``index``: class names taken round-robin."""
    picked = [
        names[(index * classes_per_prompt + k) % len(names)] for k in range(classes_per_prompt)
    ]
    return " ".join(f"a {name}." for name in picked)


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
    """``FP8_DEFAULT_CFG`` with the text-tower projections switched on explicitly.

    Later entries override earlier ones, so the enable entries go last. Newer ModelOpt
    versions keep the entries in a list, older ones in a dict keyed by quantizer pattern.
    """
    config = copy.deepcopy(mtq.FP8_DEFAULT_CFG)
    for kind in ("input_quantizer", "weight_quantizer"):
        pattern = f"*{TEXT_PREFIX}.encoder.layer.*.{kind}"
        if isinstance(config["quant_cfg"], list):
            config["quant_cfg"].append({"quantizer_name": pattern, "enable": True})
        else:
            config["quant_cfg"][pattern] = {"enable": True}
    return config


def calibrate(
    model_dir: Path, images: Path, calib_images: int, classes_per_prompt: int, image_size: int
) -> None:
    """Run ModelOpt FP8 calibration and store the activation scales under the config key."""
    import modelopt.torch.quantization as mtq
    import torch
    from PIL import Image
    from transformers import AutoProcessor, MMGroundingDinoForObjectDetection

    from . import config as config_module

    cfg = config_module.resolve(model_dir, image_size=image_size)
    key = scale_key(cfg)
    names = (images / "classnames.txt").read_text().splitlines()
    paths = [images / f"img_{index:04d}.jpg" for index in range(calib_images)]
    paths = [path for path in paths if path.is_file()]
    if not paths:
        raise RuntimeError(f"no images in {images}; run the fetch command first")
    processor = AutoProcessor.from_pretrained(str(model_dir))
    model = MMGroundingDinoForObjectDetection.from_pretrained(str(model_dir), dtype=torch.float32)
    model.config.disable_custom_kernels = True
    model = model.cuda().eval()

    def forward_loop(calibration_model) -> None:
        """Detect every calibration image with its prompt."""
        with torch.no_grad():
            for index, path in enumerate(paths):
                with Image.open(path) as source:
                    image = source.convert("RGB").resize(
                        (image_size, image_size), Image.Resampling.BILINEAR
                    )
                encoding = processor(
                    images=image,
                    text=prompt_for(index, names, classes_per_prompt),
                    return_tensors="pt",
                    do_resize=False,
                )
                calibration_model(**{name: value.cuda() for name, value in encoding.items()})

    model = mtq.quantize(model, _fp8_config(mtq), forward_loop)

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
    expected = set(projections(cfg))
    if set(scales) != expected:
        raise RuntimeError(
            f"calibration missed {len(expected - set(scales))} projections "
            f"(first: {sorted(expected - set(scales))[:3]})"
        )
    table_scales = split_outlier_scales(scales)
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
    run.add_argument("--calib-images", type=int, default=200)
    run.add_argument("--classes-per-prompt", type=int, default=4)
    run.add_argument("--image-size", type=int, default=800)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch_images(args.out, args.count)
    else:
        calibrate(
            args.model_dir,
            args.images,
            args.calib_images,
            args.classes_per_prompt,
            args.image_size,
        )


if __name__ == "__main__":
    main()
