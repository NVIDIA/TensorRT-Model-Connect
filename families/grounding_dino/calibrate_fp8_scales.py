# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for a Grounding DINO model config.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.grounding_dino.calibrate_fp8_scales fetch --out images
    python -m families.grounding_dino.calibrate_fp8_scales calibrate \
        --model-dir <original Grounding DINO checkpoint> --images images

``fetch`` downloads COCO validation images (ungated dataset ``detection-datasets/coco``) and
writes them as ``img_NNNN.jpg`` plus ``prompts.txt``, one text prompt per image: the object
categories present in the image (largest first, at most five) and one category that is not
in it, written as ``"cat. dog. frisbee."`` the way the model is prompted. ``calibrate`` loads
the model in PyTorch and runs ModelOpt ``FP8_DEFAULT_CFG`` (max calibration) over the first
``--calib-images`` images with their prompts, resized to the engine's square input size like
the bundle does, and stores ``input_quantizer.amax / 448`` of every projection listed in
``quantization.projections`` under the model config key (see ``quantization.scale_key``). A
projection whose scale is above 20 times the median of its kind is stored as ``null`` and
stays in fp16. The images after the first ``--calib-images`` are left for evaluation.
``fetch`` needs network access; ``calibrate`` needs a GPU.
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import random
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    PARTS,
    projections,
    scale_key,
    split_outlier_scales,
)

_DATASET = "detection-datasets/coco"
_MAX_PHRASES = 5
# Category order of the dataset's ClassLabel (the 80 COCO classes).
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


def build_prompt(categories: list[str], areas: list[float], names: list[str], seed: int) -> str:
    """The text prompt of one image: its largest categories plus one that is absent."""
    ranked = sorted(zip(areas, categories), key=lambda item: -item[0])
    present: list[str] = []
    for _, name in ranked:
        if name not in present:
            present.append(name)
    chosen = present[:_MAX_PHRASES]
    absent = [name for name in names if name not in present]
    chosen.append(random.Random(seed).choice(absent))
    random.Random(seed + 1).shuffle(chosen)
    return " ".join(f"{name}." for name in chosen)


def fetch_images(out: Path, count: int) -> None:
    """Write the first ``count`` COCO validation images and one prompt per image."""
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
    names = list(_COCO_CLASSES)
    prompts: list[str] = []
    for name in files:
        table = pq.read_table(hf_hub_download(_DATASET, name, repo_type="dataset"))
        for row in table.to_pylist():
            if len(prompts) >= count:
                break
            objects = row["objects"]
            if not objects["category"]:
                continue
            picture = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
            picture.save(out / f"img_{len(prompts):04d}.jpg", quality=95)
            prompts.append(
                build_prompt(
                    [names[c] for c in objects["category"]],
                    list(objects["area"]),
                    names,
                    seed=len(prompts),
                )
            )
        if len(prompts) >= count:
            break
    (out / "prompts.txt").write_text("\n".join(prompts) + "\n", encoding="utf-8")
    print(f"wrote {len(prompts)} images and prompts to {out}")


def load_images(images: Path, start: int, stop: int, size: int):
    """RGB PIL images ``start..stop`` resized to the engine's square input, with their prompts."""
    from PIL import Image

    prompts = (images / "prompts.txt").read_text(encoding="utf-8").splitlines()
    pictures, texts = [], []
    for index in range(start, min(stop, len(prompts))):
        path = images / f"img_{index:04d}.jpg"
        if not path.is_file():
            break
        picture = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
        pictures.append(picture)
        texts.append(prompts[index])
    return pictures, texts


def _fp8_config(mtq, names: list[str]) -> dict:
    """``FP8_DEFAULT_CFG`` with every listed projection switched on.

    Later entries override earlier ones, so the enable entries go last. Newer ModelOpt
    versions keep the entries in a list, older ones in a dict keyed by quantizer pattern.
    """
    config = copy.deepcopy(mtq.FP8_DEFAULT_CFG)
    patterns = [
        f"{name}.{kind}" for name in names for kind in ("input_quantizer", "weight_quantizer")
    ]
    for pattern in patterns:
        if isinstance(config["quant_cfg"], list):
            config["quant_cfg"].append({"quantizer_name": pattern, "enable": True})
        else:
            config["quant_cfg"][pattern] = {"enable": True}
    return config


def _fingerprint(weight) -> tuple:
    """Shape and two sums of a weight: identifies a projection whatever the module is named."""
    import numpy as np

    array = np.asarray(weight, dtype=np.float32)
    return (
        tuple(array.shape),
        float(array.sum(dtype=np.float64)),
        float(np.abs(array).sum(dtype=np.float64)),
    )


def module_names(model, weights: dict, wanted: list[str]) -> dict[str, str]:
    """Map every ``nn.Linear`` of the PyTorch model to the checkpoint name of its weight.

    The module names of ``transformers`` change between releases (Swin attention is
    ``q_proj`` in recent ones, ``self.query`` in the checkpoint), so the projections are
    matched by their weight values. A shared module (the box head is tied across decoder
    layers) maps every alias to the same checkpoint name.
    """
    import torch

    index: dict[tuple, str] = {}
    for name in wanted:
        key = _fingerprint(weights[f"{name}.weight"])
        if key in index:
            raise RuntimeError(f"{name} and {index[key]} have identical weights")
        index[key] = name
    mapping = {}
    for module_name, module in model.named_modules(remove_duplicate=False):
        if isinstance(module, torch.nn.Linear):
            match = index.get(_fingerprint(module.weight.detach().float().cpu().numpy()))
            if match is not None:
                mapping[module_name] = match
    return mapping


def calibrate(model_dir: Path, images: Path, calib_images: int, image_size: int = 800) -> None:
    """Run ModelOpt FP8 calibration and store the activation scales under the config key."""
    import modelopt.torch.quantization as mtq
    import torch
    from transformers import AutoProcessor, GroundingDinoForObjectDetection

    from . import config as config_module
    from .model import _load_weights

    cfg = config_module.resolve(model_dir, image_size=image_size)
    weights = _load_weights(Path(model_dir))
    key = scale_key(cfg, weights)
    expected = projections(cfg, PARTS)

    pictures, texts = load_images(images, 0, calib_images, image_size)
    if not pictures:
        raise RuntimeError(f"no images in {images}; run the fetch command first")
    processor = AutoProcessor.from_pretrained(str(model_dir))
    model = GroundingDinoForObjectDetection.from_pretrained(str(model_dir), dtype=torch.float32)
    model = model.cuda().eval()

    def forward_loop(calibration_model) -> None:
        """Detect with each image's own prompt, one image at a time."""
        with torch.no_grad():
            for picture, text in zip(pictures, texts):
                encoding = processor(
                    images=picture, text=text, do_resize=False, return_tensors="pt"
                )
                calibration_model(**{k: v.cuda() for k, v in encoding.items()})

    mapping = module_names(model, weights, expected)
    model = mtq.quantize(model, _fp8_config(mtq, sorted(mapping)), forward_loop)

    wanted = set(expected)
    scales: dict[str, float] = {}
    skipped: list[str] = []
    # A shared module (the box head) has several names; the largest range of its aliases
    # is its scale.
    for module_name, module in model.named_modules(remove_duplicate=False):
        name = mapping.get(module_name)
        if name is None or not hasattr(module, "input_quantizer"):
            continue
        amax = module.input_quantizer.amax
        if amax is None or not float(amax) > 0:
            skipped.append(name)
            continue
        scales[name] = max(scales.get(name, 0.0), float(amax) / FP8_E4M3_MAX)
    # Every projection must be calibrated: a partial table would build a half-quantized
    # engine without any error.
    if set(scales) != wanted:
        missing = sorted(wanted - set(scales))
        raise RuntimeError(
            f"calibration missed {len(missing)} projections "
            f"(no amax: {skipped[:3]}, missing: {missing[:3]})"
        )
    table_entry = split_outlier_scales(scales)
    outliers = sorted(name for name, value in table_entry.items() if value is None)
    print(f"outlier projections left in fp16: {len(outliers)} {outliers}")

    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = dict(sorted(table_entry.items()))
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(scales)} scales for {key!r} to {path}")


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
    run.add_argument("--image-size", type=int, default=800)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch_images(args.out, args.count)
    else:
        calibrate(args.model_dir, args.images, args.calib_images, args.image_size)


if __name__ == "__main__":
    main()
