# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for the Stable Video Diffusion XT UNet.

Not used when building an engine. Run it once per supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.stable_video_diffusion.calibrate_fp8_scales \
        --model-dir <diffusers img2vid-xt checkpoint>

The tool loads the official pipeline in PyTorch (FP32 with TF32 products), puts a forward
pre-hook on every UNet layer that ``quantization.is_quantized`` selects, generates a clip for
each calibration image over the whole 25-step schedule and records ``max(abs(input))`` of each
layer over all UNet calls: the statistic of ModelOpt's max calibration. It stores ``amax / 448``
under the model key (``quantization.scale_key``). One table serves every video size: the
maximum is taken over the native size (576 x 1024, 25 frames) and a small size (320 x 576,
14 frames). FP32 keeps the GEGLU product, which can exceed the FP16 range, finite; the engine
computes it in FP32 as well.

Images are the first landscape photos of the COCO 2017 validation split
(``detection-datasets/coco``), center-cropped to the video aspect. ``select_images`` keeps the
first ``CALIBRATION_POOL`` of them for calibration, so held-out evaluation images can be taken
after them.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

from . import config as config_module
from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, is_quantized, scale_key

_IMAGE_REPO = "detection-datasets/coco"
_IMAGE_FILE = "data/val-00000-of-00002-c4f2e391ee4aba11.parquet"
_IMAGE_REVISION = "cf0b22332314a937e9dc8a1957b21725430bb41d"
CALIBRATION_POOL = 24
# (height, width, frames, images): the native size and the size of the small E2E case.
_SIZES = ((576, 1024, 25, 16), (320, 576, 14, 8))
_STEPS = 25
_SEED = 1000


def is_landscape(width: int, height: int) -> bool:
    """Photos at least 600 pixels wide and 1.3 times wider than high, like a video frame."""
    return width >= 600 and width >= 1.3 * height


def select_images(parquet_path: Path, count: int, offset: int = 0) -> list:
    """``count`` landscape RGB photos of the parquet file, starting at landscape photo ``offset``.

    Calibration uses ``offset=0`` and at most ``CALIBRATION_POOL`` photos.
    """
    import pyarrow.parquet as pq
    from PIL import Image

    images = []
    seen = 0
    for record in pq.read_table(parquet_path, columns=["image"]).column("image").to_pylist():
        image = Image.open(io.BytesIO(record["bytes"])).convert("RGB")
        if not is_landscape(image.width, image.height):
            continue
        if seen >= offset:
            images.append(image)
            if len(images) == count:
                break
        seen += 1
    if len(images) < count:
        raise ValueError(f"only {len(images)} landscape photos after {offset}")
    return images


def fit(image, height: int, width: int):
    """Center-crop ``image`` to the video aspect and resize it to ``width`` x ``height``."""
    from PIL import Image

    crop_width = min(image.width, round(image.height * width / height))
    crop_height = min(image.height, round(crop_width * height / width))
    left = (image.width - crop_width) // 2
    top = (image.height - crop_height) // 2
    image = image.crop((left, top, left + crop_width, top + crop_height))
    return image.resize((width, height), Image.Resampling.LANCZOS)


def _download_images() -> Path:
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(_IMAGE_REPO, _IMAGE_FILE, repo_type="dataset", revision=_IMAGE_REVISION)
    )


def calibrate(model_dir: Path) -> None:
    """Record the layer input maxima over all sizes and store the scales under the model key."""
    import torch
    from diffusers import StableVideoDiffusionPipeline

    key = scale_key(config_module.resolve(model_dir)["unet"])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    pipe = StableVideoDiffusionPipeline.from_pretrained(model_dir, torch_dtype=torch.float32)
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    layers = {
        name: module
        for name, module in pipe.unet.named_modules()
        if isinstance(module, (torch.nn.Conv2d, torch.nn.Conv3d, torch.nn.Linear))
        and is_quantized(name, module.weight.dim())
    }
    amax: dict[str, torch.Tensor] = {}

    def make_hook(name: str):
        def hook(_module, args) -> None:
            value = args[0].detach().abs().amax().float()
            amax[name] = value if name not in amax else torch.maximum(amax[name], value)

        return hook

    photos = select_images(_download_images(), max(count for *_, count in _SIZES))
    handles = [module.register_forward_pre_hook(make_hook(name)) for name, module in layers.items()]
    try:
        for height, width, frames, count in _SIZES:
            for index, photo in enumerate(photos[:count]):
                with torch.no_grad():
                    pipe(
                        fit(photo, height, width),
                        height=height,
                        width=width,
                        num_frames=frames,
                        num_inference_steps=_STEPS,
                        decode_chunk_size=frames,
                        generator=torch.Generator("cpu").manual_seed(_SEED + index),
                        output_type="latent",
                    )
                print(
                    f"calibrated image {index + 1}/{count} at {height}x{width}x{frames}", flush=True
                )
    finally:
        for handle in handles:
            handle.remove()

    if set(amax) != set(layers):
        raise RuntimeError(
            f"{len(set(layers) - set(amax))} quantized layers never ran during calibration"
        )
    scales = {name: float(value) / FP8_E4M3_MAX for name, value in amax.items()}
    if not all(0 < scale < float("inf") for scale in scales.values()):
        raise RuntimeError("calibration produced a zero or non-finite activation scale")
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = dict(sorted(scales.items()))
    path.write_text(json.dumps(dict(sorted(table.items())), indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(scales)} scales for {key!r} to {path}")


def main() -> None:
    """Parse the command line and run the calibration."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args()
    calibrate(args.model_dir)


if __name__ == "__main__":
    main()
