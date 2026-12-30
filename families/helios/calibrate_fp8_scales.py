# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for the Helios denoiser.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.helios.calibrate_fp8_scales <diffusers Helios-Base checkpoint>

The tool loads the Diffusers pipeline in PyTorch (BF16, the VAE in float32), puts a forward
pre-hook on the projections of every transformer block (``quantization.PROJECTIONS``) and
continues the ``CLIPS`` (33 history frames at 384 x 640, all 50 steps with classifier-free
guidance 5, one seed per clip) while the hooks record ``max(abs(input))``. It stores
``max / 448`` of every block under the model config key (see ``quantization.scale_key``):
one maximum over all clips and steps. It needs a GPU, ``diffusers`` and OpenCV.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, PROJECTIONS, scale_key


_ASSETS = (
    "https://raw.githubusercontent.com/abhinavg4/cosmos-transfer2.5/"
    "8a4a4ec87516d0ae3e7c38fa03044270984d56f7/"
)
# Real driving and street clips with a prompt for the continuation. The E2E clip (a drawn
# car on a road) is not among them.
CLIPS = (
    (
        "assets/car_example/car_input.mp4",
        "A car drives along a sunny road; the camera follows it smoothly.",
    ),
    (
        "assets_nim/5sec_video/sample-5s.mp4",
        "The scene continues with natural motion and steady lighting.",
    ),
    (
        "assets/multiview_example/input_videos/night_front_wide_120fov.mp4",
        "Driving forward on a city street at night, street lights and traffic ahead.",
    ),
    (
        "assets/multiview_example/input_videos/night_rear_left_70fov.mp4",
        "A quiet residential street at night with parked cars and warm street lights.",
    ),
)
FRAMES = 33
HEIGHT, WIDTH = 384, 640
STEPS = 50
GUIDANCE = 5.0
TEXT_LENGTH = 512
SEED = 1000


def fetch_clip(asset: str, folder: Path, clips_dir: Path | None = None) -> Path:
    """Local path of one ``CLIPS`` file (``clips_dir`` holds copies named by file name)."""
    if clips_dir is not None:
        return clips_dir / Path(asset).name
    path = folder / Path(asset).name
    if not path.is_file():
        urllib.request.urlretrieve(_ASSETS + asset, path)
    return path


def read_clip(path: Path, frames: int = FRAMES, height: int = HEIGHT, width: int = WIDTH):
    """The first ``frames`` frames as RGB images, center-cropped to the aspect and resized."""
    import cv2
    from PIL import Image

    capture = cv2.VideoCapture(str(path))
    images = []
    try:
        while len(images) < frames:
            ok, frame = capture.read()
            if not ok:
                break
            rows, cols = frame.shape[:2]
            crop_cols = min(cols, rows * width // height)
            crop_rows = min(rows, cols * height // width)
            top, left = (rows - crop_rows) // 2, (cols - crop_cols) // 2
            frame = frame[top : top + crop_rows, left : left + crop_cols]
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            images.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    finally:
        capture.release()
    if len(images) < frames:
        raise ValueError(f"{path} has fewer than {frames} frames")
    return images


def calibrate(root: Path, clips_dir: Path | None = None, steps: int = STEPS):
    """Return the model config key and the input maxima of every block projection."""
    import tempfile

    import torch
    from diffusers import AutoencoderKLWan, HeliosPipeline

    vae = AutoencoderKLWan.from_pretrained(
        root / "vae", torch_dtype=torch.float32, local_files_only=True
    )
    pipe = HeliosPipeline.from_pretrained(
        root, vae=vae, torch_dtype=torch.bfloat16, local_files_only=True
    ).to("cuda")
    transformer = pipe.transformer
    names = [
        f"blocks.{block}.{name}"
        for block in range(transformer.config.num_layers)
        for name in PROJECTIONS
    ]
    maxima = dict.fromkeys(names, 0.0)
    modules = dict(transformer.named_modules())

    def hook(name):
        def record(_module, inputs):
            maxima[name] = max(maxima[name], float(inputs[0].detach().abs().amax()))

        return record

    handles = [modules[name].register_forward_pre_hook(hook(name)) for name in names]
    try:
        with tempfile.TemporaryDirectory() as folder, torch.inference_mode():
            for index, (asset, prompt) in enumerate(CLIPS):
                frames = read_clip(fetch_clip(asset, Path(folder), clips_dir))
                pipe(
                    prompt=prompt,
                    video=frames,
                    height=HEIGHT,
                    width=WIDTH,
                    num_frames=FRAMES,
                    num_inference_steps=steps,
                    guidance_scale=GUIDANCE,
                    max_sequence_length=TEXT_LENGTH,
                    generator=torch.Generator(device="cuda").manual_seed(SEED + index),
                    output_type="latent",
                )
                print(f"calibrated {asset}", flush=True)
    finally:
        for handle in handles:
            handle.remove()
    return scale_key(transformer.config), maxima


def main(argv=None) -> None:
    """Parse the command line and run the calibration."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    )
    parser.add_argument("--clips-dir", type=Path, help="local copies of the CLIPS files")
    parser.add_argument("--steps", type=int, default=STEPS)
    args = parser.parse_args(argv)
    key, maxima = calibrate(args.checkpoint, args.clips_dir, args.steps)
    scales = {}
    for name, amax in maxima.items():
        if not amax > 0:
            raise RuntimeError(f"{name} saw no non-zero activation")
        scales[name] = amax / FP8_E4M3_MAX
    table = json.loads(args.output.read_text(encoding="utf-8")) if args.output.is_file() else {}
    table[key] = scales
    args.output.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {len(scales)} scales for {key!r} to {args.output}")


if __name__ == "__main__":
    main()
