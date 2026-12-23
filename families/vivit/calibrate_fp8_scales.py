# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate ViViT FP8 activation scales.

Not used when building an engine. Calibrate a checkpoint once and commit the updated
``fp8_activation_scales.json``::

    python -m families.vivit.calibrate_fp8_scales calibrate \\
        --model-dir <original ViViT checkpoint> --videos <UCF101 subset>/train

The clips are the ``train`` split of ``sayakpaul/ucf101-subset`` (``UCF101_subset.tar.gz``
at revision ``b9984b8d2a95e4a1879e1b071e9433858d0bc24a``); the measurements in the README
use its ``test`` and ``val`` splits, so the two are disjoint. Each clip is 32 frames
taken every second frame from the middle of the video and prepared by the checkpoint's
``VivitImageProcessor``. ``calibrate`` runs the first ``--clips`` clips through the
Transformers fp32 model with forward pre-hooks that record the largest absolute input of
each quantized projection, and stores ``max(abs(input)) / 448``. Decoding the videos
needs PyAV (``av``); calibration needs a GPU.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, projection_names, scale_key

FRAMES = 32
_PROJECTION = re.compile(r"^vivit\.encoder\.layer\.(?P<layer>\d+)\.(?P<module>[a-z.]+)$")
_SHORT = {
    "attention.attention.query": "q",
    "attention.attention.key": "k",
    "attention.attention.value": "v",
    "intermediate.dense": "fc1",
    "output.dense": "fc2",
}


def short_name(module_name: str) -> str | None:
    """Short name fed by a Transformers module, or None when it is not hooked."""
    match = _PROJECTION.match(module_name)
    if match is None or match.group("module") not in _SHORT:
        return None
    return f"layer.{match.group('layer')}.{_SHORT[match.group('module')]}"


def sample_frames(frames: list, count: int = FRAMES) -> list:
    """``count`` frames from the middle of the video, every second frame when it is long enough.

    A short video is extended by playing it backwards.
    """
    if not frames:
        raise ValueError("the video has no frames")
    if len(frames) >= 2 * count:
        frames = frames[::2]
    if len(frames) < count:
        frames = frames + frames[::-1] * (count // len(frames) + 1)
    start = (len(frames) - count) // 2
    return frames[start : start + count]


def read_frames(path: Path) -> list:
    """Every RGB frame of a video (numpy ``[H, W, 3]`` uint8)."""
    import av

    with av.open(str(path)) as container:
        return [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]


def calibrate(model_dir: Path, videos: Path, clips: int) -> None:
    """Record the input range of every quantized projection over the clips; store the scales."""
    import torch
    from transformers import VivitForVideoClassification, VivitImageProcessor

    from .model import validate_config

    config = validate_config(json.loads((model_dir / "config.json").read_text(encoding="utf-8")))
    raw = torch.load(model_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
    key = scale_key(config, {"classifier.bias": raw["classifier.bias"].float().numpy()})
    names = projection_names(config["num_hidden_layers"])
    paths = sorted(videos.rglob("*.avi"))[:clips]
    if not paths:
        raise RuntimeError(f"no .avi videos under {videos}")
    processor = VivitImageProcessor.from_pretrained(model_dir)
    model = VivitForVideoClassification.from_pretrained(model_dir, dtype=torch.float32)
    model = model.cuda().eval()

    amax: dict[str, float] = {}

    def make_hook(name: str):
        def hook(_module, inputs):
            amax[name] = max(amax.get(name, 0.0), float(inputs[0].detach().abs().max()))

        return hook

    for module_name, module in model.named_modules():
        name = short_name(module_name)
        if name is not None:
            module.register_forward_pre_hook(make_hook(name))
    with torch.no_grad():
        for path in paths:
            pixels = processor(sample_frames(read_frames(path)), return_tensors="pt").pixel_values
            model(pixels.cuda())
    scales = {name: value / FP8_E4M3_MAX for name, value in amax.items() if value > 0}
    if set(scales) != set(names):
        raise RuntimeError(
            f"calibrated {len(scales)} of {len(names)} projections; refusing a partial table"
        )
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = {name: scales[name] for name in names}
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(scales)} scales for {key!r} from {len(paths)} clips to {path}")


def main(argv=None) -> None:
    """Parse the command line and run the calibrate command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--videos", type=Path, required=True)
    run.add_argument("--clips", type=int, default=128)
    args = parser.parse_args(argv)
    calibrate(args.model_dir, args.videos, args.clips)


if __name__ == "__main__":
    main()
