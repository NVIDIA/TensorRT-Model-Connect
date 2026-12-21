# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for a VideoMAE model config.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.videomae.calibrate_fp8_scales calibrate \
        --model-dir <original VideoMAE checkpoint> --videos <UCF101 subset>/train

The clips are the ``train`` split of ``sayakpaul/ucf101-subset`` (``UCF101_subset.tar.gz``
at revision ``b9984b8d2a95e4a1879e1b071e9433858d0bc24a``); the family's evaluation uses its
``test`` split, so the two are disjoint. Each clip is ``num_frames`` frames taken every
``FRAME_STRIDE`` frames from the start of the video, prepared by the checkpoint's
``VideoMAEImageProcessor``, and masked with the pre-training tube mask (90 % of the tubes,
seeded per clip). ``calibrate`` runs ModelOpt ``FP8_DEFAULT_CFG`` (max calibration) over the
first ``--clips`` clips and stores ``input_quantizer.amax / 448`` of every encoder and decoder
projection under the model-config key (see ``quantization.scale_key``). A projection whose
scale is more than ``OUTLIER_RATIO`` times the median of its kind is stored as ``null`` and
is not quantized. Decoding the videos needs PyAV (``av``); calibration needs a GPU.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    LAYER_PROJECTIONS,
    OUTLIER_RATIO,
    projections,
    scale_key,
)

FRAME_STRIDE = 4
MASK_RATIO = 0.9
_PROJECTION_NAME = re.compile(
    r"^(?:videomae\.encoder\.layer|decoder\.decoder_layers)\.\d+\."
    r"(?:attention\.attention\.(?:query|key|value)|attention\.output\.dense"
    r"|intermediate\.dense|output\.dense)$"
)


def projection_name(module_name: str) -> str | None:
    """Checkpoint name of an HF module path, or None when it is not a quantized projection."""
    return module_name if _PROJECTION_NAME.match(module_name) else None


def read_frames(path: Path, count: int, stride: int = FRAME_STRIDE) -> list:
    """``count`` RGB frames (numpy ``[H, W, 3]`` uint8) every ``stride`` frames from the start.

    A short video repeats its last frame.
    """
    import av

    frames = []
    with av.open(str(path)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if index % stride == 0:
                frames.append(frame.to_ndarray(format="rgb24"))
            if len(frames) == count:
                break
    if not frames:
        raise ValueError(f"{path} has no video frames")
    return frames + [frames[-1]] * (count - len(frames))


def tube_mask(tubes_per_frame: int, tubelets: int, seed: int):
    """The pre-training tube mask: the same ``MASK_RATIO`` of the patches in every tubelet."""
    import numpy as np

    rng = np.random.default_rng(seed)
    masked = int(MASK_RATIO * tubes_per_frame)
    plane = np.zeros(tubes_per_frame, dtype=bool)
    plane[rng.permutation(tubes_per_frame)[:masked]] = True
    return np.tile(plane, tubelets)


def mark_outliers(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace the scale of every outlier projection by None.

    An outlier is a scale more than ``OUTLIER_RATIO`` times the median of its kind (the same
    projection in every encoder layer, or in every decoder layer).
    """
    marked: dict[str, float | None] = dict(scales)
    for part in ("videomae.encoder.layer", "decoder.decoder_layers"):
        for stem in LAYER_PROJECTIONS:
            pattern = re.compile(rf"{re.escape(part)}\.\d+\.{re.escape(stem)}")
            kind = {name: v for name, v in scales.items() if pattern.fullmatch(name)}
            if not kind:
                continue
            median = statistics.median(kind.values())
            for name, value in kind.items():
                if value > OUTLIER_RATIO * median:
                    marked[name] = None
    return marked


def calibrate(model_dir: Path, videos: Path, clips: int) -> None:
    """Run ModelOpt FP8 calibration and store the activation scales under the config key."""
    import modelopt.torch.quantization as mtq
    import torch
    from transformers import VideoMAEForPreTraining, VideoMAEImageProcessor

    from . import config as config_module

    cfg = config_module.resolve(model_dir)
    key = scale_key(cfg)
    paths = sorted(videos.rglob("*.avi"))[:clips]
    if not paths:
        raise RuntimeError(f"no .avi videos under {videos}")
    processor = VideoMAEImageProcessor.from_pretrained(str(model_dir))
    per_frame = cfg["grid"] * cfg["grid"]
    tubelets = cfg["num_frames"] // cfg["tubelet_size"]
    batches = []
    for seed, path in enumerate(paths):
        pixels = processor(read_frames(path, cfg["num_frames"]), return_tensors="pt")[
            "pixel_values"
        ]
        mask = torch.from_numpy(tube_mask(per_frame, tubelets, seed))[None]
        batches.append((pixels, mask))
    # Eager attention, as the family's E2E reference runs the model.
    model = VideoMAEForPreTraining.from_pretrained(
        str(model_dir), dtype=torch.float32, attn_implementation="eager"
    )
    model = model.cuda().eval()

    def forward_loop(calibration_model) -> None:
        """Run every calibration clip through the model once."""
        with torch.no_grad():
            for pixels, mask in batches:
                calibration_model(pixel_values=pixels.cuda(), bool_masked_pos=mask.cuda())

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
    expected = set(projections(cfg))
    if set(scales) != expected:
        raise RuntimeError(f"calibration missed {len(expected - set(scales))} projections")

    marked = mark_outliers(scales)
    outliers = sorted(name for name, value in marked.items() if value is None)
    print(f"outliers left unquantized (> {OUTLIER_RATIO}x median of their kind): {outliers}")

    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = dict(sorted(marked.items()))
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(marked)} entries for {key!r} from {len(batches)} clips to {path}")


def main() -> None:
    """Parse the command line and run the calibrate command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--videos", type=Path, required=True)
    run.add_argument("--clips", type=int, default=128)
    args = parser.parse_args()
    calibrate(args.model_dir, args.videos, args.clips)


if __name__ == "__main__":
    main()
