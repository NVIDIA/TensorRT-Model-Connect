# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the FP8 input scales of the feature-engine convolutions.

Not used when building an engine. Calibrate a checkpoint and commit the updated
``fp8_activation_scales.json``::

    python families/fast_foundation_stereo/tests/prepare_middlebury_q.py --output <data>
    python -m families.fast_foundation_stereo.calibrate_fp8_scales calibrate \
        --model-dir <prepared model directory> --dataset <data>/dataset.json

``calibrate`` runs the official PyTorch model (fp16 autocast, 8 iterations, as the reference
of the E2E test) on the calibration scenes of the Middlebury v3 trainingQ 700 x 700 profile
(``CALIBRATION_SCENES``, the first 8 scenes by name; the other 7 are the held-out evaluation
scenes) and stores ``max(abs(input)) / 448`` of every eligible feature convolution (the
ModelOpt max-calibration statistic) under the checkpoint key (``quantization.scale_key``).
Needs a GPU.

A convolution whose input scale is more than 20 times the median of all eligible convolutions
has a massive activation and is stored as ``null``: the build keeps it in fp16 on purpose.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    feature_convolutions,
    scale_key,
)

_OUTLIER_RATIO = 20.0
CALIBRATION_SCENES = (
    "Adirondack", "ArtL", "Jadeplant", "Motorcycle", "MotorcycleE", "Piano", "PianoL", "Pipes",
)  # fmt: skip


def split_outlier_scales(scales: dict[str, float]) -> tuple[dict[str, float | None], list[str]]:
    """Replace a scale above 20x the median by ``None``; returns the table and the nulled names."""
    median = statistics.median(scales.values())
    table: dict[str, float | None] = {}
    excluded = []
    for name, value in scales.items():
        if value > _OUTLIER_RATIO * median:
            table[name] = None
            excluded.append(name)
        else:
            table[name] = value
    return table, sorted(excluded)


def calibration_requests(dataset: Path) -> list[dict]:
    """The calibration scenes of a ``prepare_middlebury_q.py`` dataset file."""
    requests = json.loads(dataset.read_text(encoding="utf-8"))["requests"]
    chosen = [item["inputs"] for item in requests if item["inputs"]["scene"] in CALIBRATION_SCENES]
    if len(chosen) != len(CALIBRATION_SCENES):
        raise RuntimeError(
            f"{dataset} does not hold the {len(CALIBRATION_SCENES)} calibration scenes"
        )
    return chosen


def calibrate(model_dir: Path, dataset: Path) -> None:
    """Run the calibration scenes through PyTorch and store the input scales."""
    import numpy as np
    import torch
    from PIL import Image

    from .builder import _load_model, _model_source_scope

    model_dir = model_dir.resolve()
    with _model_source_scope(model_dir):
        from core.utils.utils import InputPadder
        from Utils import AMP_DTYPE

        model = _load_model(model_dir, max_disparity=192, valid_iters=8)
    convolutions = feature_convolutions(model)
    key = scale_key(convolutions)
    amax: dict[str, float] = {}

    def hook(name):
        def record(_, inputs):
            amax[name] = max(amax.get(name, 0.0), float(inputs[0].detach().float().abs().max()))

        return record

    handles = [module.register_forward_pre_hook(hook(n)) for n, module in convolutions.items()]
    model = model.cuda().eval()
    with torch.inference_mode(), torch.amp.autocast("cuda", enabled=True, dtype=AMP_DTYPE):
        for inputs in calibration_requests(dataset):
            images = [
                torch.as_tensor(np.asarray(Image.open(inputs[side]).convert("RGB")), device="cuda")
                .float()[None]
                .permute(0, 3, 1, 2)
                for side in ("left_image", "right_image")
            ]
            padder = InputPadder(images[0].shape, divis_by=32, force_square=False)
            left, right = padder.pad(*images)
            model.forward(left, right, iters=8, test_mode=True, optimize_build_volume="pytorch1")
    for handle in handles:
        handle.remove()
    if set(amax) != set(convolutions):
        raise RuntimeError(f"calibration missed {len(set(convolutions) - set(amax))} convolutions")
    table, excluded = split_outlier_scales({n: amax[n] / FP8_E4M3_MAX for n in convolutions})
    if excluded:
        print(f"massive activations, left in fp16 (null): {excluded}")
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    stored = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    stored[key] = table
    path.write_text(json.dumps(dict(sorted(stored.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(table)} scales ({len(excluded)} null) for {key!r} to {path}")


def main() -> None:
    """Parse the command line and run the calibrate command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()
    calibrate(args.model_dir, args.dataset)


if __name__ == "__main__":
    main()
