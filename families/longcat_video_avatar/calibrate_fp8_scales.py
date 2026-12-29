# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the DiT activation scales of LongCat-Video-Avatar 1.6.

Not used when building an engine. Run it once per supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.longcat_video_avatar.calibrate_fp8_scales \\
        --avatar-dir <LongCat-Video-Avatar-1.6 snapshot> \\
        --base-dir <LongCat-Video snapshot> \\
        --cases cases.json

``cases.json`` lists ``{"image", "audio", "prompt", "seed"}`` entries (paths relative to the
file). Each case runs the PyTorch reference pipeline of the E2E test (BF16, 480x832, 93
frames, the official 8-step distilled schedule with both LoRA phases) while a wrapper around
its projection helper records ``max(abs(input))`` of the DiT block projections. The file
stores ``max / 448`` for every projection of ``quantization.FP8_PROJECTIONS``: one maximum
over all cases and all denoising steps. ``--report`` writes the maxima of every block
projection per case (also the unquantized ones). It needs a GPU with about 80 GB of memory.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    FP8_PROJECTIONS,
    scale_key,
)

# Lines added to the reference script: wrap its projection helper and record input maxima.
_RECORDER = """
_CALIBRATION_MAXIMA = {}
_calibration_projection = _lora_linear


def _lora_linear(x, sd_gpu, adapters, mod_name, has_bias=True):
    amax = x.detach().abs().amax().float()
    previous = _CALIBRATION_MAXIMA.get(mod_name)
    _CALIBRATION_MAXIMA[mod_name] = amax if previous is None else torch.maximum(previous, amax)
    return _calibration_projection(x, sd_gpu, adapters, mod_name, has_bias)

"""
_SCHEDULE_MARKER = "# Official 8-step distilled schedule"
_BLOCK_PROJECTION = re.compile(r"^blocks\.\d+\.([a-z_]+\.[a-z0-9_]+)$")

# Build settings of the calibrated profile (the default build of the family).
PROFILE = {
    "image_height": 480,
    "image_width": 832,
    "video_num_frames": 93,
    "max_sequence_length": 512,
}


def instrumented_reference_script(script: str) -> str:
    """The E2E reference script with the input-maximum recorder in front of the schedule."""
    if script.count(_SCHEDULE_MARKER) != 1 or "def _lora_linear(" not in script:
        raise ValueError("the reference script layout changed; update the calibration recorder")
    head, tail = script.split(_SCHEDULE_MARKER)
    return head + _RECORDER + _SCHEDULE_MARKER + tail


def block_projection_maxima(maxima: dict) -> dict[str, float]:
    """Keep the ``blocks.N.<module>.<linear>`` entries, as floats."""
    return {name: float(value) for name, value in maxima.items() if _BLOCK_PROJECTION.match(name)}


def recipe_maxima(maxima: dict[str, float]) -> dict[str, float]:
    """Keep the projections of ``FP8_PROJECTIONS``."""
    kept = {}
    for name, value in maxima.items():
        match = _BLOCK_PROJECTION.match(name)
        if match is not None and match.group(1) in FP8_PROJECTIONS:
            kept[name] = value
    return kept


def merge_maxima(total: dict[str, float], new: dict[str, float]) -> dict[str, float]:
    """Element-wise maximum of two ``{name: max}`` tables."""
    merged = dict(total)
    for name, value in new.items():
        merged[name] = max(merged.get(name, 0.0), float(value))
    return merged


def scales_from_maxima(maxima: dict[str, float]) -> dict[str, float]:
    """``max / 448`` per projection, refusing a zero or non-finite maximum."""
    scales = {}
    for name in sorted(maxima):
        value = float(maxima[name])
        if not value > 0 or value == float("inf"):
            raise ValueError(f"{name} recorded no finite positive input maximum ({value})")
        scales[name] = value / FP8_E4M3_MAX
    return scales


def model_config_key(avatar_dir: Path) -> str:
    """Scale-file key of the checkpoint (hidden size, depth, feed-forward size)."""
    from .checkpoint import SafetensorsStore

    raw = json.loads((avatar_dir / "base_model" / "config.json").read_text(encoding="utf-8"))
    with SafetensorsStore(avatar_dir / "base_model") as store:
        ffn_dim = int(store.meta("blocks.0.ffn.w1.weight")[1][0])
    return scale_key(int(raw["hidden_size"]), int(raw["depth"]), ffn_dim)


def run_case(
    script: str, avatar_dir: Path, base_dir: Path, case: dict, root: Path, work: Path
) -> dict[str, float]:
    """Run one case through the instrumented reference; return its projection maxima."""
    import gc

    import torch

    work.mkdir(parents=True, exist_ok=True)
    manifest = dict(PROFILE)
    full_case = {"num_steps": 8, "fps": 25.0, **case}
    (work / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (work / "case.json").write_text(json.dumps(full_case), encoding="utf-8")
    argv = [
        "reference",
        str(avatar_dir),
        str(base_dir),
        str(work / "manifest.json"),
        str(work / "case.json"),
        str(root),
        str(work / "video.raw"),
    ]
    namespace = {"__name__": "__longcat_avatar_calibration__"}
    saved_argv = sys.argv
    sys.argv = argv
    try:
        exec(compile(script, "longcat_avatar_reference", "exec"), namespace)  # noqa: S102
    finally:
        sys.argv = saved_argv
    maxima = block_projection_maxima(namespace["_CALIBRATION_MAXIMA"])
    namespace.clear()
    gc.collect()
    torch.cuda.empty_cache()
    return maxima


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--avatar-dir", type=Path, required=True)
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("calibration_work"))
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name(ACTIVATION_SCALES_FILENAME)
    )
    parser.add_argument("--report", type=Path, default=None, help="write maxima per case")
    args = parser.parse_args(argv)

    from .tests.test_e2e import _REFERENCE_SCRIPT

    script = instrumented_reference_script(_REFERENCE_SCRIPT)
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    total: dict[str, float] = {}
    per_case = []
    for index, case in enumerate(cases):
        maxima = run_case(
            script,
            args.avatar_dir,
            args.base_dir,
            case,
            args.cases.parent,
            args.work_dir / str(index),
        )
        per_case.append(maxima)
        total = merge_maxima(total, maxima)
        print(f"case {index}: {len(maxima)} projections", flush=True)
    key = model_config_key(args.avatar_dir)
    table = json.loads(args.output.read_text(encoding="utf-8")) if args.output.exists() else {}
    table[key] = scales_from_maxima(recipe_maxima(total))
    args.output.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    if args.report is not None:
        args.report.write_text(json.dumps(per_case, indent=1, sort_keys=True), encoding="utf-8")
    print(f"wrote {len(table[key])} scales for {key} to {args.output}")


if __name__ == "__main__":
    main()
