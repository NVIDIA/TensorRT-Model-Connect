# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for a TimesFM 2.5 model config.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.timesfm2_5.calibrate_fp8_scales calibrate \
        --model-dir <original TimesFM 2.5 checkpoint>

The series are the M4 weekly, monthly, quarterly and yearly sets of
``autogluon/chronos_datasets`` (``CALIBRATION_SETS``, a seeded sample of each); the family's
evaluation uses the M4 hourly and daily sets, so the two are disjoint. Each series runs
through the Transformers model with ``forecast_context_len=--context`` (the family's default
engine capacity). ``calibrate`` runs ModelOpt ``FP8_DEFAULT_CFG`` (max calibration) and stores
``input_quantizer.amax / 448`` of every quantized projection under the model-config key (see
``quantization.scale_key``). A projection whose scale is more than ``OUTLIER_RATIO`` times the
median of its kind is stored as ``null`` and is not quantized. Reading the series needs
``pyarrow``; calibration needs a GPU.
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

DATASET = "autogluon/chronos_datasets"
DATASET_REVISION = "eeecad0b82a8c237e212ce6f8d1abecb513e2cec"
# (config name, number of series sampled with SEED)
CALIBRATION_SETS = (("m4_weekly", 359), ("m4_monthly", 200), ("m4_quarterly", 100), ("m4_yearly", 100))
SEED = 2026
_PROJECTION_NAME = re.compile(
    r"^model\.layers\.\d+\.(?:self_attn\.(?:q_proj|k_proj|v_proj)|mlp\.fc1|mlp\.fc2)$")


def projection_name(module_name: str) -> str | None:
    """Checkpoint name of an HF module path, or None when it is not a quantized projection."""
    return module_name if _PROJECTION_NAME.match(module_name) else None


def sample(series: list, count: int, seed: int = SEED) -> list:
    """``count`` series drawn without replacement (all of them when there are fewer), in order."""
    import numpy as np

    if count >= len(series):
        return list(series)
    picked = np.random.default_rng(seed).choice(len(series), count, replace=False)
    return [series[index] for index in sorted(picked)]


def load_series(name: str) -> list:
    """Float32 arrays of one ``chronos_datasets`` config."""
    import numpy as np
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download(DATASET, repo_type="dataset", revision=DATASET_REVISION,
                                  allow_patterns=[f"{name}/*"]))
    series = []
    for path in sorted((root / name).glob("*.parquet")):
        series += [np.asarray(values, dtype=np.float32) for values in pq.read_table(path).column("target").to_pylist()]
    if not series:
        raise RuntimeError(f"{DATASET} {name} has no series")
    return series


def mark_outliers(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace the scale of every outlier projection (``OUTLIER_RATIO`` x its kind's median) by None."""
    marked: dict[str, float | None] = dict(scales)
    for stem in LAYER_PROJECTIONS:
        pattern = re.compile(rf"model\.layers\.\d+\.{re.escape(stem)}")
        kind = {name: value for name, value in scales.items() if pattern.fullmatch(name)}
        if not kind:
            continue
        median = statistics.median(kind.values())
        for name, value in kind.items():
            if value > OUTLIER_RATIO * median:
                marked[name] = None
    return marked


def calibrate(model_dir: Path, context: int) -> None:
    """Run ModelOpt FP8 calibration and store the activation scales under the config key."""
    import modelopt.torch.quantization as mtq
    import torch
    from transformers import TimesFm2_5ModelForPrediction

    config = json.loads((model_dir / "config.json").read_text())
    key = scale_key(config)
    series = [values for name, count in CALIBRATION_SETS for values in sample(load_series(name), count)]
    # Eager attention, as the family's E2E reference runs the model.
    model = TimesFm2_5ModelForPrediction.from_pretrained(
        str(model_dir), dtype=torch.float32, attn_implementation="eager").cuda().eval()

    def forward_loop(calibration_model) -> None:
        """Run every calibration series through the model once, 16 at a time."""
        with torch.no_grad():
            for start in range(0, len(series), 16):
                batch = [torch.from_numpy(values[-context:]).cuda() for values in series[start:start + 16]]
                calibration_model(past_values=batch, forecast_context_len=context)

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
    expected = set(projections(config))
    if set(scales) != expected:
        raise RuntimeError(f"calibration missed {len(expected - set(scales))} projections")
    marked = mark_outliers(scales)
    outliers = sorted(name for name, value in marked.items() if value is None)
    print(f"outliers left unquantized (> {OUTLIER_RATIO}x median of their kind): {outliers}")
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = dict(sorted(marked.items()))
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(marked)} entries for {key!r} from {len(series)} series to {path}")


def main() -> None:
    """Parse the command line and run the calibrate command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--context", type=int, default=512)
    args = parser.parse_args()
    calibrate(args.model_dir, args.context)


if __name__ == "__main__":
    main()
