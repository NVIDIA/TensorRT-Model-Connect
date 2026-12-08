# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for a Chronos-Bolt model config.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.chronos_bolt.calibrate_fp8_scales fetch --out windows.npz
    python -m families.chronos_bolt.calibrate_fp8_scales calibrate \
        --model-dir <original Chronos-Bolt checkpoint> --windows windows.npz

``fetch`` downloads two public datasets from ``autogluon/chronos_datasets``
(``monash_electricity_hourly`` and ``m4_daily``) and cuts ``--count`` context windows from
them at fixed random positions (seed 0), half from each dataset, with context lengths
from 64 to 2048 values, left-padded with NaN to 2048 values as the native runtime does.
``calibrate`` loads the model in PyTorch (``chronos`` ``ChronosBoltPipeline``, float32),
runs ModelOpt ``FP8_DEFAULT_CFG`` (max calibration) over the windows through the full
forecast model, and stores ``input_quantizer.amax / 448`` of every quantized projection
under the model-config key (see ``quantization.scale_key``). Projections that read the
same input (q, k and v of the self-attention; k and v of the cross-attention) share one
value. ``fetch`` needs network access and ``pyarrow``; ``calibrate`` needs a GPU,
``chronos-forecasting`` and ModelOpt.

A projection whose input scale is more than 20 times the median of the same projection in
the other blocks has a massive activation and is not quantized: its entry is stored as
``null``, so the build leaves it in fp16 on purpose, while a projection that is missing
from the file is an error. The quantized modules are listed in
``quantization.ENCODER_PROJECTIONS`` and ``quantization.DECODER_PROJECTIONS``.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

import numpy as np

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    projection_names,
    scale_key,
)

_DATASET = "autogluon/chronos_datasets"
# Dataset revision the committed scales were calibrated with.
_DATASET_REVISION = "eeecad0b82a8c237e212ce6f8d1abecb513e2cec"
_CONFIGS = ("monash_electricity_hourly", "m4_daily")
_OUTLIER_RATIO = 20.0
_MIN_CONTEXT = 64
_CONTEXT_LENGTH = 2048
# HF module names of the T5 projections; projections that read the same input map to one
# shared entry (``SelfAttention.qkv``, ``EncDecAttention.kv``).
_PROJECTION_NAME = re.compile(
    r"^(?:model\.)?((?:encoder|decoder)\.block\.\d+\.layer\.\d+)\."
    r"(SelfAttention|EncDecAttention|DenseReluDense)\.(q|k|v|o|wi|wo)$"
)


def projection_name(module_name: str) -> str | None:
    """Scale-file name of an HF module path, or None when it is not a T5 projection."""
    match = _PROJECTION_NAME.match(module_name)
    if match is None:
        return None
    block, kind, part = match.groups()
    if kind == "SelfAttention" and part in ("q", "k", "v"):
        part = "qkv"
    elif kind == "EncDecAttention" and part in ("k", "v"):
        part = "kv"
    return f"{block}.{kind}.{part}"


def _kind(name: str) -> str:
    """``encoder.layer.1.DenseReluDense.wo`` for ``encoder.block.3.layer.1.DenseReluDense.wo``."""
    side, _, _, rest = name.split(".", 3)
    return f"{side}.{rest}"


def split_outlier_scales(scales: dict[str, float]) -> tuple[dict[str, float | None], list[str]]:
    """Replace the scale of a projection far above the median of its kind by ``None``.

    Returns the table (``None`` marks an unquantized projection) and the sorted names of
    the projections left unquantized.
    """
    by_kind: dict[str, list[float]] = {}
    for name, value in scales.items():
        by_kind.setdefault(_kind(name), []).append(value)
    median = {key: statistics.median(values) for key, values in by_kind.items()}
    table: dict[str, float | None] = {}
    excluded = []
    for name, value in scales.items():
        if value > _OUTLIER_RATIO * median[_kind(name)]:
            table[name] = None
            excluded.append(name)
        else:
            table[name] = value
    return table, sorted(excluded)


def left_pad(context: np.ndarray, context_length: int = _CONTEXT_LENGTH) -> np.ndarray:
    """One window, left-padded with NaN to ``context_length`` (the native runtime input)."""
    raw = np.asarray(context, dtype=np.float32)[-context_length:]
    values = np.full(context_length, np.nan, np.float32)
    values[context_length - len(raw) :] = raw
    return values


def cut_windows(series: list[np.ndarray], count: int, rng: np.random.Generator) -> np.ndarray:
    """``count`` left-padded windows of random series, end points and lengths."""
    values = []
    usable = [s for s in series if len(s) > _MIN_CONTEXT and np.isfinite(s).all()]
    for _ in range(count):
        s = usable[int(rng.integers(len(usable)))]
        length = int(rng.integers(_MIN_CONTEXT, min(_CONTEXT_LENGTH, len(s)) + 1))
        end = int(rng.integers(length, len(s) + 1))
        values.append(left_pad(s[end - length : end]))
    return np.stack(values)


def fetch_windows(out: Path, count: int) -> None:
    """Download the calibration datasets and write ``count`` windows to ``out`` (npz)."""
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    rng = np.random.default_rng(0)
    values = []
    for index, name in enumerate(_CONFIGS):
        root = Path(
            snapshot_download(
                _DATASET,
                repo_type="dataset",
                revision=_DATASET_REVISION,
                allow_patterns=[f"{name}/*"],
            )
        )
        series = []
        for path in sorted((root / name).glob("*.parquet")):
            column = pq.read_table(path).column("target").to_pylist()
            series += [np.asarray(item, dtype=np.float64) for item in column]
        share = count // len(_CONFIGS) + (index < count % len(_CONFIGS))
        values.append(cut_windows(series, share, rng))
    np.savez_compressed(out, values=np.concatenate(values))
    print(f"wrote {count} windows to {out}")


def collect_scales(model_dir: Path, windows: Path, batch: int = 32) -> dict[str, float]:
    """ModelOpt FP8 calibration: ``amax / 448`` of the input of every T5 projection."""
    import modelopt.torch.quantization as mtq
    import torch
    from chronos import ChronosBoltPipeline

    data = np.load(windows)["values"]
    pipeline = ChronosBoltPipeline.from_pretrained(
        str(model_dir), device_map="cuda", dtype=torch.float32
    )
    model = pipeline.model.eval()

    def forward_loop(calibration_model) -> None:
        """Feed every calibration window through the forecast model once."""
        with torch.no_grad():
            for start in range(0, len(data), batch):
                calibration_model(context=torch.tensor(data[start : start + batch]).cuda())

    model = mtq.quantize(model, mtq.FP8_DEFAULT_CFG, forward_loop)

    scales: dict[str, float] = {}
    for name, module in model.named_modules():
        target = projection_name(name)
        if target is None or not hasattr(module, "input_quantizer"):
            continue
        amax = module.input_quantizer.amax
        if amax is not None and float(amax) > 0:
            scales[target] = max(scales.get(target, 0.0), float(amax) / FP8_E4M3_MAX)
    return scales


def calibrate(model_dir: Path, windows: Path) -> None:
    """Run ModelOpt FP8 calibration and store the activation scales under the config key."""
    from .config import ModelConfig
    from .model import _load_all_tensors

    config = ModelConfig.from_dir(model_dir)
    raw = config.raw
    layers = int(raw.get("num_layers", 0))
    # The loader the build uses, so the key (config and weight sums) matches at build time.
    weights = _load_all_tensors(
        model_dir,
        precision="fp32",
        fp32_layers=(),
        num_encoder_layers=layers,
        num_decoder_layers=int(raw.get("num_decoder_layers", layers)),
    )
    key = scale_key(raw, weights)
    del weights

    expected = projection_names(raw)
    collected = collect_scales(model_dir, windows)
    # Every projection must be calibrated: a partial table would build a half-quantized
    # engine without any error.
    missing = sorted(set(expected) - set(collected))
    if missing:
        raise RuntimeError(f"calibration missed {len(missing)} projections, e.g. {missing[0]}")
    table, excluded = split_outlier_scales({name: collected[name] for name in expected})
    if excluded:
        print(f"massive activations, left in fp16 (null): {excluded}")

    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    stored = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    stored[key] = {name: table[name] for name in expected}
    path.write_text(json.dumps(dict(sorted(stored.items())), indent=2) + "\n", encoding="utf-8")
    print(f"stored {len(table)} scales for {key} in {path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = parser.add_subparsers(dest="command", required=True)
    fetch = sub.add_parser("fetch", help="download and cut calibration windows")
    fetch.add_argument("--out", type=Path, required=True)
    fetch.add_argument("--count", type=int, default=512)
    cal = sub.add_parser("calibrate", help="calibrate and store the activation scales")
    cal.add_argument("--model-dir", type=Path, required=True)
    cal.add_argument("--windows", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "fetch":
        fetch_windows(args.out, args.count)
    else:
        calibrate(args.model_dir, args.windows)


if __name__ == "__main__":
    main()
