# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LongT5 FP8 self-quantization of the original checkpoint at build time.

FP8 weights are never stored: the original float32 checkpoint is quantized while the engines
are built (``--precision bf16 --quantization fp8``).

Projections: the attention projections (``q``, ``k``, ``v``, ``o``) and the gated MLP
(``wi_0``, ``wi_1``, ``wo``) of every encoder and decoder layer, including the
cross-attention keys and values that the encoder engine computes. The embedding, the RMS
norms, the relative-position biases, the attention products and softmax, GELU and the LM
head stay bf16.

W8A8: FP8 e4m3 weights with one scale per output channel, ``amax(row) / 448`` with a floor
of 2^-24, computed from the checkpoint weight on every build. The static per-tensor
activation scale of each GEMM input was calibrated once offline with
``calibrate_fp8_scales.py`` and is read from ``fp8_activation_scales.json``, keyed by the
model config. A projection stored as ``null`` stays bf16; a missing entry is an error.
Graph::

    activation -> Quantize -> Dequantize(bf16) -> MatMul -> bf16
    FP8 weight -> Dequantize(bf16, per row) ---^
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .weights import ENCODER_ATTENTION

FP8_E4M3_MAX = 448.0
# Smallest weight scale: a near-zero output channel never gets scale 0 (0/0 -> NaN).
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
FORMATS = ("fp8",)


def gemms(config) -> list[tuple[str, ...]]:
    """Projections of every layer, grouped by the tensor they read (one input scale each)."""
    groups = []
    for layer in range(config.encoder_layers):
        attention = f"encoder.block.{layer}.layer.0.{ENCODER_ATTENTION}"
        mlp = f"encoder.block.{layer}.layer.1.DenseReluDense"
        groups += [
            (f"{attention}.q",),
            (f"{attention}.k", f"{attention}.v"),
            (f"{attention}.o",),
            (f"{mlp}.wi_0", f"{mlp}.wi_1"),
            (f"{mlp}.wo",),
        ]
    for layer in range(config.decoder_layers):
        own = f"decoder.block.{layer}.layer.0.SelfAttention"
        cross = f"decoder.block.{layer}.layer.1.EncDecAttention"
        mlp = f"decoder.block.{layer}.layer.2.DenseReluDense"
        groups += [
            (f"{own}.q", f"{own}.k", f"{own}.v"),
            (f"{own}.o",),
            (f"{cross}.q",),
            (f"{cross}.k", f"{cross}.v"),
            (f"{cross}.o",),
            (f"{mlp}.wi_0", f"{mlp}.wi_1"),
            (f"{mlp}.wo",),
        ]
    return groups


def projections(config) -> list[str]:
    return [name for group in gemms(config) for name in group]


def scale_key(config) -> str:
    """Key of this model config in the activation-scale file."""
    return (
        f"longt5-h{config.hidden}-e{config.encoder_layers}-d{config.decoder_layers}"
        f"-f{config.ffn}-v{config.vocab}"
    )


def load_activation_scales(config) -> dict[str, float | None]:
    """The committed activation scales of this model config; raise if it was not calibrated."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(config)
    if key not in table:
        raise NotImplementedError(
            f"longt5 has no calibrated FP8 activation scales for {key!r} (available: "
            f"{sorted(table)}); run families/longt5/calibrate_fp8_scales.py for this model"
        )
    return table[key]


def gemm_input_scales(config, table: dict[str, float | None]) -> dict[str, float]:
    """Input scale of every FP8 projection; projections of one input share the largest value.

    A group with a ``null`` projection is left out and stays bf16.
    """
    scales = {}
    for group in gemms(config):
        missing = [name for name in group if name not in table]
        if missing:
            raise ValueError(
                f"{missing[0]} has no entry in {ACTIVATION_SCALES_FILENAME}; "
                "run calibrate_fp8_scales.py"
            )
        values = [table[name] for name in group]
        if any(value is None for value in values):
            continue  # left bf16 on purpose by the calibration
        for name, value in zip(group, values):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not np.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"activation scale of {name} must be finite and positive")
        scales.update(dict.fromkeys(group, float(max(values))))
    if not scales:
        raise RuntimeError("longt5 FP8 quantization matched no projection")
    return scales


def quantize_fp8_weight(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Raw e4m3 bytes of ``weight / scale`` ``[out, in]`` and ``scale = amax(row) / 448``."""
    import ml_dtypes

    weight = np.asarray(weight, dtype=np.float32)
    if weight.ndim != 2 or not weight.size:
        raise ValueError("FP8 weight quantization expects a non-empty [out, in] matrix")
    if not np.isfinite(weight).all():
        raise ValueError("weight has a non-finite value")
    amax = np.abs(weight).max(axis=1)
    scale = np.maximum(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR).astype(np.float32)
    scaled = np.clip(weight / scale[:, None], -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = np.ascontiguousarray(scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8))
    return packed, scale


_QUANTIZED_NAME = re.compile(r"\.(weight_scale|weight_scale_2|input_scale|weight_packed)$")


def reject_quantized_checkpoint(model_dir: Path) -> None:
    """The builder needs the original checkpoint, not a quantized export."""
    from safetensors import safe_open

    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if config.get("quantization_config") or (model_dir / "hf_quant_config.json").exists():
        raise ValueError(
            "the longt5 checkpoint is already quantized; the builder needs the original "
            "checkpoint (use --quantization fp8 on it for an FP8 engine)"
        )
    scaled = []
    for path in sorted(model_dir.glob("*.safetensors")):
        with safe_open(str(path), framework="np") as checkpoint:
            scaled += [name for name in checkpoint.keys() if _QUANTIZED_NAME.search(name)]
    scaled.sort()
    if scaled:
        raise ValueError(
            "the longt5 checkpoint is already quantized (it has tensors such as "
            f"{scaled[0]}); the builder needs the original checkpoint"
        )
