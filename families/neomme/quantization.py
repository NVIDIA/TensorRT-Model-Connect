# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NeoMME-owned FP8 self-quantization.

FP8 (``quantization="fp8"``) quantizes the original checkpoint at build time; no FP8
checkpoint exists for NeoMME and none is stored. Each weight gets one per-tensor scale,
``max(max(abs(weight)) / 448, 2**-24)`` (448 is the largest finite e4m3 value; the floor
keeps an all-zero weight finite), and its FP8 bytes become an engine constant. The static
activation scale of each projection input needs real data, so it was calibrated once
offline with ``calibrate_fp8_scales.py`` (max calibration, ModelOpt ``FP8_DEFAULT_CFG``)
and is read from ``fp8_activation_scales.json`` under the model config key. Users do not
run calibration.

Recipe: the MLP ``down_proj`` of every layer (``LAYER_PROJECTIONS``). Quantizing the
query, key, value, gate, output and ``up_proj`` projections too gives 2.6 times the error
of the PyTorch bf16 model and no speed gain (see the README), so they stay bf16 GEMMs, as do the factorized
token embedding, the value embeddings, the patch stem, the norms, the attention matmuls
and the masked-LM head. A projection stored as ``null`` in the table is an outlier and
stays unquantized. A projection with no entry, or a table entry with no projection, is an
error: there is no silent unquantized fallback.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .config import NeoMMEModelConfig

FP8_E4M3_MAX = 448.0
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
CALIBRATION_TOOL = "python -m families.neomme.calibrate_fp8_scales"
# A projection input scale above this multiple of the median of its kind is an outlier.
OUTLIER_RATIO = 20.0
SUPPORTED_QUANTIZATIONS = ("fp8",)
LAYER_PREFIX = "layers"
LAYER_PROJECTIONS = ("mlp.down_proj",)


@dataclass(frozen=True)
class FP8Projection:
    """One projection: raw fp8_e4m3 weight bytes, its scale and the static input scale."""

    packed: np.ndarray  # [out_features, in_features] uint8 (fp8_e4m3 bit patterns)
    weight_scale: float
    input_scale: float


@dataclass
class NeoMMEQuantContext:
    """FP8 projections by checkpoint name (``layers.3.mlp.up_proj``); others stay unquantized."""

    projections: dict[str, FP8Projection]
    keep_alive: list = field(default_factory=list)

    def get(self, name: str) -> FP8Projection | None:
        return self.projections.get(name)


def scale_key(cfg: NeoMMEModelConfig) -> str:
    """Key of this model config in the activation-scale file."""
    return (
        f"neomme-h{cfg.hidden_size}-l{cfg.num_hidden_layers}-i{cfg.intermediate_size}"
        f"-a{cfg.num_attention_heads}x{cfg.num_key_value_heads}x{cfg.head_dim}-v{cfg.vocab_size}"
    )


def projections(cfg: NeoMMEModelConfig) -> list[str]:
    """Checkpoint names (without ``.weight``) of every projection in the recipe."""
    return [
        f"{LAYER_PREFIX}.{layer}.{stem}"
        for layer in range(cfg.num_hidden_layers)
        for stem in LAYER_PROJECTIONS
    ]


def quantize_fp8_weight(weight: np.ndarray) -> tuple[np.ndarray, float]:
    """Quantize one weight to FP8 e4m3 with one scale; returns (raw bytes, dequantize scale)."""
    import ml_dtypes

    w = np.asarray(weight, dtype=np.float32)
    amax = float(np.abs(w).max()) if w.size else 0.0
    if not np.isfinite(amax):
        raise ValueError("weight tensor has a non-finite amax")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = np.clip(w / np.float32(scale), -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    return np.ascontiguousarray(packed), scale


def load_activation_scales(cfg: NeoMMEModelConfig, path: Path | None = None) -> dict:
    """Committed activation scales for this model config; raises when there are none."""
    path = path or Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(f"NeoMME FP8 build requires {path}, which was not found") from error
    key = scale_key(cfg)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: {sorted(table)}. "
            f"Run `{CALIBRATION_TOOL}` for this model config."
        )
    return table[key]


def build_quant_context(
    weights: dict[str, np.ndarray],
    cfg: NeoMMEModelConfig,
    quantization: str,
    *,
    activation_scales: dict | None = None,
) -> NeoMMEQuantContext:
    """Quantize the recipe's projections one at a time and pair them with the stored scales."""
    if quantization not in SUPPORTED_QUANTIZATIONS:
        raise ValueError(
            f"neomme supports quantization {list(SUPPORTED_QUANTIZATIONS)} or none; "
            f"got {quantization!r}"
        )
    table = load_activation_scales(cfg) if activation_scales is None else activation_scales
    names = projections(cfg)
    missing = sorted(set(names) - set(table))
    unused = sorted(set(table) - set(names))
    if missing or unused:
        raise ValueError(
            f"FP8 scale table {scale_key(cfg)!r} does not match the model: "
            f"{len(missing)} projections without an entry (first: {missing[:3]}), "
            f"{len(unused)} entries without a projection (first: {unused[:3]}). "
            f"Re-run `{CALIBRATION_TOOL}` for this model config."
        )
    result: dict[str, FP8Projection] = {}
    for name in names:
        if f"{name}.weight_scale" in weights or f"{name}.input_scale" in weights:
            raise ValueError(
                f"{name} is already quantized; fp8 self-quantization needs the original checkpoint"
            )
        input_scale = table[name]
        if input_scale is None:
            continue  # outlier projection: stays unquantized
        if (
            isinstance(input_scale, bool)
            or not isinstance(input_scale, (int, float))
            or not np.isfinite(input_scale)
            or input_scale <= 0
        ):
            raise ValueError(f"{name}: activation scale {input_scale!r} is not finite and positive")
        key = f"{name}.weight"
        if key not in weights:
            raise ValueError(f"checkpoint has no {key}")
        packed, weight_scale = quantize_fp8_weight(weights[key])
        result[name] = FP8Projection(packed, weight_scale, float(input_scale))
    if not result:
        raise RuntimeError("NeoMME FP8 self-quantization matched no projection")
    return NeoMMEQuantContext(result)
