# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ministral 3 encoder FP8 self-quantization of the BF16 checkpoint at build time.

FP8 weights are never stored: the original BF16 checkpoint is quantized while the engine is
built (``--precision bf16 --quantization fp8``).

Projections: the fused q/k/v GEMM, the fused gate/up GEMM and the down projection of every
layer. The attention output projection stays BF16 (an FP8 Quantize right after the fused
attention layer is a known TensorRT build failure), and so do the embedding, the norms, SiLU
and the final norm.

W8A8: FP8 e4m3 weights with one scale per output channel, ``amax(row) / 448``, computed from
the BF16 weight on every build. The static per-tensor activation scale of each GEMM input was
calibrated once offline with ``calibrate_fp8_scales.py`` (ModelOpt ``FP8_DEFAULT_CFG``, max
calibration) and is read from ``fp8_activation_scales.json``, keyed by the model config. A GEMM
whose projections are stored as ``null`` stays BF16; a missing entry is an error. Graph::

    activation -> Quantize -> Dequantize(bf16) -> MatMul -> bf16
    FP8 weight -> Dequantize(bf16, per row) ---^
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
FORMATS = ("fp8",)

# Projections that share one input run as one GEMM; they are also the scale-file names
# under ``layers.N``.
GEMMS = (
    ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    ("mlp.gate_proj", "mlp.up_proj"),
    ("mlp.down_proj",),
)
PROJECTIONS = tuple(projection for gemm in GEMMS for projection in gemm)


def scale_key(config) -> str:
    """Key of this model config in the activation-scale file."""
    return (
        f"ministral3-h{config.hidden_size}-l{config.num_hidden_layers}"
        f"-i{config.intermediate_size}-kv{config.num_key_value_heads}-v{config.vocab_size}"
    )


def projection_name(layer: int, projection: str) -> str:
    """Scale-file name of one projection, ``layers.N.<module>``."""
    return f"layers.{layer}.{projection}"


def load_activation_scales(config) -> dict[str, float | None]:
    """The committed activation scales of this model config; raise if it was not calibrated."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(config)
    if key not in table:
        raise NotImplementedError(
            f"ministral3 has no calibrated FP8 activation scales for {key!r} (available: "
            f"{sorted(table)}); run families/ministral3/calibrate_fp8_scales.py for this model"
        )
    return table[key]


def gemm_input_scales(num_layers: int, table: dict[str, float | None]) -> dict[str, float]:
    """Input scale of every FP8 GEMM, keyed by the name of its first projection.

    The projections of one GEMM read the same tensor, so they share one scale (the largest
    stored value). A GEMM with a ``null`` projection is left out and stays BF16.
    """
    scales = {}
    for layer in range(num_layers):
        for gemm in GEMMS:
            names = [projection_name(layer, projection) for projection in gemm]
            missing = [name for name in names if name not in table]
            if missing:
                raise ValueError(
                    f"{missing[0]} has no entry in {ACTIVATION_SCALES_FILENAME}; "
                    "run calibrate_fp8_scales.py"
                )
            values = [table[name] for name in names]
            if any(value is None for value in values):
                continue  # left BF16 on purpose by the calibration
            for name, value in zip(names, values):
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not np.isfinite(value)
                    or value <= 0
                ):
                    raise ValueError(f"activation scale of {name} must be finite and positive")
            scales[names[0]] = float(max(values))
    if not scales:
        raise RuntimeError("ministral3 FP8 quantization matched no projection")
    return scales


def quantize_fp8_weight(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Raw e4m3 bytes of ``weight / scale`` ``[out, in]`` and ``scale = amax(row) / 448``."""
    import ml_dtypes

    weight = np.asarray(weight, dtype=np.float32)
    if weight.ndim != 2 or not weight.size:
        raise ValueError("FP8 weight quantization expects a non-empty [out, in] matrix")
    amax = np.abs(weight).max(axis=1)
    if not np.isfinite(amax).all():
        raise ValueError("weight has a non-finite value")
    # An all-zero row keeps a tiny positive scale; its FP8 values are zero.
    scale = (np.maximum(amax, 1e-12) / FP8_E4M3_MAX).astype(np.float32)
    scaled = np.clip(weight / scale[:, None], -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = np.ascontiguousarray(scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8))
    return packed, scale


def reject_quantized_checkpoint(model_dir: Path) -> None:
    """The builder needs the original BF16 checkpoint, not a quantized export.

    Quantized tensors such as ``weight_scale`` are also refused by the exact tensor check of
    ``weights.load_weights``; this check names the reason first.
    """
    model_dir = Path(model_dir)
    raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if raw.get("quantization_config") or (model_dir / "hf_quant_config.json").exists():
        raise ValueError(
            "the ministral3 checkpoint is already quantized; the builder needs the original "
            "BF16 checkpoint (use --quantization fp8 on it for an FP8 engine)"
        )
