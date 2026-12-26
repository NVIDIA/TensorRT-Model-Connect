# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""T5Gemma 2 FP8 self-quantization of the original checkpoint at build time.

FP8 weights are never stored: the original checkpoint is quantized while the engines are
built (``--precision bf16 --quantization fp8``).

Projections: the gated MLP (``gate``, ``up``, ``down``) of every encoder and decoder layer
(ModelOpt's MLP-only recipe). The attention projections stay bf16: quantizing them as well
(including the decoder's keys and values of the encoder output) raised the KL against the
FP32 model from 0.0057 to 0.0073 at the same speed. The embedding (and the tied LM head), the
RMS norms, rotary embeddings, the attention products and Softmax and GELU stay bf16 (FP32
where the bf16 build uses FP32).

W8A8: FP8 e4m3 weights with one scale per output row, ``amax(row) / 448`` with a floor of
2^-24, computed from the checkpoint weight on every build. The static per-tensor activation
scale of each GEMM input was calibrated once offline with ``calibrate_fp8_scales.py`` and is
read from ``fp8_activation_scales.json``, keyed by the model config. A projection stored as
``null`` stays bf16 together with the projections that read the same tensor; a missing entry
is an error. Graph::

    activation -> Quantize -> Dequantize(bf16) -> MatMul -> bf16
    FP8 weight -> Dequantize(bf16, per row) ---^
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

FP8_E4M3_MAX = 448.0
# Smallest weight scale: a near-zero output row never gets scale 0 (0/0 -> NaN).
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"


def gemms(encoder_layers: int, decoder_layers: int) -> list[tuple[str, ...]]:
    """Scale names grouped by the tensor they read (one input scale per group)."""
    groups = []
    for stack, count in (("encoder", encoder_layers), ("decoder", decoder_layers)):
        for layer in range(count):
            mlp = f"model.{stack}.layers.{layer}.mlp"
            groups += [(f"{mlp}.gate_proj", f"{mlp}.up_proj"), (f"{mlp}.down_proj",)]
    return groups


def projections(encoder_layers: int, decoder_layers: int) -> list[str]:
    return [name for group in gemms(encoder_layers, decoder_layers) for name in group]


def scale_key(encoder: dict, decoder: dict) -> str:
    """Key of this model config in the activation-scale file."""
    return (
        f"t5gemma2-e{encoder['hidden_size']}x{encoder['num_hidden_layers']}"
        f"-f{encoder['intermediate_size']}-d{decoder['hidden_size']}"
        f"x{decoder['num_hidden_layers']}-f{decoder['intermediate_size']}"
        f"-v{decoder['vocab_size']}"
    )


def load_activation_scales(encoder: dict, decoder: dict) -> dict[str, float | None]:
    """The committed activation scales of this model config; raise if it was not calibrated."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(encoder, decoder)
    if key not in table:
        raise NotImplementedError(
            f"t5gemma2 has no calibrated FP8 activation scales for {key!r} (available: "
            f"{sorted(table)}); run families/t5gemma2/calibrate_fp8_scales.py for this model"
        )
    return table[key]


def gemm_input_scales(
    encoder_layers: int, decoder_layers: int, table: dict[str, float | None]
) -> dict[str, float]:
    """Input scale of every FP8 projection; projections of one input share the largest value.

    A group with a ``null`` projection is left out and stays bf16.
    """
    scales = {}
    for group in gemms(encoder_layers, decoder_layers):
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
        raise RuntimeError("t5gemma2 FP8 quantization matched no projection")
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


def reject_quantized_checkpoint(directory: Path, config: dict, names) -> None:
    """The builder needs the original checkpoint, not a quantized export."""
    if config.get("quantization_config") or (Path(directory) / "hf_quant_config.json").exists():
        raise ValueError(
            "the t5gemma2 checkpoint is already quantized; the builder needs the original "
            "checkpoint (use --quantization fp8 on it for an FP8 engine)"
        )
    scaled = sorted(name for name in names if _QUANTIZED_NAME.search(name))
    if scaled:
        raise ValueError(
            "the t5gemma2 checkpoint is already quantized (it has tensors such as "
            f"{scaled[0]}); the builder needs the original checkpoint"
        )
