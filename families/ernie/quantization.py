# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ERNIE encoder FP8 self-quantization of the original checkpoint at build time.

FP8 weights are never stored: the original float32 checkpoint is quantized while the engine
is built (``--precision fp16 --quantization fp8``).

Projections: the intermediate dense and the output dense (the feed-forward block) of every
encoder layer. The embeddings, the query/key/value and attention output projections, the
attention products and softmax, GELU, the LayerNorms and the pooler stay fp16 or fp32 as in
the fp16 engine: quantizing the attention projections too gave no extra speed and lowered
the smallest sentence-embedding cosine from 0.994 to 0.975.

W8A8: FP8 e4m3 weights with one per-tensor scale, ``amax / 448``, computed from the
checkpoint weight on every build. The static per-tensor activation scale of each GEMM input
was calibrated once offline with ``calibrate_fp8_scales.py`` and is read from
``fp8_activation_scales.json``, keyed by the model config. A projection stored as ``null``
stays fp16; a missing entry is an error. Graph::

    activation -> Quantize -> Dequantize(fp16) -> MatMul -> fp16
    FP8 weight -> Dequantize(fp16) ------------^
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
FORMATS = ("fp8",)
PROJECTIONS = ("intermediate.dense", "output.dense")


def scale_key(cfg) -> str:
    """Key of one model config in the scale file."""
    return (
        f"ernie-h{cfg.hidden_size}-l{cfg.num_hidden_layers}-i{cfg.intermediate_size}"
        f"-v{cfg.vocab_size}"
    )


def projection_name(layer: int, projection: str) -> str:
    """Scale-file name of one projection, the checkpoint module name."""
    return f"encoder.layer.{layer}.{projection}"


def load_activation_scales(cfg, table: dict | None = None) -> dict[str, float]:
    """Input scale of every FP8 projection of this model config; raise if it was not calibrated.

    ``table`` defaults to the committed ``fp8_activation_scales.json``.
    """
    key = scale_key(cfg)
    if table is None:
        path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
        table = json.loads(path.read_text(encoding="utf-8"))
    if key not in table:
        raise NotImplementedError(
            f"ernie has no calibrated FP8 activation scales for {key!r} (available: "
            f"{sorted(table)}); run families/ernie/calibrate_fp8_scales.py for this model"
        )
    entries = table[key]
    scales = {}
    for layer in range(cfg.num_hidden_layers):
        for projection in PROJECTIONS:
            name = projection_name(layer, projection)
            if name not in entries:
                raise ValueError(
                    f"{name} has no entry in {ACTIVATION_SCALES_FILENAME}; "
                    "run calibrate_fp8_scales.py"
                )
            value = entries[name]
            if value is None:
                continue  # left fp16 on purpose by the calibration
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not np.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"activation scale of {name} must be finite and positive")
            scales[name] = float(value)
    if not scales:
        raise RuntimeError("ernie FP8 quantization matched no projection")
    return scales


def quantize_fp8_weight(weight: np.ndarray) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight / scale`` ``[out, in]`` and ``scale = amax / 448``."""
    import ml_dtypes

    weight = np.asarray(weight, dtype=np.float32)
    if weight.ndim != 2 or not weight.size:
        raise ValueError("FP8 weight quantization expects a non-empty [out, in] matrix")
    amax = float(np.abs(weight).max())
    if not (np.isfinite(amax) and amax > 0):
        raise ValueError("FP8 weight quantization needs a finite, non-zero weight")
    scale = amax / FP8_E4M3_MAX
    scaled = np.clip(weight / np.float32(scale), -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = np.ascontiguousarray(scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8))
    return packed, scale


def reject_quantized_checkpoint(config: dict, model_dir: Path) -> None:
    """The builder needs the original checkpoint, not a quantized export."""
    if config.get("quantization_config") or (Path(model_dir) / "hf_quant_config.json").exists():
        raise ValueError(
            "the ernie checkpoint is already quantized; the builder needs the original "
            "checkpoint (use --quantization fp8 on it for an FP8 engine)"
        )
