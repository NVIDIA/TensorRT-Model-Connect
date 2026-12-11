# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Jina embeddings v3 FP8 self-quantization of the original checkpoint at build time.

FP8 weights are never stored: the original checkpoint is quantized while the engine
is built (``--precision fp16 --quantization fp8``).

Projections: the base weights of the fused query/key/value ``mixer.Wqkv`` (one GEMM) and
of the MLP ``mlp.fc1`` and ``mlp.fc2`` of every layer. The attention output ``mixer.out_proj``
stays fp16: an FP8 Quantize right after the attention does not build on TensorRT 11.4. The
retrieval LoRA adapters (rank 4, applied to the unquantized input), the embeddings, the layer
norms, the rotation, the attention products and softmax, GELU and the pooling stay fp16.

W8A8: FP8 e4m3 weights with one scale per output channel, ``amax(row) / 448`` with a floor
of 2^-24, computed from the checkpoint weight on every build. The static per-tensor
activation scale of each GEMM input was calibrated once offline with
``calibrate_fp8_scales.py`` and is read from ``fp8_activation_scales.json``, keyed by the
model config. A projection stored as ``null`` stays fp16; a missing entry is an error. Graph::

    activation -> Quantize -> Dequantize(fp16) -> MatMul -> fp16
    FP8 weight -> Dequantize(fp16, per row) ---^
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

FP8_E4M3_MAX = 448.0
# Smallest weight scale: a near-zero output channel never gets scale 0 (0/0 -> NaN).
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
FORMATS = ("fp8",)

# Projections that read the same tensor share one input scale (the largest stored value).
GEMMS = (("mixer.Wqkv",), ("mlp.fc1",), ("mlp.fc2",))
PROJECTIONS = tuple(projection for gemm in GEMMS for projection in gemm)


def scale_key(config: dict) -> str:
    """Key of this model config in the activation-scale file."""
    return (
        f"jina_embeddings_v3-h{config['hidden_size']}-l{config['num_hidden_layers']}"
        f"-i{config['intermediate_size']}-v{config['vocab_size']}"
    )


def projection_name(layer: int, projection: str) -> str:
    """Scale-file name of one projection, ``layers.N.<module>``."""
    return f"layers.{layer}.{projection}"


def load_activation_scales(config: dict) -> dict[str, float | None]:
    """The committed activation scales of this model config; raise if it was not calibrated."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(config)
    if key not in table:
        raise NotImplementedError(
            f"jina_embeddings_v3 has no calibrated FP8 activation scales for {key!r} (available: "
            f"{sorted(table)}); run families/jina_embeddings_v3/calibrate_fp8_scales.py for this model"
        )
    return table[key]


def gemm_input_scales(config: dict, table: dict[str, float | None]) -> dict[str, float]:
    """Input scale of every FP8 GEMM, keyed by the name of each of its projections.

    The projections of one GEMM read the same tensor, so they share one scale (the largest
    stored value). A GEMM with a ``null`` projection is left out and stays fp16.
    """
    scales = {}
    for layer in range(config["num_hidden_layers"]):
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
                continue  # left fp16 on purpose by the calibration
            for name, value in zip(names, values):
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not np.isfinite(value)
                    or value <= 0
                ):
                    raise ValueError(f"activation scale of {name} must be finite and positive")
            scales.update(dict.fromkeys(names, float(max(values))))
    if not scales:
        raise RuntimeError("jina_embeddings_v3 FP8 quantization matched no projection")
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


def reject_quantized_checkpoint(config: dict, model_dir: Path, tensor_names) -> None:
    """The builder needs the original checkpoint, not a quantized export."""
    if config.get("quantization_config") or (Path(model_dir) / "hf_quant_config.json").exists():
        raise ValueError(
            "the jina_embeddings_v3 checkpoint is already quantized; the builder needs the original "
            "checkpoint (use --quantization fp8 on it for an FP8 engine)"
        )
    scaled = sorted(name for name in tensor_names if _QUANTIZED_NAME.search(name))
    if scaled:
        raise ValueError(
            "the jina_embeddings_v3 checkpoint is already quantized (it has tensors such as "
            f"{scaled[0]}); the builder needs the original checkpoint"
        )
