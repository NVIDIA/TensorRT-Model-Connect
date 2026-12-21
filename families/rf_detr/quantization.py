# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RF-DETR-owned FP8 TensorRT Q/DQ graph context.

FP8 (``quantization="fp8"``) is self-quantization of the original checkpoint: no ModelOpt
FP8 checkpoint exists for RF-DETR. Weights are quantized at build time, one projection at
a time: ``scale = max(abs(weight)) / 448`` (448 is the largest finite e4m3 value), and the
FP8 bytes are fed to the engine as a constant. FP8 weights are never stored. The input
scale of each projection was calibrated once offline with ``calibrate_fp8_scales.py``
(max calibration, the statistic of ModelOpt ``FP8_DEFAULT_CFG``, over COCO val images)
and is read from ``fp8_activation_scales.json``, one table per checkpoint. Users do not
run calibration.
Each quantized projection becomes ``activation -> Quantize -> Dequantize -> MatMul`` with
``FP8 weight -> Dequantize`` on the other input; the Dequantize output type is the type of
the activation (the backbone work precision).

Recipe (the public ViT recipes of ModelOpt and TensorRT and the dinov2 family, adapted to
the per-tensor scales of this path): the query, key and value projections, the attention
output projection and the two MLP projections of every DINOv2 layer. The patch
convolution, the position embeddings, layer norms, layer scales, GELU and the attention
matmuls stay unquantized. A projection whose calibrated input scale is more than 20 times
the median of its kind is stored as ``null`` and stays unquantized.

A checkpoint with no table, or a projection with no entry in the table (a ``null`` entry is
an explicit entry), raises and names the calibration tool: there is no silent fallback.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import ml_dtypes
import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
SUPPORTED = ("fp8",)
BACKBONE_PREFIX = "encoder.layer"
LAYER_PROJECTIONS = (
    "attention.attention.query",
    "attention.attention.key",
    "attention.attention.value",
    "attention.output.dense",
    "mlp.fc1",
    "mlp.fc2",
)
# A projection whose input scale exceeds this multiple of the median of its kind stays unquantized.
OUTLIER_RATIO = 20.0


@dataclass(frozen=True)
class FP8Projection:
    """One projection: raw fp8_e4m3 weight bytes, its scale and the static input scale."""

    packed: np.ndarray  # [out_features, in_features] raw fp8_e4m3 bytes
    weight_scale: float
    input_scale: float


def _scale_const(network, value: float, dtype: trt.DataType):
    np_dtype = np.float16 if dtype == trt.float16 else np.float32
    data = np.asarray([value], dtype=np_dtype)
    return network.add_constant((1,), trt.Weights(data)).get_output(0)


def fp8_matmul(network, activation, proj: FP8Projection, keep_alive: list):
    """``activation @ weight.T`` with an FP8 weight and a static FP8 activation scale."""
    dtype = activation.dtype
    if dtype not in (trt.float16, trt.float32):
        raise ValueError(f"RF-DETR FP8 supports fp16 or fp32 activations, got {dtype}")
    out_features, in_features = proj.packed.shape
    rank = len(tuple(activation.shape))
    shape = (1,) * max(0, rank - 2) + (out_features, in_features)
    # trt.Weights holds a raw pointer, so the buffer must outlive the build.
    keep_alive.append(proj.packed)
    w_fp8 = trt.Weights(trt.DataType.FP8, proj.packed.ctypes.data, out_features * in_features)
    w_const = network.add_constant(shape, w_fp8).get_output(0)
    w_dequant = network.add_dequantize(
        w_const, _scale_const(network, proj.weight_scale, dtype), dtype
    )
    act_scale = _scale_const(network, proj.input_scale, dtype)
    a_quant = network.add_quantize(activation, act_scale, trt.DataType.FP8)
    a_dequant = network.add_dequantize(a_quant.get_output(0), act_scale, dtype)
    return network.add_matrix_multiply(
        a_dequant.get_output(0),
        trt.MatrixOperation.NONE,
        w_dequant.get_output(0),
        trt.MatrixOperation.TRANSPOSE,
    ).get_output(0)


@dataclass
class QuantContext:
    """Routes the quantized projections through Q/DQ; every other linear stays unquantized."""

    projections: dict[str, FP8Projection]
    keep_alive: list = field(default_factory=list)

    def matmul(self, name: str) -> Any:
        """The FP8 matmul callable for ``name`` (``(network, input) -> output``), or None."""
        proj = self.projections.get(name)
        if proj is None:
            return None
        return lambda network, activation: fp8_matmul(network, activation, proj, self.keep_alive)


def projections(cfg: dict) -> list[str]:
    """Backbone weight names (without ``.weight``) of every quantizable projection."""
    return [
        f"{BACKBONE_PREFIX}.{layer}.{stem}"
        for layer in range(cfg["num_hidden_layers"])
        for stem in LAYER_PROJECTIONS
    ]


def scale_key(cfg: dict) -> str:
    """Key of a calibrated table: the model config (width, depth, heads, input size)."""
    return (
        f"rf_detr-h{cfg['hidden_size']}-l{cfg['num_hidden_layers']}"
        f"-n{cfg['num_attention_heads']}-s{cfg['input_size']}"
    )


def quantize_fp8_weight(weight: np.ndarray) -> tuple[np.ndarray, float]:
    """Raw fp8 bytes of ``weight`` and its per-tensor scale ``max(abs(weight)) / 448``."""
    amax = float(np.abs(weight).max())
    if not np.isfinite(amax) or amax <= 0:
        raise ValueError("weight tensor has no finite positive amax to scale from")
    scale = amax / FP8_E4M3_MAX
    scaled = np.clip(weight.astype(np.float32) / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    return np.ascontiguousarray(packed), scale


def load_activation_scales(key: str) -> dict[str, float | None]:
    """The committed input scales of one checkpoint, or raise when there are none."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: {sorted(table)}. "
            "Run families/rf_detr/calibrate_fp8_scales.py for this checkpoint."
        )
    return table[key]


def quant_context(
    weights: dict[str, np.ndarray],
    cfg: dict,
    quantization: str,
    activation_scales: dict[str, float | None] | None = None,
) -> QuantContext:
    """Quantize the backbone projections one at a time and pair them with their input scales."""
    if quantization not in SUPPORTED:
        raise NotImplementedError(
            f"rf_detr supports quantization {list(SUPPORTED)} or none; got {quantization!r}"
        )
    if activation_scales is None:
        activation_scales = load_activation_scales(scale_key(cfg))
    names = projections(cfg)
    missing = sorted(set(names) - set(activation_scales))
    unused = sorted(set(activation_scales) - set(names))
    if missing or unused:
        raise ValueError(
            f"FP8 scale table does not match the model: {len(missing)} projections without an "
            f"entry (first: {missing[:3]}), {len(unused)} entries without a projection "
            f"(first: {unused[:3]}). Re-run families/rf_detr/calibrate_fp8_scales.py."
        )
    result: dict[str, FP8Projection] = {}
    if any(key.endswith((".weight_scale", ".input_scale")) for key in weights):
        raise ValueError("checkpoint is already quantized; fp8 needs the original checkpoint")
    for name in names:
        input_scale = activation_scales[name]
        if input_scale is None:
            continue  # outlier projection, stays unquantized
        if type(input_scale) is not float or not np.isfinite(input_scale) or input_scale <= 0:
            raise ValueError(f"FP8 activation scale of {name!r} must be a finite positive number")
        packed, weight_scale = quantize_fp8_weight(weights[f"{name}.weight"])
        result[name] = FP8Projection(packed, weight_scale, input_scale)
    if not result:
        raise RuntimeError("RF-DETR FP8 quantized no projection")
    return QuantContext(result)
