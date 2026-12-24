# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPT-NeoX Japanese FP8 TensorRT Q/DQ graph context.

This is self-quantization of the original FP16 checkpoint, because no FP8 checkpoint of
``abeja/gpt-neox-japanese-2.7b`` exists. Weights are quantized at build time, one projection at
a time, while the graph is built; quantized weights are never stored. The activation scale of
each projection input needs real data, so it was calibrated once offline with
``calibrate_fp8_scales.py`` (ModelOpt ``FP8_DEFAULT_CFG``, max calibration over Japanese
Wikipedia text) and is read from ``fp8_activation_scales.json``, one table per model config.
Users do not run calibration.

``quantization="fp8"`` (with ``precision="fp16"``): the four projections of each decoder layer
from layer ``FIRST_QUANTIZED_LAYER`` on (the interleaved query/key/value projection, the
attention output, ``dense_h_to_4h`` and ``dense_4h_to_h``), W8A8 with one scale per tensor:
``weight_scale = max(abs(weight)) / 448`` (floor ``2**-24``) and the stored static input scale.
The query, key and value weights are quantized one at a time with their own weight scale and
share the input scale. Each projection becomes ``activation -> Quantize -> Dequantize ->
MatMul`` with ``FP8 weight -> Dequantize`` on the other input; the Dequantize layers and the
GEMM are FP16, like the unquantized FP16 projections. The weight scale is rounded up to the
next FP16 value before the weight is quantized, so the FP16 Dequantize scale is exact.

Not quantized: the token embedding, the norms, the attention matmuls and the projections of
the first three layers. Those layers are the most sensitive: quantizing them too moved some
token features to a cosine of 0.78 against the FP32 model (0.97 without them). Their entries
in the table are ``null``. A model config with no table, or a projection with no entry in it,
raises and names the calibration tool: there is no silent fallback.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
# Smallest FP8 weight scale: an all-zero weight would otherwise get scale 0 and NaN on 0/0.
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
CALIBRATION_TOOL = "families/gpt_neox_japanese/calibrate_fp8_scales.py"

# Every projection of a decoder layer; the scale table has an entry (or null) for each.
LAYER_PROJECTIONS = (
    "attention.query_key_value",
    "attention.dense",
    "mlp.dense_h_to_4h",
    "mlp.dense_4h_to_h",
)
# Layers below this index keep their unquantized projections (null in the table).
FIRST_QUANTIZED_LAYER = 3


def quantize_fp8_weight(weight: np.ndarray) -> tuple[np.ndarray, float]:
    """Quantize one weight (FP16 values, any float array) to FP8 e4m3 with one scalar scale.

    Returns the FP8 bytes and ``scale = max(max(abs(weight)) / 448, 2**-24)`` rounded up to an
    FP16 value; the same scale is the FP16 Dequantize scale in the engine.
    """
    import torch

    values = torch.from_numpy(np.ascontiguousarray(weight, dtype=np.float32))
    amax = float(values.abs().max())
    if not np.isfinite(amax):
        raise ValueError("weight tensor has no finite amax to scale from")
    scale = _fp16_at_least(max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR))
    scaled = (values / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.to(torch.float8_e4m3fn).view(torch.uint8).numpy()
    return np.ascontiguousarray(packed), scale


def _fp16_at_least(value: float) -> float:
    """The smallest FP16 value that is not below the positive ``value``."""
    rounded = np.float16(value)
    if float(rounded) < value:
        rounded = np.nextafter(rounded, np.float16(np.inf))
    return float(rounded)


def _scale(network, value: float) -> trt.ITensor:
    """One-element FP16 scale constant (a folded cast of an FP32 constant)."""
    scale = network.add_constant((1,), trt.Weights(np.asarray([value], np.float32)))
    return network.add_cast(scale.get_output(0), trt.float16).get_output(0)


@dataclass
class NeoxJapaneseQuantContext:
    """Static FP8 input scale per quantized projection; weights are quantized while building."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    def should_quantize(self, name: str) -> bool:
        """True when ``name`` (for example ``layers.3.mlp.dense_h_to_4h``) is quantized."""
        return name in self.input_scales

    def matmul(self, network, activation, name: str, weight: np.ndarray):
        """``activation @ weight.T`` for the quantized projection ``name``, in FP16.

        ``activation`` is an FP16 ``[1, tokens, in]`` tensor; ``weight`` is ``[out, in]``.
        """
        if activation.dtype != trt.float16:
            raise ValueError(
                f"gpt_neox_japanese fp8 needs FP16 activations, got {activation.dtype}"
            )
        packed, weight_scale = quantize_fp8_weight(weight)
        packed = packed.reshape(1, *packed.shape)
        # trt.Weights holds a raw pointer, so the buffer must outlive the build.
        self.keep_alive.append(packed)
        constant = network.add_constant(
            packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        weight_tensor = network.add_dequantize(
            constant, _scale(network, weight_scale), trt.float16
        ).get_output(0)
        activation_scale = _scale(network, self.input_scales[name])
        quantized = network.add_quantize(activation, activation_scale, trt.DataType.FP8)
        activation = network.add_dequantize(
            quantized.get_output(0), activation_scale, trt.float16
        ).get_output(0)
        return network.add_matrix_multiply(
            activation, trt.MatrixOperation.NONE, weight_tensor, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)


def scale_key(cfg: dict) -> str:
    """Key of this model's table in the activation-scale file, from the checkpoint config."""
    width, layers = cfg["hidden_size"], cfg["num_hidden_layers"]
    return f"gpt_neox_japanese-h{width}-l{layers}-m{cfg['intermediate_multiple_size']}"


def projections(cfg: dict) -> list[str]:
    """Checkpoint names (without ``.weight``) of every projection of the graph."""
    return [
        f"layers.{layer}.{stem}"
        for layer in range(cfg["num_hidden_layers"])
        for stem in LAYER_PROJECTIONS
    ]


def load_activation_scales(cfg: dict) -> dict[str, float | None]:
    """Return the committed activation scales for this model config, or raise when none exist."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(
            f"gpt_neox_japanese fp8 build requires {path}, which was not found"
        ) from error
    key = scale_key(cfg)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated activation scales for {key!r}; available: {sorted(table)}. "
            f"Run {CALIBRATION_TOOL} for this model config."
        )
    return table[key]


def make_quant_context(cfg: dict, weights: dict) -> NeoxJapaneseQuantContext:
    """Check the stored scales against the model config and the checkpoint tensors."""
    activation_scales = load_activation_scales(cfg)
    names = projections(cfg)
    missing = sorted(set(names) - set(activation_scales))
    unused = sorted(set(activation_scales) - set(names))
    if missing or unused:
        raise ValueError(
            f"scale table {scale_key(cfg)!r} does not match the model: "
            f"{len(missing)} projections without an entry (first: {missing[:3]}), "
            f"{len(unused)} entries without a projection (first: {unused[:3]}). "
            f"Re-run {CALIBRATION_TOOL} for this model config."
        )
    chosen: dict[str, float] = {}
    for name in names:
        value = activation_scales[name]
        if value is None:
            continue  # one of the first layers, stays unquantized
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"activation scale of {name!r} must be a number or null")
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"activation scale of {name!r} must be finite and positive")
        if f"{name}.weight" not in weights:
            raise ValueError(f"gpt_neox_japanese checkpoint has no {name}.weight")
        chosen[name] = float(value)
    if not chosen:
        raise RuntimeError("gpt_neox_japanese fp8 matched no projection in the checkpoint")
    return NeoxJapaneseQuantContext(chosen)
