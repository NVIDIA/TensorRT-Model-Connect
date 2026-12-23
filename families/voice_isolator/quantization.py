# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""voice_isolator-owned FP8 self-quantization of the Mamba projections.

FP8 (``quantization="fp8"``, precision fp16) quantizes the original checkpoint at build
time; no FP8 checkpoint exists. Quantized: the ``in_proj`` and ``out_proj`` linears of
every forward and backward Mamba block (time and frequency paths, 24 projections). Each
weight gets one scale per output row, ``max(abs(row)) / 448`` (448 is the largest finite
e4m3 value), and its FP8 bytes are fed to the engine as a constant; FP8 weights are never
stored. The static activation scale of each projection input was calibrated once offline
with ``calibrate_fp8_scales.py`` (max calibration over noisy LibriSpeech validation
mixtures) and is read from ``fp8_activation_scales.json``. Users do not run calibration.

Each quantized projection becomes::

    activation -> Quantize -> Dequantize(activation type) -> MatMul
    FP8 weight -> Dequantize(activation type, one fp32 scale per row) --^

``in_proj`` reads the fp16 block input; ``out_proj`` reads the float32 gated scan output
(it exceeds the float16 range), so its Dequantize and MatMul stay float32.

Kept unquantized: the transformer blocks (quantizing them gave no speedup and a larger
error), the Mamba ``x_proj`` / ``dt_proj`` (narrow), the depthwise convolution, the band
encoders and decoder heads. A projection missing from the scale file is an error.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
_SUPPORTED = ("fp8",)


def projection_names(config: dict) -> list[str]:
    """Checkpoint module names of every quantized projection of ``config``."""
    names = []
    for index, kind in enumerate(config["block_types"]):
        if kind == "transformer":
            continue
        for axis in ("time", "freq"):
            for direction in ("forward", "backward"):
                for projection in ("in_proj", "out_proj"):
                    names.append(f"blocks.{index}.{axis}_mamba.{direction}_blocks.{projection}")
    return names


def scale_key(config: dict, weights: dict) -> str:
    """Key of this checkpoint's entry in the activation-scale file.

    The family accepts one model config, so the key holds the width, the block layout and
    the sum of absolute values (5 significant digits) of the first quantized weight, which
    tells retrained checkpoints of the same config apart.
    """
    first = projection_names(config)[0]
    total = float(np.abs(np.asarray(weights[f"{first}.weight"], np.float32)).sum(dtype=np.float64))
    layout = "".join("t" if kind == "transformer" else "m" for kind in config["block_types"])
    return f"voice-isolator-w{config['width']}-{layout}-w{total:.4e}"


def quantize_fp8_weight(weight) -> tuple[np.ndarray, np.ndarray]:
    """Quantize an ``[out, in]`` weight to e4m3 with one scale per row.

    Returns the raw FP8 bytes and ``scale[r] = max(abs(weight[r])) / 448``, which is also the
    dequantize scale in the engine. An all-zero row gets scale 1.
    """
    weight = np.asarray(weight, dtype=np.float32)
    if weight.ndim != 2:
        raise ValueError(f"expected a 2-D projection weight, got shape {weight.shape}")
    amax = np.abs(weight).max(axis=1)
    if not np.all(np.isfinite(amax)) or not np.any(amax > 0):
        raise ValueError("projection weight has no finite positive amax to scale from")
    scale = np.where(amax > 0, amax / FP8_E4M3_MAX, 1.0).astype(np.float32)
    scaled = np.clip(weight / scale[:, None], -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    return np.ascontiguousarray(packed), scale


def load_activation_scales(config: dict, weights: dict) -> dict:
    """The committed activation scales of this checkpoint; raise when none exist."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(config, weights)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: {sorted(table)}. "
            "Run calibrate_fp8_scales.py for this checkpoint."
        )
    return table[key]


@dataclass
class Fp8Projections:
    """Builds the quantized projections; the other linears stay unquantized."""

    input_scales: dict[str, float]
    weights: dict[str, tuple[np.ndarray, np.ndarray]]
    keep_alive: list = field(default_factory=list)

    def __contains__(self, key: str) -> bool:
        return key in self.input_scales

    def _constant(self, network, values):
        values = np.ascontiguousarray(values)
        self.keep_alive.append(values)
        return network.add_constant(values.shape, trt.Weights(values)).get_output(0)

    def linear(self, network, x, key: str):
        """``x @ W.T`` of the projection ``key`` with an FP8 activation and FP8 weight."""
        packed, weight_scale = self.weights[key]
        scale = self._constant(network, np.float32(self.input_scales[key]).reshape(()))
        quantized = network.add_quantize(x, scale, trt.DataType.FP8).get_output(0)
        activation = network.add_dequantize(quantized, scale, x.dtype).get_output(0)
        self.keep_alive.append(packed)
        # trt.Weights holds a raw pointer, so the bytes must outlive the build.
        constant = network.add_constant(
            packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        dequantize = network.add_dequantize(
            constant, self._constant(network, weight_scale), x.dtype
        )
        dequantize.axis = 0
        weight = dequantize.get_output(0)
        if len(x.shape) == 3:
            shuffle = network.add_shuffle(weight)
            shuffle.reshape_dims = (1, *packed.shape)
            weight = shuffle.get_output(0)
        return network.add_matrix_multiply(
            activation, trt.MatrixOperation.NONE, weight, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)


def fp8_projections(config: dict, weights: dict, quantization: str, precision: str):
    """Quantize the projection weights and pair them with their stored activation scales."""
    if quantization not in _SUPPORTED:
        raise NotImplementedError(
            f"voice_isolator supports quantization {list(_SUPPORTED)} or none; got {quantization!r}"
        )
    if precision != "fp16":
        raise ValueError(f"voice_isolator FP8 needs precision fp16, got {precision!r}")
    if any(str(name).endswith((".weight_scale", ".input_scale")) for name in weights):
        raise ValueError(
            "the checkpoint is already quantized; FP8 self-quantization needs the original"
        )
    stored = load_activation_scales(config, weights)
    names = projection_names(config)
    if set(stored) != set(names):
        raise ValueError(
            f"{ACTIVATION_SCALES_FILENAME} does not list exactly the {len(names)} quantized "
            "projections; run calibrate_fp8_scales.py"
        )
    input_scales, packed = {}, {}
    for name in names:
        value = stored[name]
        if value is None or not np.isfinite(value) or value <= 0:
            raise ValueError(f"activation scale of {name} must be finite and positive")
        input_scales[name] = float(value)
        packed[name] = quantize_fp8_weight(weights[f"{name}.weight"])
    return Fp8Projections(input_scales, packed)
