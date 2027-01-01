# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 (W8A8) quantization of the EXAONE 4.5 language-model MLP, calibrated at build time.

The publisher's FP8 checkpoint (``LGAI-EXAONE/EXAONE-4.5-33B-FP8``) stores per-channel
weight scales for dynamic per-token activations (compressed-tensors), which TensorRT
cannot run as an FP8 GEMM. This module follows its layer list: the MLP projections
(gate, up, down) of all decoder layers are FP8; attention projections, the vision
tower, merger, embedding, norms and ``lm_head`` keep BF16 (the checkpoint's ignore list).

Weights are quantized from the BF16 checkpoint while the engine is built, with one
per-tensor scale ``amax / 448``. Activations use static per-tensor scales ``amax / 448``
of each projection input, with headroom for image rows in the first layers (see
:mod:`.calibration`). Nothing derived from the weights is stored: the activation
maxima are measured during the build by :mod:`.calibration`, which runs the BF16 text
decoder layer by layer in PyTorch over the fixed prompts of
:data:`.calibration.PROMPTS`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import tensorrt as trt

from .checkpoint import BF16

QUANTIZATIONS = ("none", "fp8")
FP8_MAX = 448.0
# Quantized projection inputs: gate and up share one Quantize of their common input.
INPUTS = ("gate_up", "down")


@dataclass(frozen=True)
class LayerScales:
    """Static FP8 activation scales of one decoder layer's MLP inputs."""

    gate_up: float
    down: float

    def __post_init__(self):
        for name in INPUTS:
            value = getattr(self, name)
            if not (np.isfinite(value) and value > 0):
                raise ValueError(f"invalid EXAONE FP8 activation scale {name}={value!r}")


@dataclass(frozen=True)
class Fp8Context:
    """Per-layer activation scales; ``input_scale_multiplier`` exists for broken-build checks."""

    layers: tuple[LayerScales, ...]
    input_scale_multiplier: float = 1.0

    def scale(self, layer: int, name: str) -> float:
        return getattr(self.layers[layer], name) * self.input_scale_multiplier


def quantization_mode(value) -> str:
    mode = "none" if value is None else value
    if mode not in QUANTIZATIONS:
        raise ValueError(f"EXAONE 4.5 supports quantization {QUANTIZATIONS}, got {value!r}")
    return mode


def quantize_weight(weight: np.ndarray) -> tuple[np.ndarray, float]:
    """Return FP8 e4m3 bytes ``[out, in]`` and the per-tensor scale ``amax / 448``.

    Runs in PyTorch (on the GPU when present; the FP8 build needs PyTorch for
    calibration anyway). Rounding is to nearest even, as in ``ml_dtypes``.
    """
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    source = np.ascontiguousarray(weight)
    if source.dtype == BF16:
        wide = torch.from_numpy(source.view(np.int16)).to(device).view(torch.bfloat16).float()
    else:
        wide = torch.from_numpy(source.astype(np.float32)).to(device)
    amax = float(wide.abs().max())
    if not np.isfinite(amax) or amax <= 0:
        raise ValueError("EXAONE FP8 quantization needs a finite, nonzero weight")
    scale = float(np.float32(amax / FP8_MAX))
    quantized = (wide / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return quantized.view(torch.uint8).cpu().numpy(), scale


def fp8_constant(net, data: np.ndarray) -> trt.ITensor:
    array = np.ascontiguousarray(data, dtype=np.uint8)
    net._arrays.append(array)
    weights = trt.Weights(trt.DataType.FP8, array.ctypes.data, array.size)
    return net.network.add_constant(array.shape, weights).get_output(0)


def quantize_activation(net, tensor: trt.ITensor, scale: float) -> trt.ITensor:
    """Static per-tensor Q/DQ of a BF16 activation; the DQ feeds the FP8 GEMM."""
    value = net.constant(np.array(scale, dtype=np.float32))
    quantized = net.network.add_quantize(tensor, value, trt.DataType.FP8).get_output(0)
    return net.network.add_dequantize(quantized, value, trt.bfloat16).get_output(0)


def fp8_linear(net, activation: trt.ITensor, weight: np.ndarray) -> trt.ITensor:
    """``activation @ weight.T`` with an FP8 weight; ``activation`` is already Q/DQ."""
    data, scale = quantize_weight(weight)
    dequantized = net.network.add_dequantize(
        fp8_constant(net, data), net.constant(np.array(scale, dtype=np.float32)), trt.bfloat16
    ).get_output(0)
    return net.network.add_matrix_multiply(
        activation, trt.MatrixOperation.NONE, dequantized, trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
