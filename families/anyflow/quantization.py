# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 weight-only quantization of the AnyFlow UMT5 text encoder.

``quantization="fp8"`` quantizes the original BF16 checkpoint while the bundle
is built; no FP8 checkpoint of AnyFlow exists. Every linear of the 24 UMT5
encoder layers (attention ``q``, ``k``, ``v``, ``o`` and the gated feed-forward
``fc1``, ``gate`` and ``fc2``, 168 projections) stores its weight as FP8 e4m3
with one per-tensor scale ``max(abs(weight)) / 448``. A Dequantize turns the
weight back into BF16 in front of the unchanged BF16 GEMM, so activations stay
BF16 (W8A16). The build needs no calibration data and no stored scale file,
and FP8 weights exist only inside the engine plan.

The embedding, norms, relative attention bias, attention, the denoiser and the
VAE stay as in the BF16 build. Quantizing the denoiser was measured and not
used (see the README).
"""

import ml_dtypes
import numpy as np

FP8_E4M3_MAX = 448.0
# Smallest weight scale; keeps an all-zero weight finite.
MIN_WEIGHT_SCALE = 2.0**-24
SUPPORTED = ("none", "fp8")
TEXT_ENCODER_LAYERS = 24
TEXT_ENCODER_PROJECTIONS = (
    "attention.q",
    "attention.k",
    "attention.v",
    "attention.o",
    "ffn.fc1",
    "ffn.gate",
    "ffn.fc2",
)


def normalize(quantization: str | None) -> str:
    """Return ``"none"`` or ``"fp8"``; refuse every other quantization."""

    value = "none" if quantization is None else quantization
    if value not in SUPPORTED:
        raise ValueError(f"AnyFlow supports quantization 'none' or 'fp8', got {value!r}")
    return value


def text_encoder_projections() -> tuple[str, ...]:
    """Names of the quantized text encoder weights (family layout)."""

    return tuple(
        f"layers.{index}.{projection}.weight"
        for index in range(TEXT_ENCODER_LAYERS)
        for projection in TEXT_ENCODER_PROJECTIONS
    )


def quantize_weight(weight: np.ndarray) -> tuple[np.ndarray, float]:
    """Return FP8 e4m3 values and the per-tensor scale of an ``[out, in]`` weight."""

    values = np.asarray(weight, dtype=np.float32)
    if values.ndim != 2 or not values.size:
        raise ValueError("FP8 weights must be non-empty [out, in] matrices")
    if not np.isfinite(values).all():
        raise ValueError("FP8 weights must be finite")
    scale = max(float(np.abs(values).max()) / FP8_E4M3_MAX, MIN_WEIGHT_SCALE)
    scaled = np.clip(values / np.float32(scale), -FP8_E4M3_MAX, FP8_E4M3_MAX)
    return np.ascontiguousarray(scaled.astype(ml_dtypes.float8_e4m3fn)), scale


def fp8_weight(network, weight: np.ndarray, refs: list, trt):
    """Add an FP8 weight constant and its Dequantize to BF16; return the BF16 tensor.

    ``refs`` keeps the NumPy storage alive until TensorRT has serialized the network.
    """

    values, scale = quantize_weight(weight)
    scale_array = np.asarray([scale], dtype=np.float32)
    refs.extend((values, scale_array))
    constant = network.add_constant(
        values.shape, trt.Weights(trt.DataType.FP8, values.ctypes.data, values.size)
    ).get_output(0)
    scale_tensor = network.add_constant((1,), scale_array).get_output(0)
    return network.add_dequantize(constant, scale_tensor, trt.bfloat16).get_output(0)
