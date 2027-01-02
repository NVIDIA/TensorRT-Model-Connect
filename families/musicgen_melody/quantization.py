# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 weight-only quantization of the MusicGen Melody decoder MLP, done while the engine is built.

``quantization="fp8"`` (with ``precision="fp16"``) stores the ``fc1`` and ``fc2`` weights of
all decoder layers as FP8 e4m3 with one per-tensor scale, ``max(abs(weight)) / 448`` (448 is
the largest finite e4m3 value), which is also the Dequantize scale. Each of these projections
becomes ``FP8 weight -> Dequantize(BF16) -> MatMul`` with the BF16 activation (W8A16): no
activation is quantized, so there is nothing to calibrate and no scale is stored. FP8 weights
are computed from the original checkpoint on every build and are never stored.

The attention projections, embeddings, norms, attention and the codebook heads stay as in
the ``fp16`` build. FP8 activations (W8A8, static scales measured during the build) lose too
much accuracy on this model; see the family README.
"""

from __future__ import annotations

import ml_dtypes
import numpy as np

FP8_E4M3_MAX = 448.0
QUANTIZATIONS = ("fp8",)
# Decoder projections whose weights are stored as FP8 in an ``fp8`` build.
PROJECTIONS = ("fc1", "fc2")


def quantize_fp8_weight(weight) -> tuple[np.ndarray, float]:
    """Return the FP8 e4m3 bytes of ``weight`` and its per-tensor scale.

    The scale is rounded to BF16 first, because the BF16 Dequantize applies the rounded value.
    """
    values = np.asarray(weight, dtype=np.float32)
    amax = float(np.max(np.abs(values))) if values.size else 0.0
    if not np.isfinite(amax) or amax <= 0.0:
        raise ValueError("FP8 weight needs a finite, positive maximum to scale from")
    scale = float(np.float32(amax / FP8_E4M3_MAX).astype(ml_dtypes.bfloat16))
    scaled = np.clip(values / np.float32(scale), -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    return np.ascontiguousarray(packed), scale


def fp8_weight_linear(graph, x, weight):
    """``x @ weight.T`` in BF16 with ``weight`` stored as FP8 and dequantized in the engine."""
    import tensorrt as trt

    x = graph.cast(x, trt.bfloat16)
    transposed = np.asarray(weight, dtype=np.float32).T
    transposed = transposed.reshape((1,) * (len(x.shape) - 2) + transposed.shape)
    packed, scale = quantize_fp8_weight(transposed)
    # trt.Weights holds a raw pointer, so the buffer must outlive the build.
    graph.weights.append(packed)
    constant = graph.net.add_constant(
        packed.shape, trt.Weights(trt.fp8, packed.ctypes.data, packed.size)
    ).get_output(0)
    weight_bf16 = graph.net.add_dequantize(
        constant, graph.typed_const(np.array([scale]), trt.bfloat16), trt.bfloat16
    ).get_output(0)
    return graph.net.add_matrix_multiply(
        x, trt.MatrixOperation.NONE, weight_bf16, trt.MatrixOperation.NONE
    ).get_output(0)
