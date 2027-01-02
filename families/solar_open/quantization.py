# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 weight-only (W8A16) routed experts, quantized from the BF16 checkpoint at build time.

``quantization="fp8"`` converts the 128 routed experts of every decoder layer (about 94 % of the
checkpoint) to FP8 e4m3 while each decoder plan is built. The scale of an expert projection is
``max(abs(weight)) / 448`` of that expert (448 is the largest finite e4m3 value). Activations
stay BF16, so no calibration data and no stored scale file are needed, and FP8 weights are never
written outside the bundle.

TensorRT folds a Dequantize of a constant into a 16-bit constant and refuses a Gather on FP8
constants. The Dequantize therefore runs on the whole expert stack with a scale that is 1 at run
time but computed from the router output, so it cannot be folded; the Gather of the selected
experts follows it, and each selected expert's matmul output is multiplied by its scale. The
plan keeps the experts at 8 bits.

Not quantized: attention projections, the shared expert, router, embedding, ``lm_head`` and
norms.
"""

import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
SUPPORTED = ("fp8",)


def bf16_to_float32(value):
    """FP32 copy of a BF16 (``ml_dtypes``) or float array."""
    import ml_dtypes

    value = np.ascontiguousarray(value)
    if value.dtype == ml_dtypes.bfloat16:
        return (value.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    return value.astype(np.float32)


def quantize_expert_stack(stack):
    """Quantize ``[experts, out, in]`` weights to FP8 with one scale per expert.

    Returns the raw e4m3 bytes (uint8, same shape) and the FP32 scales ``[experts]``; the
    scale is also the dequantize scale of the engine.
    """
    import torch

    if stack.ndim != 3:
        raise ValueError("solar_open expert stack must be [experts, out, in]")
    packed = np.empty(stack.shape, dtype=np.uint8)
    scales = np.empty(stack.shape[0], dtype=np.float32)
    for expert in range(stack.shape[0]):
        value = torch.from_numpy(bf16_to_float32(stack[expert]))
        amax = float(value.abs().max())
        if not np.isfinite(amax) or amax <= 0:
            raise ValueError(f"solar_open expert {expert} has no finite positive amax")
        scale = np.float32(amax / FP8_E4M3_MAX)
        scaled = (value / torch.tensor(scale)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
        packed[expert] = scaled.to(torch.float8_e4m3fn).view(torch.uint8).numpy()
        scales[expert] = scale
    return packed, scales


def dequantize_expert_stack(packed, scales):
    """FP32 values the FP8 bytes stand for (what the engine dequantizes to)."""
    import ml_dtypes

    values = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32)
    return values * scales.reshape(-1, 1, 1)


def run_time_one(g, indices):
    """``[1]`` FP32 tensor equal to 1 at run time, derived from the router indices."""
    first = g.n.add_slice(indices, (0, 0), (1, 1), (1, 1)).get_output(0)
    first = g.reshape(g.cast(first, trt.float32), (1,))
    zero = g.n.add_elementwise(
        first, g.constant(np.zeros(1, np.float32)), trt.ElementWiseOperation.PROD
    ).get_output(0)
    return g.n.add_elementwise(
        zero, g.constant(np.ones(1, np.float32)), trt.ElementWiseOperation.SUM
    ).get_output(0)


def expert_stack(g, stack, unit):
    """FP8 experts as a BF16 ``[experts, out, in]`` tensor of unscaled e4m3 values, and scales.

    The Dequantize uses the run-time scalar 1, and the caller multiplies each selected
    expert's matmul output by its scale ``[experts]`` (exact, as the scale is per expert).
    A per-expert Dequantize scale (``axis=0``) followed by the Gather gives non-finite values
    on TensorRT 11.5.
    """
    packed, scales = quantize_expert_stack(stack)
    g.storage.append(packed)
    constant = g.n.add_constant(
        packed.shape, trt.Weights(trt.fp8, packed.ctypes.data, packed.size)
    ).get_output(0)
    values = g.n.add_dequantize(constant, unit, trt.bfloat16).get_output(0)
    return values, g.constant(scales)
