# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Cohere decoder projections at build time.

No FP8 or NVFP4 export of Command R v01 is published, so ``quantization="fp8"``
quantizes the checkpoint's FP16 weights while the engine is built; quantized
weights and scales are never stored.

Recipe (dense text LLM): the q, k, v, o, gate, up and down projections of every
decoder layer (W8A8, per-tensor scales). Each weight gets one e4m3 scale
``max(max(abs(weight)) / 448, 2**-24)``. Each projection input gets one scale
``s = max(max(abs(input)) / 448, 2**-24)`` computed by the engine over the rows of
the current call, so no calibration data or stored scale table is needed and the
scale follows the input. Projections that read the same input (q, k, v, gate and
up read the LayerNorm output) share one Quantize. The embedding, the tied output
projection, the LayerNorm, rotary encoding and the attention products are not
quantized. ``graph`` builds each quantized projection as::

    input / s -> Quantize(1) -> Dequantize(1) -> MatMul (FP32) -> * s -> FP16
    FP8 weight -> Dequantize(weight scale) -------^

TensorRT 11.5 lowers this to an FP8 x FP8 GEMM only when the Quantize and
Dequantize scales are build-time constants (with the run-time scale on the
Quantize it falls back to FP16 GEMMs on FP8-rounded inputs, slower than the
FP16 build), hence the division by ``s`` before a Quantize with scale 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FP8_E4M3_MAX = 448.0
# Smallest scale: an all-zero weight or input never gets scale 0.
SCALE_FLOOR = 2.0**-24
QUANTIZATIONS = ("fp8",)
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@dataclass(frozen=True)
class FP8Weight:
    """Per-tensor FP8 weight of one ``[out, in]`` projection."""

    packed: np.ndarray  # [out, in] raw e4m3 bytes
    scale: float


def quantize_fp8_weight(weight: np.ndarray) -> FP8Weight:
    """Quantize one ``[out, in]`` FP16 weight to per-tensor FP8 e4m3."""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    values = torch.from_numpy(np.ascontiguousarray(weight)).to(device).float()
    amax = float(values.abs().max())
    if not np.isfinite(amax):
        raise ValueError("Cohere FP8 weight has a non-finite value")
    scale = max(amax / FP8_E4M3_MAX, SCALE_FLOOR)
    packed = values.div_(scale).clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return FP8Weight(np.ascontiguousarray(packed.view(torch.uint8).cpu().numpy()), scale)


def check_quantization(quantization: str | None) -> str | None:
    """``None`` for an unquantized build, else the validated quantization name."""
    if quantization in (None, "none"):
        return None
    if quantization not in QUANTIZATIONS:
        raise ValueError(
            f"Cohere supports quantization {list(QUANTIZATIONS)} or none; got {quantization!r}"
        )
    return quantization
