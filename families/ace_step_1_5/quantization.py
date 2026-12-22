# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the ACE-Step 1.5 Turbo DiT.

No FP8 checkpoint of ACE-Step 1.5 exists, so ``quantization="fp8"`` quantizes the BF16
checkpoint at build time, one projection at a time:
``weight_scale = max(max(abs(weight)) / 448, 2**-24)`` (448 is the largest finite e4m3
value). FP8 weights are never stored. The static input scale of each projection was
calibrated once offline with ``calibrate_fp8_scales.py`` (max of ``abs(input)`` / 448 over
real captions and all eight Turbo steps) and is read from ``fp8_activation_scales.json``.

Recipe: the MLP (gate, up, down) of the 24 DiT layers, listed in ``PROJECTIONS`` (the FFN-only
DiT recipe). The attention projections, the conditioner (Qwen3 text encoder, lyric and timbre
encoders), the patch, time and condition embedders, the norms, the attention matmuls,
the output projection and the Oobleck decoder stay as in the BF16 build. A projection
whose table entry is ``null`` stays BF16. A table that does not match ``PROJECTIONS`` is an
error: there is no silent unquantized fallback.

Each quantized projection becomes::

    activation -> Quantize -> Dequantize(BF16) -> MatMul (BF16 output)
    FP8 weight -> Dequantize(BF16) ----------------^
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
# Smallest weight scale: keeps an all-zero weight finite after the division.
WEIGHT_SCALE_FLOOR = 2.0**-24
QUANTIZATIONS = ("fp8",)
LAYERS = 24
MODEL_KEY = "acestep-v15-turbo-h2048-l24-i6144"
SCALES_PATH = Path(__file__).with_name("fp8_activation_scales.json")
CALIBRATION_TOOL = "python -m families.ace_step_1_5.calibrate_fp8_scales"
# Attention projections stay BF16: FP8 q/k/v/o of self- and cross-attention lowered the
# final-latent cosine to the reference from 0.964 to 0.950 for a 3% faster step (README).
PROJECTIONS = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def projection_names() -> tuple[str, ...]:
    """Checkpoint names (without ``.weight``) of every DiT projection in the recipe."""
    return tuple(
        f"decoder.layers.{layer}.{stem}" for layer in range(LAYERS) for stem in PROJECTIONS
    )


def quantize_fp8_weight(weight) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` ``[out, in]`` and its per-tensor dequantize scale."""
    import torch

    tensor = torch.as_tensor(np.ascontiguousarray(np.asarray(weight, dtype=np.float32)))
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    amax = float(tensor.abs().max())
    if not math.isfinite(amax):
        raise ValueError("ACE-Step 1.5 weight has a non-finite value and cannot be quantized")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = (tensor / torch.tensor(scale, dtype=torch.float32, device=tensor.device)).clamp_(
        -FP8_E4M3_MAX, FP8_E4M3_MAX
    )
    packed = scaled.to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy()
    return np.ascontiguousarray(packed), scale


def fp8_linear(g, x, weight, input_scale: float):
    """``x @ weight.T`` as an FP8 GEMM with a BF16 result (``x`` is BF16 or FP32)."""
    if not math.isfinite(input_scale) or input_scale <= 0:
        raise ValueError(f"ACE-Step 1.5 FP8 input scale must be positive, got {input_scale!r}")
    network = g.net
    rank = len(x.shape)
    packed, weight_scale = quantize_fp8_weight(weight)
    g.anchors.append(packed)
    shape = (1,) * (rank - 2) + tuple(packed.shape)
    constant = network.add_constant(
        shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
    ).get_output(0)
    w = network.add_dequantize(constant, g.const([weight_scale]), trt.bfloat16).get_output(0)
    a_scale = g.const([input_scale])
    q = network.add_quantize(x, a_scale, trt.DataType.FP8).get_output(0)
    a = network.add_dequantize(q, a_scale, trt.bfloat16).get_output(0)
    return g.mm(a, w, transpose_b=True)


def load_activation_scales(path: Path = SCALES_PATH) -> dict[str, float | None]:
    """The calibrated input scale of every recipe projection (``None``: stays BF16)."""
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(f"ACE-Step 1.5 FP8 build requires {path}") from error
    if MODEL_KEY not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {MODEL_KEY!r}; available: {sorted(table)}. "
            f"Run `{CALIBRATION_TOOL}` for this model config."
        )
    scales = table[MODEL_KEY]
    names = set(projection_names())
    missing, unused = sorted(names - set(scales)), sorted(set(scales) - names)
    if missing or unused:
        raise ValueError(
            f"FP8 scale table {MODEL_KEY!r} does not match the recipe: {len(missing)} "
            f"projections without an entry (first: {missing[:3]}), {len(unused)} entries "
            f"without a projection (first: {unused[:3]}). Re-run `{CALIBRATION_TOOL}`."
        )
    for name, value in scales.items():
        if value is not None and (
            type(value) not in (int, float) or not math.isfinite(value) or value <= 0
        ):
            raise ValueError(f"{name}: FP8 activation scale {value!r} is not finite and positive")
    return scales


def flow_fp8_scales(quantization: str | None) -> dict[str, float]:
    """Input scale of each DiT projection that the build quantizes (empty when unquantized)."""
    if quantization in (None, "none"):
        return {}
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"ACE-Step 1.5 quantization must be none or fp8, not {quantization!r}")
    scales = {name: value for name, value in load_activation_scales().items() if value is not None}
    if not scales:
        raise RuntimeError("ACE-Step 1.5 FP8 recipe quantizes no projection")
    return scales
