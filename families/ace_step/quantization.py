# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the ACE-Step v1.5 XL Turbo DiT.

No FP8 checkpoint of ACE-Step v1.5 XL Turbo exists, so ``quantization="fp8"`` quantizes the
BF16 checkpoint at build time, one projection at a time:
``weight_scale = max(max(abs(weight)) / 448, 2**-24)`` (448 is the largest finite e4m3 value).
FP8 weights are never stored. The static input scale of each projection was calibrated once
offline with ``calibrate_fp8_scales.py`` (``max(abs(input)) / 448`` over real captions and all
eight Turbo steps of the Diffusers pipeline) and is read from ``fp8_activation_scales.json``.

Recipe: the MLP (gate, up, down) of DiT layers 2 to 29, listed by ``projection_names``. The
first and last two layers (``BF16_LAYERS``), the attention projections, the conditioner (Qwen3
text encoder, lyric and timbre encoders), the embedders, the norms, the attention matmuls, the
output projection and the Oobleck decoder stay as in the BF16 build. A projection whose table
entry is ``null`` stays BF16. A table that does not match the recipe is an error: there is no
silent unquantized fallback.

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
LAYERS = 32
# FP8 in the first and last two layers as well moves the output further from the BF16 build
# (final-latent cosine 0.966 to 0.972 instead of 0.970 to 0.980, README) for at most 2% speed.
BF16_LAYERS = (0, 1, 30, 31)
MODEL_KEY = "acestep-v15-xl-turbo-h2560-l32-i9728"
SCALES_PATH = Path(__file__).with_name("fp8_activation_scales.json")
CALIBRATION_TOOL = "python -m families.ace_step.calibrate_fp8_scales"
# Attention projections stay BF16: FP8 q/k/v/o as well lowered the final-latent cosine to the
# BF16 build to 0.93 to 0.94 for a 5% faster step (README).
PROJECTIONS = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def projection_names() -> tuple[str, ...]:
    """Checkpoint names (without ``.weight``) of every DiT projection in the recipe."""
    return tuple(
        f"layers.{layer}.{stem}"
        for layer in range(LAYERS)
        if layer not in BF16_LAYERS
        for stem in PROJECTIONS
    )


def projection_stem(name: str) -> str:
    """``layers.3.mlp.up_proj`` -> ``mlp.up_proj``."""
    return name.split(".", 2)[2]


def quantize_fp8_weight(weight) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` ``[out, in]`` and its per-tensor dequantize scale."""
    import torch

    tensor = torch.as_tensor(np.ascontiguousarray(np.asarray(weight, dtype=np.float32)))
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    amax = float(tensor.abs().max())
    if not math.isfinite(amax):
        raise ValueError("ACE-Step weight has a non-finite value and cannot be quantized")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = (tensor / torch.tensor(scale, dtype=torch.float32, device=tensor.device)).clamp_(
        -FP8_E4M3_MAX, FP8_E4M3_MAX
    )
    packed = scaled.to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy()
    return np.ascontiguousarray(packed), scale


def fp8_linear(g, x, weight, input_scale: float):
    """``x @ weight.T`` as an FP8 GEMM with a result in the dtype of ``x`` (BF16)."""
    if not math.isfinite(input_scale) or input_scale <= 0:
        raise ValueError(f"ACE-Step FP8 input scale must be positive, got {input_scale!r}")
    network = g.net
    rank = len(x.shape)
    packed, weight_scale = quantize_fp8_weight(weight)
    g.anchors.append(packed)
    constant = network.add_constant(
        (1,) * (rank - 2) + tuple(packed.shape),
        trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size),
    ).get_output(0)
    w = network.add_dequantize(constant, g.const([weight_scale]), x.dtype).get_output(0)
    a_scale = g.const([input_scale])
    q = network.add_quantize(x, a_scale, trt.DataType.FP8).get_output(0)
    a = network.add_dequantize(q, a_scale, x.dtype).get_output(0)
    return g.mm(a, w, transpose_b=True)


def load_activation_scales(path: Path = SCALES_PATH) -> dict[str, float | None]:
    """The calibrated input scale of every recipe projection (``None``: stays BF16)."""
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(f"ACE-Step FP8 build requires {path}") from error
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
        raise ValueError(f"ACE-Step quantization must be none or fp8, not {quantization!r}")
    scales = {name: value for name, value in load_activation_scales().items() if value is not None}
    if not scales:
        raise RuntimeError("ACE-Step FP8 recipe quantizes no projection")
    return scales
