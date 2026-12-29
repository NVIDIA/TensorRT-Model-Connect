# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the LongCat-Video-Avatar DiT projections.

No FP8 checkpoint of LongCat-Video-Avatar 1.6 is published, so ``quantization="fp8"``
quantizes the original BF16 base weights at build time; no quantized checkpoint is written.
Only the base weight of a projection is quantized: the two LoRA branches (``loraA`` /
``loraB``) keep their BF16 path on the unquantized input.

Weights: ``weight_scale = max(abs(weight)) / 448`` per tensor (448 is the largest finite e4m3
value); the FP8 bytes are a plan constant. The activation scale of each projection input is
static: ``max(abs(input)) / 448`` from real denoising runs of the PyTorch model (all 8 steps,
both LoRA phases), calibrated once offline with ``calibrate_fp8_scales.py`` and read from
``fp8_activation_scales.json``. Users do not run calibration. A recipe projection with no
entry in that file is an error. Each quantized projection becomes::

    activation (bf16) -> Quantize -> Dequantize (bf16) -> MatMul (bf16) -> + bias
    FP8 weight -> Dequantize (bf16) -----------------------^

Quantized, in each of the 48 blocks: ``attn.qkv``, ``cross_attn.q_linear``,
``audio_cross_attn.q_linear``, ``ffn.w1`` and ``ffn.w3``. Kept in BF16, for measured reasons
(see the README): ``ffn.w2`` (its input is heavy-tailed, block maxima from 1e3 to 1.4e6:
3x the loss for 3% more DiT speed), the attention output projections (about 1% more DiT
speed), the text and audio key / value projections (512 and 32 rows: no gain), the LoRA
branches, AdaLN, embedders, final layer, text encoder, audio encoder and VAE.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
SUPPORTED_QUANTIZATIONS = ("fp8",)

# Quantized projections inside one DiT block (engine names ``blocks.N.<stem>``).
FP8_PROJECTIONS = (
    "attn.qkv",
    "cross_attn.q_linear",
    "audio_cross_attn.q_linear",
    "ffn.w1",
    "ffn.w3",
)


def scale_key(hidden_size: int, depth: int, ffn_dim: int) -> str:
    """Key of one model config in the activation-scale file."""
    return f"longcat_video_avatar-h{int(hidden_size)}-l{int(depth)}-i{int(ffn_dim)}"


def quantized_names(depth: int, stems: tuple[str, ...] = FP8_PROJECTIONS) -> list[str]:
    """Engine names (``blocks.N.<stem>``) of the quantized projections, in block order."""
    return [f"blocks.{index}.{stem}" for index in range(depth) for stem in stems]


def quantize_fp8_weight(weight_fp32: np.ndarray) -> tuple[np.ndarray, float]:
    """Quantize one weight to FP8 e4m3 with ``scale = max(abs(weight)) / 448``.

    Returns the raw FP8 bytes (same shape) and the scale, which is also the dequantize scale.
    """
    import ml_dtypes

    weight = np.asarray(weight_fp32, dtype=np.float32)
    amax = float(np.abs(weight).max()) if weight.size else 0.0
    if not math.isfinite(amax) or amax <= 0:
        raise ValueError("weight tensor has no finite positive amax to scale from")
    scale = amax / FP8_E4M3_MAX
    scaled = np.clip(weight / np.float32(scale), -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    return np.ascontiguousarray(packed), scale


def load_activation_scales(hidden_size: int, depth: int, ffn_dim: int) -> dict[str, float]:
    """Committed activation scales of this model config, or raise when there are none."""
    path = Path(__file__).with_name(ACTIVATION_SCALES_FILENAME)
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(
            f"LongCat-Video-Avatar FP8 builds require {path}, which was not found"
        ) from error
    key = scale_key(hidden_size, depth, ffn_dim)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for model config {key!r}; available: "
            f"{sorted(table)}. Run calibrate_fp8_scales.py for this model config."
        )
    return table[key]


@dataclass
class AvatarQuantContext:
    """Routes the recipe projections through FP8 Q/DQ; every other matmul stays BF16."""

    scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    def should_quantize(self, name: str) -> bool:
        """True when the projection ``name`` (for example ``blocks.3.ffn.w1``) is quantized."""
        return name in self.scales

    def _scale(self, g, value: float):
        arr = np.asarray([value], dtype=np.float32)
        self.keep_alive.append(arr)
        return g.net.add_constant((1,), g.trt.Weights(arr)).get_output(0)

    def linear(self, g, x, weight_fp32: np.ndarray, name: str):
        """``x @ weight.T`` for a ``[out, in]`` weight, in the activation type of ``x``."""
        trt = g.trt
        dtype = x.dtype
        out_features, in_features = weight_fp32.shape
        packed, weight_scale = quantize_fp8_weight(weight_fp32)
        # trt.Weights holds a raw pointer, so the buffer must outlive the build.
        self.keep_alive.append(packed)
        w_const = g.net.add_constant(
            (out_features, in_features),
            trt.Weights(trt.DataType.FP8, packed.ctypes.data, int(packed.size)),
        ).get_output(0)
        w_dq = g.net.add_dequantize(w_const, self._scale(g, weight_scale), dtype).get_output(0)
        act_scale = self._scale(g, self.scales[name])
        x_q = g.net.add_quantize(x, act_scale, trt.DataType.FP8).get_output(0)
        x_dq = g.net.add_dequantize(x_q, act_scale, dtype).get_output(0)
        rank = len(x.shape)
        if rank > 2:
            w_dq = g.reshape(w_dq, (1,) * (rank - 2) + (out_features, in_features))
        return g.matmul(x_dq, w_dq, trans_b=True)


def make_quant_context(
    quantization: str,
    *,
    hidden_size: int,
    depth: int,
    ffn_dim: int,
    has_weight,
) -> AvatarQuantContext:
    """Pair the committed activation scales with the checkpoint, after validating both."""
    if quantization not in SUPPORTED_QUANTIZATIONS:
        raise NotImplementedError(
            f"longcat_video_avatar supports quantization {list(SUPPORTED_QUANTIZATIONS)} or "
            f"none; got {quantization!r}"
        )
    table = load_activation_scales(hidden_size, depth, ffn_dim)
    scales: dict[str, float] = {}
    for name in quantized_names(depth):
        value = table.get(name)
        if value is None:
            raise ValueError(
                f"{name} has no activation scale in {ACTIVATION_SCALES_FILENAME}; "
                "run calibrate_fp8_scales.py"
            )
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"activation scale of {name} must be a number")
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"activation scale of {name} must be finite and positive")
        if not has_weight(f"{name}.weight"):
            raise ValueError(f"checkpoint has no weight for {name}")
        scales[name] = float(value)
    return AvatarQuantContext(scales=scales)
