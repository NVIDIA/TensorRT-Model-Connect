# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the SANA-Video denoiser projections.

No ModelOpt FP8 or NVFP4 export of SANA-Video is published, so
``quantization="fp8"`` quantizes the original checkpoint while the engine is
built, one projection at a time. FP8 weights are never stored.

Recipe (W8A8, per-tensor scales, ``RECIPE``): the two dense 1x1 convolutions
of the feed-forward of all 20 transformer blocks; attention stays BF16. The weight scale is ``amax / 448`` of the checkpoint
weight; the input scale is static, calibrated once offline by
``calibrate_fp8_scales.py`` (``max(abs(input)) / 448`` over real denoising
steps, the ModelOpt ``FP8_DEFAULT_CFG`` max statistic) and read from
``fp8_activation_scales.json``. Users do not run calibration; an unknown
checkpoint raises. A projection whose scale is ``null`` keeps the build
precision. Each quantized projection becomes::

    activation -> Quantize -> Dequantize(bf16) -> 1x1 Conv (bf16)
    FP8 weight -> Dequantize(bf16) ---------------^
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
# Smallest weight scale: an all-zero weight never gets scale 0.
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
QUANTIZATIONS = ("fp8",)
LAYERS = 20
IDENTITY_VALUES = 8
IDENTITY_TENSOR = "patch_embedding.bias"
# Projections quantized in each transformer block (Diffusers names under the block).
RECIPE = (
    "ff.conv_inverted",
    "ff.conv_point",
)


def quantized_names(layers: int = LAYERS, recipe=RECIPE) -> list[str]:
    """Every projection the recipe quantizes (``transformer_blocks.<i>.<stem>``)."""
    return [f"transformer_blocks.{index}.{stem}" for index in range(layers) for stem in recipe]


def scale_key(config) -> str:
    """Key of one denoiser config in the activation-scale file."""
    hidden = int(config["num_attention_heads"]) * int(config["attention_head_dim"])
    return f"sana_video-h{hidden}-l{int(config['num_layers'])}"


def checkpoint_identity(values) -> list[float]:
    """The first values of ``patch_embedding.bias``, which tell checkpoints apart."""
    flat = np.asarray(values, dtype=np.float32).reshape(-1)
    return [float(value) for value in flat[:IDENTITY_VALUES]]


def load_activation_scales(key: str, identity) -> dict[str, float | None]:
    """The committed activation scales of this checkpoint, or raise."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    entry = table.get(key)
    if entry is None or entry["identity"] != checkpoint_identity(identity):
        raise NotImplementedError(
            f"SANA-Video has no calibrated FP8 activation scales for this checkpoint ({key}); "
            f"calibrated configs: {sorted(table)}. Run calibrate_fp8_scales.py for it."
        )
    return entry["scales"]


def quantize_fp8_weight(weight) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` and its per-tensor scale ``amax / 448``."""
    values = np.asarray(weight, dtype=np.float32)
    amax = float(np.abs(values).max())
    if not np.isfinite(amax):
        raise ValueError("SANA-Video weight has a nonfinite value and cannot be quantized")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = np.clip(values / np.float32(scale), -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    return np.ascontiguousarray(packed), scale


@dataclass
class QuantContext:
    """Static FP8 input scale of each quantized projection (``transformer_blocks.<i>.<stem>``)."""

    input_scales: dict[str, float]

    def configure(self, config) -> None:
        """Keep layer names in the plan for kernel inspection."""
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

    def quantized(self, name: str) -> bool:
        return name in self.input_scales

    @staticmethod
    def _scalar(g, value: float):
        array = np.asarray([value], dtype=np.float32)
        g.retain(array)
        return g.network.add_constant((1,), trt.Weights(array)).get_output(0)

    def _weight(self, g, weight, dtype, shape):
        packed, weight_scale = quantize_fp8_weight(weight)
        g.retain(packed)
        constant = g.network.add_constant(
            shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        return g.network.add_dequantize(constant, self._scalar(g, weight_scale), dtype).get_output(
            0
        )

    def _activation(self, g, x, name):
        scale = self._scalar(g, self.input_scales[name])
        q = g.network.add_quantize(x, scale, trt.DataType.FP8).get_output(0)
        return g.network.add_dequantize(q, scale, x.dtype).get_output(0)

    def linear(self, g, x, weight, name: str):
        """``x @ weight.T`` as an FP8 GEMM with a result in the input type."""
        rank = len(x.shape)
        w = self._weight(g, weight, x.dtype, (1,) * (rank - 2) + tuple(weight.shape))
        return g.network.add_matrix_multiply(
            self._activation(g, x, name),
            trt.MatrixOperation.NONE,
            w,
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)

    def conv(self, g, x, weight, name: str):
        """A dense 1x1 convolution over ``[N, C, H, W]`` with FP8 input and weight."""
        if tuple(weight.shape[2:]) != (1, 1):
            raise ValueError(f"SANA-Video FP8 quantizes only 1x1 convolutions, not {name}")
        layer = g.network.add_convolution_nd(
            self._activation(g, x, name), weight.shape[0], (1, 1), trt.Weights(), trt.Weights()
        )
        layer.set_input(1, self._weight(g, weight, x.dtype, tuple(weight.shape)))
        return layer.get_output(0)


def denoiser_quantization(weights, config, quantization: str, *, recipe=RECIPE):
    """The FP8 recipe for this checkpoint: one input scale per quantized projection."""
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"SANA-Video quantization must be none or fp8, not {quantization!r}")
    scales = load_activation_scales(scale_key(config), weights[IDENTITY_TENSOR])
    input_scales = {}
    for name in quantized_names(int(config["num_layers"]), recipe):
        if name not in scales:
            raise ValueError(f"SANA-Video activation scale file has no entry for {name}")
        scale = scales[name]
        if scale is None:
            continue
        if isinstance(scale, bool) or not (
            isinstance(scale, (int, float)) and np.isfinite(scale) and scale > 0
        ):
            raise ValueError(f"SANA-Video activation scale of {name} must be finite and positive")
        input_scales[name] = float(scale)
    if not input_scales:
        raise RuntimeError("SANA-Video FP8 recipe matched no projection")
    return QuantContext(input_scales)
