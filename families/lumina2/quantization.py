# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Lumina 2 NextDiT denoiser linears.

The published ``unsloth/Lumina-Image-2.0-FP8`` checkpoint stores torchao
``Float8Tensor`` weights with per-row weight scales and dynamic per-token
activation scales; TensorRT cannot use that format, so ``quantization="fp8"``
quantizes the original checkpoint while the engine is built, one projection
at a time. FP8 weights are never stored.

Recipe (W8A8, per-tensor scales): the attention ``to_q``, ``to_k`` and
``to_v`` and the three feed-forward linears (``linear_1``, ``linear_3`` and
``linear_2``) of the 26 joint layers (``RECIPE`` and ``QUANTIZED_BLOCKS``),
the layer list of the published checkpoint without the projections below.
The attention output projections stay BF16 because TensorRT 11.5 cannot build
an FP8 Quantize right after its fused attention. The two context-refiner
blocks see only the text tokens, the noise-refiner blocks gave no measurable
speed, and the AdaLN modulation, embedders and final layer are few-row GEMMs;
they keep the build precision, like the Gemma 2 encoder and the VAE. The
weight scale is ``amax / 448`` of the checkpoint
weight; the input scale is static, calibrated once offline by
``calibrate_fp8_scales.py`` (``max(abs(input)) / 448`` over real denoising
steps, the ModelOpt ``FP8_DEFAULT_CFG`` max statistic) and read from
``fp8_activation_scales.json``. Users do not run calibration; an unknown
checkpoint raises. A projection whose scale is ``null`` stays BF16. Each
quantized projection becomes::

    activation -> Quantize -> Dequantize(bf16) -> MatMul (bf16)
    FP8 weight -> Dequantize(bf16) -------------^
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
# Smallest weight scale: an all-zero weight never gets scale 0.
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
QUANTIZATIONS = ("fp8",)
HIDDEN = 2304
LAYERS = 26
IDENTITY_VALUES = 8
IDENTITY_TENSOR = "x_embedder.bias"
_DUAL_GEMM_KNOB = "peep:match_dual_gemm"
# Projections quantized in each quantized block (Diffusers names under the block).
RECIPE = (
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "feed_forward.linear_1",
    "feed_forward.linear_2",
    "feed_forward.linear_3",
)
# Quantized blocks: the 26 joint text-image layers (4352 tokens at 1024x1024).
QUANTIZED_BLOCKS = tuple(f"layers.{index}" for index in range(LAYERS))


def quantized_names(blocks=QUANTIZED_BLOCKS, recipe=RECIPE) -> list[str]:
    """Every projection the recipe quantizes (``<block>.<stem>``)."""
    return [f"{block}.{stem}" for block in blocks for stem in recipe]


def scale_key(hidden: int, layers: int) -> str:
    """Key of one denoiser config in the activation-scale file."""
    return f"lumina2-h{int(hidden)}-l{int(layers)}"


def checkpoint_identity(values) -> list[float]:
    """The first values of ``x_embedder.bias``, which tell checkpoints apart."""
    flat = np.asarray(values, dtype=np.float32).reshape(-1)
    return [float(value) for value in flat[:IDENTITY_VALUES]]


def load_activation_scales(hidden: int, layers: int, identity) -> dict[str, float | None]:
    """The committed activation scales of this checkpoint, or raise."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(hidden, layers)
    entry = table.get(key)
    if entry is None or entry["identity"] != checkpoint_identity(identity):
        raise NotImplementedError(
            f"Lumina 2 has no calibrated FP8 activation scales for this checkpoint ({key}); "
            f"calibrated configs: {sorted(table)}. Run calibrate_fp8_scales.py for it."
        )
    return entry["scales"]


def quantize_fp8_weight(weight) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` and its per-tensor scale ``amax / 448``."""
    values = np.asarray(weight, dtype=np.float32)
    amax = float(np.abs(values).max())
    if not np.isfinite(amax):
        raise ValueError("Lumina 2 weight has a nonfinite value and cannot be quantized")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = np.clip(values / np.float32(scale), -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    return np.ascontiguousarray(packed), scale


@dataclass
class QuantContext:
    """Static FP8 input scale of each quantized projection (``<block>.<stem>``)."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    def configure(self, config) -> None:
        """Keep layer names in the plan and turn the fused dual-GEMM kernel off when listed."""
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if _DUAL_GEMM_KNOB in getattr(config, "all_build_routes", ""):
            config.build_route = f"-{_DUAL_GEMM_KNOB}=off"

    def quantized(self, name: str) -> bool:
        return name in self.input_scales

    def _scalar(self, network, value: float):
        array = np.asarray([value], dtype=np.float32)
        self.keep_alive.append(array)
        return network.add_constant((1,), trt.Weights(array)).get_output(0)

    def linear(self, graph, x, weight, name: str):
        """``x @ weight.T`` as an FP8 GEMM with a result in the compute type."""
        network = graph.net
        x = graph.cast(x, graph.dtype)
        rank = len(x.shape)
        packed, weight_scale = quantize_fp8_weight(weight)
        self.keep_alive.append(packed)
        shape = (1,) * (rank - 2) + tuple(packed.shape)
        constant = network.add_constant(
            shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        w = network.add_dequantize(constant, self._scalar(network, weight_scale), x.dtype)
        a_scale = self._scalar(network, self.input_scales[name])
        q = network.add_quantize(x, a_scale, trt.DataType.FP8).get_output(0)
        a = network.add_dequantize(q, a_scale, x.dtype).get_output(0)
        return network.add_matrix_multiply(
            a, trt.MatrixOperation.NONE, w.get_output(0), trt.MatrixOperation.TRANSPOSE
        ).get_output(0)


def denoiser_quantization(weights, quantization: str, *, blocks=QUANTIZED_BLOCKS, recipe=RECIPE):
    """The FP8 recipe for this checkpoint: one input scale per quantized projection."""
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"Lumina 2 quantization must be none or fp8, not {quantization!r}")
    scales = load_activation_scales(HIDDEN, LAYERS, weights[IDENTITY_TENSOR])
    input_scales = {}
    for name in quantized_names(blocks, recipe):
        if name not in scales:
            raise ValueError(f"Lumina 2 activation scale file has no entry for {name}")
        scale = scales[name]
        if scale is None:
            continue
        if isinstance(scale, bool) or not (
            isinstance(scale, (int, float)) and np.isfinite(scale) and scale > 0
        ):
            raise ValueError(f"Lumina 2 activation scale of {name} must be finite and positive")
        input_scales[name] = float(scale)
    if not input_scales:
        raise RuntimeError("Lumina 2 FP8 recipe matched no projection")
    return QuantContext(input_scales)
