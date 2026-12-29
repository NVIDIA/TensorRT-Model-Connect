# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the OmniGen v1 transformer projections.

No quantized OmniGen checkpoint exists. ``quantization="fp8"`` quantizes the original BF16
projection weights at build time: ``scale = max(abs(weight)) / 448`` per tensor, and the FP8
bytes are fed to the engine as a constant. The activation scale of each projection input was
calibrated once offline with ``calibrate_fp8_scales.py`` (static per-tensor scale, max over real
editing requests, all guidance branches and the whole step schedule) and is read from
``fp8_activation_scales.json``. Users do not run calibration.

Recipe: the query, key and value projections and both MLP projections (``gate_up_proj``,
``down_proj``) of all 32 layers, as in the public FP8 recipes for DiT transformers. Each
quantized projection becomes::

    activation -> Quantize -> Dequantize -> MatMul
    FP8 weight -> Dequantize --------------^

Both Dequantize layers output BF16, the type of the transformer.

Stays in BF16: the attention output projection (as in the other FP8 families here, where an FP8
Quantize right after the fused attention does not build), the patch and time embeddings, the final
adaptive norm and output projection, the norms and the VAE.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
SUPPORTED_QUANTIZATIONS = ("fp8",)
SCALE_KEY = "omnigen-v1"
LAYERS = 32
_MIN_ACTIVATION_SCALE = 1e-4 / FP8_E4M3_MAX
_DUAL_GEMM_KNOB = "peep:match_dual_gemm"

# Projections that are quantized, matched against the module name (weight key without ".weight").
QUANTIZED = r"^layers\.\d+\.(self_attn\.to_[qkv]|mlp\.gate_up_proj|mlp\.down_proj)$"
_QUANTIZED = re.compile(QUANTIZED)


def is_quantized(name: str) -> bool:
    return bool(_QUANTIZED.match(name))


def quantized_names() -> list[str]:
    """Module names of every quantized projection of the 32-layer transformer."""
    names = []
    for layer in range(LAYERS):
        for suffix in ("self_attn.to_q", "self_attn.to_k", "self_attn.to_v", "mlp.gate_up_proj", "mlp.down_proj"):
            names.append(f"layers.{layer}.{suffix}")
    return sorted(name for name in names if is_quantized(name))


def quantize_fp8_weight(weight_fp32: np.ndarray) -> tuple[np.ndarray, float]:
    """Quantize one weight to FP8 e4m3 with ``scale = max(abs(weight)) / 448``."""
    amax = float(np.abs(weight_fp32).max())
    if not np.isfinite(amax) or amax <= 0:
        raise ValueError("weight tensor has no finite positive amax to scale from")
    scale = amax / FP8_E4M3_MAX
    scaled = np.clip(weight_fp32 / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    return np.ascontiguousarray(scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)), scale


def load_activation_scales(key: str = SCALE_KEY) -> dict[str, float]:
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(f"OmniGen FP8 builds require {path}, which was not found") from error
    if key not in table:
        raise NotImplementedError(
            f"no calibrated activation scales for {key!r}; available: {sorted(table)}. "
            "Run calibrate_fp8_scales.py for this checkpoint."
        )
    return table[key]


def _scale_const(network, value, scale_type=trt.float32):
    constant = network.add_constant((1,), trt.Weights(np.asarray([value], dtype=np.float32))).get_output(0)
    if scale_type != trt.float32:
        constant = network.add_cast(constant, scale_type).get_output(0)
    return constant


class QuantContext:
    """Routes the selected transformer projections through FP8 Q/DQ."""

    def __init__(self, scales: dict[str, float]) -> None:
        self.scales = dict(scales)
        # trt.Weights holds a raw pointer, so the buffers must outlive the build.
        self.keep_alive: list = []

    def should_quantize(self, name: str) -> bool:
        return name in self.scales

    def linear(self, network, x, weight, name: str):
        """``x @ weight.T`` for a bias-free projection; ``weight`` is [out, in] (any float type)."""
        weight = np.asarray(weight, dtype=np.float32)
        dtype = x.dtype
        packed, weight_scale = quantize_fp8_weight(weight)
        self.keep_alive.append(packed)
        prefix = (1,) * (len(x.shape) - 2)
        constant = network.add_constant(
            prefix + packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, int(packed.size))
        ).get_output(0)
        weight_dq = network.add_dequantize(constant, _scale_const(network, weight_scale, dtype), dtype).get_output(0)
        scale = max(float(self.scales[name]), _MIN_ACTIVATION_SCALE)
        quantized = network.add_quantize(x, _scale_const(network, scale), trt.DataType.FP8).get_output(0)
        act_dq = network.add_dequantize(quantized, _scale_const(network, scale, dtype), dtype).get_output(0)
        return network.add_matrix_multiply(
            act_dq, trt.MatrixOperation.NONE, weight_dq, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)


def configure_build(trt_config) -> None:
    """Keep layer names for kernel inspection and turn off the fused dual-GEMM kernel."""
    trt_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    # TensorRT's fused dual-GEMM kernel fails to compile with scalar-scale FP8.
    # The route is set only when this TensorRT build lists the knob.
    if _DUAL_GEMM_KNOB in getattr(trt_config, "all_build_routes", ""):
        trt_config.build_route = f"-{_DUAL_GEMM_KNOB}=off"


def quant_context(quantization: str) -> QuantContext:
    """Pair the committed activation scales with the recipe, after validating them."""
    if quantization not in SUPPORTED_QUANTIZATIONS:
        raise NotImplementedError(
            f"OmniGen supports quantization {list(SUPPORTED_QUANTIZATIONS)} or none; got {quantization!r}"
        )
    scales = load_activation_scales()
    names = quantized_names()
    if missing := [name for name in names if name not in scales]:
        raise ValueError(f"no activation scale for {len(missing)} projections, e.g. {missing[:3]}")
    for name in names:
        if not np.isfinite(scales[name]) or scales[name] <= 0:
            raise ValueError(f"activation scale of {name} must be finite and positive")
    return QuantContext({name: float(scales[name]) for name in names})
