# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Dory2.0 decoder projections.

The published ``Dory2.0-4B-NVFP4`` checkpoint stores weight-only NVFP4 and
MXFP8 tensors with BF16 activations and no activation scales, a format the
TensorRT path of this family does not read. ``quantization="fp8"`` therefore
quantizes the original BF16 checkpoint while the engines are built, one
projection at a time. FP8 weights are never stored.

Recipe (W8A8, per-tensor scales; the hybrid row of the ModelOpt FP8 recipe):
the z, v, k, q and output projections of every Gated DeltaProduct layer, the
q, k, v and o projections of every attention layer, and the up and down
projections of every MLP layer. The recurrent block runs up to
``n_recurrent_loops`` times with one set of weights: each of its projections
has one static activation scale that covers every loop and every loop count.
The tiny ``a_proj`` and ``b_proj`` gate projections, the depthwise
convolution, the Gated DeltaProduct recurrence and its state, the
loop-conditioning adapters and tables, the state update, the embedding, the
language-model head and the norms stay as in the default build. A scale
stored as ``null`` keeps that projection BF16 (the calibration stores
``null`` for an input amax above 20 times the median of its kind).

Weight scale ``max(amax(W) / 448, 2**-24)``; the activation scale is
``amax(input) / 448`` over calibration text, measured once offline by
``calibrate_scales.py`` and read from ``fp8_activation_scales.json``. Users do
not run calibration; a checkpoint without scales raises. Each quantized
projection becomes::

    activation -> Quantize -> Dequantize(bf16) -> MatMul (bf16 output)
    FP8 weight -> Dequantize(bf16) -------------^
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt

from .config import FULL_ATTENTION, LINEAR_ATTENTION, Dory2Config


FP8_E4M3_MAX = 448.0
# Smallest weight scale: an all-zero or near-zero weight never gets scale 0.
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
QUANTIZATIONS = ("fp8",)
IDENTITY_VALUES = 8
_DUAL_GEMM_KNOB = "peep:match_dual_gemm"
# Quantized projections of each layer kind (checkpoint module names under ``mixer``).
STEMS = {
    LINEAR_ATTENTION: ("z_proj", "v_proj", "k_proj", "q_proj", "out_proj"),
    FULL_ATTENTION: ("q_proj", "k_proj", "v_proj", "o_proj"),
    "mlp": ("up_proj", "down_proj"),
}


def scale_key(cfg: Dory2Config) -> str:
    """Key of one decoder config in the activation-scale file."""
    return f"dory2-h{cfg.hidden_size}-l{cfg.num_hidden_layers}-i{cfg.intermediate_size}"


def scale_name(layer: int, stem: str) -> str:
    """Scale name of a projection: its checkpoint module, e.g. ``model.layers.4.mixer.q_proj``."""
    return f"model.layers.{layer}.mixer.{stem}"


def scale_names(cfg: Dory2Config) -> list[str]:
    """Every projection the recipe quantizes, in layer order."""
    return [
        scale_name(layer, stem)
        for layer, kind in enumerate(cfg.layer_types)
        for stem in STEMS[kind]
    ]


def _float32(values) -> np.ndarray:
    """Float32 copy of a BF16 array, also when it is stored as raw ``uint16`` bits."""
    array = np.asarray(values)
    if array.dtype == np.uint16:
        array = (array.astype(np.uint32) << 16).view(np.float32)
    return array.astype(np.float32)


def final_norm_head(norm) -> list[float]:
    """The first 8 values of the final norm weight (float32), which tell checkpoints apart."""
    return [float(value) for value in _float32(norm).reshape(-1)[:IDENTITY_VALUES]]


def load_activation_scales(cfg: Dory2Config, norm, path: Path | None = None) -> dict:
    """The committed FP8 activation scales of this checkpoint, or raise.

    Fine-tunes share the decoder config but not the activation ranges, so an
    entry also stores the first values of the final norm weight of the
    calibrated checkpoint, and another checkpoint is refused.
    """
    path = path or Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(cfg)
    entry = table.get(key)
    if entry is None or entry["final_norm_head"] != final_norm_head(norm):
        raise NotImplementedError(
            f"Dory2 has no calibrated FP8 activation scales for this checkpoint ({key}); "
            f"calibrated configs: {sorted(table)}. Run calibrate_scales.py for it."
        )
    return entry["scales"]


def quantize_fp8_weight(weight) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` ``[out, in]`` (BF16 or float) and its per-tensor scale."""
    values = _float32(weight)
    amax = float(np.abs(values).max())
    if not np.isfinite(amax):
        raise ValueError("Dory2 weight has a nonfinite value and cannot be quantized")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = np.clip(values / np.float32(scale), -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    return np.ascontiguousarray(packed), scale


@dataclass
class QuantContext:
    """Static FP8 activation scale of each quantized projection."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)
    _weights: dict = field(default_factory=dict)

    def configure(self, config: trt.IBuilderConfig) -> None:
        """Keep layer names and turn the fused gate/up kernel off.

        TensorRT 11.1 fails to compile the fused dual GEMM kernel whose output
        feeds an FP8 Quantize in other families; the route is set only when
        this TensorRT build lists the knob.
        """
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if _DUAL_GEMM_KNOB in getattr(config, "all_build_routes", ""):
            config.build_route = f"-{_DUAL_GEMM_KNOB}=off"

    def quantized(self, name: str) -> bool:
        return name in self.input_scales

    def _scalar(self, net: trt.INetworkDefinition, value: float) -> trt.ITensor:
        array = np.asarray([value], dtype=np.float32)
        self.keep_alive.append(array)
        return net.add_constant((1,), trt.Weights(array)).get_output(0)

    def _weight(self, net: trt.INetworkDefinition, name: str, weight, dtype) -> trt.ITensor:
        """FP8 constant -> Dequantize of a checkpoint weight, made once."""
        if name not in self._weights:
            packed, weight_scale = quantize_fp8_weight(weight)
            # trt.Weights keep raw pointers: the bytes must outlive the build.
            self.keep_alive.append(packed)
            constant = net.add_constant(
                packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
            ).get_output(0)
            self._weights[name] = net.add_dequantize(
                constant, self._scalar(net, weight_scale), dtype
            ).get_output(0)
        return self._weights[name]

    def linear(self, net: trt.INetworkDefinition, x: trt.ITensor, weight, name: str) -> trt.ITensor:
        """``x @ weight.T`` as an FP8 GEMM whose Dequantize writes the dtype of ``x``."""
        w = self._weight(net, name, weight, x.dtype)
        a_scale = self._scalar(net, self.input_scales[name])
        q = net.add_quantize(x, a_scale, trt.DataType.FP8).get_output(0)
        a = net.add_dequantize(q, a_scale, x.dtype).get_output(0)
        return net.add_matrix_multiply(
            a, trt.MatrixOperation.NONE, w, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)


def decoder_quantization(
    cfg: Dory2Config, norm, quantization: str, path: Path | None = None
) -> QuantContext:
    """The FP8 recipe for this checkpoint: one activation scale per quantized projection."""
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"Dory2 quantization must be none or fp8, not {quantization!r}")
    scales = load_activation_scales(cfg, norm, path)
    input_scales = {}
    for name in scale_names(cfg):
        if name not in scales:
            raise ValueError(f"Dory2 activation scale file has no entry for {name}")
        scale = scales[name]
        if scale is None:
            continue
        if isinstance(scale, bool) or not (
            isinstance(scale, (int, float)) and np.isfinite(scale) and scale > 0
        ):
            raise ValueError(f"Dory2 activation scale of {name} must be finite and positive")
        input_scales[name] = float(scale)
    return QuantContext(input_scales)
