# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cohere Compass FP8 self-quantization and TensorRT Q/DQ graph context.

FP8 (``quantization="fp8"``) quantizes the original BF16 checkpoint while the engines are
built, because no FP8 checkpoint of this model exists. Each weight gets one per-tensor
scale, ``max(abs(weight)) / 448`` (448 is the largest finite e4m3 value) with a floor of
``2**-24``, and its FP8 bytes become an engine constant; FP8 weights are never stored. The
activation scale of each projection input needs real images, so it was calibrated once
offline with ``calibrate_fp8_scales.py`` (``max(abs(input)) / 448``, the statistic of
ModelOpt ``FP8_DEFAULT_CFG`` max calibration) and is read from
``fp8_activation_scales.json``, one table per model config. Users do not run calibration.

Each quantized projection becomes::

    activation -> Quantize -> Dequantize(bf16) -> MatMul
    FP8 weight -> Dequantize(bf16) ---------------^

The Q/DQ scales are bfloat16 constants; the weight scale is rounded to bfloat16 before the
weight is quantized, so quantization and dequantization use the same value. Projections
that read the same tensor (query, key and value; gate and up) share one Quantize.

Recipe (the decoder-LLM rows of the public ModelOpt and Edge-LLM recipes): the projections in
``TEXT_PROJECTIONS`` of every decoder layer. The vision tower, the token embedding and the
tied LM head, the norms, the rotary products, the attention products and Softmax stay in
bfloat16 or float32, as in the BF16 build. A projection whose calibrated input scale is more
than 20 times the median of the same projection in the other layers is stored as ``null``
and stays unquantized. A model config without a table, or a projection without an entry,
raises and names the calibration tool: there is no silent fallback.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt

from .checkpoint import TEXT


FP8_E4M3_MAX = 448.0
# Smallest weight scale: an all-zero weight would otherwise get scale 0 and NaN on 0/0.
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
# A projection whose input scale exceeds this multiple of the median of its kind stays unquantized.
OUTLIER_RATIO = 20.0
_DUAL_GEMM_KNOB = "peep:match_dual_gemm"

TEXT_PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


def projections(cfg) -> list[str]:
    """Checkpoint module names (without ``.weight``) of every projection in the recipe."""
    return [
        f"{TEXT}.layers.{layer}.{stem}"
        for layer in range(len(cfg.text.sliding_layers))
        for stem in TEXT_PROJECTIONS
    ]


def kind(name: str) -> str:
    """Projection kind of a module name, the same for every layer (outlier-rule group)."""
    head, _, rest = name.partition(".layers.")
    return head + "." + rest.partition(".")[2]


def _bf16(value: float) -> float:
    return float(np.asarray(value, dtype=ml_dtypes.bfloat16))


def quantize_fp8_weight(weight: np.ndarray) -> tuple[np.ndarray, float]:
    """Quantize one weight to FP8 e4m3 with a single scalar scale.

    Returns the raw fp8 bytes and ``scale = max(max(abs(weight)) / 448, 2**-24)`` rounded to
    bfloat16; the same scale is the dequantize scale in the engine.
    """
    weight = np.asarray(weight, dtype=np.float32)
    amax = float(np.abs(weight).max()) if weight.size else float("nan")
    if not np.isfinite(amax):
        raise ValueError("weight tensor has no finite amax to scale from")
    scale = _bf16(max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR))
    scaled = np.clip(weight / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    return np.ascontiguousarray(scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)), scale


def _abs_sum(array) -> float:
    return float(np.abs(np.asarray(array, dtype=np.float32)).sum(dtype=np.float64))


def scale_key(weights, cfg) -> str:
    """Key of this model's table in the activation-scale file.

    The key holds the model config (widths, feed-forward size, layers) and, because
    fine-tunes of one config differ in their activation ranges, the sum of absolute values
    (5 significant digits) of the first and the last decoder query weights.
    """
    text = cfg.text
    last = len(text.sliding_layers) - 1
    return (
        f"cohere_compass-t{text.width}x{len(text.sliding_layers)}-i{text.intermediate}"
        f"-h{text.heads}x{text.kv_heads}x{text.head_dim}"
        f"-w{_abs_sum(weights(f'{TEXT}.layers.0.self_attn.q_proj.weight')):.4e}"
        f"-{_abs_sum(weights(f'{TEXT}.layers.{last}.self_attn.q_proj.weight')):.4e}"
    )


def load_activation_scales(weights, cfg) -> dict[str, float | None]:
    """Return the committed activation scales of this checkpoint, or raise when none exist."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(
            f"Cohere Compass FP8 build requires {path}, which was not found"
        ) from error
    key = scale_key(weights, cfg)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: {sorted(table)}. "
            "Run families/cohere_compass/calibrate_fp8_scales.py for this checkpoint."
        )
    return table[key]


def configure_fp8_build(options) -> None:
    """Keep per-layer tactic names so the FP8 lowering can be inspected."""
    options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    if _DUAL_GEMM_KNOB in getattr(options, "all_build_routes", ""):
        # The fused dual-GEMM kernel does not compile with scalar-scale FP8 on some
        # TensorRT releases; the route is set only when this TensorRT lists the knob.
        options.build_route = f"-{_DUAL_GEMM_KNOB}=off"


@dataclass
class CompassQuantContext:
    """Static activation scales per projection; weights are quantized while the graph is built."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)
    _network: object = None
    _inputs: dict = field(default_factory=dict)

    def should_quantize(self, name: str) -> bool:
        """True when ``name`` (for example ``model.language_model.layers.3.mlp.up_proj``) is FP8."""
        return name in self.input_scales

    def _scale(self, network, value: float):
        data = np.asarray([value], dtype=ml_dtypes.bfloat16)
        self.keep_alive.append(data)
        weights = trt.Weights(trt.bfloat16, data.ctypes.data, 1)
        return network.add_constant((1,), weights).get_output(0)

    def _dequantized_input(self, network, activation, scale: float):
        if network is not self._network:
            # A new network starts an empty cache. The context holds the network, so its
            # tensors stay alive and a cached tensor cannot alias one of the next network.
            self._network, self._inputs = network, {}
        # One Quantize per (tensor, scale): projections that read one tensor share it.
        key = (id(activation), scale)
        if key not in self._inputs:
            constant = self._scale(network, scale)
            quant = network.add_quantize(activation, constant, trt.DataType.FP8).get_output(0)
            dequant = network.add_dequantize(quant, constant, trt.bfloat16).get_output(0)
            self._inputs[key] = (activation, dequant)
        return self._inputs[key][1]

    def matmul(self, network, activation, name: str, weight: np.ndarray):
        """``activation @ weight.T`` with an FP8 weight and the static input scale of ``name``.

        ``activation`` is a bfloat16 tensor and ``weight`` the checkpoint's
        ``[out_features, in_features]`` tensor.
        """
        if activation.dtype != trt.bfloat16:
            raise ValueError(
                f"Cohere Compass FP8 needs bfloat16 activations, got {activation.dtype}"
            )
        packed, weight_scale = quantize_fp8_weight(weight)
        out_features, in_features = packed.shape
        # trt.Weights holds a raw pointer, so the buffer must outlive the build.
        self.keep_alive.append(packed)
        data = trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        constant = network.add_constant((out_features, in_features), data).get_output(0)
        weight_bf16 = network.add_dequantize(
            constant, self._scale(network, weight_scale), trt.bfloat16
        ).get_output(0)
        source = self._dequantized_input(network, activation, self.input_scales[name])
        return network.add_matrix_multiply(
            source, trt.MatrixOperation.NONE, weight_bf16, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)


def make_quant_context(weights, cfg) -> CompassQuantContext:
    """Check the stored scales against the model; weights are quantized while building."""
    table = load_activation_scales(weights, cfg)
    names = projections(cfg)
    missing = sorted(set(names) - set(table))
    unused = sorted(set(table) - set(names))
    if missing or unused:
        raise ValueError(
            f"FP8 scale table {scale_key(weights, cfg)!r} does not match the model: "
            f"{len(missing)} projections without an entry (first: {missing[:3]}), "
            f"{len(unused)} entries without a projection (first: {unused[:3]}). "
            "Re-run families/cohere_compass/calibrate_fp8_scales.py for this checkpoint."
        )
    scales = {}
    for name in names:
        value = table[name]
        if value is None:
            continue  # outlier input, stays unquantized
        if type(value) not in (int, float) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"FP8 activation scale of {name!r} must be a finite positive number")
        scales[name] = _bf16(value)
    if not scales:
        raise RuntimeError("Cohere Compass FP8 self-quantization matched no projection")
    return CompassQuantContext(scales)
