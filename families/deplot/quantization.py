# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deplot-owned FP8 self-quantization and TensorRT Q/DQ graph context.

FP8 (``quantization="fp8"``) quantizes the original checkpoint while the engines are built,
because no FP8 checkpoint of Deplot exists. Each weight gets one per-tensor scale,
``max(abs(weight)) / 448`` (448 is the largest finite e4m3 value) with a floor of ``2**-24``,
and its FP8 bytes become an engine constant; FP8 weights are never stored. The activation
scale of each projection input needs real charts, so it was calibrated once offline with
``calibrate_fp8_scales.py`` (``max(abs(input)) / 448``, the statistic of ModelOpt
``FP8_DEFAULT_CFG`` max calibration) and is read from ``fp8_activation_scales.json``, one
table per model config. Users do not run calibration.

Each quantized projection becomes::

    activation -> Quantize -> Dequantize(bf16) -> MatMul
    FP8 weight -> Dequantize(bf16) ---------------^

The Q/DQ scales are bfloat16 constants; the weight scale is rounded to bfloat16 before the
weight is quantized, so quantization and dequantization use the same value.

Projections that read the same tensor (query, key and value; ``wi_0`` and ``wi_1``; the
cross-attention key and value, computed by the encoder engine) share one Quantize, so
TensorRT can run them as one GEMM.

Recipe (the encoder-decoder and ViT rows of the public ModelOpt and Edge-LLM recipes; no
official config exists): the projections in ``ENCODER_PROJECTIONS`` of every encoder layer
and in ``DECODER_PROJECTIONS`` of every decoder layer. The patch projection, the row and
column embeddings, the norms, the attention products and Softmax, the relative position
bias, the token embedding and the LM head stay in bfloat16 or float32, as in the bf16 build. A projection whose calibrated input scale is more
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

FP8_E4M3_MAX = 448.0
# Smallest weight scale: an all-zero weight would otherwise get scale 0 and NaN on 0/0.
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
# A projection whose input scale exceeds this multiple of the median of its kind stays unquantized.
OUTLIER_RATIO = 20.0
_DUAL_GEMM_KNOB = "peep:match_dual_gemm"

ENCODER_PROJECTIONS = (
    "attention.query",
    "attention.key",
    "attention.value",
    "attention.output",
    "mlp.wi_0",
    "mlp.wi_1",
    "mlp.wo",
)
DECODER_PROJECTIONS = (
    "self_attention.attention.query",
    "self_attention.attention.key",
    "self_attention.attention.value",
    "self_attention.attention.output",
    "encoder_decoder_attention.attention.query",
    "encoder_decoder_attention.attention.key",
    "encoder_decoder_attention.attention.value",
    "encoder_decoder_attention.attention.output",
    "mlp.DenseReluDense.wi_0",
    "mlp.DenseReluDense.wi_1",
    "mlp.DenseReluDense.wo",
)


def projections(config: dict) -> list[str]:
    """Checkpoint module names (without ``.weight``) of every projection in the recipe."""
    vision, text = config["vision_config"], config["text_config"]
    return [
        f"encoder.encoder.layer.{layer}.{stem}"
        for layer in range(vision["num_hidden_layers"])
        for stem in ENCODER_PROJECTIONS
    ] + [
        f"decoder.layer.{layer}.{stem}"
        for layer in range(text["num_layers"])
        for stem in DECODER_PROJECTIONS
    ]


def kind(name: str) -> str:
    """Projection kind of a module name, the same for every layer (outlier-rule group)."""
    head, _, rest = name.partition(".layer.")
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


def scale_key(weights, config: dict) -> str:
    """Key of this model's table in the activation-scale file.

    The key holds the model config (widths, feed-forward sizes, layers) and, because
    fine-tunes of one config differ in their activation ranges, the sum of absolute values
    (5 significant digits) of the patch projection and of the first decoder query weight.
    """
    vision, text = config["vision_config"], config["text_config"]
    return (
        f"deplot-v{vision['hidden_size']}x{vision['num_hidden_layers']}-i{vision['d_ff']}"
        f"-t{text['hidden_size']}x{text['num_layers']}-i{text['d_ff']}"
        f"-w{_abs_sum(weights['encoder.embeddings.patch_projection.weight']):.4e}"
        f"-{_abs_sum(weights['decoder.layer.0.self_attention.attention.query.weight']):.4e}"
    )


def load_activation_scales(weights, config: dict) -> dict[str, float | None]:
    """Return the committed activation scales of this checkpoint, or raise when none exist."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(f"deplot FP8 build requires {path}, which was not found") from error
    key = scale_key(weights, config)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: {sorted(table)}. "
            "Run families/deplot/calibrate_fp8_scales.py for this checkpoint."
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
class DeplotQuantContext:
    """Static activation scales per projection; weights are quantized while the graph is built."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)
    _network: object = None
    _inputs: dict = field(default_factory=dict)

    def should_quantize(self, name: str) -> bool:
        """True when ``name`` (for example ``decoder.layer.3.mlp.DenseReluDense.wo``) is FP8."""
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
        ``[out_features, in_features]`` float32 tensor.
        """
        if activation.dtype != trt.bfloat16:
            raise ValueError(f"deplot FP8 needs bfloat16 activations, got {activation.dtype}")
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


def make_quant_context(weights, config: dict) -> DeplotQuantContext:
    """Check the stored scales against the model and the checkpoint; weights stay float32."""
    if any(name.endswith(("weight_scale", "input_scale")) for name in weights):
        raise ValueError(
            "the deplot checkpoint is already quantized; fp8 self-quantization needs the "
            "original checkpoint"
        )
    table = load_activation_scales(weights, config)
    names = projections(config)
    missing = sorted(set(names) - set(table))
    unused = sorted(set(table) - set(names))
    if missing or unused:
        raise ValueError(
            f"FP8 scale table {scale_key(weights, config)!r} does not match the model: "
            f"{len(missing)} projections without an entry (first: {missing[:3]}), "
            f"{len(unused)} entries without a projection (first: {unused[:3]}). "
            "Re-run families/deplot/calibrate_fp8_scales.py for this checkpoint."
        )
    scales = {}
    for name in names:
        value = table[name]
        if value is None:
            continue  # outlier input, stays unquantized
        if type(value) not in (int, float) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"FP8 activation scale of {name!r} must be a finite positive number")
        if name + ".weight" not in weights:
            raise ValueError(f"deplot checkpoint has no {name}.weight")
        scales[name] = _bf16(value)
    if not scales:
        raise RuntimeError("deplot FP8 self-quantization matched no projection")
    return DeplotQuantContext(scales)
