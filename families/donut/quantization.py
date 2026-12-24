# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Donut-owned FP8 self-quantization and TensorRT Q/DQ graph context.

FP8 (``quantization="fp8"``) quantizes the original checkpoint at build time, because no
FP8 checkpoint exists for this model. Weights are quantized one projection at a time:
``scale = max(abs(weight)) / 448`` (448 is the largest finite e4m3 value), and the FP8 bytes
are fed to the engine as a constant. FP8 weights are never stored. The activation scale of
each projection input needs real data, so it was calibrated once offline with
``calibrate_fp8_scales.py`` (ModelOpt ``FP8_DEFAULT_CFG``, max calibration, IRS form pages)
and is read from ``fp8_activation_scales.json``. Users do not run calibration.

Quantized (recipe: the public ViT / Swin encoder recipes, all encoder linears): the fused
query/key/value projection, the attention output projection, ``intermediate.dense`` and
``output.dense`` of all 20 Swin blocks, and the three patch-merging reductions. The
query, key and value share one input, so the fused projection uses the largest of their
three stored input scales and one weight scale over the fused weight. The patch
projection, the layer norms, the attention matmuls and softmax, GELU, the pooling and the
classifier stay as in the fp16 engine.

Each quantized projection becomes::

    activation -> Quantize -> Dequantize(fp16) -> MatMul
    FP8 weight -> Dequantize(fp16) --------------^

so the FP8 GEMM writes fp16 and the bias add fuses into its epilogue.

A projection whose calibrated input scale is more than 20 times the median of the same
kind has a massive activation: its entry in the scale file is ``null`` and it stays in
fp16 on purpose. A projection missing from the file is an error.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt

from . import config

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
# Smallest normal fp16 value; a smaller Q/DQ scale would lose precision as an fp16 constant.
_FP16_MIN_NORMAL = 2.0**-14

_SUPPORTED = ("fp8",)
# Calibrated modules of one Swin block, named as in the checkpoint.
QKV = ("attention.self.query", "attention.self.key", "attention.self.value")
BLOCK_PROJECTIONS = (*QKV, "attention.output.dense", "intermediate.dense", "output.dense")


@dataclass(frozen=True)
class _LayerScales:
    """Static activation scale and the FP8 weight of one (possibly fused) projection."""

    input_scale: float
    packed: np.ndarray  # [out, in] raw fp8_e4m3 bytes
    weight_scale: float


def _scale_const(network, value: float, keep_alive: list):
    """One-element fp16 constant holding a Q/DQ scale (the Dequantize output type)."""
    data = np.asarray([value], dtype=np.float16)
    keep_alive.append(data)
    return network.add_constant((1,), trt.Weights(data)).get_output(0)


@dataclass(frozen=True)
class DonutQuantContext:
    """Routes the quantized projections through Q/DQ; others stay unquantized."""

    # Keyed by the projection name the graph uses: ``<block>.attention.self`` for the
    # fused query/key/value projection, the checkpoint module name otherwise.
    scales: dict[str, _LayerScales]
    # trt.Weights holds a raw pointer, so the buffers must outlive the build.
    keep_alive: list = field(default_factory=list)

    def should_quantize(self, name: str) -> bool:
        """True when projection ``name`` runs as FP8."""
        return name in self.scales

    def matmul(self, network, activation, name: str):
        """``activation @ weight.T`` with the FP8 weight and the static FP8 input scale."""
        if activation.dtype != trt.float16:
            raise ValueError(f"Donut FP8 needs an fp16 activation, got {activation.dtype}")
        layer = self.scales[name]
        scale = _scale_const(network, layer.input_scale, self.keep_alive)
        quant = network.add_quantize(activation, scale, trt.DataType.FP8)
        dequant = network.add_dequantize(quant.get_output(0), scale, trt.float16).get_output(0)
        self.keep_alive.append(layer.packed)
        # The weight gets the activation's rank (leading ones), as the matmul requires.
        shape = (1,) * (len(activation.shape) - 2) + layer.packed.shape
        weights = trt.Weights(trt.DataType.FP8, layer.packed.ctypes.data, layer.packed.size)
        constant = network.add_constant(shape, weights).get_output(0)
        weight_scale = _scale_const(network, layer.weight_scale, self.keep_alive)
        weight = network.add_dequantize(constant, weight_scale, trt.float16).get_output(0)
        op = trt.MatrixOperation
        return network.add_matrix_multiply(dequant, op.NONE, weight, op.TRANSPOSE).get_output(0)


def configure_fp8_build(builder_config, quant_ctx) -> None:
    """Keep per-layer tactic names in a quantized plan so FP8 lowering can be inspected."""
    if quant_ctx is None:
        return
    builder_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED


def _abs_sum(array) -> float:
    return float(np.abs(np.asarray(array, dtype=np.float32)).sum(dtype=np.float64))


def scale_key(weights) -> str:
    """Key of this model's entry in the activation-scale file.

    The key holds the config values that change the activation ranges (depths, input
    size) and, because checkpoints of the same architecture differ in training, the sum of
    absolute values (5 significant digits) of the patch projection and of the first
    block's ``intermediate.dense`` weight.
    """
    patch = weights["swin.embeddings.patch_embeddings.projection.weight"]
    dense = weights["swin.encoder.layers.0.blocks.0.intermediate.dense.weight"]
    return (
        f"donut-swin-d{'x'.join(str(depth) for depth in config.DEPTHS)}"
        f"-s{config.HEIGHT}x{config.WIDTH}-w{_abs_sum(patch):.4e}-{_abs_sum(dense):.4e}"
    )


def quantize_fp8_weight(weight_fp32: np.ndarray) -> tuple[np.ndarray, float]:
    """Quantize one weight to FP8 e4m3 with a single scalar scale.

    Returns the raw fp8 bytes and ``scale = max(abs(weight)) / 448``; the same scale is
    the dequantize scale in the engine.
    """
    amax = float(np.abs(weight_fp32).max())
    if not np.isfinite(amax) or amax <= 0:
        raise ValueError("weight tensor has no finite positive amax to scale from")
    scale = amax / FP8_E4M3_MAX
    scaled = np.clip(weight_fp32 / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    return np.ascontiguousarray(packed), scale


def _blocks() -> list[str]:
    return [
        f"swin.encoder.layers.{stage}.blocks.{block}"
        for stage, depth in enumerate(config.DEPTHS)
        for block in range(depth)
    ]


def _reductions() -> list[str]:
    return [
        f"swin.encoder.layers.{stage}.downsample.reduction"
        for stage in range(len(config.DEPTHS) - 1)
    ]


def calibrated_names() -> list[str]:
    """Checkpoint module names that have an entry in the scale file."""
    return [f"{block}.{stem}" for block in _blocks() for stem in BLOCK_PROJECTIONS] + _reductions()


def projection_groups() -> dict[str, tuple[str, ...]]:
    """Graph projection name -> the checkpoint modules it is made of."""
    groups: dict[str, tuple[str, ...]] = {}
    for block in _blocks():
        groups[f"{block}.attention.self"] = tuple(f"{block}.{stem}" for stem in QKV)
        for stem in BLOCK_PROJECTIONS[len(QKV) :]:
            groups[f"{block}.{stem}"] = (f"{block}.{stem}",)
    for name in _reductions():
        groups[name] = (name,)
    return groups


def load_activation_scales(weights) -> dict[str, float | None]:
    """Return the committed activation scales for this model, or raise when none exist.

    An entry of ``None`` marks a projection the calibration left unquantized on purpose.
    """
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(f"Donut FP8 build requires {path}, which was not found") from error
    key = scale_key(weights)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: "
            f"{sorted(table)}. Run calibrate_fp8_scales.py for this checkpoint."
        )
    return table[key]


def calibrate_donut(weights, quantization: str, *, precision: str) -> DonutQuantContext:
    """Quantize the projection weights one at a time and pair each with its stored scale.

    A projection with no stored scale, or a stored scale for a module that is not
    quantized, is an error. A fused query/key/value projection stays fp16 when any of its
    three entries is ``null``.
    """
    if quantization not in _SUPPORTED:
        raise NotImplementedError(
            f"Donut supports quantization {list(_SUPPORTED)} or none; got {quantization!r}"
        )
    if precision != "fp16":
        raise ValueError(f"Donut FP8 needs precision fp16, got {precision!r}")
    if any(str(key).endswith((".weight_scale", ".input_scale")) for key in weights):
        raise ValueError(
            "the checkpoint is already quantized; FP8 self-quantization needs the original"
        )
    activation_scales = load_activation_scales(weights)
    unexpected = sorted(set(activation_scales) - set(calibrated_names()))
    if unexpected:
        raise ValueError(
            f"{ACTIVATION_SCALES_FILENAME} has scales for modules that are not quantized, "
            f"for example {unexpected[0]}; run calibrate_fp8_scales.py for this checkpoint"
        )
    scales: dict[str, _LayerScales] = {}
    for name, modules in projection_groups().items():
        stored = []
        for module in modules:
            if module not in activation_scales:
                raise ValueError(
                    f"{module} has no activation scale in {ACTIVATION_SCALES_FILENAME}; "
                    "run calibrate_fp8_scales.py"
                )
            value = activation_scales[module]
            if value is not None and (not np.isfinite(value) or value <= 0):
                raise ValueError(f"activation scale of {module} must be finite and positive")
            stored.append(value)
        if any(value is None for value in stored):
            continue  # massive-activation projection, left in fp16 by the calibration
        input_scale = max(stored)
        weight = np.concatenate(
            [np.asarray(weights[f"{module}.weight"], dtype=np.float32) for module in modules]
        )
        packed, weight_scale = quantize_fp8_weight(weight)
        if min(input_scale, weight_scale) < _FP16_MIN_NORMAL:
            raise ValueError(f"FP8 scale of {name} is below the smallest normal fp16 value")
        scales[name] = _LayerScales(float(input_scale), packed, weight_scale)
    if not scales:
        raise RuntimeError("Donut FP8 self-quantization matched no projection")
    return DonutQuantContext(scales=scales)
