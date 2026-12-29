# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Megatron-BERT FP8 self-quantization and TensorRT Q/DQ graph context.

FP8 (``quantization="fp8"``) quantizes the original checkpoint at build time, because no
FP8 checkpoint and no official quantization config exist for GatorTron. Weights are
quantized one projection at a time: ``scale = max(abs(weight)) / 448`` (448 is the largest
finite e4m3 value), and the FP8 bytes are fed to the engine as constants. FP8 weights are
never stored. The activation scale of each projection input needs real data, so it was
calibrated once offline with ``calibrate_fp8_scales.py`` (ModelOpt ``FP8_DEFAULT_CFG``, max
calibration, WikiText training text) and is read from ``fp8_activation_scales.json``.
Users do not run calibration.

Each quantized projection becomes::

    activation -> Quantize -> Dequantize(fp16) -> MatMul
    FP8 weight -> Dequantize(fp16) -----------------^

Both Dequantize layers output fp16, so the FP8 GEMM writes fp16 and no cast pass is added.
The risk of fp16 is an overflow above 65504 in a projection output; the NaN scan on
held-out text found none.

Quantized (recipe: the encoder linears, as in the public FP8 recipes of small text
encoders and the BERT family): per layer ``attention.self.query``, ``attention.self.key``,
``attention.self.value``, ``intermediate.dense`` and ``output.dense``. Query, key and value
read the same activation, so they share one Quantize/Dequantize whose scale is the largest
of their calibrated scales (calibration gives the three the same value); each keeps its own
weight scale. The attention output projection ``attention.output.dense`` stays fp16:
attention is one fused attention layer, and TensorRT cannot compile an FP8 Quantize right
after a fused attention; retest it on every newer TensorRT release. Embeddings, layer
norms, attention and GELU stay fp16 (layer-norm statistics in fp32).

A projection whose calibrated input scale is more than 20 times the median of the same
projection kind has a massive activation: its entry in the scale file is ``null`` and it
stays fp16 on purpose. A projection missing from the file is an error.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
# Smallest normal fp16 value; a smaller Q/DQ scale would lose precision as an fp16 constant.
_FP16_MIN_NORMAL = 2.0**-14

SUPPORTED = ("fp8",)
# Quantized projections of one layer, named below ``encoder.layer.N`` as in the checkpoint.
PROJECTIONS = (
    "attention.self.query",
    "attention.self.key",
    "attention.self.value",
    "intermediate.dense",
    "output.dense",
)


@dataclass(frozen=True)
class _FP8Weight:
    """One projection weight stored as raw fp8_e4m3 bytes with one per-tensor scale."""

    packed: np.ndarray  # [out_features, in_features] raw fp8_e4m3 bytes
    weight_scale: float


@dataclass(frozen=True)
class _ProjectionScales:
    """Static input scale and FP8 weight of one projection."""

    input_scale: float
    weight: _FP8Weight


def _scale_const(network, value: float):
    """One-element fp16 constant holding a Q/DQ scale (the Dequantize output type)."""
    data = np.asarray([value], dtype=np.float16)
    return network.add_constant((1,), trt.Weights(data)).get_output(0)


@dataclass(frozen=True)
class QuantContext:
    """Routes the quantized projections through Q/DQ; other projections stay unquantized."""

    scales: dict[str, _ProjectionScales]
    keep_alive: list = field(default_factory=list)

    def quantize_input(self, network, activation, modules):
        """One Quantize/Dequantize on the input shared by ``modules``, or None when none is FP8.

        The scale is the largest input scale of the quantized modules, so none of them clips.
        """
        scales = [self.scales[name].input_scale for name in modules if name in self.scales]
        if not scales:
            return None
        if activation.dtype != trt.float16:
            raise ValueError(f"Megatron-BERT FP8 needs an fp16 activation, got {activation.dtype}")
        scale = _scale_const(network, max(scales))
        quantized = network.add_quantize(activation, scale, trt.DataType.FP8).get_output(0)
        return network.add_dequantize(quantized, scale, trt.float16).get_output(0)

    def matmul(self, network, dequantized_activation, module: str):
        """``activation @ weight.T`` for the FP8 weight of ``module`` (``[out, in]``)."""
        weight = self.scales[module].weight
        rows, columns = weight.packed.shape
        # trt.Weights holds a raw pointer, so the buffer must outlive the build.
        self.keep_alive.append(weight.packed)
        constant = network.add_constant(
            (rows, columns),
            trt.Weights(trt.DataType.FP8, weight.packed.ctypes.data, rows * columns),
        ).get_output(0)
        dequantized = network.add_dequantize(
            constant, _scale_const(network, weight.weight_scale), trt.float16
        ).get_output(0)
        return network.add_matrix_multiply(
            dequantized_activation,
            trt.MatrixOperation.NONE,
            dequantized,
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)


def _abs_sum(tensor) -> float:
    return float(np.abs(np.asarray(tensor, dtype=np.float32)).sum(dtype=np.float64))


def scale_key(config, weights) -> str:
    """Key of this model's entry in the activation-scale file.

    The key holds the model config values that change the activation ranges (hidden size,
    layers, intermediate size, heads, vocabulary). Fine-tunes share the config of their
    base model, so the key also holds two numeric weight sums (sum of absolute values, 5
    significant digits): the final layer norm and the query weight of layer 0.
    """
    final_norm = weights["encoder.ln.weight"].detach().float().numpy()
    query = weights["encoder.layer.0.attention.self.query.weight"].detach().float().numpy()
    return (
        f"megatron_bert-h{config.hidden}-l{config.layers}-i{config.intermediate}"
        f"-n{config.heads}-v{config.vocab}-w{_abs_sum(final_norm):.4e}-{_abs_sum(query):.4e}"
    )


def quantize_fp8_weight(weight: np.ndarray) -> tuple[np.ndarray, float]:
    """Quantize one weight to FP8 e4m3 with the scale ``max(abs(weight)) / 448``.

    Returns the raw fp8 bytes and the scale, which is also the dequantize scale.
    """
    amax = float(np.abs(weight).max())
    if not np.isfinite(amax) or amax <= 0:
        raise ValueError("weight tensor has no finite positive amax to scale from")
    scale = amax / FP8_E4M3_MAX
    scaled = np.clip(weight / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    return np.ascontiguousarray(scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)), scale


def module_names(num_layers: int) -> list[str]:
    """Names of every quantizable projection of this model config."""
    return [f"layer.{layer}.{stem}" for layer in range(num_layers) for stem in PROJECTIONS]


def load_activation_scales(config, weights) -> dict[str, float | None]:
    """Return the committed activation scales for this model config, or raise when none exist.

    An entry of ``None`` marks a projection the calibration left unquantized on purpose.
    """
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(config, weights)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: "
            f"{sorted(table)}. Run calibrate_fp8_scales.py for this model config."
        )
    return table[key]


def quantize_checkpoint(config, weights, quantization: str, *, precision: str) -> QuantContext:
    """Quantize the checkpoint projections one at a time and pair each with its input scale.

    A projection with no stored scale, or a stored scale for a projection this model config
    does not have, is an error.
    """
    if quantization not in SUPPORTED:
        raise NotImplementedError(
            f"Megatron-BERT supports quantization {list(SUPPORTED)} or none; got {quantization!r}"
        )
    if precision != "fp16":
        raise ValueError(f"Megatron-BERT FP8 needs precision fp16, got {precision!r}")
    if any(str(name).endswith((".weight_scale", ".input_scale")) for name in weights):
        raise ValueError("the checkpoint is already quantized; FP8 needs the original weights")
    activation_scales = load_activation_scales(config, weights)
    names = module_names(config.layers)
    unexpected = sorted(set(activation_scales) - set(names))
    if unexpected:
        raise ValueError(
            f"{ACTIVATION_SCALES_FILENAME} has scales for projections that are not quantized, "
            f"for example {unexpected[0]}; run calibrate_fp8_scales.py for this model config"
        )
    scales: dict[str, _ProjectionScales] = {}
    for name in names:
        if name not in activation_scales:
            raise ValueError(
                f"{name} has no activation scale in {ACTIVATION_SCALES_FILENAME}; "
                "run calibrate_fp8_scales.py"
            )
        input_scale = activation_scales[name]
        if input_scale is None:
            continue  # massive-activation projection, left fp16 by the calibration
        if not np.isfinite(input_scale) or input_scale <= 0:
            raise ValueError(f"activation scale of {name} must be finite and positive")
        matrix = weights[f"encoder.{name}.weight"].detach().float().numpy()  # [out, in]
        packed, weight_scale = quantize_fp8_weight(matrix)
        if min(input_scale, weight_scale) < _FP16_MIN_NORMAL:
            raise ValueError(f"FP8 scale of {name} is below the smallest normal fp16 value")
        scales[name] = _ProjectionScales(float(input_scale), _FP8Weight(packed, weight_scale))
    if not scales:
        raise RuntimeError("Megatron-BERT FP8 self-quantization matched no projection")
    return QuantContext(scales=scales)
