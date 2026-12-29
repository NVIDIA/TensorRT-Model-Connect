# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the X-MOD encoder and its English adapter.

``quantization="fp8"`` quantizes the original checkpoint at build time, because no FP8
checkpoint exists for it. Weights are quantized one projection at a time:
``scale = max(abs(weight)) / 448`` (448 is the largest finite e4m3 value), and the FP8
bytes are fed to the engine as constants. FP8 weights are never stored. The activation
scale of each projection input needs real data, so it was calibrated once offline with
``calibrate_fp8_scales.py`` (ModelOpt ``FP8_DEFAULT_CFG``, max calibration, WikiText-2
training text) and is read from ``fp8_activation_scales.json``. Users do not run
calibration.

Each quantized projection becomes::

    activation -> Quantize -> Dequantize(fp16) -> MatMul
    FP8 weight -> Dequantize(fp16) -----------------^

Quantized: per layer ``attention.self.query``, ``attention.self.key``,
``attention.self.value``, ``intermediate.dense``, ``output.dense`` and the English adapter
``output.adapter_modules.en_XX.dense1`` and ``dense2``. Query, key and value read the same
hidden state, so they share one Quantize/Dequantize with the largest of their scales
(calibration gives the three the same value); each keeps its own weight scale. The attention
output projection stays fp16: quantizing it made the engine slower and the features worse.
Embeddings, layer norms, attention and GELU stay fp16.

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
ROOT = "roberta."
# Smallest normal fp16 value; a smaller Q/DQ scale would lose precision as an fp16 constant.
_FP16_MIN_NORMAL = 2.0**-14
SUPPORTED = ("fp8",)
# Quantized projections of one layer, as named below ``encoder.layer.N``.
PROJECTIONS = (
    "attention.self.query",
    "attention.self.key",
    "attention.self.value",
    "intermediate.dense",
    "output.dense",
    "output.adapter_modules.en_XX.dense1",
    "output.adapter_modules.en_XX.dense2",
)


@dataclass(frozen=True)
class _FP8Weight:
    """One projection weight stored as raw fp8_e4m3 bytes with one per-tensor scale."""

    packed: np.ndarray  # [in_features, out_features] raw fp8_e4m3 bytes
    weight_scale: float


@dataclass(frozen=True)
class _ProjectionScales:
    """Static input scale and FP8 weight of one projection."""

    input_scale: float
    weight: _FP8Weight


def _scale_const(network, value: float, keep_alive: list):
    """One-element fp16 constant holding a Q/DQ scale (the Dequantize output type)."""
    data = np.asarray([value], dtype=np.float16)
    keep_alive.append(data)
    return network.add_constant((1,), trt.Weights(data)).get_output(0)


@dataclass(frozen=True)
class QuantContext:
    """Routes the quantized projections through Q/DQ; other projections stay fp16."""

    scales: dict[str, _ProjectionScales]
    # trt.Weights holds raw pointers, so every buffer must outlive the engine build.
    keep_alive: list = field(default_factory=list)

    def should_quantize(self, module: str) -> bool:
        """True when ``module`` (for example ``layer.3.intermediate.dense``) runs as FP8."""
        return module in self.scales

    def quantize_input(self, network, activation, modules):
        """One Quantize/Dequantize on the input shared by ``modules``, or None when none is FP8.

        The scale is the largest input scale of the quantized modules, so none of them clips.
        """
        scales = [self.scales[name].input_scale for name in modules if name in self.scales]
        if not scales:
            return None
        if activation.dtype != trt.float16:
            raise ValueError(f"xmod FP8 needs an fp16 activation, got {activation.dtype}")
        scale = _scale_const(network, max(scales), self.keep_alive)
        quantized = network.add_quantize(activation, scale, trt.DataType.FP8).get_output(0)
        return network.add_dequantize(quantized, scale, trt.float16).get_output(0)

    def matmul(self, network, dequantized_activation, module: str):
        """``activation @ weight`` for the FP8 weight of ``module`` (fp16 output)."""
        weight = self.scales[module].weight
        self.keep_alive.append(weight.packed)
        constant = network.add_constant(
            weight.packed.shape,
            trt.Weights(trt.DataType.FP8, weight.packed.ctypes.data, weight.packed.size),
        ).get_output(0)
        dequantized = network.add_dequantize(
            constant, _scale_const(network, weight.weight_scale, self.keep_alive), trt.float16
        ).get_output(0)
        return network.add_matrix_multiply(
            dequantized_activation, trt.MatrixOperation.NONE, dequantized, trt.MatrixOperation.NONE
        ).get_output(0)

    def configure_build(self, builder_config) -> None:
        """Keep per-layer tactic names in a quantized plan so FP8 lowering can be inspected."""
        builder_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED


def _abs_sum(array) -> float:
    return float(np.abs(np.asarray(array, dtype=np.float32)).sum(dtype=np.float64))


def scale_key(config: dict, weights: dict) -> str:
    """Key of this model's entry in the activation-scale file.

    The key holds the model config values that change the activation ranges (hidden size,
    layers, intermediate size, heads, vocabulary) and two numeric weight sums (sum of
    absolute values, 5 significant digits), so a fine-tune of the same model config does
    not reuse these scales: the embedding layer norm and the query weight of layer 0.
    """
    norm = weights[ROOT + "embeddings.LayerNorm.weight"]
    query = weights[ROOT + "encoder.layer.0.attention.self.query.weight"]
    return (
        f"xmod-h{config['hidden_size']}-l{config['num_hidden_layers']}"
        f"-i{config['intermediate_size']}-n{config['num_attention_heads']}"
        f"-v{config['vocab_size']}-w{_abs_sum(norm):.4e}-{_abs_sum(query):.4e}"
    )


def quantize_fp8_weight(weight_fp32: np.ndarray) -> tuple[np.ndarray, float]:
    """Quantize one weight to FP8 e4m3 with ``scale = max(abs(weight)) / 448``.

    Returns the raw fp8 bytes and the scale, which is also the dequantize scale.
    """
    amax = float(np.abs(weight_fp32).max())
    if not np.isfinite(amax) or amax <= 0:
        raise ValueError("weight tensor has no finite positive amax to scale from")
    scale = amax / FP8_E4M3_MAX
    scaled = np.clip(weight_fp32 / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    return np.ascontiguousarray(scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)), scale


def module_names(num_layers: int) -> list[str]:
    """Names of every quantizable projection of this model config."""
    return [f"layer.{layer}.{stem}" for layer in range(num_layers) for stem in PROJECTIONS]


def load_activation_scales(config: dict, weights: dict) -> dict[str, float | None]:
    """Return the committed activation scales for this model, or raise when none exist.

    An entry of ``None`` marks a projection the calibration left fp16 on purpose.
    """
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(config, weights)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: "
            f"{sorted(table)}. Run calibrate_fp8_scales.py for this checkpoint."
        )
    return table[key]


def refuse_quantized_checkpoint(config: dict, tensor_names) -> None:
    """Raise when the checkpoint is already quantized (scale tensors or a quantization config)."""
    if config.get("quantization_config") or any(
        str(name).endswith((".weight_scale", ".input_scale")) for name in tensor_names
    ):
        raise ValueError(
            "the checkpoint is already quantized; FP8 self-quantization needs the original"
        )


def build_quant_context(config: dict, weights: dict, quantization: str) -> QuantContext:
    """Quantize the projection weights and pair each with its stored activation scale.

    A projection with no stored scale, or a stored scale for a projection this model config
    does not have, is an error.
    """
    if quantization not in SUPPORTED:
        raise NotImplementedError(
            f"xmod supports quantization {list(SUPPORTED)} or none; got {quantization!r}"
        )
    refuse_quantized_checkpoint(config, weights)
    activation_scales = load_activation_scales(config, weights)
    names = module_names(int(config["num_hidden_layers"]))
    unexpected = sorted(set(activation_scales) - set(names))
    if unexpected:
        raise ValueError(
            f"{ACTIVATION_SCALES_FILENAME} has scales for projections that are not quantized, "
            f"for example {unexpected[0]}; run calibrate_fp8_scales.py for this checkpoint"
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
        matrix = np.asarray(weights[f"{ROOT}encoder.{name}.weight"], dtype=np.float32)
        packed, weight_scale = quantize_fp8_weight(np.ascontiguousarray(matrix.T))
        if min(input_scale, weight_scale) < _FP16_MIN_NORMAL:
            raise ValueError(f"FP8 scale of {name} is below the smallest normal fp16 value")
        scales[name] = _ProjectionScales(float(input_scale), _FP8Weight(packed, weight_scale))
    if not scales:
        raise RuntimeError("xmod FP8 matched no projection in the checkpoint")
    return QuantContext(scales=scales)
