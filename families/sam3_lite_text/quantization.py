# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""sam3_lite_text-owned FP8 self-quantization of the MobileCLIP text encoder.

`--quantization fp8` quantizes the text plan of the pinned `vil-uob/sam3-litetext-s0`
checkpoint at build time, because no FP8 or NVFP4 checkpoint of this model exists. Weights are
quantized one projection at a time: `scale = max(abs(weight)) / 448` (448 is the largest finite
e4m3 value), and the FP8 bytes become an engine constant. FP8 weights are never stored in the
family or on the Hub. The activation scale of each projection input needs real data, so it was
calibrated once with `calibrate_fp8_scales.py` (ModelOpt max calibration over text prompts, with
a forward-hook fallback that records the same statistic) and is read from
`fp8_activation_scales.json`. Users do not run calibration.

Each quantized projection becomes::

    activation -> Quantize -> Dequantize(fp16) -> MatMul -> bias
    FP8 weight -> Dequantize(fp16) ------------^

Both Dequantize layers emit fp16, so the FP8 GEMM writes fp16; the text plan already runs in
fp16 (an fp32 activation is cast first). The risk of fp16 is a projection output above 65504;
the non-finite scan over held-out and odd prompts found none.

Quantized (the attention and MLP linears of the attention blocks, as in the public text-encoder
FP8 recipes): per attention block the query, key and value projections (`self_attn.qkv`: they
read the same layer-norm output and share one input scale, each keeps its own weight scale),
the attention output projection (`self_attn.out_proj`) and the two MLP projections (`mlp.fc1`,
`mlp.fc2`).

Kept in the plan precision on purpose: the two RepMixer convolution blocks (first and last text
layer: depthwise and 1x1 convolutions, batch norms and layer scales, which every public recipe
keeps), the token and position embeddings, the layer norms, the attention matmuls, and the text
projection. The image plan and the detector core plan are not quantized: static per-tensor FP8
on the image backbone lowers the mask IoU against PyTorch from 0.998 to 0.966 (see README).

A projection whose calibrated input scale is more than 20 times the median of the same
projection in the other blocks has a massive activation: its entry in the scale file is `null`
and it stays in the plan precision on purpose. A projection missing from the file is an error.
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
OUTLIER_RATIO = 20.0
SUPPORTED = ("fp8",)
TEXT_PROJECTIONS = ("self_attn.qkv", "self_attn.out_proj", "mlp.fc1", "mlp.fc2")
QKV = ("q_proj", "k_proj", "v_proj")


@dataclass(frozen=True)
class Fp8Weight:
    """One projection weight as raw fp8_e4m3 bytes with one per-tensor scale."""

    packed: np.ndarray
    weight_scale: float


@dataclass(frozen=True)
class LayerScales:
    """Static activation scale and the FP8 weights (q, k, v for ``qkv``) of one module."""

    input_scale: float
    weights: tuple[Fp8Weight, ...]


@dataclass
class QuantContext:
    """Routes the quantized projections through Q/DQ; every other module stays unquantized."""

    scales: dict[str, LayerScales]
    keep_alive: list = field(default_factory=list)

    def should_quantize(self, module: str) -> bool:
        """True when ``module`` (for example ``text_encoder.layers.3.mlp.fc1``) runs as FP8."""
        return module in self.scales

    def quantize_input(self, network, activation, module: str):
        """Add the Quantize/Dequantize pair on the input of ``module`` (shared by q, k and v)."""
        if activation.dtype != trt.float16:
            activation = network.add_cast(activation, trt.float16).get_output(0)
        scale = self._scale_constant(network, self.scales[module].input_scale)
        quantized = network.add_quantize(activation, scale, trt.DataType.FP8).get_output(0)
        return network.add_dequantize(quantized, scale, trt.float16).get_output(0)

    def matmul(self, network, quantized_activation, module: str, part: int = 0, out_dtype=None):
        """Add ``activation @ weight`` for weight number ``part`` of ``module``."""
        weight = self.scales[module].weights[part]
        self.keep_alive.append(weight.packed)
        constant = network.add_constant(
            (1,) + weight.packed.shape,
            trt.Weights(trt.DataType.FP8, weight.packed.ctypes.data, weight.packed.size),
        ).get_output(0)
        dequantized = network.add_dequantize(
            constant, self._scale_constant(network, weight.weight_scale), trt.float16
        ).get_output(0)
        out = network.add_matrix_multiply(
            quantized_activation,
            trt.MatrixOperation.NONE,
            dequantized,
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)
        if out_dtype is not None and out_dtype != out.dtype:
            out = network.add_cast(out, out_dtype).get_output(0)
        return out

    def _scale_constant(self, network, value: float):
        data = np.asarray([value], dtype=np.float16)
        self.keep_alive.append(data)
        return network.add_constant((1,), trt.Weights(data)).get_output(0)


def configure_fp8_build(options, quant_ctx) -> None:
    """Keep per-layer tactic names in a quantized plan so the FP8 lowering can be inspected."""
    if quant_ctx is not None:
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED


def quantize_fp8_weight(weight: np.ndarray) -> tuple[np.ndarray, float]:
    """Quantize one weight to FP8 e4m3 with a single scalar scale.

    Returns the raw fp8 bytes and ``scale = max(abs(weight)) / 448``; the same scale is the
    dequantize scale in the plan.
    """
    values = np.asarray(weight, dtype=np.float32)
    amax = float(np.abs(values).max()) if values.size else 0.0
    if not np.isfinite(amax) or amax <= 0:
        raise ValueError("sam3_lite_text FP8 weight has no finite positive amax to scale from")
    scale = amax / FP8_E4M3_MAX
    scaled = np.clip(values / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = np.ascontiguousarray(scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8))
    return packed, scale


def attention_layers(text_config: dict) -> list[int]:
    """Indices of the text layers that run as attention blocks (the others are RepMixer)."""
    last = text_config["num_hidden_layers"] - 1
    if not text_config["use_repmixer_blocks"]:
        return list(range(text_config["num_hidden_layers"]))
    return [index for index in range(text_config["num_hidden_layers"]) if index not in (0, last)]


def module_name(layer: int, stem: str) -> str:
    """Name of a text block module in the scale file and in the quantization context."""
    return f"text_encoder.layers.{layer}.{stem}"


def projection_names(text_config: dict) -> list[str]:
    """Names of every quantizable projection module of this model config."""
    return [
        module_name(layer, stem)
        for layer in attention_layers(text_config)
        for stem in TEXT_PROJECTIONS
    ]


def _abs_sum(weights, name: str) -> float:
    if name not in weights:
        raise ValueError(f"sam3_lite_text checkpoint is missing {name}")
    return float(np.abs(np.asarray(weights[name], dtype=np.float32)).sum(dtype=np.float64))


def scale_key(text_config: dict, weights) -> str:
    """Key of this model's entry in the activation-scale file.

    The key holds the config values that change the text activation ranges (hidden size,
    layers, MLP size, heads, vocabulary, context length) plus the sums of absolute values of two
    first-block weights, so another checkpoint of the same architecture cannot reuse the table.
    """
    layer = attention_layers(text_config)[0]
    return (
        f"sam3-litetext-h{text_config['hidden_size']}"
        f"-l{text_config['num_hidden_layers']}"
        f"-i{text_config['intermediate_size']}"
        f"-n{text_config['num_attention_heads']}"
        f"-v{text_config['vocab_size']}"
        f"-s{text_config['max_position_embeddings']}"
        f"-w{_abs_sum(weights, module_name(layer, 'self_attn.q_proj') + '.weight'):.4e}"
        f"-{_abs_sum(weights, module_name(layer, 'mlp.fc1') + '.weight'):.4e}"
    )


def load_activation_scales(text_config: dict, weights) -> dict[str, float | None]:
    """Return the committed activation scales for this model config, or raise when none exist."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(
            f"sam3_lite_text FP8 build requires {path}, which was not found"
        ) from error
    key = scale_key(text_config, weights)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: {sorted(table)}. "
            "Run calibrate_fp8_scales.py for this model config."
        )
    return table[key]


def _weight_names(module: str) -> list[str]:
    """Names of the weights of a module (q, k and v for ``self_attn.qkv``)."""
    if module.endswith("self_attn.qkv"):
        base = module[: -len("qkv")]
        return [f"{base}{part}.weight" for part in QKV]
    return [f"{module}.weight"]


def calibrate(text_config: dict, weights, quantization: str) -> QuantContext:
    """Quantize the text weights one projection at a time and pair them with the stored scales.

    A projection with no stored scale, or a stored scale for a projection this model config does
    not quantize, is an error; a stored ``null`` keeps the projection unquantized.
    """
    if quantization not in SUPPORTED:
        raise NotImplementedError(
            f"sam3_lite_text supports quantization {SUPPORTED}, got {quantization!r}"
        )
    stored = load_activation_scales(text_config, weights)
    expected = projection_names(text_config)
    unknown = sorted(set(stored) - set(expected))
    if unknown:
        raise ValueError(f"sam3_lite_text FP8 scale file has unknown projections {unknown}")
    scales: dict[str, LayerScales] = {}
    for module in expected:
        if module not in stored:
            raise ValueError(
                f"sam3_lite_text FP8 scale file has no activation scale for {module!r}"
            )
        input_scale = stored[module]
        if input_scale is None:
            continue
        if not isinstance(input_scale, (int, float)) or not 0 < float(input_scale) < np.inf:
            raise ValueError(f"sam3_lite_text FP8 activation scale of {module!r} is not positive")
        packed = []
        for name in _weight_names(module):
            if name not in weights:
                raise ValueError(f"sam3_lite_text checkpoint is missing {name}")
            bytes_, weight_scale = quantize_fp8_weight(weights[name])
            packed.append(Fp8Weight(packed=bytes_, weight_scale=weight_scale))
        scales[module] = LayerScales(input_scale=float(input_scale), weights=tuple(packed))
    if not scales:
        raise ValueError("sam3_lite_text FP8 build quantizes no projection")
    return QuantContext(scales=scales)
