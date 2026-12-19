# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Chronos-Bolt-owned FP8 self-quantization and TensorRT Q/DQ graph context.

FP8 (``quantization="fp8"``) quantizes the original checkpoint at build time, because no
FP8 checkpoint exists for Chronos-Bolt. Weights are quantized one projection at a time:
``scale = max(abs(weight)) / 448`` (448 is the largest finite e4m3 value), and the FP8
bytes are fed to the engine as a constant. FP8 weights are never stored. The activation
scale of each projection input needs real data, so it was calibrated once offline with
``calibrate_fp8_scales.py`` (ModelOpt ``FP8_DEFAULT_CFG``, max calibration, public time
series) and is read from ``fp8_activation_scales.json``. Users do not run calibration.

Each quantized projection becomes::

    activation -> Quantize -> Dequantize(fp16) -> MatMul
    FP8 weight -> Dequantize(fp16) -----------------^

Quantized (recipe: the linears of the T5 encoder and decoder, as for T5 text encoders):
per encoder block the shared query/key/value input (``SelfAttention.qkv``: q, k and v read
the same RMS-norm output and share one input scale, each keeps its own weight scale) and
the feed-forward ``wi`` and ``wo``; per decoder block the cross-attention key/value input
(``EncDecAttention.kv``, the encoder output) and the feed-forward ``wi`` and ``wo``. The
attention output projections (``o``) stay in fp16: on TensorRT 11.4 an FP8 Quantize right
after the fused attention does not compile. The decoder self-attention and the
cross-attention query read one row (the single decoder token) and stay in fp16. The
input and output residual blocks, the norms, the attention and the scaling stay as in the
fp16 build.

A projection whose calibrated input scale is more than 20 times the median of the same
projection in the other blocks has a massive activation: its entry in the scale file is
``null`` and it stays in fp16 on purpose. A projection missing from the file is an error.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
# Smallest normal fp16 value; a smaller Q/DQ scale would lose precision as an fp16 constant.
_FP16_MIN_NORMAL = 2.0**-14
_DUAL_GEMM_KNOB = "peep:match_dual_gemm"

_SUPPORTED = ("fp8",)
# Quantized modules of one encoder and one decoder block. A module that ends in ``qkv`` or
# ``kv`` stands for the projections that read the same input and share one input scale.
ENCODER_PROJECTIONS = (
    "layer.0.SelfAttention.qkv",
    "layer.1.DenseReluDense.wi",
    "layer.1.DenseReluDense.wo",
)
DECODER_PROJECTIONS = (
    "layer.1.EncDecAttention.kv",
    "layer.2.DenseReluDense.wi",
    "layer.2.DenseReluDense.wo",
)
_GROUPS = {"qkv": ("q", "k", "v"), "kv": ("k", "v")}


@dataclass(frozen=True)
class _FP8Weight:
    """One projection weight stored as raw fp8_e4m3 bytes with one per-tensor scale."""

    packed: np.ndarray  # [in_features, out_features] raw fp8_e4m3 bytes
    weight_scale: float
    in_features: int
    out_features: int


@dataclass(frozen=True)
class _ModuleScales:
    """Static activation scale and the FP8 weights (q, k, v for a ``qkv`` module)."""

    input_scale: float
    weights: tuple[_FP8Weight, ...]


def _scale_const(network, value: float):
    """One-element fp16 constant holding a Q/DQ scale (the Dequantize output type)."""
    data = np.asarray([value], dtype=np.float16)
    return network.add_constant((1,), trt.Weights(data)).get_output(0)


def _quantize_dequantize(network, activation, input_scale: float):
    """``activation -> Quantize -> Dequantize`` with the static per-tensor scale."""
    if activation.dtype != trt.float16:
        raise ValueError(f"Chronos-Bolt FP8 needs an fp16 activation, got {activation.dtype}")
    act_scale = _scale_const(network, input_scale)
    quant = network.add_quantize(activation, act_scale, trt.DataType.FP8)
    return network.add_dequantize(quant.get_output(0), act_scale, trt.float16).get_output(0)


def _fp8_weight_matmul(network, dequantized_activation, weight: _FP8Weight, *, keep_alive: list):
    """Add ``activation @ weight`` for an FP8 weight constant with fp16 Dequantize."""
    rank = len(tuple(dequantized_activation.shape))
    shape = (1,) * max(0, rank - 2) + (weight.in_features, weight.out_features)
    # trt.Weights holds a raw pointer, so the buffer must outlive the build.
    keep_alive.append(weight.packed)
    w_fp8 = trt.Weights(
        trt.DataType.FP8, weight.packed.ctypes.data, weight.in_features * weight.out_features
    )
    w_const = network.add_constant(shape, w_fp8).get_output(0)
    w_dequant = network.add_dequantize(
        w_const, _scale_const(network, weight.weight_scale), trt.float16
    )
    return network.add_matrix_multiply(
        dequantized_activation,
        trt.MatrixOperation.NONE,
        w_dequant.get_output(0),
        trt.MatrixOperation.NONE,
    ).get_output(0)


@dataclass(frozen=True)
class ChronosBoltQuantContext:
    """Routes the quantized projections through Q/DQ; others stay unquantized."""

    scales: dict[str, _ModuleScales]
    keep_alive: list = None  # type: ignore[assignment]

    def __post_init__(self):
        """Create the list that keeps weight buffers alive during the build."""
        if self.keep_alive is None:
            object.__setattr__(self, "keep_alive", [])

    def should_quantize(self, module: str) -> bool:
        """True when ``module`` (for example ``encoder.block.0.layer.1.DenseReluDense.wi``) is FP8."""
        return module in self.scales

    def quantize_input(self, network, activation, module: str):
        """The Quantize/Dequantize pair on the input of ``module`` (shared by q, k and v)."""
        return _quantize_dequantize(network, activation, self.scales[module].input_scale)

    def matmul(self, network, dequantized_activation, module: str, part: int = 0):
        """``activation @ weight`` for weight number ``part`` of ``module`` (0 for one weight)."""
        return _fp8_weight_matmul(
            network,
            dequantized_activation,
            self.scales[module].weights[part],
            keep_alive=self.keep_alive,
        )


def configure_fp8_build(trt_config, quant_ctx) -> None:
    """Keep per-layer tactic names in a quantized plan so FP8 lowering can be inspected."""
    if quant_ctx is None:
        return
    trt_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    if _DUAL_GEMM_KNOB in getattr(trt_config, "all_build_routes", ""):
        # TensorRT's fused dual-GEMM kernel fails to compile with scalar-scale FP8.
        # The route is set only when this TensorRT build lists the knob.
        trt_config.build_route = f"-{_DUAL_GEMM_KNOB}=off"


def _abs_sum(array) -> float:
    return float(np.abs(np.asarray(array, dtype=np.float32)).sum(dtype=np.float64))


def _chronos(raw: dict) -> dict:
    chronos = raw.get("chronos_config")
    return chronos if isinstance(chronos, dict) else {}


def scale_key(raw: dict, weights) -> str:
    """Key of this model's entry in the activation-scale file.

    The key holds every config value that changes the activation ranges (model width,
    encoder and decoder blocks, feed-forward size, heads, context length and patch size).
    Checkpoints of the same architecture differ in training, so the key also holds the
    numeric weight sums (sum of absolute values, 5 significant digits) of the input
    residual block and of the first encoder block's query projection.
    """
    chronos = _chronos(raw)
    layers = int(raw.get("num_layers", 0))
    return (
        f"chronos_bolt-d{int(raw['d_model'])}-l{layers}"
        f"-dl{int(raw.get('num_decoder_layers', layers))}-f{int(raw['d_ff'])}"
        f"-n{int(raw['num_heads'])}-c{int(chronos.get('context_length', 0))}"
        f"-p{int(chronos.get('input_patch_size', 0))}"
        f"-w{_abs_sum(weights['input_patch_embedding.hidden_layer.weight']):.4e}"
        f"-{_abs_sum(weights['encoder.block.0.layer.0.SelfAttention.q.weight']):.4e}"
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


def load_activation_scales(raw: dict, weights) -> dict[str, float | None]:
    """Return the committed activation scales for this model config, or raise when none exist.

    An entry of ``None`` marks a projection the calibration left unquantized on purpose.
    """
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(f"Chronos-Bolt FP8 build requires {path}, which was not found") from error
    key = scale_key(raw, weights)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: "
            f"{sorted(table)}. Run families/chronos_bolt/calibrate_fp8_scales.py for this "
            "model config."
        )
    return table[key]


def projection_names(
    raw: dict,
    encoder_projections: tuple[str, ...] = ENCODER_PROJECTIONS,
    decoder_projections: tuple[str, ...] = DECODER_PROJECTIONS,
) -> list[str]:
    """Module names of every quantized projection of this model config."""
    layers = int(raw.get("num_layers", 0))
    decoder_layers = int(raw.get("num_decoder_layers", layers))
    return [
        f"encoder.block.{block}.{stem}" for block in range(layers) for stem in encoder_projections
    ] + [
        f"decoder.block.{block}.{stem}"
        for block in range(decoder_layers)
        for stem in decoder_projections
    ]


def weight_names(name: str) -> list[str]:
    """Checkpoint weights (HF ``[out, in]``) behind one quantized module name."""
    base, last = name.rsplit(".", 1)
    parts = _GROUPS.get(last, (last,))
    return [f"{base}.{part}.weight" for part in parts]


def make_context(weights, activation_scales: dict, names: list[str]) -> ChronosBoltQuantContext:
    """Quantize the weights of ``names`` and pair them with their activation scales."""
    unexpected = sorted(set(activation_scales) - set(names))
    if unexpected:
        raise ValueError(
            f"{ACTIVATION_SCALES_FILENAME} has scales for projections that are not quantized, "
            f"for example {unexpected[0]}; run calibrate_fp8_scales.py for this model config"
        )
    scales: dict[str, _ModuleScales] = {}
    for name in names:
        if name not in activation_scales:
            raise ValueError(
                f"{name} has no activation scale in {ACTIVATION_SCALES_FILENAME}; "
                "run families/chronos_bolt/calibrate_fp8_scales.py"
            )
        input_scale = activation_scales[name]
        if input_scale is None:
            continue  # massive-activation projection, left in fp16 by the calibration
        if not np.isfinite(input_scale) or input_scale <= 0:
            raise ValueError(f"activation scale of {name} must be finite and positive")
        packed_parts = []
        for key in weight_names(name):
            if key not in weights:
                raise ValueError(f"checkpoint has no {key}")
            # The family loader stores T5 projections as [in, out] (activation @ weight).
            matrix = np.asarray(weights[key], dtype=np.float32)
            packed, weight_scale = quantize_fp8_weight(matrix)
            if min(input_scale, weight_scale) < _FP16_MIN_NORMAL:
                raise ValueError(f"FP8 scale of {name} is below the smallest normal fp16 value")
            packed_parts.append(_FP8Weight(packed, weight_scale, matrix.shape[0], matrix.shape[1]))
        scales[name] = _ModuleScales(float(input_scale), tuple(packed_parts))
    if not scales:
        raise RuntimeError("Chronos-Bolt FP8 self-quantization matched no projection")
    return ChronosBoltQuantContext(scales=scales)


def calibrate_chronos_bolt(raw: dict, weights, quantization: str, *, precision: str):
    """Quantize the loaded weights one projection at a time and pair them with their scales.

    A projection with no stored scale, or a stored scale for a projection this model config
    does not quantize, is an error.
    """
    if quantization not in _SUPPORTED:
        raise NotImplementedError(
            f"Chronos-Bolt supports quantization {list(_SUPPORTED)} or none; got {quantization!r}"
        )
    if precision != "fp16":
        raise ValueError(f"Chronos-Bolt FP8 needs precision fp16, got {precision!r}")
    if any(str(key).endswith((".weight_scale", ".input_scale")) for key in weights):
        raise ValueError(
            "the checkpoint is already quantized; FP8 self-quantization needs the original"
        )
    return make_context(weights, load_activation_scales(raw, weights), projection_names(raw))
