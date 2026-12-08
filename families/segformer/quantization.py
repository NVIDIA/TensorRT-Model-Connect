# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""segformer-owned FP8 self-quantization and TensorRT Q/DQ graph context.

FP8 (``quantization="fp8"``) quantizes the original checkpoint at build time, because no
FP8 checkpoint exists for SegFormer. Weights are quantized one projection at a time:
``scale = max(abs(weight)) / 448`` (448 is the largest finite e4m3 value), and the FP8 bytes
are fed to the engine as a constant. FP8 weights are never stored. The activation scale of
each projection input needs real data, so it was calibrated once offline with
``calibrate_fp8_scales.py`` (ModelOpt ``FP8_DEFAULT_CFG``, max calibration, ADE20K validation
images) and is read from ``fp8_activation_scales.json``. Users do not run calibration.

Each quantized projection becomes::

    activation -> Quantize -> Dequantize(fp16) -> MatMul
    FP8 weight -> Dequantize(fp16) -----------------^

Quantized per encoder block (recipe: the linears of the transformer blocks except the
attention output projection): the query projection (``attn.q``), the key and value
projections (``attn.kv``: both read the same reduced sequence and share one input scale, each
keeps its own weight scale) and the two Mix-FFN projections (``mlp.fc1``, ``mlp.fc2``).
The attention output projection (``attn.o``) stays in fp16: TensorRT 11.4 cannot compile an
FP8 Quantize right after the fused attention (the Quantize is moved into the attention and
an fp8 operand reaches the softmax, which has no implementation). It builds again if a newer
TensorRT release fixes this; retest it then. The convolutions (overlap patch embedding,
sequence reduction, depthwise 3x3), the layer norms, the attention itself and the fp32
decode head stay unquantized.

A projection whose calibrated input scale is more than 20 times the median of the same
projection in the other blocks has a massive activation: its entry in the
scale file is ``null`` and it stays in fp16 on purpose. A projection missing from the file
is an error.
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

_SUPPORTED = ("fp8",)
# Quantized modules of one block. key and value read the same tensor and share one scale.
PROJECTIONS = ("attn.q", "attn.kv", "mlp.fc1", "mlp.fc2")
# Weight keys of each module in the loaded weight dict (``[in, out]`` layout).
_WEIGHT_KEYS = {
    "attn.q": ("attn.q.weight",),
    "attn.kv": ("attn.k.weight", "attn.v.weight"),
    "mlp.fc1": ("mlp.fc1.weight",),
    "mlp.fc2": ("mlp.fc2.weight",),
}


@dataclass(frozen=True)
class _FP8Weight:
    """One projection weight stored as raw fp8_e4m3 bytes with one per-tensor scale."""

    packed: np.ndarray  # [in_features, out_features] raw fp8_e4m3 bytes
    weight_scale: float
    in_features: int
    out_features: int


@dataclass(frozen=True)
class _LayerScales:
    """Static activation scale and the FP8 weights (key, value for ``attn.kv``) of a module."""

    input_scale: float
    weights: tuple[_FP8Weight, ...]


def _scale_const(network, value: float):
    """One-element fp16 constant holding a Q/DQ scale (the Dequantize output type)."""
    data = np.asarray([value], dtype=np.float16)
    return network.add_constant((1,), trt.Weights(data)).get_output(0)


def _quantize_dequantize(network, activation, input_scale: float):
    """``activation -> Quantize -> Dequantize`` with the static per-tensor scale."""
    if activation.dtype != trt.float16:
        raise ValueError(f"segformer FP8 needs an fp16 activation, got {activation.dtype}")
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
class SegformerQuantContext:
    """Routes the quantized projections through Q/DQ; others stay unquantized."""

    scales: dict[str, _LayerScales]
    keep_alive: list = None  # type: ignore[assignment]

    def __post_init__(self):
        """Create the list that keeps weight buffers alive during the build."""
        if self.keep_alive is None:
            object.__setattr__(self, "keep_alive", [])

    def should_quantize(self, module: str) -> bool:
        """True when ``module`` (for example ``stage1.block0.mlp.fc1``) runs as an FP8 GEMM."""
        return module in self.scales

    def quantize_input(self, network, activation, module: str):
        """The Quantize/Dequantize pair on the input of ``module``."""
        return _quantize_dequantize(network, activation, self.scales[module].input_scale)

    def matmul(self, network, dequantized_activation, module: str, part: int = 0):
        """``activation @ weight`` for weight number ``part`` of ``module`` (0 for single weights)."""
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


def _abs_sum(array) -> float:
    return float(np.abs(np.asarray(array, dtype=np.float32)).sum(dtype=np.float64))


def scale_key(raw: dict, weights) -> str:
    """Key of this model's entry in the activation-scale file.

    The key holds every config value that changes the activation ranges (depths, hidden
    sizes, heads, reduction ratios, input size). Checkpoints of the same architecture differ
    in training, so the key also holds the numeric weight sums (sum of absolute values, 5
    significant digits) of the first patch embedding and of the first block's query.
    """

    def join(values) -> str:
        return "-".join(str(int(v)) for v in values)

    return (
        f"segformer-d{join(raw.get('depths', [2, 2, 2, 2]))}"
        f"-h{join(raw.get('hidden_sizes', [32, 64, 160, 256]))}"
        f"-n{join(raw.get('num_attention_heads', [1, 2, 5, 8]))}"
        f"-r{join(raw.get('sr_ratios', [8, 4, 2, 1]))}"
        f"-s{int(raw.get('_resolved_image_size', 512))}"
        f"-w{_abs_sum(weights['stage0.patch_embed.proj.weight']):.4e}"
        f"-{_abs_sum(weights['stage0.block0.attn.q.weight']):.4e}"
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
        raise RuntimeError(f"segformer FP8 build requires {path}, which was not found") from error
    key = scale_key(raw, weights)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: "
            f"{sorted(table)}. Run calibrate_fp8_scales.py for this model config."
        )
    return table[key]


def projection_names(raw: dict) -> list[str]:
    """Weight-dict names of every quantizable projection of this model config."""
    return [
        f"stage{stage}.block{block}.{stem}"
        for stage, depth in enumerate(raw.get("depths", [2, 2, 2, 2]))
        for block in range(depth)
        for stem in PROJECTIONS
    ]


def calibrate_segformer(raw: dict, weights, quantization: str, *, precision: str):
    """Quantize the loaded weights (``[in, out]`` layout) one projection at a time.

    Pairs each with its stored activation scale. A projection with no stored scale, or a
    stored scale for a projection this model config does not quantize, is an error.
    """
    if quantization not in _SUPPORTED:
        raise NotImplementedError(
            f"segformer supports quantization {list(_SUPPORTED)} or none; got {quantization!r}"
        )
    if precision != "fp16":
        raise ValueError(f"segformer FP8 needs precision fp16, got {precision!r}")
    if any(str(key).endswith((".weight_scale", ".input_scale")) for key in weights):
        raise ValueError(
            "the checkpoint is already quantized; FP8 self-quantization needs the original"
        )
    activation_scales = load_activation_scales(raw, weights)

    names = projection_names(raw)
    unexpected = sorted(set(activation_scales) - set(names))
    if unexpected:
        raise ValueError(
            f"{ACTIVATION_SCALES_FILENAME} has scales for projections that are not quantized, "
            f"for example {unexpected[0]}; run calibrate_fp8_scales.py for this model config"
        )
    scales: dict[str, _LayerScales] = {}
    for name in names:
        if name not in activation_scales:
            raise ValueError(
                f"{name} has no activation scale in {ACTIVATION_SCALES_FILENAME}; "
                "run calibrate_fp8_scales.py"
            )
        input_scale = activation_scales[name]
        if input_scale is None:
            continue  # massive-activation projection, left in fp16 by the calibration
        if not np.isfinite(input_scale) or input_scale <= 0:
            raise ValueError(f"activation scale of {name} must be finite and positive")
        stem = name.split(".", 2)[2]
        parts = []
        for weight_key in _WEIGHT_KEYS[stem]:
            key = f"{name.rsplit('.', 2)[0]}.{weight_key}"
            if key not in weights:
                raise ValueError(f"checkpoint has no {key}")
            matrix = np.asarray(weights[key], dtype=np.float32)
            packed, weight_scale = quantize_fp8_weight(matrix)
            if min(input_scale, weight_scale) < _FP16_MIN_NORMAL:
                raise ValueError(f"FP8 scale of {name} is below the smallest normal fp16 value")
            parts.append(_FP8Weight(packed, weight_scale, matrix.shape[0], matrix.shape[1]))
        scales[name] = _LayerScales(float(input_scale), tuple(parts))
    if not scales:
        raise RuntimeError(
            "segformer FP8 self-quantization matched no projection in the checkpoint"
        )
    return SegformerQuantContext(scales=scales)
