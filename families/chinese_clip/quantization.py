# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Chinese-CLIP-owned FP8 self-quantization and TensorRT Q/DQ graph context.

FP8 (``quantization="fp8"``) quantizes the original checkpoint at build time; no FP8
checkpoint exists for Chinese-CLIP and none is stored. Weights are quantized one
projection at a time: ``scale = max(max(abs(weight)) / 448, 2**-24)`` (448 is the largest
finite e4m3 value; the floor keeps an all-zero weight from getting a zero scale), and the
FP8 bytes are fed to the engine as a constant. The activation scale of each projection
input needs real data, so it was calibrated once offline with ``calibrate_fp8_scales.py``
(ModelOpt ``FP8_DEFAULT_CFG``, max calibration) and is read from
``fp8_activation_scales.json`` under the model config key. Users do not run calibration.

Recipe: the encoder projections of both towers except their first and last layer. Image
tower: q/k/v/out_proj, fc1 and fc2. Text tower (BERT): query/key/value,
``attention.output.dense``, ``intermediate.dense`` and ``output.dense``. The first and
last layer of each tower stay in the work precision: quantizing all layers lost 1.4
points of ImageNet zero-shot top-1 against the original model, without them the loss is
0.2 point (the PR has the measurements). The patch convolution, the embeddings, the layer
norms, the attention matmuls, the activations and the two final projections stay in the
engine work precision as well.
A projection whose calibrated input scale is more than 20x the median of its kind in its
tower is an outlier: the table stores ``null`` for it and it stays unquantized. A
projection with no entry in the table, or a table whose projections do not match the
checkpoint, is an error: there is no silent unquantized fallback.

Each quantized projection becomes::

    activation -> Quantize -> Dequantize(work dtype) -> MatMul
    FP8 weight -> Dequantize(work dtype) --------------^

so in an fp16 engine the FP8 GEMM writes fp16 and the bias add fuses into its epilogue.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import ml_dtypes
import numpy as np
import tensorrt as trt

from . import graph

FP8_E4M3_MAX = 448.0
# Smallest weight scale: keeps an all-zero (or nearly zero) weight finite after the division.
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
CALIBRATION_TOOL = "python -m families.chinese_clip.calibrate_fp8_scales"
# A projection input scale above this multiple of the median of its kind is an outlier.
OUTLIER_RATIO = 20.0
# Smallest normal fp16 value; a smaller Q/DQ scale would lose precision as an fp16 constant.
_FP16_MIN_NORMAL = 2.0**-14

_SUPPORTED = ("fp8",)
VISION_PREFIX = "vision_model.encoder.layers"
TEXT_PREFIX = "text_model.encoder.layer"
VISION_PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.out_proj",
    "mlp.fc1",
    "mlp.fc2",
)
TEXT_PROJECTIONS = (
    "attention.self.query",
    "attention.self.key",
    "attention.self.value",
    "attention.output.dense",
    "intermediate.dense",
    "output.dense",
)
# (tower key in the resolved config, checkpoint prefix, projection stems)
TOWERS = (
    ("vision", VISION_PREFIX, VISION_PROJECTIONS),
    ("text", TEXT_PREFIX, TEXT_PROJECTIONS),
)


@dataclass(frozen=True)
class _FP8Weight:
    """One projection weight stored as raw fp8_e4m3 bytes with one per-tensor scale."""

    packed: np.ndarray  # [out_features, in_features] raw fp8_e4m3 bytes
    weight_scale: float
    out_features: int
    in_features: int


@dataclass(frozen=True)
class _LayerScales:
    """Activation scale and the packed weight of one quantized projection."""

    input_scale: float
    weight: _FP8Weight


def _scale_const(network, value: float, dtype: trt.DataType):
    """One-element constant holding a Q/DQ scale in the Dequantize output type."""
    np_dtype = np.float16 if dtype == trt.float16 else np.float32
    return graph.add_constant(network, (1,), np.asarray([value]), dtype=np_dtype)


def _wrap_fp8_matmul(network, activation, scales: _LayerScales, *, keep_alive: list):
    """Add ``activation @ weight.T`` with an FP8 weight and a static FP8 activation scale.

    The Dequantize layers and the matmul use the type of ``activation`` (fp16 or fp32), so
    the matmul output has the same type and no cast is added.
    """
    dtype = activation.dtype
    if dtype not in (trt.float16, trt.float32):
        raise ValueError(f"Chinese-CLIP FP8 supports fp16 or fp32 activations, got {dtype}")
    w = scales.weight
    n, k = w.out_features, w.in_features

    # trt.Weights holds a raw pointer, so the buffer must outlive the build.
    keep_alive.append(w.packed)
    w_fp8 = trt.Weights(trt.DataType.FP8, w.packed.ctypes.data, n * k)
    w_const = network.add_constant((n, k), w_fp8).get_output(0)
    w_dequant = network.add_dequantize(w_const, _scale_const(network, w.weight_scale, dtype), dtype)

    act_scale = _scale_const(network, scales.input_scale, dtype)
    a_quant = network.add_quantize(activation, act_scale, trt.DataType.FP8)
    a_dequant = network.add_dequantize(a_quant.get_output(0), act_scale, dtype)

    return network.add_matrix_multiply(
        a_dequant.get_output(0),
        trt.MatrixOperation.NONE,
        w_dequant.get_output(0),
        trt.MatrixOperation.TRANSPOSE,
    ).get_output(0)


@dataclass(frozen=True)
class ChineseClipQuantContext:
    """Routes the quantized projections through Q/DQ; others stay unquantized."""

    scales: dict[str, _LayerScales]
    keep_alive: list = None  # type: ignore[assignment]

    @property
    def has_fp8_weights(self) -> bool:
        """True when any projection is FP8 (selects the FP8 build options)."""
        return bool(self.scales)

    def __post_init__(self):
        """Create the list that keeps weight buffers alive during the build."""
        if self.keep_alive is None:
            object.__setattr__(self, "keep_alive", [])

    def should_quantize(self, name: str) -> bool:
        """True when ``name`` (for example ``text_model.encoder.layer.3.output.dense``) is FP8."""
        return name in self.scales

    def matmul(self, name: str) -> Any:
        """The FP8 matmul callable for ``name`` (``(network, input) -> output``), or None."""
        entry = self.scales.get(name)
        if entry is None:
            return None

        def run(network, activation):
            return _wrap_fp8_matmul(network, activation, entry, keep_alive=self.keep_alive)

        return run


def scale_key(cfg: dict) -> str:
    """Key of this model's entry in the activation-scale file, from the resolved config."""
    vision, text = cfg["vision"], cfg["text"]
    return (
        f"chinese_clip-v{vision['hidden_size']}x{vision['num_layers']}"
        f"m{vision['intermediate_size']}p{vision['patch_size']}i{vision['image_size']}"
        f"-t{text['hidden_size']}x{text['num_layers']}m{text['intermediate_size']}"
        f"v{text['vocab_size']}"
    )


def quantize_fp8_weight(weight_fp32: np.ndarray) -> tuple[np.ndarray, float]:
    """Quantize one weight to FP8 e4m3 with a single scalar scale.

    Returns the raw fp8 bytes and ``scale = max(max(abs(weight)) / 448, 2**-24)``; the
    same scale is the dequantize scale in the engine.
    """
    amax = float(np.abs(weight_fp32).max())
    if not np.isfinite(amax):
        raise ValueError("weight tensor has a non-finite amax")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = np.clip(weight_fp32 / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    return np.ascontiguousarray(packed), scale


def load_activation_scales(cfg: dict) -> dict[str, float | None]:
    """Return the committed activation scales for this model config, or raise when none exist."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(
            f"Chinese-CLIP FP8 build requires {path}, which was not found"
        ) from error
    key = scale_key(cfg)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: "
            f"{sorted(table)}. Run `{CALIBRATION_TOOL}` for this model config."
        )
    return table[key]


def projections(cfg: dict) -> list[str]:
    """Checkpoint names (without the ``.weight`` suffix) of every quantizable projection."""
    names = []
    for key, prefix, stems in TOWERS:
        for layer in range(cfg[key]["num_layers"]):
            names.extend(f"{prefix}.{layer}.{stem}" for stem in stems)
    return names


def quantized_projections(cfg: dict) -> list[str]:
    """The projections the recipe quantizes: all but the first and last layer of each tower."""
    names = []
    for key, prefix, stems in TOWERS:
        for layer in range(1, cfg[key]["num_layers"] - 1):
            names.extend(f"{prefix}.{layer}.{stem}" for stem in stems)
    return names


def calibrate_chinese_clip(
    weights: dict,
    cfg: dict,
    quantization: str,
    *,
    precision: str = "fp16",
) -> ChineseClipQuantContext:
    """Quantize the checkpoint one projection at a time and pair it with the stored scales."""
    if quantization not in _SUPPORTED:
        raise NotImplementedError(
            f"Chinese-CLIP supports quantization {list(_SUPPORTED)} or none; got {quantization!r}"
        )
    activation_scales = load_activation_scales(cfg)
    names = projections(cfg)
    missing = sorted(set(names) - set(activation_scales))
    unused = sorted(set(activation_scales) - set(names))
    if missing or unused:
        raise ValueError(
            f"FP8 scale table {scale_key(cfg)!r} does not match the model: "
            f"{len(missing)} projections without an entry (first: {missing[:3]}), "
            f"{len(unused)} entries without a projection (first: {unused[:3]}). "
            f"Re-run `{CALIBRATION_TOOL}` for this model config."
        )
    scales: dict[str, _LayerScales] = {}
    for name in names:
        if f"{name}.weight_scale" in weights or f"{name}.input_scale" in weights:
            raise ValueError(
                f"{name} is already quantized; fp8 self-quantization needs the original checkpoint"
            )
    for name in quantized_projections(cfg):
        input_scale = activation_scales[name]
        if input_scale is None:
            continue  # outlier projection: stays unquantized
        if not np.isfinite(input_scale) or input_scale <= 0:
            raise ValueError(f"{name}: activation scale {input_scale!r} is not finite and positive")
        if precision == "fp16" and input_scale < _FP16_MIN_NORMAL:
            raise ValueError(
                f"{name}: activation scale {input_scale:g} is below the smallest normal fp16 "
                "value and cannot be an fp16 Q/DQ scale"
            )
        key = f"{name}.weight"
        if key not in weights:
            raise ValueError(f"checkpoint has no {key}")
        weight = np.asarray(weights[key], dtype=np.float32)
        packed, weight_scale = quantize_fp8_weight(weight)
        out_features, in_features = weight.shape
        scales[name] = _LayerScales(
            float(input_scale), _FP8Weight(packed, weight_scale, out_features, in_features)
        )
    if not scales:
        raise RuntimeError("Chinese-CLIP FP8 self-quantization matched no projection")
    return ChineseClipQuantContext(scales=scales)
