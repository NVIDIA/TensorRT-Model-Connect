# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""mm_grounding_dino-owned FP8 self-quantization and TensorRT Q/DQ graph context.

FP8 (``quantization="fp8"``) quantizes the original checkpoint at build time; no FP8
checkpoint exists for MM Grounding DINO and none is stored. Weights are quantized one
projection at a time: ``scale = max(max(abs(weight)) / 448, 2**-24)`` (448 is the largest
finite e4m3 value; the floor keeps an all-zero weight from getting a zero scale), and the
FP8 bytes are fed to the engine as a constant. The activation scale of each projection
input needs real data, so it was calibrated once offline with ``calibrate_fp8_scales.py``
(ModelOpt ``FP8_DEFAULT_CFG``, max calibration) on COCO validation images with text
prompts and is read from ``fp8_activation_scales.json`` under the model config key. Users
do not run calibration. A model config with no table, or a projection with no entry in
the table, is an error. An entry of ``null`` marks an outlier projection (activation scale
above 20 times the median of its kind), which stays in the work precision.

Recipe (the Grounding DINO text-tower recipe, ``families/grounding_dino``): the query,
key, value, attention output, intermediate and output projections of the 12 BERT layers
of the text tower (72 projections). The Swin backbone, the input projections, the fusion
and enhancer encoder, the deformable attention, the decoder, the heads, the text
projection, the embeddings, the layer norms, the attention matmuls and the contrastive
logits stay in the work precision.

Each quantized projection becomes::

    activation -> Quantize -> Dequantize(work dtype) -> MatMul
    FP8 weight -> Dequantize(work dtype) --------------^

q, k and v read the same tensor, so one Quantize/Dequantize pair feeds all three.
The attention here is explicit matmul, softmax, matmul, so no fused attention feeds a
Quantize and the attention output projection can be quantized.
"""

from __future__ import annotations

import json
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
# Smallest weight scale: keeps an all-zero (or nearly zero) weight finite after the division.
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
CALIBRATION_TOOL = "python -m families.mm_grounding_dino.calibrate_fp8_scales"
# A projection whose calibrated scale is above this multiple of the median of its kind
# (same stem in every layer) stays in the work precision.
OUTLIER_RATIO = 20.0
# Smallest normal fp16 value; a smaller Q/DQ scale would lose precision as an fp16 constant.
_FP16_MIN_NORMAL = 2.0**-14

_SUPPORTED = ("fp8",)
TEXT_PREFIX = "model.text_backbone"
LAYER_PROJECTIONS = (
    "attention.self.query",
    "attention.self.key",
    "attention.self.value",
    "attention.output.dense",
    "intermediate.dense",
    "output.dense",
)
_DUAL_GEMM_KNOB = "peep:match_dual_gemm"


@dataclass(frozen=True)
class _FP8Weight:
    """One projection weight stored as raw fp8_e4m3 bytes with one per-tensor scale."""

    packed: np.ndarray  # [out_features, in_features] raw fp8_e4m3 bytes
    weight_scale: float
    out_features: int
    in_features: int


@dataclass(frozen=True)
class _LayerScales:
    """Static activation scale and FP8 weight of one quantized projection."""

    input_scale: float
    weight: _FP8Weight


def _scale_const(network, value: float, dtype, keep_alive: list):
    """One-element constant holding a Q/DQ scale in the Dequantize output type."""
    data = np.asarray([value], dtype=np.float16 if dtype == trt.float16 else np.float32)
    keep_alive.append(data)
    return network.add_constant((1,), trt.Weights(data)).get_output(0)


@dataclass(frozen=True)
class MMGroundingDinoQuantContext:
    """Routes the quantized projections through Q/DQ; others stay unquantized."""

    scales: dict[str, _LayerScales]
    keep_alive: list = field(default_factory=list)
    _inputs: dict = field(default_factory=dict)

    @property
    def has_fp8_weights(self) -> bool:
        """True when any projection is FP8 (selects the FP8 build options)."""
        return bool(self.scales)

    def should_quantize(self, module: str | None) -> bool:
        """True when ``module`` (for example ``model.text_backbone.encoder.layer.0.output.dense``)."""
        return module in self.scales

    def _quantize_input(self, network, activation, input_scale: float):
        """``activation -> Quantize -> Dequantize``, shared by projections of one input."""
        dtype = activation.dtype
        if dtype not in (trt.float16, trt.float32):
            raise ValueError(f"mm_grounding_dino FP8 needs an fp16 or fp32 activation, got {dtype}")
        key = (id(network), id(activation), input_scale)
        cached = self._inputs.get(key)
        if cached is not None:
            return cached[2]
        scale = _scale_const(network, input_scale, dtype, self.keep_alive)
        quant = network.add_quantize(activation, scale, trt.DataType.FP8)
        out = network.add_dequantize(quant.get_output(0), scale, dtype).get_output(0)
        # Keep the activation alive so its id is not reused by another tensor.
        self._inputs[key] = (network, activation, out)
        return out

    def matmul(self, network, activation, module: str):
        """``activation @ weight.T`` of ``module`` as an FP8 GEMM (no bias)."""
        entry = self.scales[module]
        rank = len(tuple(activation.shape))
        dequantized = self._quantize_input(network, activation, entry.input_scale)
        weight = entry.weight
        shape = (1,) * (rank - 2) + (weight.out_features, weight.in_features)
        # trt.Weights holds a raw pointer, so the buffer must outlive the build.
        self.keep_alive.append(weight.packed)
        constant = network.add_constant(
            shape,
            trt.Weights(
                trt.DataType.FP8,
                weight.packed.ctypes.data,
                weight.out_features * weight.in_features,
            ),
        ).get_output(0)
        scale = _scale_const(network, weight.weight_scale, activation.dtype, self.keep_alive)
        dequantized_weight = network.add_dequantize(constant, scale, activation.dtype).get_output(0)
        return network.add_matrix_multiply(
            dequantized,
            trt.MatrixOperation.NONE,
            dequantized_weight,
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)


def configure_fp8_build(trt_config, quant_ctx) -> None:
    """Keep per-layer tactic names in a quantized plan so FP8 lowering can be inspected."""
    if quant_ctx is None:
        return
    trt_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    if quant_ctx.has_fp8_weights and _DUAL_GEMM_KNOB in getattr(trt_config, "all_build_routes", ""):
        # TensorRT's fused dual-GEMM kernel fails to compile with scalar-scale FP8.
        # The route is set only when this TensorRT build lists the knob.
        trt_config.build_route = f"-{_DUAL_GEMM_KNOB}=off"


def scale_key(cfg: dict) -> str:
    """Key of this model's table in the scale file, from the resolved model config."""
    swin, text = cfg["swin"], cfg["text"]
    return (
        f"mm_grounding_dino-p{swin['patch_size']}w{swin['window_size']}"
        f"d{'-'.join(map(str, swin['depths']))}"
        f"-t{text['num_hidden_layers']}h{text['num_attention_heads']}"
        f"-m{cfg['d_model']}e{cfg['encoder_layers']}d{cfg['decoder_layers']}"
        f"-i{cfg['image_size']}-w{cfg['max_text_len']}"
    )


def projections(cfg: dict) -> list[str]:
    """Checkpoint names (without ``.weight``) of every quantized projection."""
    return [
        f"{TEXT_PREFIX}.encoder.layer.{layer}.{stem}"
        for layer in range(cfg["text"]["num_hidden_layers"])
        for stem in LAYER_PROJECTIONS
    ]


def _kind(name: str) -> str:
    """The projection with its layer index removed."""
    return re.sub(r"\.layer\.\d+\.", ".layer.N.", name)


def split_outlier_scales(scales: dict[str, float]) -> dict[str, float | None]:
    """Set to ``None`` every scale above ``OUTLIER_RATIO`` times the median of its kind."""
    kinds: dict[str, list[float]] = {}
    for name, value in scales.items():
        kinds.setdefault(_kind(name), []).append(value)
    medians = {kind: statistics.median(values) for kind, values in kinds.items()}
    return {
        name: (None if value > OUTLIER_RATIO * medians[_kind(name)] else value)
        for name, value in scales.items()
    }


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
            f"mm_grounding_dino FP8 build requires {path}, which was not found"
        ) from error
    key = scale_key(cfg)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: "
            f"{sorted(table)}. Run `{CALIBRATION_TOOL}` for this model config."
        )
    return table[key]


def reject_quantized_checkpoint(weights: dict) -> None:
    """Raise when the checkpoint already carries quantization scales."""
    if any(str(key).endswith((".weight_scale", ".input_scale")) for key in weights):
        raise ValueError(
            "the checkpoint is already quantized; FP8 self-quantization needs the original"
        )


def calibrate_mm_grounding_dino(
    weights: dict, cfg: dict, quantization: str, *, precision: str = "fp16"
) -> MMGroundingDinoQuantContext:
    """Quantize the checkpoint one projection at a time and pair it with the stored scales."""
    if quantization not in _SUPPORTED:
        raise NotImplementedError(
            f"mm_grounding_dino supports quantization {list(_SUPPORTED)} or none; "
            f"got {quantization!r}"
        )
    reject_quantized_checkpoint(weights)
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
        input_scale = activation_scales[name]
        if input_scale is None:
            continue  # outlier projection, stays unquantized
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
        raise RuntimeError("mm_grounding_dino FP8 self-quantization matched no projection")
    return MMGroundingDinoQuantContext(scales=scales)
