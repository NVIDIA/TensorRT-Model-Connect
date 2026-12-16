# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""deformable_detr-owned FP8 self-quantization and TensorRT Q/DQ graph context.

FP8 (``quantization="fp8"``) quantizes the original checkpoint at build time, because no FP8
checkpoint exists for Deformable DETR. Weights are quantized one projection at a time:
``scale = max(abs(weight)) / 448`` (448 is the largest finite e4m3 value), and the FP8 bytes
are fed to the engine as a constant. FP8 weights are never stored. The activation scale of
each projection input needs real data, so it was calibrated once offline with
``calibrate_fp8_scales.py`` (ModelOpt ``FP8_DEFAULT_CFG``, max calibration, COCO validation
images) and is read from ``fp8_activation_scales.json``. Users do not run calibration.

Each quantized projection becomes::

    activation -> Quantize -> Dequantize(fp16) -> MatMul(transpose B) -> + bias
    FP8 weight [out, in] -> Dequantize(fp16) ----^

Recipe: see ``RECIPE_GROUPS``. The file holds a scale for every linear that could be
quantized (``CANDIDATE_GROUPS``), so a recipe change needs no new calibration; the build
quantizes only the recipe groups. Everything else stays in fp16 on purpose: the backbone
convolutions and the input projections (no FP8 convolution path in this family), the
position embeddings, the layer norms, the grid sample and the softmaxes.

A projection whose calibrated input scale is more than 20 times the median of the same
kind in the other layers has a massive activation: its entry is ``null`` and it stays in
fp16 on purpose. A projection missing from the file is an error.
"""

from __future__ import annotations

import json
import re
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

# Every linear that can be quantized, by group. Module names are the builder names (see
# ``checkpoint.canonical_name``); ``{}`` is the layer index.
CANDIDATE_GROUPS: dict[str, tuple[str, ...]] = {
    "enc_value_proj": (r"model\.encoder\.layers\.\d+\.self_attn\.value_proj",),
    "enc_output_proj": (r"model\.encoder\.layers\.\d+\.self_attn\.output_proj",),
    "enc_sampling_offsets": (r"model\.encoder\.layers\.\d+\.self_attn\.sampling_offsets",),
    "enc_attention_weights": (r"model\.encoder\.layers\.\d+\.self_attn\.attention_weights",),
    "enc_ffn": (r"model\.encoder\.layers\.\d+\.mlp\.fc[12]",),
    "dec_self_attn": (r"model\.decoder\.layers\.\d+\.self_attn\.(?:q|k|v|o)_proj",),
    "dec_cross_value_proj": (r"model\.decoder\.layers\.\d+\.encoder_attn\.value_proj",),
    "dec_cross_output_proj": (r"model\.decoder\.layers\.\d+\.encoder_attn\.output_proj",),
    "dec_cross_sampling_offsets": (r"model\.decoder\.layers\.\d+\.encoder_attn\.sampling_offsets",),
    "dec_cross_attention_weights": (
        r"model\.decoder\.layers\.\d+\.encoder_attn\.attention_weights",
    ),
    "dec_ffn": (r"model\.decoder\.layers\.\d+\.mlp\.fc[12]",),
    "head_class": (r"class_embed\.0",),
    "head_box": (r"bbox_embed\.0\.layers\.\d+",),
}
# The groups the build quantizes. Set from the measured quality and speed (see the PR body).
RECIPE_GROUPS: tuple[str, ...] = (
    "enc_value_proj",
    "enc_output_proj",
    "enc_ffn",
    "dec_self_attn",
    "dec_cross_value_proj",
    "dec_cross_output_proj",
    "dec_ffn",
)

_GROUP_PATTERNS = {
    group: re.compile("^(?:" + "|".join(patterns) + ")$")
    for group, patterns in CANDIDATE_GROUPS.items()
}


def group_of(module: str) -> str | None:
    """Group of a linear module name, or None when it is not a quantization candidate."""
    for group, pattern in _GROUP_PATTERNS.items():
        if pattern.match(module):
            return group
    return None


def candidate_names(cfg: dict) -> list[str]:
    """Builder names of every candidate linear of this model config."""
    names = []
    for layer in range(cfg["encoder_layers"]):
        base = f"model.encoder.layers.{layer}"
        names += [
            f"{base}.self_attn.{stem}"
            for stem in ("value_proj", "output_proj", "sampling_offsets", "attention_weights")
        ]
        names += [f"{base}.mlp.fc1", f"{base}.mlp.fc2"]
    for layer in range(cfg["decoder_layers"]):
        base = f"model.decoder.layers.{layer}"
        names += [f"{base}.self_attn.{stem}" for stem in ("q_proj", "k_proj", "v_proj", "o_proj")]
        names += [
            f"{base}.encoder_attn.{stem}"
            for stem in ("value_proj", "output_proj", "sampling_offsets", "attention_weights")
        ]
        names += [f"{base}.mlp.fc1", f"{base}.mlp.fc2"]
    names += ["class_embed.0"]
    names += [f"bbox_embed.0.layers.{index}" for index in range(cfg["box_head_layers"])]
    return names


@dataclass(frozen=True)
class _FP8Weight:
    """One projection weight stored as raw fp8_e4m3 bytes with one per-tensor scale."""

    packed: np.ndarray  # [out_features, in_features] raw fp8_e4m3 bytes
    weight_scale: float
    out_features: int
    in_features: int


@dataclass(frozen=True)
class _LayerScales:
    """Static activation scale and the FP8 weight of one projection."""

    input_scale: float
    weight: _FP8Weight


def _scale_const(network, value: float):
    """One-element fp16 constant holding a Q/DQ scale (the Dequantize output type)."""
    data = np.asarray([value], dtype=np.float16)
    return network.add_constant((1,), trt.Weights(data)).get_output(0)


def _quantize_dequantize(network, activation, input_scale: float):
    """``activation -> Quantize -> Dequantize`` with the static per-tensor scale."""
    if activation.dtype != trt.float16:
        raise ValueError(f"deformable_detr FP8 needs an fp16 activation, got {activation.dtype}")
    act_scale = _scale_const(network, input_scale)
    quant = network.add_quantize(activation, act_scale, trt.DataType.FP8)
    return network.add_dequantize(quant.get_output(0), act_scale, trt.float16).get_output(0)


@dataclass(frozen=True)
class DeformableDetrQuantContext:
    """Routes the quantized projections through Q/DQ; others stay unquantized."""

    scales: dict[str, _LayerScales]
    keep_alive: list = None  # type: ignore[assignment]

    def __post_init__(self):
        """Create the list that keeps weight buffers alive during the build."""
        if self.keep_alive is None:
            object.__setattr__(self, "keep_alive", [])

    def should_quantize(self, module: str) -> bool:
        """True when ``module`` (for example ``model.encoder.layers.3.mlp.fc1``) runs as FP8."""
        return module in self.scales

    def matmul(self, network, activation, module: str):
        """``activation @ weight.T`` of ``module`` with an FP8 weight and fp16 Dequantize."""
        entry = self.scales[module]
        weight = entry.weight
        dequantized = _quantize_dequantize(network, activation, entry.input_scale)
        rank = len(tuple(dequantized.shape))
        shape = (1,) * max(0, rank - 2) + (weight.out_features, weight.in_features)
        # trt.Weights holds a raw pointer, so the buffer must outlive the build.
        self.keep_alive.append(weight.packed)
        w_fp8 = trt.Weights(
            trt.DataType.FP8, weight.packed.ctypes.data, weight.out_features * weight.in_features
        )
        w_const = network.add_constant(shape, w_fp8).get_output(0)
        w_dequant = network.add_dequantize(
            w_const, _scale_const(network, weight.weight_scale), trt.float16
        )
        return network.add_matrix_multiply(
            dequantized,
            trt.MatrixOperation.NONE,
            w_dequant.get_output(0),
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)


def configure_fp8_build(trt_config, quant_ctx) -> None:
    """Keep per-layer tactic names in a quantized plan so FP8 lowering can be inspected."""
    if quant_ctx is None:
        return
    trt_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED


def _abs_sum(array) -> float:
    return float(np.abs(np.asarray(array, dtype=np.float32)).sum(dtype=np.float64))


def scale_key(cfg: dict, weights) -> str:
    """Key of this model's entry in the activation-scale file.

    The key holds every config value that changes the activation ranges. Checkpoints of the
    same architecture differ in training, so it also holds the numeric weight sums (sum of
    absolute values, 5 significant digits) of the first encoder ``fc1`` and the class head.
    """
    return (
        f"deformable_detr-d{cfg['d_model']}-e{cfg['encoder_layers']}-d{cfg['decoder_layers']}"
        f"-h{cfg['encoder_attention_heads']}-p{cfg['encoder_n_points']}"
        f"-l{cfg['num_feature_levels']}-q{cfg['num_queries']}-c{cfg['num_labels']}"
        f"-w{_abs_sum(weights['model.encoder.layers.0.mlp.fc1.weight']):.4e}"
        f"-{_abs_sum(weights['class_embed.0.weight']):.4e}"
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


def load_activation_scales(cfg: dict, weights) -> dict[str, float | None]:
    """Return the committed activation scales for this model config, or raise when none exist.

    An entry of ``None`` marks a projection the calibration left unquantized on purpose.
    """
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(
            f"deformable_detr FP8 build requires {path}, which was not found"
        ) from error
    key = scale_key(cfg, weights)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: "
            f"{sorted(table)}. Run calibrate_fp8_scales.py for this model config."
        )
    return table[key]


def calibrate_deformable_detr(
    cfg: dict, weights, quantization: str, *, precision: str, groups=None
):
    """Quantize the loaded weights (``[out, in]`` layout) one projection at a time.

    ``groups`` defaults to ``RECIPE_GROUPS``. Pairs each projection with its stored
    activation scale. A projection with no stored scale, or a stored scale for a module this
    model config does not have, is an error.
    """
    if quantization not in _SUPPORTED:
        raise NotImplementedError(
            f"deformable_detr supports quantization {list(_SUPPORTED)} or none; "
            f"got {quantization!r}"
        )
    if precision != "fp16":
        raise ValueError(f"deformable_detr FP8 needs precision fp16, got {precision!r}")
    if any(str(key).endswith((".weight_scale", ".input_scale")) for key in weights):
        raise ValueError(
            "the checkpoint is already quantized; FP8 self-quantization needs the original"
        )
    groups = tuple(RECIPE_GROUPS if groups is None else groups)
    unknown = sorted(set(groups) - set(CANDIDATE_GROUPS))
    if unknown:
        raise ValueError(f"unknown deformable_detr quantization groups: {unknown}")
    activation_scales = load_activation_scales(cfg, weights)

    names = candidate_names(cfg)
    unexpected = sorted(set(activation_scales) - set(names))
    if unexpected:
        raise ValueError(
            f"{ACTIVATION_SCALES_FILENAME} has scales for modules this model config does not "
            f"have, for example {unexpected[0]}; run calibrate_fp8_scales.py for this model config"
        )
    scales: dict[str, _LayerScales] = {}
    for name in names:
        if group_of(name) not in groups:
            continue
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
        key = f"{name}.weight"
        if key not in weights:
            raise ValueError(f"checkpoint has no {key}")
        matrix = np.asarray(weights[key], dtype=np.float32)
        packed, weight_scale = quantize_fp8_weight(matrix)
        if min(input_scale, weight_scale) < _FP16_MIN_NORMAL:
            raise ValueError(f"FP8 scale of {name} is below the smallest normal fp16 value")
        scales[name] = _LayerScales(
            float(input_scale),
            _FP8Weight(packed, weight_scale, matrix.shape[0], matrix.shape[1]),
        )
    if not scales:
        raise RuntimeError(
            "deformable_detr FP8 self-quantization matched no projection in the checkpoint"
        )
    return DeformableDetrQuantContext(scales=scales)
