# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PE audiovisual FP8 self-quantization and the TensorRT Q/DQ projections.

FP8 (``quantization="fp8"``) quantizes the original checkpoint at build time; no FP8
checkpoint of PE-AV exists and none is stored. Each projection weight gets one scale,
``max(max(abs(weight)) / 448, 2**-24)`` (448 is the largest finite e4m3 value; the floor
keeps an all-zero weight finite), and its FP8 bytes become an engine constant. The input
scale of each projection was calibrated once offline with ``calibrate_fp8_scales.py``
(ModelOpt ``FP8_DEFAULT_CFG``, max calibration, real audio and images) and is read from
``fp8_activation_scales.json`` under the model config key. Users do not run calibration.

Recipe: every projection of the four media engines: the query, key, value, output, gate,
up and down projections of the audio (28 layers), video (4 layers) and fusion (6 layers)
transformers, and the qkv, output, fc1 and fc2 projections of the 24 vision blocks. The
text engine stays in the work precision: its MLP output projections have input scales up
to 150 times the median of their kind, and FP8 text has a 7% relative error even with
those kept FP16. The DAC frontend,
the patch embedders, the norms, the attention matmuls, the pooling and the heads stay in
the work precision too. A projection whose calibrated input scale is above 20x the median
of its kind is an outlier: the table stores ``null`` for it and it stays unquantized (none
is, for the published checkpoint). A projection with no entry, or a table that does not
match the checkpoint, is an error: there is no silent unquantized fallback.

Each quantized projection becomes::

    activation -> Quantize -> Dequantize(fp16) -> MatMul (-> + bias)
    FP8 weight -> Dequantize(fp16) -------------^
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
# Smallest weight scale: keeps an all-zero (or nearly zero) weight finite after the division.
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
CALIBRATION_TOOL = "python -m families.pe_audio_video.calibrate_fp8_scales"
# A projection input scale above this multiple of the median of its kind is an outlier.
OUTLIER_RATIO = 20.0
# Smallest normal fp16 value; a smaller Q/DQ scale would lose precision as an fp16 constant.
_FP16_MIN_NORMAL = 2.0**-14
TRANSFORMER_PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
VISION_PROJECTIONS = ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2")
# Layer-list prefix of each quantized stack (checkpoint names) and its projections.
AUDIO_PREFIX = "audio_model.audio_encoder.layers"
VISION_PREFIX = "video_model.video_encoder.embedder.vision_model.timm_model.blocks"
VIDEO_PREFIX = "video_model.video_encoder.layers"
FUSION_PREFIX = "audio_video_encoder.layers"
STACKS = (
    (AUDIO_PREFIX, TRANSFORMER_PROJECTIONS),
    (VISION_PREFIX, VISION_PROJECTIONS),
    (VIDEO_PREFIX, TRANSFORMER_PROJECTIONS),
    (FUSION_PREFIX, TRANSFORMER_PROJECTIONS),
)
# Blocks of the published ``vit_pe_core_large_patch14_336`` vision encoder.
VISION_BLOCKS = {"vit_pe_core_large_patch14_336": 24}


@dataclass(frozen=True)
class FP8Projection:
    """One projection: raw fp8_e4m3 weight bytes ``[out, in]``, their scale, the input scale."""

    packed: np.ndarray
    weight_scale: float
    input_scale: float


@dataclass(frozen=True)
class QuantContext:
    """Routes the quantized projections through Q/DQ; the others stay unquantized."""

    projections: dict[str, FP8Projection]
    keep_alive: list = field(default_factory=list)

    def strip(self, prefix: str) -> QuantContext:
        """The projections under ``prefix``, named without it (for a sub-graph's names)."""
        return QuantContext(
            {k[len(prefix) :]: v for k, v in self.projections.items() if k.startswith(prefix)},
            self.keep_alive,
        )

    def matmul(self, network, activation, name):
        """``activation @ weight.T`` with FP8 operands for ``name``, or None if unquantized.

        The Dequantize layers use the activation type, so the product keeps that type.
        """
        entry = self.projections.get(name)
        if entry is None:
            return None
        dtype = activation.dtype
        if dtype != trt.float16:
            raise ValueError(f"pe_audio_video FP8 projections need FP16 activations, got {dtype}")
        out_features, in_features = entry.packed.shape
        # trt.Weights holds a raw pointer, so the buffers must outlive the build.
        self.keep_alive.append(entry.packed)
        weight = network.add_constant(
            (1,) * (len(activation.shape) - 2) + (out_features, in_features),
            trt.Weights(trt.DataType.FP8, entry.packed.ctypes.data, entry.packed.size),
        ).get_output(0)
        weight = network.add_dequantize(
            weight, self._scale(network, entry.weight_scale), dtype
        ).get_output(0)
        scale = self._scale(network, entry.input_scale)
        quantized = network.add_quantize(activation, scale, trt.DataType.FP8).get_output(0)
        activation = network.add_dequantize(quantized, scale, dtype).get_output(0)
        return network.add_matrix_multiply(
            activation, trt.MatrixOperation.NONE, weight, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)

    def _scale(self, network, value):
        array = np.asarray([value], dtype=np.float16)
        self.keep_alive.append(array)
        return network.add_constant((1,), array).get_output(0)


def _layers(config: dict) -> dict[str, int]:
    """Layer count of each quantized stack."""
    av = config["audio_video_config"]
    vision = av["video_config"]["vision_config"]
    if vision["architecture"] not in VISION_BLOCKS:
        raise NotImplementedError(
            f"pe_audio_video FP8 has no recipe for vision {vision['architecture']!r}"
        )
    model_args = vision.get("model_args") or {}
    return {
        AUDIO_PREFIX: int(av["audio_config"]["num_hidden_layers"]),
        VISION_PREFIX: int(model_args.get("depth", VISION_BLOCKS[vision["architecture"]])),
        VIDEO_PREFIX: int(av["video_config"]["num_hidden_layers"]),
        FUSION_PREFIX: int(av["num_hidden_layers"]),
    }


def scale_key(config: dict) -> str:
    """Key of this model's entry in the activation-scale file, from the model config."""
    av = config["audio_video_config"]
    layers = _layers(config)
    return (
        f"pe-av-h{av['hidden_size']}-i{av['intermediate_size']}-a{layers[AUDIO_PREFIX]}"
        f"-b{layers[VISION_PREFIX]}-v{layers[VIDEO_PREFIX]}-f{layers[FUSION_PREFIX]}"
        f"-{av['video_config']['vision_config']['architecture']}"
    )


def projections(config: dict) -> list[str]:
    """Checkpoint names (without ``.weight``) of every quantizable projection."""
    layers = _layers(config)
    return [
        f"{prefix}.{layer}.{stem}"
        for prefix, stems in STACKS
        for layer in range(layers[prefix])
        for stem in stems
    ]


def quantize_fp8_weight(weight: np.ndarray) -> tuple[np.ndarray, float]:
    """Raw fp8_e4m3 bytes of ``weight`` and its scale ``max(max|w| / 448, 2**-24)``."""
    amax = float(np.abs(weight).max())
    if not np.isfinite(amax):
        raise ValueError("weight tensor has a non-finite amax")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = np.clip(np.asarray(weight, np.float32) / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    return np.ascontiguousarray(scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)), scale


def load_activation_scales(config: dict) -> dict[str, float | None]:
    """The committed activation scales of this model config; raise when there are none."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(config)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: {sorted(table)}. "
            f"Run `{CALIBRATION_TOOL}` for this model config."
        )
    return table[key]


def quantize(weights: dict, config: dict) -> QuantContext:
    """Quantize the checkpoint one projection at a time and pair it with the stored scales."""
    scales = load_activation_scales(config)
    names = projections(config)
    missing = sorted(set(names) - set(scales))
    unused = sorted(set(scales) - set(names))
    if missing or unused:
        raise ValueError(
            f"FP8 scale table {scale_key(config)!r} does not match the model: "
            f"{len(missing)} projections without an entry (first: {missing[:3]}), "
            f"{len(unused)} entries without a projection (first: {unused[:3]}). "
            f"Re-run `{CALIBRATION_TOOL}` for this model config."
        )
    result = {}
    for name in names:
        if f"{name}.weight_scale" in weights or f"{name}.input_scale" in weights:
            raise ValueError(
                f"{name} is already quantized; FP8 self-quantization needs the original checkpoint"
            )
        input_scale = scales[name]
        if input_scale is None:
            continue  # outlier projection: stays unquantized
        if not np.isfinite(input_scale) or input_scale < _FP16_MIN_NORMAL:
            raise ValueError(f"{name}: activation scale {input_scale!r} is not a normal FP16 value")
        if f"{name}.weight" not in weights:
            raise ValueError(f"checkpoint has no {name}.weight")
        packed, weight_scale = quantize_fp8_weight(weights[f"{name}.weight"])
        if weight_scale < _FP16_MIN_NORMAL:
            raise ValueError(f"{name}: weight scale {weight_scale:g} is not a normal FP16 value")
        result[name] = FP8Projection(packed, weight_scale, float(input_scale))
    if not result:
        raise RuntimeError("pe_audio_video FP8 self-quantization matched no projection")
    return QuantContext(result)
