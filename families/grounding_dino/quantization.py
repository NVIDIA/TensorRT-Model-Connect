# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""grounding_dino-owned FP8 self-quantization and TensorRT Q/DQ graph context.

FP8 (``quantization="fp8"``) quantizes the original checkpoint at build time; no FP8
checkpoint exists for Grounding DINO and none is stored. Weights are quantized one
projection at a time: ``scale = max(abs(weight)) / 448`` (448 is the largest finite e4m3
value), and the FP8 bytes are fed to the engine as a constant. The activation scale of each
projection input needs real data, so it was calibrated once offline with
``calibrate_fp8_scales.py`` (ModelOpt ``FP8_DEFAULT_CFG``, max calibration) on COCO
validation images with text prompts and is read from ``fp8_activation_scales.json`` under the
model config key. Users do not run calibration. A model config with no table, or a projection
with no entry in the table, is an error. An entry of ``null`` marks an outlier projection
(activation scale above 20 times the median of its kind), which stays in fp16.

Each quantized projection becomes::

    activation -> Quantize -> Dequantize(fp16) -> MatMul
    FP8 weight -> Dequantize(fp16) -------------------^

Both Dequantize layers output fp16, so the FP8 GEMM writes fp16 and the bias add stays next
to it. FP8 needs the fp16 engine (``precision="fp16"``); the fp32 engine is not quantized.

The projections form parts that are measured and can be quantized separately (see the PR for
the numbers). ``quantization="fp8"`` quantizes only ``DEFAULT_PARTS`` = ``text``, the one part
that keeps the detections at the fp16 floor and also lowers to real FP8 GEMMs. The other
parts are measured but not enabled: Swin and the decoder text cross-attention lose
precision and recall, and the small 256-wide projections of the encoder, the decoder and
the heads are folded to fp16 by TensorRT, so they give no size or speed and only add
error. The parts:

* ``swin``: query, key, value, attention output, both MLP projections of the 12 Swin blocks.
* ``text``: the same six projections of the 12 BERT layers.
* ``fusion``: the six projections of the bidirectional vision/text cross-attention of each
  encoder layer.
* ``enhancer``: q, k, v, out_proj, fc1, fc2 of the text enhancer of each encoder layer.
* ``enc_deformable``: value_proj, output_proj, fc1, fc2 of the encoder deformable layers.
* ``dec_self``, ``dec_text``: q, k, v, out_proj of the decoder self-attention and of the
  decoder text cross-attention.
* ``dec_deformable``: value_proj and output_proj of the decoder deformable cross-attention.
* ``dec_ffn``: fc1 and fc2 of the decoder layers.
* ``heads``: the box-refinement head layers (the 4-output layer never), the query
  selection projection and the reference-point head.

``sampling_offsets`` and ``attention_weights`` of every deformable attention stay in fp16: they
set where the attention samples and their outputs are tiny (64 and 32 wide). The text
projection, the 4-output box layers, the patch embedding, the Swin patch merging, the input
projections (convolutions), embeddings, layer norms, the attention matmuls and the
contrastive logits stay in fp16 as well.

The attention here is explicit matmul, softmax, matmul, so no fused attention feeds a Quantize
and the output projections can be quantized (the TensorRT 11.4 limit does not apply; retest if
the attention is ever replaced by the fused layer).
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
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
# A projection whose calibrated scale is above this multiple of the median of its kind
# (same stem in every layer or block) stays in fp16.
OUTLIER_FACTOR = 20.0
# Smallest normal fp16 value; a smaller Q/DQ scale would lose precision as an fp16 constant.
_FP16_MIN_NORMAL = 2.0**-14

_SUPPORTED = ("fp8",)
SWIN_PREFIX = "model.backbone.conv_encoder.model"
TEXT_PREFIX = "model.text_backbone"
_BERT_STEMS = (
    "attention.self.query",
    "attention.self.key",
    "attention.self.value",
    "attention.output.dense",
    "intermediate.dense",
    "output.dense",
)
_MHA_STEMS = ("query", "key", "value", "out_proj")
# part -> (where its layers live, stems under each layer); see ``projections``.
PARTS = (
    "swin",
    "text",
    "fusion",
    "enhancer",
    "enc_deformable",
    "dec_self",
    "dec_text",
    "dec_deformable",
    "dec_ffn",
    "heads",
)
# Parts quantized by ``quantization="fp8"``.
DEFAULT_PARTS = ("text",)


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


def _scale_const(network, value: float):
    """One-element fp16 constant holding a Q/DQ scale (the Dequantize output type)."""
    data = np.asarray([value], dtype=np.float16)
    return network.add_constant((1,), trt.Weights(data)).get_output(0)


@dataclass(frozen=True)
class GroundingDinoQuantContext:
    """Routes the quantized projections through Q/DQ; others stay unquantized."""

    scales: dict[str, _LayerScales]
    keep_alive: list = field(default_factory=list)
    _inputs: dict = field(default_factory=dict)
    _weights: dict = field(default_factory=dict)

    @property
    def has_fp8_weights(self) -> bool:
        """True when any projection is FP8 (selects the FP8 build options)."""
        return bool(self.scales)

    def should_quantize(self, module: str | None) -> bool:
        """True when ``module`` (for example ``model.decoder.layers.0.fc1``) runs as FP8."""
        return module in self.scales

    def _quantize_input(self, network, activation, input_scale: float):
        """``activation -> Quantize -> Dequantize``, shared by projections of one input.

        q, k and v (or gate and value) read the same tensor with the same calibrated scale,
        so one Q/DQ pair feeds all of them and TensorRT can still merge the GEMMs.
        """
        if activation.dtype != trt.float16:
            raise ValueError(f"grounding_dino FP8 needs an fp16 activation, got {activation.dtype}")
        key = (id(network), id(activation), input_scale)
        cached = self._inputs.get(key)
        if cached is not None:
            return cached[2]
        scale = _scale_const(network, input_scale)
        quant = network.add_quantize(activation, scale, trt.DataType.FP8)
        out = network.add_dequantize(quant.get_output(0), scale, trt.float16).get_output(0)
        # Keep the activation alive so its id is not reused by another tensor.
        self._inputs[key] = (network, activation, out)
        return out

    def _dequantized_weight(self, network, module: str, rank: int):
        """The FP8 weight constant of ``module`` through its Dequantize, one per network."""
        key = (id(network), module, rank)
        cached = self._weights.get(key)
        if cached is not None:
            return cached[1]
        entry = self.scales[module].weight
        shape = (1,) * (rank - 2) + (entry.out_features, entry.in_features)
        # trt.Weights holds a raw pointer, so the buffer must outlive the build.
        self.keep_alive.append(entry.packed)
        weights = trt.Weights(
            trt.DataType.FP8, entry.packed.ctypes.data, entry.out_features * entry.in_features
        )
        constant = network.add_constant(shape, weights).get_output(0)
        out = network.add_dequantize(
            constant, _scale_const(network, entry.weight_scale), trt.float16
        ).get_output(0)
        self._weights[key] = (network, out)
        return out

    def matmul(self, network, activation, module: str):
        """``activation @ weight.T`` of ``module`` as an FP8 GEMM (no bias)."""
        rank = len(tuple(activation.shape))
        dequantized = self._quantize_input(network, activation, self.scales[module].input_scale)
        return network.add_matrix_multiply(
            dequantized,
            trt.MatrixOperation.NONE,
            self._dequantized_weight(network, module, rank),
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
    """Key of this model's table in the scale file.

    The key holds every config value that changes the activation ranges (backbone and text
    widths and depths, model width, layer counts, input size). Checkpoints of the same
    architecture differ in training, so it also holds the numeric weight sums (sum of absolute
    values, 4 significant digits) of the patch embedding, the first BERT query, the first
    fusion projection and the first decoder feed-forward.
    """
    swin = cfg["swin"]
    patch = weights[f"{SWIN_PREFIX}.embeddings.patch_embeddings.projection.weight"]
    text_query = weights[f"{TEXT_PREFIX}.encoder.layer.0.attention.self.query.weight"]
    fusion = weights["model.encoder.layers.0.fusion_layer.attn.vision_proj.weight"]
    ffn = weights["model.decoder.layers.0.fc1.weight"]
    return (
        f"grounding_dino-s{patch.shape[0]}d{'-'.join(map(str, swin['depths']))}"
        f"-t{text_query.shape[0]}x{cfg['text']['num_hidden_layers']}"
        f"-m{cfg['d_model']}e{cfg['encoder_layers']}d{cfg['decoder_layers']}"
        f"-i{cfg['image_size']}"
        f"-w{_abs_sum(patch):.3e}-{_abs_sum(text_query):.3e}"
        f"-{_abs_sum(fusion):.3e}-{_abs_sum(ffn):.3e}"
    )


def projections(cfg: dict, parts: tuple[str, ...] = DEFAULT_PARTS) -> list[str]:
    """Checkpoint names (without ``.weight``) of every quantizable projection of ``parts``."""
    unknown = sorted(set(parts) - set(PARTS))
    if unknown:
        raise ValueError(f"unknown grounding_dino FP8 parts {unknown}; choose from {list(PARTS)}")
    names: list[str] = []
    encoder = [f"model.encoder.layers.{i}" for i in range(cfg["encoder_layers"])]
    decoder = [f"model.decoder.layers.{i}" for i in range(cfg["decoder_layers"])]
    if "swin" in parts:
        for stage, depth in enumerate(cfg["swin"]["depths"]):
            for block in range(depth):
                base = f"{SWIN_PREFIX}.encoder.layers.{stage}.blocks.{block}"
                names.extend(f"{base}.{stem}" for stem in _BERT_STEMS)
    if "text" in parts:
        for layer in range(cfg["text"]["num_hidden_layers"]):
            base = f"{TEXT_PREFIX}.encoder.layer.{layer}"
            names.extend(f"{base}.{stem}" for stem in _BERT_STEMS)
    for base in encoder:
        if "fusion" in parts:
            names.extend(
                f"{base}.fusion_layer.attn.{stem}"
                for stem in (
                    "vision_proj",
                    "text_proj",
                    "values_vision_proj",
                    "values_text_proj",
                    "out_vision_proj",
                    "out_text_proj",
                )
            )
        if "enhancer" in parts:
            enhancer = f"{base}.text_enhancer_layer"
            names.extend(f"{enhancer}.self_attn.{stem}" for stem in _MHA_STEMS)
            names.extend(f"{enhancer}.{stem}" for stem in ("fc1", "fc2"))
        if "enc_deformable" in parts:
            deformable = f"{base}.deformable_layer"
            names.extend(f"{deformable}.self_attn.{stem}" for stem in ("value_proj", "output_proj"))
            names.extend(f"{deformable}.{stem}" for stem in ("fc1", "fc2"))
    for base in decoder:
        if "dec_self" in parts:
            names.extend(f"{base}.self_attn.{stem}" for stem in _MHA_STEMS)
        if "dec_text" in parts:
            names.extend(f"{base}.encoder_attn_text.{stem}" for stem in _MHA_STEMS)
        if "dec_deformable" in parts:
            names.extend(f"{base}.encoder_attn.{stem}" for stem in ("value_proj", "output_proj"))
        if "dec_ffn" in parts:
            names.extend(f"{base}.{stem}" for stem in ("fc1", "fc2"))
    if "heads" in parts:
        names.extend(f"bbox_embed.0.layers.{i}" for i in (0, 1))
        names.extend(f"model.encoder_output_bbox_embed.layers.{i}" for i in (0, 1))
        names.append("model.enc_output")
        names.extend(f"model.decoder.reference_points_head.layers.{i}" for i in (0, 1))
    return names


def _kind(name: str) -> str:
    """The projection with its layer and block indices removed."""
    return re.sub(r"\.(layers?|blocks)\.\d+(?=\.)", r".\1.N", name)


def split_outlier_scales(scales: dict[str, float]) -> dict[str, float | None]:
    """Set to ``None`` every scale above ``OUTLIER_FACTOR`` times the median of its kind."""
    kinds: dict[str, list[float]] = {}
    for name, value in scales.items():
        kinds.setdefault(_kind(name), []).append(value)
    medians = {kind: statistics.median(values) for kind, values in kinds.items()}
    return {
        name: (None if value > OUTLIER_FACTOR * medians[_kind(name)] else value)
        for name, value in scales.items()
    }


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

    An entry of ``None`` marks a projection the calibration left in fp16 on purpose.
    """
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(
            f"grounding_dino FP8 build requires {path}, which was not found"
        ) from error
    key = scale_key(cfg, weights)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: "
            f"{sorted(table)}. Run calibrate_fp8_scales.py for this model config."
        )
    return table[key]


def calibrate_grounding_dino(
    weights: dict,
    cfg: dict,
    quantization: str,
    *,
    precision: str,
    parts: tuple[str, ...] = DEFAULT_PARTS,
) -> GroundingDinoQuantContext:
    """Quantize the checkpoint one projection at a time and pair it with the stored scales."""
    if quantization not in _SUPPORTED:
        raise NotImplementedError(
            f"grounding_dino supports quantization {list(_SUPPORTED)} or none; got {quantization!r}"
        )
    if precision != "fp16":
        raise ValueError(f"grounding_dino FP8 needs precision fp16, got {precision!r}")
    if any(str(key).endswith((".weight_scale", ".input_scale")) for key in weights):
        raise ValueError(
            "the checkpoint is already quantized; FP8 self-quantization needs the original"
        )
    activation_scales = load_activation_scales(cfg, weights)
    unexpected = sorted(set(activation_scales) - set(projections(cfg, PARTS)))
    if unexpected:
        raise ValueError(
            f"{ACTIVATION_SCALES_FILENAME} has scales for projections that are not quantized, "
            f"for example {unexpected[0]}; run calibrate_fp8_scales.py for this model config"
        )
    scales: dict[str, _LayerScales] = {}
    for name in projections(cfg, parts):
        if name not in activation_scales:
            raise ValueError(
                f"{name} has no activation scale in {ACTIVATION_SCALES_FILENAME}; "
                "run calibrate_fp8_scales.py"
            )
        input_scale = activation_scales[name]
        if input_scale is None:
            continue  # outlier projection, stays in fp16
        if not np.isfinite(input_scale) or input_scale <= 0:
            raise ValueError(f"activation scale of {name} must be finite and positive")
        key = f"{name}.weight"
        if key not in weights:
            raise ValueError(f"checkpoint has no {key}")
        weight = np.asarray(weights[key], dtype=np.float32)
        packed, weight_scale = quantize_fp8_weight(weight)
        if min(input_scale, weight_scale) < _FP16_MIN_NORMAL:
            raise ValueError(f"FP8 scale of {name} is below the smallest normal fp16 value")
        out_features, in_features = weight.shape
        scales[name] = _LayerScales(
            float(input_scale), _FP8Weight(packed, weight_scale, out_features, in_features)
        )
    if not scales:
        raise RuntimeError(
            "grounding_dino FP8 self-quantization matched no projection in the checkpoint"
        )
    return GroundingDinoQuantContext(scales=scales)
