# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""rt_detr_v2-owned FP8 self-quantization and TensorRT Q/DQ graph context.

FP8 (``quantization="fp8"``) quantizes the original checkpoint at build time, because no FP8
checkpoint exists for RT-DETR v2. Weights are quantized one projection at a time:
``scale = max(abs(weight)) / 448`` (448 is the largest finite e4m3 value) and the FP8 bytes
are fed to the engine as a constant. FP8 weights are never stored. The activation scale of each
projection input needs real data, so it was calibrated once offline with
``calibrate_fp8_scales.py`` (ModelOpt ``FP8_DEFAULT_CFG``, max calibration, COCO validation
images) and is read from ``fp8_activation_scales.json``. Users do not run calibration.

Each quantized projection becomes::

    activation -> Quantize -> Dequantize(fp16) -> MatMul (+ bias)
    FP8 weight -> Dequantize(fp16) ---------------^

Only linear layers are in scope. The ResNet-D backbone and the convolutions of the hybrid
encoder (CCFM fusion) have no FP8 path in this family and stay fp16, as do layer norms,
the deformable-attention sampling (grid sample, softmax, weighted sum), the attention
matmuls, the top-k query selection and the anchors.

The linear layers are split in parts so each can be measured and kept or dropped on its own
(``PARTS``). ``DEFAULT_PARTS`` lists the parts the build quantizes; ``calibrate_rt_detr_v2`` takes
any other selection of parts for experiments. A linear whose input or
output width is not a multiple of 16 (``query_pos_head.layers.0`` reads 4 values, the last
layer of a box head writes 4) cannot run as an FP8 GEMM and stays fp16.

A projection whose calibrated input scale is more than 20 times the median of the same
projection in the other layers has a massive activation: its entry in the scale file is
``null`` and it stays in fp16 on purpose. A projection missing from the file is an error.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt

from . import graph as g

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
# Smallest normal fp16 value; a smaller Q/DQ scale would lose precision as an fp16 constant.
_FP16_MIN_NORMAL = 2.0**-14
_SUPPORTED = ("fp8",)

_ENCODER_LAYER = "model.encoder.encoder.{slot}.layers.0"
_DECODER_LAYER = "model.decoder.layers.{layer}"

# Parts of the model, each a list of projection-name templates. ``{slot}`` is an AIFI layer,
# ``{layer}`` a decoder layer and ``{index}`` a layer of a box head or of the query position head.
PARTS: dict[str, tuple[str, ...]] = {
    # The AIFI transformer layer of the hybrid encoder.
    "aifi": tuple(
        f"{_ENCODER_LAYER}.{stem}"
        for stem in (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.out_proj",
            "fc1",
            "fc2",
        )
    ),
    # Decoder self-attention.
    "decoder_self": tuple(
        f"{_DECODER_LAYER}.self_attn.{stem}" for stem in ("q_proj", "k_proj", "v_proj", "out_proj")
    ),
    # Deformable cross-attention: value and output projections.
    "decoder_value": tuple(
        f"{_DECODER_LAYER}.encoder_attn.{stem}" for stem in ("value_proj", "output_proj")
    ),
    # Deformable cross-attention: the predictors of sampling offsets and attention weights.
    "decoder_sampling": tuple(
        f"{_DECODER_LAYER}.encoder_attn.{stem}"
        for stem in ("sampling_offsets", "attention_weights")
    ),
    "decoder_ffn": tuple(f"{_DECODER_LAYER}.{stem}" for stem in ("fc1", "fc2")),
    # Query selection: the encoder output projection, class score and box head.
    "query_select": (
        "model.enc_output.0",
        "model.enc_score_head",
        "model.enc_bbox_head.layers.{index}",
    ),
    # Iterative refinement: query position head, per-layer box deltas, class heads.
    "refine": (
        "model.decoder.query_pos_head.layers.{index}",
        "model.decoder.bbox_embed.{layer}.layers.{index}",
        "model.decoder.class_embed.{layer}",
    ),
}
# Parts the build quantizes: the two whose quantization moves the detections least (the AIFI
# transformer layer and the value and output projections of the deformable cross-attention).
# Every part keeps the COCO AP of the fp16 engine, but each one moves 2 to 3 percent of the
# detections at the 0.3 score threshold, the effect adds up (all parts but the sampling
# predictors: 5 percent), and no part or combination speeds the engine up beyond the run-to-run
# noise of about 2 percent, so the build quantizes only these two. ``decoder_sampling`` is
# excluded on purpose: with both of its projections quantized, TensorRT 11.4 returns non-finite
# outputs (TensorRT 11.1 does not).
DEFAULT_PARTS: tuple[str, ...] = ("aifi", "decoder_value")

_BOX_HEAD_LAYERS = 3
_QUERY_POS_LAYERS = 2


@dataclass(frozen=True)
class _FP8Weight:
    """One projection weight stored as raw fp8_e4m3 bytes with one per-tensor scale."""

    packed: np.ndarray  # [in_features, out_features] raw fp8_e4m3 bytes
    weight_scale: float
    in_features: int
    out_features: int


@dataclass(frozen=True)
class _LayerScales:
    """Static input scale and the FP8 weight of one projection."""

    input_scale: float
    weight: _FP8Weight


def _scale_const(network, value: float):
    """One-element fp16 constant holding a Q/DQ scale (the Dequantize output type)."""
    data = np.asarray([value], dtype=np.float16)
    return network.add_constant((1,), trt.Weights(data)).get_output(0)


@dataclass(frozen=True)
class RtDetrV2QuantContext:
    """Routes the quantized projections through Q/DQ; others stay unquantized."""

    scales: dict[str, _LayerScales]
    keep_alive: list = None  # type: ignore[assignment]
    quantized_inputs: dict = None  # type: ignore[assignment]

    def __post_init__(self):
        """Create the list that keeps weight buffers alive and the cache of Q/DQ pairs."""
        if self.keep_alive is None:
            object.__setattr__(self, "keep_alive", [])
        if self.quantized_inputs is None:
            object.__setattr__(self, "quantized_inputs", {})

    def should_quantize(self, module: str) -> bool:
        """True when ``module`` (for example ``model.decoder.layers.3.fc1``) runs as FP8."""
        return module in self.scales

    def quantize_input(self, network, activation, module: str):
        """``activation -> Quantize -> Dequantize`` with the static per-tensor scale.

        Projections that read the same tensor with the same scale (q and k of one attention,
        the value projections of the six decoder layers) share one pair.
        """
        if activation.dtype != trt.float16:
            raise ValueError(f"rt_detr_v2 FP8 needs an fp16 activation, got {activation.dtype}")
        input_scale = self.scales[module].input_scale
        key = (id(activation), input_scale)
        cached = self.quantized_inputs.get(key)
        if cached is not None:
            return cached[1]
        act_scale = _scale_const(network, input_scale)
        quant = network.add_quantize(activation, act_scale, trt.DataType.FP8)
        out = network.add_dequantize(quant.get_output(0), act_scale, trt.float16).get_output(0)
        # Holding the activation keeps its id from being reused for another tensor.
        self.quantized_inputs[key] = (activation, out)
        return out

    def matmul(self, network, dequantized_activation, module: str):
        """``activation @ weight`` for the FP8 weight of ``module``, fp16 Dequantize."""
        weight = self.scales[module].weight
        rank = len(tuple(dequantized_activation.shape))
        shape = (1,) * max(0, rank - 2) + (weight.in_features, weight.out_features)
        # trt.Weights holds a raw pointer, so the buffer must outlive the build.
        self.keep_alive.append(weight.packed)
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


def linear(network, inp, weights, name: str, dtype, quant_ctx=None):
    """``y = x @ W^T + b`` of checkpoint module ``name``; FP8 when the context says so."""
    bias = weights[f"{name}.bias"]
    if quant_ctx is None or not quant_ctx.should_quantize(name):
        return g.add_linear(network, inp, weights[f"{name}.weight"], bias, dtype=dtype)
    out = quant_ctx.matmul(network, quant_ctx.quantize_input(network, inp, name), name)
    shape = (1,) * (len(inp.shape) - 1) + (int(bias.shape[0]),)
    constant = g.add_constant(
        network, shape, np.asarray(bias, dtype=dtype).reshape(shape), dtype=dtype
    )
    return network.add_elementwise(out, constant, trt.ElementWiseOperation.SUM).get_output(0)


def configure_fp8_build(trt_config, quant_ctx) -> None:
    """Keep per-layer tactic names in a quantized plan so FP8 lowering can be inspected."""
    if quant_ctx is None:
        return
    trt_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED


def _abs_sum(array) -> float:
    return float(np.abs(np.asarray(array, dtype=np.float32)).sum(dtype=np.float64))


def scale_key(cfg: dict, weights) -> str:
    """Key of this model's entry in the activation-scale file.

    The key holds every config value that changes the activation ranges (hidden size, layer
    count, feed-forward sizes, queries, labels, input size). Checkpoints of the same
    architecture differ in training, so the key also holds the numeric weight sums (sum of
    absolute values, 5 significant digits) of the first backbone convolution and of the first
    decoder layer's query projection.
    """
    slot = _ENCODER_LAYER.format(slot=0)
    ffn_encoder = int(weights[f"{slot}.fc1.weight"].shape[0])
    ffn_decoder = int(weights[f"{_DECODER_LAYER.format(layer=0)}.fc1.weight"].shape[0])
    stem = weights["model.backbone.model.embedder.embedder.0.convolution.weight"]
    query = weights["model.decoder.layers.0.self_attn.q_proj.weight"]
    return (
        f"rt_detr_v2-h{cfg['d_model']}-l{cfg['decoder_layers']}-fe{ffn_encoder}-fd{ffn_decoder}"
        f"-q{cfg['num_queries']}-c{cfg['num_labels']}-s{cfg['image_size']}"
        f"-w{_abs_sum(stem):.4e}-{_abs_sum(query):.4e}"
    )


def quantize_fp8_weight(weight_fp32: np.ndarray) -> tuple[np.ndarray, float]:
    """Quantize one weight to FP8 e4m3 with a single scalar scale.

    Returns the raw fp8 bytes and ``scale = max(abs(weight)) / 448``; the same scale is the
    dequantize scale in the engine.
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
        raise RuntimeError(f"rt_detr_v2 FP8 build requires {path}, which was not found") from error
    key = scale_key(cfg, weights)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: "
            f"{sorted(table)}. Run calibrate_fp8_scales.py for this model config."
        )
    return table[key]


def projection_names(cfg: dict, parts=None) -> list[str]:
    """Checkpoint module names of every quantizable projection of this model config."""
    names: set[str] = set()
    for part in parts or tuple(PARTS):
        for template in PARTS[part]:
            slots = range(len(cfg["encode_proj_layers"])) if "{slot}" in template else (0,)
            layers = range(int(cfg["decoder_layers"])) if "{layer}" in template else (0,)
            if "{index}" not in template:
                indices = (0,)
            elif "query_pos_head" in template:
                indices = range(_QUERY_POS_LAYERS)
            else:
                indices = range(_BOX_HEAD_LAYERS)
            for slot in slots:
                for layer in layers:
                    for index in indices:
                        names.add(template.format(slot=slot, layer=layer, index=index))
    return sorted(names)


def _fits_fp8_gemm(weight: np.ndarray) -> bool:
    """FP8 GEMMs need both widths to be multiples of 16."""
    out_features, in_features = weight.shape
    return in_features % 16 == 0 and out_features % 16 == 0


def calibrate_rt_detr_v2(cfg: dict, weights, quantization: str, *, precision: str, parts=None):
    """Quantize the loaded weights (``[out, in]`` layout) one projection at a time.

    Pairs each with its stored activation scale. A projection with no stored scale, or a
    stored scale for a projection this model config does not have, is an error.
    """
    if quantization not in _SUPPORTED:
        raise NotImplementedError(
            f"rt_detr_v2 supports quantization {list(_SUPPORTED)} or none; got {quantization!r}"
        )
    if precision != "fp16":
        raise ValueError(f"rt_detr_v2 FP8 needs precision fp16, got {precision!r}")
    if any(str(key).endswith((".weight_scale", ".input_scale")) for key in weights):
        raise ValueError(
            "the checkpoint is already quantized; FP8 self-quantization needs the original"
        )
    parts = tuple(parts or DEFAULT_PARTS)
    unknown = sorted(set(parts) - set(PARTS))
    if unknown:
        raise ValueError(f"unknown rt_detr_v2 quantization parts {unknown}; known: {sorted(PARTS)}")
    activation_scales = load_activation_scales(cfg, weights)

    unexpected = sorted(set(activation_scales) - set(projection_names(cfg)))
    if unexpected:
        raise ValueError(
            f"{ACTIVATION_SCALES_FILENAME} has scales for projections that do not exist, "
            f"for example {unexpected[0]}; run calibrate_fp8_scales.py for this model config"
        )
    scales: dict[str, _LayerScales] = {}
    for name in projection_names(cfg, parts):
        key = f"{name}.weight"
        if key not in weights:
            raise ValueError(f"checkpoint has no {key}")
        matrix = np.asarray(weights[key], dtype=np.float32)
        if not _fits_fp8_gemm(matrix):
            continue  # a width that is not a multiple of 16 cannot run as an FP8 GEMM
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
        packed, weight_scale = quantize_fp8_weight(matrix.T)
        if min(input_scale, weight_scale) < _FP16_MIN_NORMAL:
            raise ValueError(f"FP8 scale of {name} is below the smallest normal fp16 value")
        scales[name] = _LayerScales(
            float(input_scale),
            _FP8Weight(packed, weight_scale, matrix.shape[1], matrix.shape[0]),
        )
    if not scales:
        raise RuntimeError(
            "rt_detr_v2 FP8 self-quantization matched no projection in the checkpoint"
        )
    return RtDetrV2QuantContext(scales=scales)
