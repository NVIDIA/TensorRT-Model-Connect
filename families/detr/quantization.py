# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""detr-owned FP8 self-quantization and TensorRT Q/DQ graph context.

FP8 (``quantization="fp8"``) quantizes the original checkpoint at build time, because no
FP8 checkpoint exists for DETR. Weights are quantized one projection at a time:
``scale = max(abs(weight)) / 448`` (448 is the largest finite e4m3 value), and the FP8 bytes
are fed to the engine as a constant. FP8 weights are never stored. The activation scale of
each projection input needs real data, so it was calibrated once offline with
``calibrate_fp8_scales.py`` (ModelOpt ``FP8_DEFAULT_CFG``, max calibration, COCO validation
images) and is read from ``fp8_activation_scales.json``. Users do not run calibration.

Each quantized projection becomes::

    activation -> Quantize -> Dequantize(fp16) -> MatMul
    FP8 weight -> Dequantize(fp16) -----------------^

Both Dequantize layers output fp16, so the FP8 GEMM writes fp16 and the bias add and ReLU
fuse into its epilogue. The risk of fp16 is an overflow above 65504 in a projection output;
the NaN scan on real COCO images and on noise, white and black images found none.

Parts of the model (``PARTS``), each a list of linears of the transformer:

* ``encoder_mlp``: fc1 and fc2 of the 6 encoder layers.
* ``encoder_attention``: q, k and v of the encoder self-attention.
* ``decoder_self_attention``, ``decoder_cross_attention``: q, k and v of the decoder
  self-attention and of the cross-attention (``encoder_attn``).
* ``decoder_mlp``: fc1 and fc2 of the 6 decoder layers.
* ``attention_output``: ``out_proj`` of all attention blocks. TensorRT 11.4 cannot compile an
  FP8 Quantize behind the fused attention (the builder fails on a softmax with an fp8
  operand), so this part is never quantized; 11.1 builds it.
* ``heads``: the class classifier and the 3 box MLP layers.

``RECIPE_PARTS`` is what the build quantizes: the two MLPs. They keep the fp16 engine's
detection quality on COCO (AP unchanged) and are the only parts that run measurably faster
(1.01x to 1.03x); see the PR for the per-part measurement. ``decoder_self_attention`` also
keeps the quality but is not faster, so it stays in fp16. ``encoder_attention``,
``decoder_cross_attention`` and ``heads`` lose quality (the box head most: 5 AP points) and
``attention_output`` does not compile on 11.4, so they stay in fp16 too. The scale file holds
a scale for every linear of every part, so a part can be switched without re-calibrating.
The ResNet-50 backbone and the 1x1 input projection are convolutions and stay in fp16 (this
family has no FP8 convolution path); the sine position embeddings, layer norms, the
attention matmuls and the softmax stay in fp16.

q and k of the self-attention read the same tensor (activation plus position embedding) and
share one Quantize/Dequantize pair; each keeps its own weight scale. A projection whose
calibrated input scale is more than 20 times the median of the same projection in the other
layers has a massive activation: its entry in the scale file is ``null`` and it stays in
fp16 on purpose. A projection missing from the file is an error.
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
# Smallest normal fp16 value; a smaller Q/DQ scale would lose precision as an fp16 constant.
_FP16_MIN_NORMAL = 2.0**-14

_SUPPORTED = ("fp8",)
_QKV = ("q_proj", "k_proj", "v_proj")
_MLP = ("fc1", "fc2")
HEAD_MODULES = (
    "class_labels_classifier",
    "bbox_predictor.layers.0",
    "bbox_predictor.layers.1",
    "bbox_predictor.layers.2",
)
PARTS = (
    "encoder_mlp",
    "encoder_attention",
    "decoder_self_attention",
    "decoder_cross_attention",
    "decoder_mlp",
    "attention_output",
    "heads",
)
RECIPE_PARTS = ("encoder_mlp", "decoder_mlp")


@dataclass(frozen=True)
class _FP8Weight:
    """One projection weight stored as raw fp8_e4m3 bytes with one per-tensor scale."""

    packed: np.ndarray  # [in_features, out_features] raw fp8_e4m3 bytes
    weight_scale: float
    in_features: int
    out_features: int


@dataclass(frozen=True)
class _LayerScales:
    """Static activation scale and FP8 weight of one projection."""

    input_scale: float
    weight: _FP8Weight


def _scale_const(network, value: float):
    """One-element fp16 constant holding a Q/DQ scale (the Dequantize output type)."""
    data = np.asarray([value], dtype=np.float16)
    return network.add_constant((1,), trt.Weights(data)).get_output(0)


def _quantize_dequantize(network, activation, input_scale: float):
    """``activation -> Quantize -> Dequantize`` with the static per-tensor scale."""
    if activation.dtype != trt.float16:
        raise ValueError(f"detr FP8 needs an fp16 activation, got {activation.dtype}")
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
class DetrQuantContext:
    """Routes the quantized projections through Q/DQ; others stay unquantized."""

    scales: dict[str, _LayerScales]
    keep_alive: list = field(default_factory=list)
    # Quantize/Dequantize results by (activation, scale), so projections that read the
    # same tensor with the same scale (q and k of a self-attention) share one pair.
    _shared: dict = field(default_factory=dict)

    def should_quantize(self, module: str) -> bool:
        """True when ``module`` (for example ``model.encoder.layers.3.fc1``) is an FP8 GEMM."""
        return module in self.scales

    def quantize_input(self, network, activation, module: str):
        """The Quantize/Dequantize pair on the input of ``module``."""
        scale = self.scales[module].input_scale
        key = (id(activation), scale)
        if key not in self._shared:
            # Keep the activation alive so its id cannot be reused by another tensor.
            self._shared[key] = (activation, _quantize_dequantize(network, activation, scale))
        return self._shared[key][1]

    def matmul(self, network, dequantized_activation, module: str):
        """``activation @ weight`` of ``module``."""
        return _fp8_weight_matmul(
            network,
            dequantized_activation,
            self.scales[module].weight,
            keep_alive=self.keep_alive,
        )


def configure_fp8_build(trt_config, quant_ctx) -> None:
    """Keep per-layer tactic names in a quantized plan so FP8 lowering can be inspected."""
    if quant_ctx is None:
        return
    trt_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED


def _abs_sum(array) -> float:
    return float(np.abs(np.asarray(array, dtype=np.float32)).sum(dtype=np.float64))


def scale_key(cfg: dict, weights) -> str:
    """Key of this model's entry in the activation-scale file.

    The key holds every config value that changes the activation ranges (hidden size,
    layers, feed-forward size, heads, queries). Checkpoints of the same architecture differ
    in training, so the key also holds the numeric weight sums (sum of absolute values,
    5 significant digits) of the input projection and of the first encoder query projection.
    """
    return (
        f"detr-d{cfg['d_model']}-e{cfg['encoder_layers']}-d{cfg['decoder_layers']}"
        f"-fe{cfg['encoder_ffn_dim']}-fd{cfg['decoder_ffn_dim']}"
        f"-h{cfg['encoder_attention_heads']}x{cfg['decoder_attention_heads']}"
        f"-q{cfg['num_queries']}"
        f"-w{_abs_sum(weights['model.input_projection.weight']):.4e}"
        f"-{_abs_sum(weights['model.encoder.layers.0.self_attn.q_proj.weight']):.4e}"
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
        raise RuntimeError(f"detr FP8 build requires {path}, which was not found") from error
    key = scale_key(cfg, weights)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: "
            f"{sorted(table)}. Run calibrate_fp8_scales.py for this model config."
        )
    return table[key]


def part_modules(cfg: dict, part: str) -> list[str]:
    """Checkpoint module names (without ``.weight``) of the linears of one part."""
    encoder = [f"model.encoder.layers.{layer}" for layer in range(cfg["encoder_layers"])]
    decoder = [f"model.decoder.layers.{layer}" for layer in range(cfg["decoder_layers"])]
    if part == "encoder_mlp":
        return [f"{layer}.{name}" for layer in encoder for name in _MLP]
    if part == "encoder_attention":
        return [f"{layer}.self_attn.{name}" for layer in encoder for name in _QKV]
    if part == "decoder_self_attention":
        return [f"{layer}.self_attn.{name}" for layer in decoder for name in _QKV]
    if part == "decoder_cross_attention":
        return [f"{layer}.encoder_attn.{name}" for layer in decoder for name in _QKV]
    if part == "decoder_mlp":
        return [f"{layer}.{name}" for layer in decoder for name in _MLP]
    if part == "attention_output":
        return [f"{layer}.self_attn.out_proj" for layer in encoder + decoder] + [
            f"{layer}.encoder_attn.out_proj" for layer in decoder
        ]
    if part == "heads":
        return list(HEAD_MODULES)
    raise ValueError(f"unknown detr part {part!r}; parts are {list(PARTS)}")


def projection_names(cfg: dict, parts: tuple[str, ...] = PARTS) -> list[str]:
    """Names of every linear of the given parts."""
    return [name for part in parts for name in part_modules(cfg, part)]


def calibrate_detr(
    cfg: dict, weights, quantization: str, *, precision: str, parts: tuple[str, ...] = RECIPE_PARTS
):
    """Quantize the loaded weights (``[out, in]`` layout) one projection at a time.

    Pairs each projection of ``parts`` with its stored activation scale. A projection with
    no stored scale, or a stored scale for a projection this model config does not have, is
    an error.
    """
    if quantization not in _SUPPORTED:
        raise NotImplementedError(
            f"detr supports quantization {list(_SUPPORTED)} or none; got {quantization!r}"
        )
    if precision != "fp16":
        raise ValueError(f"detr FP8 needs precision fp16, got {precision!r}")
    if any(str(key).endswith((".weight_scale", ".input_scale")) for key in weights):
        raise ValueError(
            "the checkpoint is already quantized; FP8 self-quantization needs the original"
        )
    activation_scales = load_activation_scales(cfg, weights)

    unexpected = sorted(set(activation_scales) - set(projection_names(cfg)))
    if unexpected:
        raise ValueError(
            f"{ACTIVATION_SCALES_FILENAME} has scales for projections that are not in this "
            f"model config, for example {unexpected[0]}; run calibrate_fp8_scales.py"
        )
    scales: dict[str, _LayerScales] = {}
    for name in projection_names(cfg, parts):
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
        matrix = np.asarray(weights[key], dtype=np.float32).T  # [in, out]
        packed, weight_scale = quantize_fp8_weight(matrix)
        if min(input_scale, weight_scale) < _FP16_MIN_NORMAL:
            raise ValueError(f"FP8 scale of {name} is below the smallest normal fp16 value")
        scales[name] = _LayerScales(
            float(input_scale), _FP8Weight(packed, weight_scale, matrix.shape[0], matrix.shape[1])
        )
    if not scales:
        raise RuntimeError("detr FP8 self-quantization matched no projection in the checkpoint")
    return DetrQuantContext(scales=scales)
