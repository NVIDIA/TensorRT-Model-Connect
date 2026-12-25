# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""upernet-owned FP8 self-quantization and TensorRT Q/DQ graph context.

FP8 (``quantization="fp8"``, fp16 precision only) quantizes the original checkpoint at build
time, because no FP8 UperNet checkpoint exists. FP8 weights are never stored:

- Swin linears: one weight scale per projection, ``max(abs(weight)) / 448`` (448 is the largest
  finite e4m3 value).
- Decode-head convolutions: one weight scale per output channel, ``max(abs(channel)) / 448``.

The activation scale of each quantized input needs real data, so it was calibrated once offline
with ``calibrate_fp8_scales.py`` (ModelOpt ``FP8_DEFAULT_CFG``, max calibration, ADE20K
validation images) and is read from ``fp8_activation_scales.json``. Users do not run
calibration.

Each quantized layer becomes::

    activation -> Quantize -> Dequantize(fp16) -> MatMul or Convolution (+ bias)
    FP8 weight -> Dequantize(fp16) ----------------^

Quantized (named as in the checkpoint):

- every Swin block: ``attention.self.query``, ``attention.self.key``, ``attention.self.value``,
  ``intermediate.dense`` and ``output.dense``, and the patch-merging ``downsample.reduction``;
- the dense decode-head convolutions: ``lateral_convs.N.conv`` (1x1), ``bottleneck.conv``,
  ``fpn_convs.N.conv`` and ``fpn_bottleneck.conv`` (3x3).

Kept in fp16: the patch embedding, layer norms, window attention (matmul, bias, softmax), the
attention output projection (no speed or size gain measured, more loss), the pyramid-pooling
convolutions (1x1 on maps of at most 6x6), batch norms and the classifier.

A layer whose calibrated input scale is more than 20 times the median of the same layer kind
has a massive activation: its entry in the scale file is ``null`` and it stays in fp16 on
purpose. A layer missing from the file is an error.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
# Smallest normal fp16 value; a smaller activation scale would lose precision as an fp16
# constant (the per-channel convolution weight scales are fp32 constants).
FP16_MIN_NORMAL = 2.0**-14

_SUPPORTED = ("fp8",)
BLOCK_LINEARS = (
    "attention.self.query",
    "attention.self.key",
    "attention.self.value",
    "intermediate.dense",
    "output.dense",
)
SWIN_PREFIX = "backbone.encoder.layers"
_HEAD = "decode_head"


@dataclass(frozen=True)
class _FP8Weight:
    """One weight as raw fp8_e4m3 bytes with its scale (one value, or one per output channel)."""

    packed: np.ndarray
    weight_scale: np.ndarray  # float32, shape [1] (linear) or [out] (convolution)


@dataclass(frozen=True)
class _LayerScales:
    """Static activation scale and the FP8 weight of one layer."""

    input_scale: float
    weight: _FP8Weight


def _constant(network, values, keep_alive: list):
    data = np.ascontiguousarray(np.atleast_1d(values))
    # trt.Weights holds a raw pointer, so the buffer must outlive the build.
    keep_alive.append(data)
    return network.add_constant(data.shape, trt.Weights(data)).get_output(0)


def _fp8_constant(network, packed: np.ndarray, shape, keep_alive: list):
    keep_alive.append(packed)
    return network.add_constant(
        tuple(int(dim) for dim in shape),
        trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size),
    ).get_output(0)


@dataclass(frozen=True)
class UperNetQuantContext:
    """Routes the quantized layers through Q/DQ; the others stay unquantized."""

    scales: dict[str, _LayerScales]
    keep_alive: list = field(default_factory=list)

    def should_quantize(self, module: str) -> bool:
        """True when ``module`` (for example ``decode_head.fpn_bottleneck.conv``) runs as FP8."""
        return module in self.scales

    def _quantize_input(self, network, activation, module: str):
        if activation.dtype != trt.float16:
            raise ValueError(f"upernet FP8 needs an fp16 activation, got {activation.dtype}")
        scale = _constant(
            network, np.float16(self.scales[module].input_scale), self.keep_alive
        )
        quant = network.add_quantize(activation, scale, trt.DataType.FP8)
        return network.add_dequantize(quant.get_output(0), scale, trt.float16).get_output(0)

    def linear(self, network, activation, module: str, bias=None):
        """``activation @ weight.T + bias`` for the FP8 weight of the linear ``module``."""
        weight = self.scales[module].weight
        rank = len(tuple(activation.shape))
        packed = weight.packed  # [in, out]
        shape = (1,) * (rank - 2) + tuple(packed.shape)
        w_const = _fp8_constant(network, packed, shape, self.keep_alive)
        w_scale = _constant(network, weight.weight_scale.astype(np.float16), self.keep_alive)
        w_dequant = network.add_dequantize(w_const, w_scale, trt.float16).get_output(0)
        out = network.add_matrix_multiply(
            self._quantize_input(network, activation, module),
            trt.MatrixOperation.NONE,
            w_dequant,
            trt.MatrixOperation.NONE,
        ).get_output(0)
        if bias is None:
            return out
        bias = np.asarray(bias, dtype=np.float16).reshape((1,) * (rank - 1) + (-1,))
        return network.add_elementwise(
            out, _constant(network, bias, self.keep_alive), trt.ElementWiseOperation.SUM
        ).get_output(0)

    def convolution(self, network, activation, module: str, bias=None, padding=(0, 0)):
        """The convolution ``module`` with its FP8 weight (one scale per output channel)."""
        weight = self.scales[module].weight
        packed = weight.packed  # [out, in, kh, kw]
        w_const = _fp8_constant(network, packed, packed.shape, self.keep_alive)
        # fp32 scales: a per-channel weight scale can be below the smallest normal fp16 value.
        w_scale = _constant(network, weight.weight_scale, self.keep_alive)
        w_dequant = network.add_dequantize(w_const, w_scale, trt.float16)
        w_dequant.axis = 0
        bias_weights = trt.Weights()
        if bias is not None:
            bias = np.ascontiguousarray(bias, dtype=np.float16)
            self.keep_alive.append(bias)
            bias_weights = trt.Weights(bias)
        conv = network.add_convolution_nd(
            self._quantize_input(network, activation, module),
            int(packed.shape[0]),
            (int(packed.shape[2]), int(packed.shape[3])),
            trt.Weights(),
            bias_weights,
        )
        if conv is None:
            raise RuntimeError(f"TensorRT rejected the FP8 UperNet convolution {module}")
        conv.set_input(1, w_dequant.get_output(0))
        conv.padding_nd = tuple(int(value) for value in padding)
        return conv.get_output(0)


def configure_fp8_build(builder_config, quant_ctx) -> None:
    """Keep per-layer tactic names in a quantized plan so FP8 lowering can be inspected."""
    if quant_ctx is None:
        return
    builder_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED


def _abs_sum(array) -> float:
    return float(np.abs(np.asarray(array, dtype=np.float32)).sum(dtype=np.float64))


def scale_key(config: dict, weights, height: int, width: int) -> str:
    """Key of this model's entry in the activation-scale file.

    The key holds every config value that changes the activation ranges (embedding width,
    depths, heads, window, decoder width, input size). Checkpoints of the same architecture
    differ in training, so the key also holds the numeric weight sums (sum of absolute values,
    5 significant digits) of the patch embedding and of the last decode-head convolution.
    """
    backbone = config["backbone_config"]
    return (
        f"upernet-swin-c{backbone['embed_dim']}"
        f"-d{'x'.join(str(depth) for depth in backbone['depths'])}"
        f"-n{'x'.join(str(heads) for heads in backbone['num_heads'])}"
        f"-win{backbone['window_size']}-h{config['hidden_size']}-s{height}x{width}"
        f"-w{_abs_sum(weights['backbone.embeddings.patch_embeddings.projection.weight']):.4e}"
        f"-{_abs_sum(weights['decode_head.fpn_bottleneck.conv.weight']):.4e}"
    )


def layer_names(config: dict, weights) -> list[str]:
    """Checkpoint module names of every quantized layer of this model config."""
    depths = config["backbone_config"]["depths"]
    names = []
    for stage, depth in enumerate(depths):
        for block in range(depth):
            names.extend(f"{SWIN_PREFIX}.{stage}.blocks.{block}.{leaf}" for leaf in BLOCK_LINEARS)
        if f"{SWIN_PREFIX}.{stage}.downsample.reduction.weight" in weights:
            names.append(f"{SWIN_PREFIX}.{stage}.downsample.reduction")
    names.extend(f"{_HEAD}.lateral_convs.{index}.conv" for index in range(len(depths) - 1))
    names.append(f"{_HEAD}.bottleneck.conv")
    names.extend(f"{_HEAD}.fpn_convs.{index}.conv" for index in range(len(depths) - 1))
    names.append(f"{_HEAD}.fpn_bottleneck.conv")
    return names


def layer_kind(name: str) -> str:
    """The layer kind used by the outlier rule: the name with stage, block and index numbers."""
    return re.sub(r"\.\d+(?=\.|$)", ".N", name)


def quantize_fp8_weight(weight_fp32: np.ndarray, *, per_channel: bool) -> tuple[np.ndarray, np.ndarray]:
    """Quantize one weight to FP8 e4m3.

    Returns the raw fp8 bytes and the scale (``max(abs) / 448`` over the tensor, or over each
    output channel along axis 0); the same scale is the dequantize scale in the engine.
    """
    weight = np.asarray(weight_fp32, dtype=np.float32)
    if per_channel:
        amax = np.abs(weight).reshape(weight.shape[0], -1).max(axis=1)
    else:
        amax = np.atleast_1d(np.abs(weight).max())
    if not np.isfinite(amax).all() or not (amax > 0).all():
        raise ValueError("weight tensor has no finite positive amax to scale from")
    scale = (amax / FP8_E4M3_MAX).astype(np.float32)
    divisor = scale.reshape((-1,) + (1,) * (weight.ndim - 1)) if per_channel else scale[0]
    scaled = np.clip(weight / divisor, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    return np.ascontiguousarray(packed), scale


def load_activation_scales(config: dict, weights, height: int, width: int) -> dict[str, float | None]:
    """Return the committed activation scales for this model config, or raise when none exist.

    An entry of ``None`` marks a layer the calibration left unquantized on purpose.
    """
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(f"upernet FP8 build requires {path}, which was not found") from error
    key = scale_key(config, weights, height, width)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: "
            f"{sorted(table)}. Run calibrate_fp8_scales.py for this model config."
        )
    return table[key]


def calibrate_upernet(
    config: dict, weights, height: int, width: int, quantization: str, *, precision: str
) -> UperNetQuantContext:
    """Quantize the loaded weights one layer at a time and pair each with its stored scale.

    A layer with no stored scale, or a stored scale for a layer this model config does not
    quantize, is an error.
    """
    if quantization not in _SUPPORTED:
        raise NotImplementedError(
            f"upernet supports quantization {list(_SUPPORTED)} or none; got {quantization!r}"
        )
    if precision != "fp16":
        raise ValueError(f"upernet FP8 needs precision fp16, got {precision!r}")
    if any(str(key).endswith((".weight_scale", ".input_scale")) for key in weights):
        raise ValueError(
            "the checkpoint is already quantized; FP8 self-quantization needs the original"
        )
    activation_scales = load_activation_scales(config, weights, height, width)
    names = layer_names(config, weights)
    unexpected = sorted(set(activation_scales) - set(names))
    if unexpected:
        raise ValueError(
            f"{ACTIVATION_SCALES_FILENAME} has scales for layers that are not quantized, "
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
            continue  # massive activation, left in fp16 by the calibration
        if not np.isfinite(input_scale) or not FP16_MIN_NORMAL <= input_scale:
            raise ValueError(
                f"activation scale of {name} must be finite and at least the smallest normal "
                "fp16 value"
            )
        if f"{name}.weight" not in weights:
            raise ValueError(f"checkpoint has no {name}.weight")
        weight = np.asarray(weights[f"{name}.weight"], dtype=np.float32)
        if weight.ndim == 4:
            packed, weight_scale = quantize_fp8_weight(weight, per_channel=True)
        else:
            packed, weight_scale = quantize_fp8_weight(weight.T, per_channel=False)  # [in, out]
            if weight_scale[0] < FP16_MIN_NORMAL:
                raise ValueError(f"weight scale of {name} is below the smallest normal fp16 value")
        scales[name] = _LayerScales(float(input_scale), _FP8Weight(packed, weight_scale))
    if not scales:
        raise RuntimeError("upernet FP8 self-quantization matched no layer in the checkpoint")
    return UperNetQuantContext(scales=scales)
