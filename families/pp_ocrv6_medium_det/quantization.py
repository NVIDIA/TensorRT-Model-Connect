# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the PP-OCRv6 medium detector's dense convolutions.

No FP8 checkpoint of this detector exists, so ``quantization="fp8"`` quantizes the original
FP32 checkpoint at build time. Each quantized convolution gets one weight scale per output
channel, ``max(abs(channel)) / 448`` (448 is the largest finite e4m3 value); the FP8 bytes go
into the engine as a constant and are never stored. The static input scale of each
convolution needs real data, so it was calibrated once offline with
``calibrate_fp8_scales.py`` (max calibration, the ModelOpt ``FP8_DEFAULT_CFG`` statistic) and
is read from ``fp8_activation_scales.json``. Users do not run calibration.

Each quantized convolution becomes::

    activation -> Quantize -> Dequantize(fp16) -> Convolution(+ bias)
    FP8 weight -> Dequantize(fp16, one fp32 scale per output channel) --^

Quantized (90): the dense (one-group) convolutions with 16n input and output channels, that
is stem convolutions 2a, 2b, 3 and 4, both pointwise convolutions of every backbone block, every
neck convolution and the first head convolution. Kept fp16: the first stem convolution
(3 input channels), the depthwise token convolutions, the squeeze-excitation gates and the two
transposed head convolutions (the last has one output channel).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .weights import expected_shapes

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
# Smallest normal fp16 value; a smaller input scale would lose precision as an fp16 constant.
FP16_MIN_NORMAL = 2.0**-14
_KEPT = (
    "convolution.stem1.",
    "token_conv",
    "squeeze_excitation",
    "head.conv_up.",
    "head.conv_final.",
)


def conv_names() -> list[str]:
    """Checkpoint names (without ``.weight``) of the convolutions FP8 quantizes."""
    names = []
    for key, shape in expected_shapes().items():
        if not key.endswith(".weight") or len(shape) != 4 or any(part in key for part in _KEPT):
            continue
        if shape[0] % 16 or shape[1] % 16:
            raise AssertionError(f"{key} has no 16n channels")
        names.append(key.removesuffix(".weight"))
    return sorted(names)


def _abs_sum(array) -> float:
    return float(np.abs(np.asarray(array, dtype=np.float32)).sum(dtype=np.float64))


def scale_key(weights) -> str:
    """Key of this checkpoint in the scale file: weight sums of the first and last quantized layers."""
    first = weights["model.backbone.encoder.convolution.stem2a.convolution.weight"]
    last = weights["head.conv_down.convolution.weight"]
    return f"pp-ocrv6-medium-det-w{_abs_sum(first):.4e}-{_abs_sum(last):.4e}"


def quantize_fp8_conv_weight(weight_fp32) -> tuple[np.ndarray, np.ndarray]:
    """Quantize an ``[out, in, kh, kw]`` weight to e4m3 with one scale per output channel.

    Returns the raw fp8 bytes and ``scale[c] = max(abs(weight[c])) / 448``; the same scales
    dequantize in the engine. An all-zero channel gets scale 1.
    """
    import ml_dtypes

    weight = np.asarray(weight_fp32, dtype=np.float32)
    if weight.ndim != 4:
        raise ValueError(f"expected a 4-D convolution weight, got shape {weight.shape}")
    amax = np.abs(weight).reshape(weight.shape[0], -1).max(axis=1)
    if not np.all(np.isfinite(amax)) or not np.any(amax > 0):
        raise ValueError("convolution weight has no finite positive amax to scale from")
    scale = np.where(amax > 0, amax / FP8_E4M3_MAX, 1.0).astype(np.float32)
    scaled = np.clip(weight / scale.reshape(-1, 1, 1, 1), -FP8_E4M3_MAX, FP8_E4M3_MAX)
    return np.ascontiguousarray(scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)), scale


def load_activation_scales(weights) -> dict:
    """The committed input scales of this checkpoint, or an error when there are none."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(weights)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: {sorted(table)}. "
            "Run calibrate_fp8_scales.py for this checkpoint."
        )
    return table[key]


@dataclass(frozen=True)
class _Conv:
    input_scale: float
    packed: np.ndarray  # [out, in, kh, kw] raw fp8_e4m3 bytes
    weight_scale: np.ndarray  # [out] float32


@dataclass(frozen=True)
class QuantContext:
    """Routes the quantized convolutions through Q/DQ; the others stay fp16."""

    convolutions: dict[str, _Conv]
    keep_alive: list = field(default_factory=list)

    def should_quantize(self, key: str) -> bool:
        return key in self.convolutions

    def convolution(self, network, x, key, bias, *, stride, padding):
        """FP8 input and weight, fp16 bias and output; ``padding`` as the fp16 convolution takes it."""
        import tensorrt as trt

        if x.dtype != trt.float16:
            raise ValueError(f"pp_ocrv6_medium_det FP8 needs an fp16 activation, got {x.dtype}")
        conv = self.convolutions[key]
        input_scale = np.full((1,), conv.input_scale, dtype=np.float16)
        weight_scale = np.ascontiguousarray(conv.weight_scale)
        bias = None if bias is None else np.ascontiguousarray(bias, dtype=np.float16)
        # trt.Weights holds a raw pointer, so the buffers must outlive the build.
        self.keep_alive.extend((input_scale, weight_scale, bias))
        scale = network.add_constant((), trt.Weights(input_scale)).get_output(0)
        quantized = network.add_quantize(x, scale, trt.DataType.FP8).get_output(0)
        x = network.add_dequantize(quantized, scale, trt.float16).get_output(0)
        packed = conv.packed
        weight = network.add_constant(
            tuple(int(dim) for dim in packed.shape),
            trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size),
        ).get_output(0)
        # fp32 scales: a per-channel weight scale can be below the smallest normal fp16 value.
        channel_scale = network.add_constant(weight_scale.shape, trt.Weights(weight_scale))
        weight = network.add_dequantize(weight, channel_scale.get_output(0), trt.float16)
        weight.axis = 0
        layer = network.add_convolution_nd(
            x,
            int(packed.shape[0]),
            tuple(int(dim) for dim in packed.shape[2:]),
            trt.Weights(trt.float16),
            trt.Weights(bias) if bias is not None else trt.Weights(trt.float16),
        )
        layer.set_input(1, weight.get_output(0))
        layer.name = key
        layer.stride_nd = (stride, stride)
        layer.padding_nd = (padding, padding) if isinstance(padding, int) else padding
        return layer.get_output(0)


class QuantizedWeights(dict):
    """Engine weights plus the FP8 convolutions that replace some of them in the graph."""

    def __init__(self, weights, quant: QuantContext):
        super().__init__(weights)
        self.quant = quant


def quantize_fp8(weights, precision) -> QuantContext:
    """Quantize the dense convolutions of FP32 ``weights`` and pair them with their input scales."""
    if precision != "fp16":
        raise ValueError(f"pp_ocrv6_medium_det FP8 needs precision fp16, got {precision!r}")
    scales = load_activation_scales(weights)
    names = conv_names()
    unexpected = sorted(set(scales) - set(names))
    if unexpected:
        raise ValueError(
            f"{ACTIVATION_SCALES_FILENAME} has a scale for {unexpected[0]}, which is not quantized"
        )
    convolutions = {}
    for name in names:
        if name not in scales:
            raise ValueError(f"{name} has no activation scale in {ACTIVATION_SCALES_FILENAME}")
        scale = scales[name]
        if scale is None:
            continue  # left fp16 by the calibration
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"activation scale of {name} must be finite and positive")
        if scale < FP16_MIN_NORMAL:
            raise ValueError(f"activation scale of {name} is below the smallest normal fp16 value")
        packed, weight_scale = quantize_fp8_conv_weight(weights[name + ".weight"])
        convolutions[name] = _Conv(float(scale), packed, weight_scale)
    if not convolutions:
        raise RuntimeError("pp_ocrv6_medium_det FP8 quantization matched no convolution")
    return QuantContext(convolutions)
