# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Kandinsky 2.1 decoder UNet.

``quantization="fp8"`` quantizes the original FP32 checkpoint at build time; no FP8 checkpoint
is needed or written. Each weight is quantized on its own: ``scale = max(abs(weight)) / 448``
per tensor (448 is the largest finite e4m3 value), and the FP8 bytes reach the engine as a
constant. The input of each quantized convolution has a static per-tensor scale, calibrated
once offline with ``calibrate_fp8_scales.py`` (max over 128 Parti prompts through the official
prior and the 50-step Diffusers decoder pipeline at 512x512) and read from
``fp8_activation_scales.json``. Users do not run calibration.

Each quantized convolution of the fp16 UNet graph is built as::

    activation -> Quantize -> Dequantize -> Convolution (+ bias)
    FP8 weight -> Dequantize ---------------^

Both Dequantize layers output fp16, the work type of the fp16 UNet.

Recipe: the UNet convolution recipe of the stable_diffusion family. FP8: the first 3x3
convolution (``conv1``) of every resnet block, including the resnet blocks that down- and
upsample (36 layers). Stays fp16: the resnet ``conv2`` layers, ``conv_in``, ``conv_out``,
``conv_shortcut``, every linear layer (attention and embedding projections), GroupNorm and
attention. The prior, both text towers and the MoVQ decoder are not quantized.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import ml_dtypes
import numpy as np

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
_MIN_ACTIVATION_SCALE = 1e-4 / FP8_E4M3_MAX

# UNet convolutions that run in FP8, matched against the weight name prefix.
QUANTIZED = re.compile(r"(^|\.)(resnets|downsamplers|upsamplers)\.\d+\.conv1$")


def is_quantized(name: str) -> bool:
    """True when the UNet Conv2d ``name`` goes to FP8."""
    return QUANTIZED.search(name) is not None


def scale_key(config, height: int, width: int) -> str:
    """Key of this UNet model config and image size in the activation-scale file."""
    channels = "-".join(str(value) for value in config["block_out_channels"])
    return f"kandinsky21-c{channels}-l{config['layers_per_block']}-{height}x{width}"


def quantize_fp8_weight(weight: np.ndarray) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` and its per-tensor scale ``max(abs(weight)) / 448``."""
    weight = np.asarray(weight, dtype=np.float32)
    amax = float(np.abs(weight).max())
    if not np.isfinite(amax) or amax <= 0:
        raise ValueError("weight tensor has no finite positive amax to scale from")
    scale = amax / FP8_E4M3_MAX
    scaled = np.clip(weight / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    return np.ascontiguousarray(scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)), scale


def require_calibrated(config, height: int, width: int) -> dict[str, float]:
    """The committed activation scales of this UNet and image size, or raise."""
    key = scale_key(config, height, width)
    table = json.loads((Path(__file__).parent / ACTIVATION_SCALES_FILENAME).read_text())
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: {sorted(table)}. "
            "Run calibrate_fp8_scales.py for this checkpoint and image size."
        )
    return table[key]


def activation_scales(config, height: int, width: int, weights) -> dict[str, float]:
    """The committed activation scales of the quantized UNet convolutions, after validating."""
    scales = require_calibrated(config, height, width)
    expected = {
        name[: -len(".weight")]
        for name, value in weights.items()
        if name.endswith(".weight") and value.ndim == 4 and is_quantized(name[: -len(".weight")])
    }
    if set(scales) != expected:
        missing, unknown = sorted(expected - set(scales)), sorted(set(scales) - expected)
        raise ValueError(
            f"FP8 activation scales do not match the UNet: missing {missing[:3]}, "
            f"unknown {unknown[:3]}; run calibrate_fp8_scales.py again"
        )
    for name, value in scales.items():
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"activation scale of {name} must be finite and positive")
    return {name: float(value) for name, value in scales.items()}


def fp8_convolution(graph, x, name, scale, padding, stride):
    """``name`` as an FP8 convolution of the fp16 graph: Q/DQ input, dequantized FP8 weight."""
    import tensorrt as trt

    if graph.dtype != trt.float16:
        raise ValueError("FP8 convolutions need the fp16 work type")
    packed, weight_scale = quantize_fp8_weight(graph.weights[f"{name}.weight"])
    graph.constants.append(packed)
    constant = graph.net.add_constant(
        packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, int(packed.size))
    ).get_output(0)
    weight = graph.net.add_dequantize(
        constant, graph.constant([weight_scale], np.float16), trt.float16
    ).get_output(0)
    scale = max(float(scale), _MIN_ACTIVATION_SCALE)
    quantized = graph.net.add_quantize(x, graph.constant([scale], np.float32), trt.DataType.FP8)
    x = graph.net.add_dequantize(
        quantized.get_output(0), graph.constant([scale], np.float16), trt.float16
    ).get_output(0)
    bias = np.ascontiguousarray(graph.weights[f"{name}.bias"], dtype=np.float16)
    graph.constants.append(bias)
    layer = graph.net.add_convolution_nd(
        x, packed.shape[0], packed.shape[-2:], trt.Weights(), trt.Weights(bias)
    )
    layer.set_input(1, weight)
    layer.padding_nd = (padding, padding)
    layer.stride_nd = (stride, stride)
    layer.name = f"{name}.fp8"
    return layer.get_output(0)
