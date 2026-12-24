# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the DDPM UNet convolutions.

``quantization="fp8"`` quantizes the original FP32 checkpoint at build time; no FP8 checkpoint
is needed or written. Each weight is quantized on its own: ``scale = max(abs(weight)) / 448``
per tensor (448 is the largest finite e4m3 value), and the FP8 bytes reach the engine as a
constant. The input of each quantized convolution has a static per-tensor scale, calibrated once
offline with ``calibrate_fp8_scales.py`` (max over 64 seeds x 100 sampling steps that cover the
whole timestep range) and read from ``fp8_activation_scales.json``. Users do not run calibration.

Each quantized convolution becomes::

    activation -> Quantize -> Dequantize -> Convolution (+ bias)
    FP8 weight -> Dequantize ---------------^

Both Dequantize layers output fp16, the work type of the fp16 engine.

Recipe: the UNet convolution recipe of the stable_diffusion family. Quantized: the first 3x3
convolution of every resnet block and the down- and upsampling convolutions. Stays fp16:

  ``conv_in``, ``conv_out``    First and last layer, the most error sensitive.
  ``conv_shortcut``            1x1 convolution on the skip concatenation.
  resnet ``conv2``             Second 3x3 convolution of every resnet block. With it in FP8
                               the image error doubled (20-step RMSE 0.0080 instead of 0.0045)
                               for no speed gain.
  Linear layers                Time embedding and attention projections: small GEMMs.
  GroupNorm, attention scores and softmax.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
SUPPORTED_QUANTIZATIONS = ("fp8",)
_MIN_ACTIVATION_SCALE = 1e-4 / FP8_E4M3_MAX

# Convolutions that stay fp16, matched against the module name (weight key without ".weight").
EXCLUDED = (
    r"^conv_in$",
    r"^conv_out$",
    r"(^|\.)conv_shortcut$",
    r"(^|\.)resnets\.\d+\.conv2$",
)
_EXCLUDED = tuple(re.compile(pattern) for pattern in EXCLUDED)


def is_quantized(name: str, weight_rank: int) -> bool:
    """True when the module ``name`` with a weight of ``weight_rank`` dimensions goes to FP8."""
    return weight_rank == 4 and not any(pattern.search(name) for pattern in _EXCLUDED)


def quantized_names(weights) -> list[str]:
    """Module names of the UNet convolutions that go to FP8."""
    return sorted(
        key[: -len(".weight")]
        for key, value in weights.items()
        if key.endswith(".weight") and is_quantized(key[: -len(".weight")], np.ndim(value))
    )


def scale_key(config: dict) -> str:
    """Key of this UNet model config in the activation-scale file."""
    channels = "-".join(str(value) for value in config["block_out_channels"])
    return f"ddpm-c{channels}-l{config['layers_per_block']}-s{config['sample_size']}"


def quantize_fp8_weight(weight: np.ndarray) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` and its per-tensor scale ``max(abs(weight)) / 448``."""
    weight = np.asarray(weight, dtype=np.float32)
    amax = float(np.abs(weight).max())
    if not np.isfinite(amax) or amax <= 0:
        raise ValueError("weight tensor has no finite positive amax to scale from")
    scale = amax / FP8_E4M3_MAX
    scaled = np.clip(weight / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    return np.ascontiguousarray(scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)), scale


def load_activation_scales(key: str) -> dict[str, float]:
    """The committed activation scales of one UNet model config, or raise."""
    table = json.loads((Path(__file__).parent / ACTIVATION_SCALES_FILENAME).read_text())
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: {sorted(table)}. "
            "Run calibrate_fp8_scales.py for this checkpoint."
        )
    return table[key]


class QuantContext:
    """Builds the FP8 convolutions; every other layer keeps the work type of the graph."""

    def __init__(self, scales: dict[str, float]) -> None:
        self.scales = dict(scales)
        # trt.Weights holds a raw pointer, so the buffers must outlive the build.
        self.keep_alive: list[np.ndarray] = []

    def should_quantize(self, name: str) -> bool:
        return name in self.scales

    def _scalar(self, network, value: float, dtype=trt.float32):
        array = np.asarray([value], dtype=np.float32)
        self.keep_alive.append(array)
        tensor = network.add_constant((1,), trt.Weights(array)).get_output(0)
        return tensor if dtype == trt.float32 else network.add_cast(tensor, dtype).get_output(0)

    def conv(self, network, x, weight, bias, name: str):
        """Convolution layer ``name`` with an FP8 input and an FP8 weight, fp16 output."""
        packed, weight_scale = quantize_fp8_weight(weight)
        self.keep_alive.append(packed)
        constant = network.add_constant(
            packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, int(packed.size))
        ).get_output(0)
        weight_dq = network.add_dequantize(
            constant, self._scalar(network, weight_scale, trt.float16), trt.float16
        ).get_output(0)
        scale = max(float(self.scales[name]), _MIN_ACTIVATION_SCALE)
        quantized = network.add_quantize(x, self._scalar(network, scale), trt.DataType.FP8)
        x_dq = network.add_dequantize(
            quantized.get_output(0), self._scalar(network, scale, trt.float16), trt.float16
        ).get_output(0)
        bias = np.ascontiguousarray(bias, dtype=np.float16)
        self.keep_alive.append(bias)
        layer = network.add_convolution_nd(
            x_dq, packed.shape[0], tuple(packed.shape[-2:]), trt.Weights(), trt.Weights(bias)
        )
        layer.set_input(1, weight_dq)
        return layer


def quant_context(weights, config: dict) -> QuantContext:
    """Pair the committed activation scales with the checkpoint, after validating both."""
    scales = load_activation_scales(scale_key(config))
    names = quantized_names(weights)
    missing = [name for name in names if name not in scales]
    if missing:
        raise ValueError(
            f"no activation scale for {len(missing)} UNet convolutions, e.g. {missing[:3]}; "
            "run calibrate_fp8_scales.py again"
        )
    unknown = sorted(set(scales) - set(names))
    if unknown:
        raise ValueError(f"activation scales for layers that are not quantized, e.g. {unknown[:3]}")
    for name in names:
        if not np.isfinite(scales[name]) or scales[name] <= 0:
            raise ValueError(f"activation scale of {name} must be finite and positive")
    return QuantContext({name: float(scales[name]) for name in names})
