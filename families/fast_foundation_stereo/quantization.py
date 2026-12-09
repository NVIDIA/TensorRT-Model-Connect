# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the feature-engine convolutions.

FP8 (``quantization="fp8"``) quantizes the original checkpoint at build time, because no FP8
checkpoint of this model exists. It covers the 2-D convolutions of the feature engine (the
EdgeNeXt-style encoder, its decoder and the 2x stem) that have ``groups == 1`` and input and
output channels that are multiples of 16. Each one becomes::

    input -> (Cast fp16) -> Quantize -> Dequantize(fp16) -> Convolution(+bias) -> (Cast back)
    FP8 kernel -> Dequantize(fp16, axis 0) -------------------^

The kernel scale is per output channel, ``max(abs(kernel)) / 448`` (448 is the largest finite
e4m3 value), computed at build time; nothing FP8 is stored. The input scale is static and per
tensor: ``max(abs(input)) / 448`` from the official PyTorch model under fp16 autocast on the
calibration scenes (the ModelOpt max-calibration statistic), stored in
``fp8_activation_scales.json`` by ``calibrate_fp8_scales.py``. Users do not run calibration.

Kept in fp16 on purpose: depthwise and grouped convolutions, convolutions with fewer than 16 or
non-multiple-of-16 channels, deconvolutions, the GEMMs and the whole post engine (cost volume,
3-D aggregation, GRU refinement, family plugins). Measured: FP8 in the post engine gives no
speed and no size gain (see README).

A convolution whose calibrated input scale is more than 20 times the median of the other
quantized convolutions has a massive activation: its entry is ``null`` and it stays in fp16 on
purpose. An eligible convolution missing from the file is an error.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import ml_dtypes
import numpy as np

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
SUPPORTED = ("fp8",)
# Modules of the feature engine (the post engine stays fp16).
FEATURE_PREFIXES = ("feature.", "stem_2.")
# Smallest normal fp16 value: a Q/DQ scale is an fp16 constant, so it must not be smaller.
_FP16_MIN_NORMAL = 2.0**-14


def eligible(module: Any) -> bool:
    """True for a 2-D convolution TensorRT runs as an FP8 convolution (groups 1, channels % 16)."""
    weight = getattr(module, "weight", None)
    if weight is None or len(tuple(weight.shape)) != 4:
        return False
    return (
        int(module.groups) == 1
        and int(module.in_channels) % 16 == 0
        and int(module.out_channels) % 16 == 0
    )


def feature_convolutions(model: Any) -> dict[str, Any]:
    """Name -> module of every eligible ``Conv2d`` of the feature engine, in model order."""
    import torch

    return {
        name: module
        for name, module in model.named_modules()
        if name.startswith(FEATURE_PREFIXES)
        and isinstance(module, torch.nn.Conv2d)
        and eligible(module)
    }


def _abs_sum(value: Any) -> float:
    if hasattr(value, "detach"):
        value = value.detach().cpu().float().numpy()
    return float(np.abs(np.asarray(value, dtype=np.float32)).sum(dtype=np.float64))


def scale_key(convolutions: dict[str, Any]) -> str:
    """Key of this checkpoint's entry in the scale file.

    The fixed build profile (704 x 704, 192 disparities, 8 iterations), the number of eligible
    feature convolutions and the kernel sums (5 significant digits) of the first and last one,
    so another checkpoint does not reuse the table.
    """
    if not convolutions:
        raise ValueError("the checkpoint has no eligible feature convolution")
    modules = list(convolutions.values())
    return (
        f"ffs-feature-704x704-d192-i8-c{len(modules)}"
        f"-w{_abs_sum(modules[0].weight):.4e}-{_abs_sum(modules[-1].weight):.4e}"
    )


def load_activation_scales(key: str) -> dict[str, float | None]:
    """The committed input scales of this checkpoint, or raise when none exist."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: {sorted(table)}. "
            "Run calibrate_fp8_scales.py for this checkpoint."
        )
    return table[key]


def quantize_fp8_kernel(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-output-channel FP8 e4m3 kernel: raw bytes and ``scale = max(abs(channel)) / 448``.

    A channel whose scale would be below the smallest normal fp16 value uses that value
    (the kernel then uses the lower part of the FP8 range); an all-zero channel gets scale 1.
    """
    weight = np.asarray(weight, dtype=np.float32)
    if not np.isfinite(weight).all():
        raise ValueError("kernel has non-finite values")
    amax = np.abs(weight).max(axis=tuple(range(1, weight.ndim)))
    scale = np.where(amax > 0, np.maximum(amax / FP8_E4M3_MAX, _FP16_MIN_NORMAL), 1.0)
    scale = scale.astype(np.float32)
    scaled = weight / scale.reshape((-1,) + (1,) * (weight.ndim - 1))
    packed = np.clip(scaled, -FP8_E4M3_MAX, FP8_E4M3_MAX).astype(ml_dtypes.float8_e4m3fn)
    return np.ascontiguousarray(packed.view(np.uint8)), scale


@dataclass
class FeatureFP8:
    """Input scale per quantized convolution, keyed by the checkpoint module."""

    scales: dict[int, float]  # id(module) -> input scale
    names: dict[int, str]  # id(module) -> module name
    built: list[str] = field(default_factory=list)

    def input_scale(self, module: Any) -> float | None:
        """Scale of ``module`` (or of the convolution a folded module came from), else None."""
        source = getattr(module, "source", module)
        return self.scales.get(id(source))


def feature_fp8_context(model: Any, quantization: str) -> FeatureFP8:
    """Pair every eligible feature convolution of ``model`` with its committed input scale."""
    if quantization not in SUPPORTED:
        raise NotImplementedError(
            f"fast_foundation_stereo supports quantization {list(SUPPORTED)} or none; "
            f"got {quantization!r}"
        )
    state = model.state_dict()
    if any(key.endswith(("weight_scale", "input_scale", "_amax")) for key in state):
        raise ValueError(
            "the checkpoint is already quantized; FP8 self-quantization needs the original"
        )
    convolutions = feature_convolutions(model)
    table = load_activation_scales(scale_key(convolutions))
    unexpected = sorted(set(table) - set(convolutions))
    if unexpected:
        raise ValueError(
            f"{ACTIVATION_SCALES_FILENAME} has scales for convolutions that are not quantized, "
            f"for example {unexpected[0]}; run calibrate_fp8_scales.py"
        )
    scales: dict[int, float] = {}
    names: dict[int, str] = {}
    for name, module in convolutions.items():
        if name not in table:
            raise ValueError(
                f"{name} has no activation scale in {ACTIVATION_SCALES_FILENAME}; "
                "run calibrate_fp8_scales.py"
            )
        value = table[name]
        if value is None:
            continue  # massive activation, left in fp16 by the calibration
        value = float(value)
        if not np.isfinite(value) or value < _FP16_MIN_NORMAL:
            raise ValueError(f"activation scale of {name} must be finite and >= 2**-14")
        scales[id(module)] = value
        names[id(module)] = name
    if not scales:
        raise RuntimeError("FP8 self-quantization matched no convolution in the checkpoint")
    return FeatureFP8(scales=scales, names=names)


def add_fp8_convolution(graph: Any, tensor: Any, module: Any, input_scale: float) -> Any:
    """Add one FP8 Q/DQ 2-D convolution; returns the output in the input's dtype."""
    trt = graph.trt
    network = graph.network
    keep = graph._weight_buffers
    output_dtype = tensor.dtype

    def fp16_constant(values: np.ndarray) -> Any:
        array = np.ascontiguousarray(np.asarray(values, dtype=np.float16).reshape(-1))
        keep.append(array)
        return network.add_constant(tuple(array.shape), trt.Weights(array)).get_output(0)

    tensor = graph.cast(tensor, trt.float16)
    act_scale = fp16_constant(np.asarray([input_scale]))
    quantized = network.add_quantize(tensor, act_scale, trt.DataType.FP8)
    activation = network.add_dequantize(quantized.get_output(0), act_scale, trt.float16).get_output(
        0
    )

    packed, kernel_scale = quantize_fp8_kernel(graph._array(module.weight, np.float32))
    keep.append(packed)
    kernel = network.add_constant(
        tuple(packed.shape), trt.Weights(trt.DataType.FP8, packed.ctypes.data, int(packed.size))
    ).get_output(0)
    kernel = network.add_dequantize(kernel, fp16_constant(kernel_scale), trt.float16)
    kernel.axis = 0
    bias = getattr(module, "bias", None)
    if bias is not None:
        bias_array = graph._array(bias, np.float16)
        keep.append(bias_array)
        biases = trt.Weights(bias_array)
    else:
        biases = trt.Weights()
    layer = network.add_convolution_nd(
        activation,
        int(module.out_channels),
        graph._tuple(module.kernel_size, 2),
        trt.Weights(),
        biases,
    )
    layer.set_input(1, kernel.get_output(0))
    layer.stride_nd = graph._tuple(module.stride, 2)
    layer.padding_nd = graph._tuple(module.padding, 2)
    layer.dilation_nd = graph._tuple(module.dilation, 2)
    return graph.cast(layer.get_output(0), output_dtype)
