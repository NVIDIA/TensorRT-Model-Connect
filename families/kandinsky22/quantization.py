# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Kandinsky 2.2 decoder UNet.

``quantization="fp8"`` quantizes the original FP32 checkpoint at build time; no FP8 checkpoint
is needed or written. Each weight is quantized on its own: ``scale = max(abs(weight)) / 448``
per tensor (448 is the largest finite e4m3 value), and the FP8 bytes reach the engine as a
constant. The input of each quantized convolution has a static per-tensor scale, calibrated
once offline with ``calibrate_fp8_scales.py`` (max over 128 Parti prompts through the official
prior and the 50-step Diffusers decoder pipeline) and read from ``fp8_activation_scales.json``.
Users do not run calibration.

The family graph comes from ONNX. After the parser created the fp16 network, every quantized
convolution is replaced by::

    activation -> Quantize -> Dequantize -> Convolution (+ bias)
    FP8 weight -> Dequantize ---------------^

Both Dequantize layers output fp16, the work type of the fp16 engine.

Recipe: the UNet convolution recipe of the stable_diffusion family. FP8: the first 3x3
convolution (``conv1``) of every resnet block, including the resnet blocks that down- and
upsample (36 layers). Stays fp16:

  ``conv2`` of the resnet blocks  Measured: also quantizing them gives 1.06x more UNet speed
                                  but doubles the image error (LPIPS 0.026 -> 0.047).
  ``conv_in``, ``conv_out``       First and last layer, the most error sensitive.
  ``conv_shortcut``               1x1 convolutions on the skip concatenations.
  Linear layers                   Measured: FP8 attention q/k/v projections make the UNet
                                  slower; the embedding projections have few rows.
  GroupNorm, attention and the MoVQ decoder.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import ml_dtypes
import numpy as np

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
SUPPORTED_QUANTIZATIONS = ("fp8",)
_MIN_ACTIVATION_SCALE = 1e-4 / FP8_E4M3_MAX

# UNet convolutions that run in FP8, matched against the module name.
QUANTIZED = re.compile(r"(^|\.)(resnets|downsamplers|upsamplers)\.\d+\.conv1$")


def is_quantized(name: str) -> bool:
    """True when the UNet Conv2d ``name`` goes to FP8."""
    return QUANTIZED.search(name) is not None


def quantized_weights(model, select=is_quantized) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """FP32 weight and bias of every UNet Conv2d that goes to FP8, by module name."""
    import torch

    found = {}
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Conv2d) and select(name):
            found[name] = (
                module.weight.detach().to(torch.float32).cpu().numpy(),
                module.bias.detach().to(torch.float32).cpu().numpy(),
            )
    return found


def scale_key(config) -> str:
    """Key of this UNet model config in the activation-scale file."""
    channels = "-".join(str(value) for value in config["block_out_channels"])
    return f"kandinsky22-c{channels}-l{config['layers_per_block']}-s{config['sample_size']}"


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


def module_name(layer_name: str) -> str:
    """UNet module of an ONNX node: ``/model/down_blocks.0/resnets.1/conv1/Conv`` gives
    ``down_blocks.0.resnets.1.conv1``."""
    parts = [part for part in layer_name.split("/") if part]
    if len(parts) < 3 or parts[0] != "model":
        return ""
    return ".".join(parts[1:-1])


class QuantContext:
    """FP8 weights and activation scales of the quantized convolutions, by module name."""

    def __init__(self, weights: dict, scales: dict[str, float]) -> None:
        if set(weights) != set(scales):
            raise ValueError("FP8 weights and activation scales name different convolutions")
        self.weights, self.scales = dict(weights), dict(scales)
        # trt.Weights holds a raw pointer, so the buffers must outlive the build.
        self.keep_alive: list[np.ndarray] = []

    def _scalar(self, network, value: float, dtype):
        import tensorrt as trt

        array = np.asarray([value], dtype=np.float32)
        self.keep_alive.append(array)
        tensor = network.add_constant((1,), trt.Weights(array)).get_output(0)
        return tensor if dtype == trt.float32 else network.add_cast(tensor, dtype).get_output(0)

    def _fp8_pair(self, network, name, activation, weight):
        """Quantize-dequantized activation and dequantized FP8 weight, both fp16."""
        import tensorrt as trt

        packed, weight_scale = quantize_fp8_weight(weight)
        self.keep_alive.append(packed)
        constant = network.add_constant(
            packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, int(packed.size))
        ).get_output(0)
        weight_dq = network.add_dequantize(
            constant, self._scalar(network, weight_scale, trt.float16), trt.float16
        ).get_output(0)
        scale = max(float(self.scales[name]), _MIN_ACTIVATION_SCALE)
        quantized = network.add_quantize(
            activation, self._scalar(network, scale, trt.float32), trt.DataType.FP8
        )
        x_dq = network.add_dequantize(
            quantized.get_output(0), self._scalar(network, scale, trt.float16), trt.float16
        ).get_output(0)
        return x_dq, weight_dq

    def _convolution(self, network, layer, name):
        import tensorrt as trt

        layer.__class__ = trt.IConvolutionLayer
        weight, bias = self.weights[name]
        if weight.ndim != 4 or tuple(weight.shape) != (
            layer.num_output_maps,
            weight.shape[1],
            *layer.kernel_size_nd,
        ):
            raise ValueError(f"{name}: weight {weight.shape} does not match the parsed layer")
        x_dq, weight_dq = self._fp8_pair(network, name, layer.get_input(0), weight)
        bias16 = np.ascontiguousarray(bias, dtype=np.float16)
        self.keep_alive.append(bias16)
        conv = network.add_convolution_nd(
            x_dq, weight.shape[0], layer.kernel_size_nd, trt.Weights(), trt.Weights(bias16)
        )
        conv.set_input(1, weight_dq)
        conv.stride_nd, conv.dilation_nd = layer.stride_nd, layer.dilation_nd
        conv.num_groups, conv.padding_mode = layer.num_groups, layer.padding_mode
        conv.pre_padding, conv.post_padding = layer.pre_padding, layer.post_padding
        conv.name = layer.name + "_fp8"
        return conv

    def apply(self, network) -> list[str]:
        """Replace every quantized convolution of the parsed network; return their names."""
        import tensorrt as trt

        layers = [network.get_layer(index) for index in range(network.num_layers)]
        done = []
        for layer in layers:
            name = module_name(layer.name)
            if name not in self.scales:
                continue
            if layer.type != trt.LayerType.CONVOLUTION:
                continue
            replacement = self._convolution(network, layer, name)
            if name in done:
                raise ValueError(f"{name} appears twice in the parsed network")
            old, new = layer.get_output(0), replacement.get_output(0)
            for other in layers:
                for index in range(other.num_inputs):
                    tensor = other.get_input(index)
                    if other is not layer and tensor is not None and tensor.name == old.name:
                        other.set_input(index, new)
            if any(network.get_output(i).name == old.name for i in range(network.num_outputs)):
                raise ValueError(f"{name} feeds an engine output and cannot be replaced")
            done.append(name)
        missing = sorted(set(self.scales) - set(done))
        if missing:
            raise ValueError(
                f"{len(missing)} quantized convolutions not found in the graph: {missing[:3]}"
            )
        return done


def quant_context(model) -> QuantContext:
    """Pair the committed activation scales with the checkpoint's convolutions, after validating."""
    weights = quantized_weights(model)
    scales = load_activation_scales(scale_key(model.config))
    missing = sorted(set(weights) - set(scales))
    if missing:
        raise ValueError(
            f"no activation scale for {len(missing)} UNet convolutions, e.g. {missing[:3]}; "
            "run calibrate_fp8_scales.py again"
        )
    unknown = sorted(set(scales) - set(weights))
    if unknown:
        raise ValueError(f"activation scales for layers that are not quantized, e.g. {unknown[:3]}")
    for name, value in scales.items():
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"activation scale of {name} must be finite and positive")
    return QuantContext(weights, {name: float(value) for name, value in scales.items()})
