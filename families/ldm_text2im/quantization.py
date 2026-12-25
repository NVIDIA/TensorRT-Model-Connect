# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the LDM text-to-image UNet (Conv2d and Linear layers).

``quantization="fp8"`` quantizes the original UNet at build time; no FP8 checkpoint is needed or
written. Each quantized weight gets one scale, ``max(abs(weight)) / 448`` (448 is the largest
finite e4m3 value), computed from the checkpoint weight at build time. The activation scale of
each layer input needs real denoising activations, so it was calibrated once offline with
``calibrate_fp8_scales.py`` (static per-tensor scale, ``max(abs(input)) / 448`` over 128 prompts
and the whole 50-step DDIM schedule, with and without guidance) and is read from
``fp8_activation_scales.json``. Users do not run calibration.

Recipe: the public ModelOpt diffusers / TensorRT demo recipe for UNets, as in the
``stable_diffusion`` and ``lcm`` families. Every Conv2d and Linear is quantized except the
layers in ``EXCLUDED``. Each quantized layer is exported as::

    activation -> QuantizeLinear -> DequantizeLinear -> Conv or MatMul -> + bias
    weight     -> QuantizeLinear -> DequantizeLinear --^

TensorRT folds the weight QuantizeLinear into an FP8 constant. Both DequantizeLinear layers
output fp16, so the convolution or GEMM writes fp16.

Stays in fp16:

  ``conv_in``, ``conv_out``    The most error sensitive layers.
  ``conv_shortcut``            1x1 convolution on the skip concatenation.
  resnet ``conv2``             Second 3x3 convolution of every resnet block.
  ``time_emb_proj``, ``time_embedding``
                               Tiny GEMMs on the conditioning vector; no gain.
  attention ``to_out.0``       TensorRT 11.5 cannot build an FP8 Quantize right after a fused
                               attention.
  attention score matmuls      Fused fp16 attention.
  GroupNorm, LayerNorm, the LDMBert text encoder and the VAE decoder.

Only the ``CompVis/ldm-text2im-large-256`` UNet at 256x256 is calibrated (see ``scale_key``); a
build whose UNet weights do not reproduce the stored weight maxima is refused.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
SUPPORTED_QUANTIZATIONS = ("fp8",)
# QuantizeLinear / DequantizeLinear with an FP8 zero point need ONNX opset 19.
ONNX_OPSET = 19
# Build-route knob that turns off TensorRT's fused dual-GEMM kernel.
_DUAL_GEMM_KNOB = "peep:match_dual_gemm"
_MIN_ACTIVATION_SCALE = 1e-4 / FP8_E4M3_MAX

# Layers that stay fp16, matched against the module name.
EXCLUDED = (
    r"^conv_in$",
    r"^conv_out$",
    r"(^|\.)conv_shortcut$",
    r"(^|\.)resnets\.\d+\.conv2$",
    r"(^|\.)time_emb_proj$",
    r"^time_embedding\.",
    r"\.to_out\.0$",
)
_EXCLUDED = tuple(re.compile(pattern) for pattern in EXCLUDED)


def is_quantized(name: str, module) -> bool:
    """True when the UNet module ``name`` is a Conv2d or Linear that goes to FP8."""
    import torch

    return isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)) and not any(
        pattern.search(name) for pattern in _EXCLUDED
    )


def quantized_names(unet) -> list[str]:
    """Module names of the UNet layers that go to FP8."""
    return sorted(name for name, module in unet.named_modules() if is_quantized(name, module))


# The calibrated UNet config; a key missing from config.json takes the diffusers default.
_CALIBRATED_UNET = {
    "block_out_channels": ([320, 640, 1280, 1280], [320, 640, 1280, 1280]),
    "layers_per_block": (2, 2),
    "cross_attention_dim": (1280, 1280),
    "attention_head_dim": (8, 8),
    "in_channels": (4, 4),
    "sample_size": (32, None),
}


def scale_key(unet_config) -> str:
    """Key of this UNet and image size in the activation-scale file, or raise when unsupported.

    ``unet_config`` is the UNet ``config.json`` mapping. Another checkpoint with the same config
    has other weights; ``quantize_unet`` refuses it by its weight maxima.
    """
    for key, (expected, default) in _CALIBRATED_UNET.items():
        value = unet_config.get(key, default)
        if (list(value) if isinstance(value, (list, tuple)) else value) != expected:
            raise NotImplementedError(
                "ldm_text2im FP8 quantization covers the ldm-text2im-large-256 UNet only; "
                f"other UNet configs are not calibrated ({key}={value!r})"
            )
    return "ldm-text2im-large-256-s256"


def load_activation_scales(key: str, path: Path | None = None) -> dict:
    """Return the committed entry (``activation_scales``, ``weight_amax``) of one model config."""
    path = path or Path(__file__).with_name(ACTIVATION_SCALES_FILENAME)
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(f"ldm_text2im FP8 builds require {path}, which was not found") from error
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: {sorted(table)}. "
            "Run calibrate_fp8_scales.py for this model."
        )
    return table[key]


def weight_scale(weight) -> float:
    """``max(abs(weight)) / 448``: the Quantize and Dequantize scale of one weight."""
    amax = float(weight.detach().float().abs().max())
    if not amax > 0 or amax == float("inf"):
        raise ValueError("weight tensor has no finite positive amax to scale from")
    return amax / FP8_E4M3_MAX


def _fp8_qdq_function():
    import torch

    class FP8QuantizeDequantize(torch.autograd.Function):
        """Per-tensor FP8 e4m3 quantize then dequantize; exports as ONNX Q/DQ."""

        @staticmethod
        def forward(ctx, tensor, scale):
            scaled = (tensor / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
            return scaled.to(torch.float8_e4m3fn).to(tensor.dtype) * scale

        @staticmethod
        def symbolic(g, tensor, scale):
            dtype = torch.float16 if tensor.type().scalarType() == "Half" else torch.float32
            scale_value = g.op("Constant", value_t=torch.tensor(scale, dtype=dtype))
            zero_point = g.op("Constant", value_t=torch.zeros((), dtype=torch.float8_e4m3fn))
            quantized = g.op("QuantizeLinear", tensor, scale_value, zero_point)
            return g.op("DequantizeLinear", quantized, scale_value, zero_point)

    return FP8QuantizeDequantize


def quantize_dequantize(tensor, scale: float):
    """FP8 fake quantization of ``tensor`` with one scale (Q/DQ in the exported graph)."""
    return _fp8_qdq_function().apply(tensor, float(scale))


def _wrappers():
    import torch
    import torch.nn.functional as functional

    class FP8Conv2d(torch.nn.Module):
        def __init__(self, conv, activation_scale: float):
            super().__init__()
            self.conv = conv
            self.activation_scale = max(float(activation_scale), _MIN_ACTIVATION_SCALE)
            self.weight_scale = weight_scale(conv.weight)

        def forward(self, tensor):
            conv = self.conv
            return functional.conv2d(
                quantize_dequantize(tensor, self.activation_scale),
                quantize_dequantize(conv.weight, self.weight_scale),
                conv.bias,
                conv.stride,
                conv.padding,
                conv.dilation,
                conv.groups,
            )

    class FP8Linear(torch.nn.Module):
        def __init__(self, linear, activation_scale: float):
            super().__init__()
            self.linear = linear
            self.activation_scale = max(float(activation_scale), _MIN_ACTIVATION_SCALE)
            self.weight_scale = weight_scale(linear.weight)

        def forward(self, tensor):
            return functional.linear(
                quantize_dequantize(tensor, self.activation_scale),
                quantize_dequantize(self.linear.weight, self.weight_scale),
                self.linear.bias,
            )

    return FP8Conv2d, FP8Linear


def quantize_unet(unet, entry: dict) -> int:
    """Replace the recipe's UNet layers with FP8 Q/DQ layers in place; return their count.

    ``entry`` is the committed table entry: the activation scale and the calibrated weight
    maximum of every quantized layer. Weights that do not reproduce those maxima are refused.
    """
    import torch

    scales, expected_amax = entry["activation_scales"], entry["weight_amax"]
    modules = dict(unet.named_modules())
    names = quantized_names(unet)
    missing = [name for name in names if name not in scales or name not in expected_amax]
    if missing:
        raise ValueError(
            f"no FP8 activation scale for {len(missing)} ldm_text2im UNet layers, e.g. "
            f"{missing[:3]}; run calibrate_fp8_scales.py again"
        )
    unknown = sorted(set(scales) - set(names))
    if unknown:
        raise ValueError(f"FP8 scales for layers that are not quantized: {unknown[:3]}")
    for name in names:
        amax = float(modules[name].weight.detach().float().abs().max())
        if abs(amax - expected_amax[name]) > 1e-3 * expected_amax[name]:
            raise NotImplementedError(
                "the ldm_text2im FP8 scales were calibrated for the CompVis/ldm-text2im-large-256 "
                f"UNet weights and do not match these weights ({name}); run "
                "calibrate_fp8_scales.py for them"
            )
    conv_wrapper, linear_wrapper = _wrappers()
    for name in names:
        value = float(scales[name])
        if not value > 0 or value == float("inf"):
            raise ValueError(f"FP8 activation scale of {name} must be finite and positive")
        parent_name, _, child = name.rpartition(".")
        parent = modules[parent_name] if parent_name else unet
        module = modules[name]
        wrapper = conv_wrapper if isinstance(module, torch.nn.Conv2d) else linear_wrapper
        setattr(parent, child, wrapper(module, value))
    return len(names)


def configure_build(config) -> None:
    """Apply the FP8 build options and keep layer names for kernel inspection."""
    import tensorrt as trt

    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    # TensorRT's fused dual-GEMM kernel can fail to compile with scalar-scale FP8.
    # The route is set only when this TensorRT build lists the knob.
    if _DUAL_GEMM_KNOB in getattr(config, "all_build_routes", ""):
        config.build_route = f"-{_DUAL_GEMM_KNOB}=off"
