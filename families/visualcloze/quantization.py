# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the VisualCloze fill transformer.

``quantization="fp8"`` (precision bf16) quantizes the BF16 weights of the fill
transformer while the denoiser plan is built. Nothing derived from the weights is
stored: the per-tensor activation scales are calibrated in the same build. The BF16
Diffusers pipeline runs ``CALIBRATION_STEPS`` steps of eight generated example tasks
(``calibration_cases``: procedural images and fixed prompts, no data files), and each
quantized projection takes ``max(abs(input)) / 448`` over all steps, the statistic of
ModelOpt's max calibration.

Recipe (the FLUX DiT FP8 layer list, minus the projections TensorRT 11.5 cannot build):

* double-stream blocks: ``attn.to_q``, ``to_k``, ``to_v``, ``add_q_proj``,
  ``add_k_proj``, ``add_v_proj``, ``ff.net.0.proj``, ``ff.net.2``,
  ``ff_context.net.0.proj``, ``ff_context.net.2``;
* single-stream blocks: ``attn.to_q``, ``to_k``, ``to_v``, ``proj_mlp`` and the
  feed-forward columns of ``proj_out`` (``proj_out`` is split into its attention
  and feed-forward parts, which sum to the original projection).

The attention output projections (``attn.to_out.0``, ``attn.to_add_out``) and the
attention columns of ``proj_out`` stay BF16: with an FP8 Quantize on the attention
output, TensorRT 11.5 fuses it into the attention and finds no implementation. The
modulation, embedders, final layer, text encoders and VAE stay BF16.

FP8 (e4m3), per-tensor weight scale ``max(abs(weight)) / 448``::

    activation -> Quantize -> Dequantize -> MatMul (+ bias)
    FP8 weight -> Dequantize ------------^

Every Dequantize outputs bf16, so each matrix multiply writes bf16 as in the BF16 build.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

FP8_E4M3_MAX = 448.0
CALIBRATION_STEPS = 30
_MIN_SCALE = 1e-4 / FP8_E4M3_MAX
DOUBLE_PROJECTIONS = (
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.add_q_proj",
    "attn.add_k_proj",
    "attn.add_v_proj",
    "ff.net.0.proj",
    "ff.net.2",
    "ff_context.net.0.proj",
    "ff_context.net.2",
)
SINGLE_PROJECTIONS = ("attn.to_q", "attn.to_k", "attn.to_v", "proj_mlp", "proj_out.mlp")
_TASKS = (
    (
        "Each row converts [IMAGE1], a grayscale image, into [IMAGE2], the same image in color.",
        "gray",
    ),
    ("Each row mirrors [IMAGE1] left to right, giving [IMAGE2].", "mirror"),
    (
        "Each row restores [IMAGE1], a pixelated image, into [IMAGE2], the full-detail image.",
        "pixel",
    ),
    ("Each row shifts the colors of [IMAGE1] to warm tones, giving [IMAGE2].", "warm"),
    ("Each row draws [IMAGE2], the outline sketch of [IMAGE1].", "outline"),
    ("Each row sharpens [IMAGE1], a blurry image, into [IMAGE2].", "blur"),
    ("Each row brightens [IMAGE1], an underexposed image, into [IMAGE2].", "dark"),
    ("Each row turns [IMAGE1] into [IMAGE2], the same scene as a flat cartoon.", "poster"),
)
_SUBJECTS = (
    "a mountain lake at sunrise",
    "a red car parked on a city street",
    "a bowl of fruit on a wooden table",
    "a portrait of a smiling woman",
    "a dog running on a beach",
    "a modern living room",
    "a bouquet of flowers in a vase",
    "an old stone bridge over a river",
)


def projection_names(config) -> list[str]:
    """Names (relative to the transformer) of every quantized projection input."""
    return [
        f"transformer_blocks.{block}.{name}"
        for block in range(config.num_layers)
        for name in DOUBLE_PROJECTIONS
    ] + [
        f"single_transformer_blocks.{block}.{name}"
        for block in range(config.num_single_layers)
        for name in SINGLE_PROJECTIONS
    ]


def _bf16(value: float) -> torch.Tensor:
    """``value`` as a bf16 scalar, rounded up so the scaled range never exceeds 448."""
    exact = torch.tensor(float(value), dtype=torch.float32)
    rounded = exact.to(torch.bfloat16)
    if rounded.float() < exact:
        rounded = (rounded.view(torch.int16) + 1).view(torch.bfloat16)
    return rounded


def quantize_fp8_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the e4m3 weight and its bf16 scale (``max(abs(weight)) / 448``)."""
    weight = weight.detach().float()
    amax = float(weight.abs().max())
    if not np.isfinite(amax) or amax <= 0:
        raise ValueError("weight tensor has no finite positive amax to scale from")
    scale = _bf16(amax / FP8_E4M3_MAX)
    quantized = (weight / scale.float()).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    return quantized.to(torch.float8_e4m3fn), scale


@torch.library.custom_op("visualcloze::fp8_quantize_dequantize", mutates_args=())
def fp8_quantize_dequantize(tensor: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    scaled = (tensor.float() / scale.float()).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    return (scaled.to(torch.float8_e4m3fn).float() * scale.float()).to(scale.dtype)


@fp8_quantize_dequantize.register_fake
def _(tensor, scale):
    return torch.empty(tensor.shape, dtype=scale.dtype, device=tensor.device)


@torch.library.custom_op("visualcloze::fp8_dequantize", mutates_args=())
def fp8_dequantize(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return (weight.float() * scale.float()).to(scale.dtype)


@fp8_dequantize.register_fake
def _(weight, scale):
    return torch.empty(weight.shape, dtype=scale.dtype, device=weight.device)


def onnx_translations() -> dict:
    """ONNX lowering of the custom ops to QuantizeLinear / DequantizeLinear."""
    from onnxscript import FLOAT8E4M3FN
    from onnxscript import opset23 as op

    def quantize_dequantize(tensor, scale):
        quantized = op.QuantizeLinear(tensor, scale, output_dtype=FLOAT8E4M3FN.dtype)
        return op.DequantizeLinear(quantized, scale)

    def dequantize(weight, scale):
        return op.DequantizeLinear(weight, scale)

    return {
        torch.ops.visualcloze.fp8_quantize_dequantize.default: quantize_dequantize,
        torch.ops.visualcloze.fp8_dequantize.default: dequantize,
    }


class Fp8Linear(nn.Module):
    """``nn.Linear`` whose input and weight go through FP8 Q/DQ; the bias stays bf16."""

    def __init__(self, linear: nn.Linear, activation_amax: float) -> None:
        super().__init__()
        weight, weight_scale = quantize_fp8_weight(linear.weight)
        self.register_buffer("weight", weight)
        self.register_buffer("weight_scale", weight_scale)
        self.register_buffer("input_scale", _bf16(max(activation_amax / FP8_E4M3_MAX, _MIN_SCALE)))
        bias = None if linear.bias is None else linear.bias.detach().to(torch.bfloat16)
        self.register_buffer("bias", bias)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        activation = fp8_quantize_dequantize(hidden, self.input_scale)
        return F.linear(activation, fp8_dequantize(self.weight, self.weight_scale), self.bias)


class SplitProjection(nn.Module):
    """``proj_out`` of a single-stream block as attention part + feed-forward part.

    The input is ``concat(attention, mlp)``; ``W @ x + b`` equals
    ``W[:, :width] @ attention + b + W[:, width:] @ mlp``.
    """

    def __init__(self, linear: nn.Linear, width: int) -> None:
        super().__init__()
        self.width = width
        weight = linear.weight.detach()
        options = {"dtype": weight.dtype, "device": weight.device}
        self.attention = nn.Linear(width, linear.out_features, **options)
        self.mlp = nn.Linear(linear.in_features - width, linear.out_features, bias=False, **options)
        with torch.no_grad():
            self.attention.weight.copy_(weight[:, :width])
            self.attention.bias.copy_(linear.bias.detach())
            self.mlp.weight.copy_(weight[:, width:])
        self.requires_grad_(False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.attention(hidden[..., : self.width]) + self.mlp(hidden[..., self.width :])


def split_projections(transformer: nn.Module) -> None:
    """Split every single-stream ``proj_out`` so its feed-forward part can be quantized."""
    width = transformer.config.num_attention_heads * transformer.config.attention_head_dim
    for block in transformer.single_transformer_blocks:
        if not isinstance(block.proj_out, SplitProjection):
            block.proj_out = SplitProjection(block.proj_out, width)


def _parent(root: nn.Module, name: str) -> tuple[nn.Module, str]:
    *owners, leaf = name.split(".")
    parent = root
    for owner in owners:
        parent = parent[int(owner)] if owner.isdigit() else getattr(parent, owner)
    return parent, leaf


def _get(parent: nn.Module, leaf: str) -> nn.Module:
    return parent[int(leaf)] if leaf.isdigit() else getattr(parent, leaf)


def apply(transformer: nn.Module, amax: dict[str, float], input_scale_multiplier=1.0) -> int:
    """Replace the recipe's projections of a split ``transformer``; return how many."""
    names = projection_names(transformer.config)
    missing = [name for name in names if amax.get(name) is None]
    if missing:
        raise ValueError(
            f"VisualCloze activation maxima are missing for {len(missing)} projections, "
            f"e.g. {missing[:3]}"
        )
    for name in names:
        parent, leaf = _parent(transformer, name)
        linear = _get(parent, leaf)
        if not isinstance(linear, nn.Linear):
            raise TypeError(f"{name} is not a linear layer")
        quantized = Fp8Linear(linear, float(amax[name]) * input_scale_multiplier)
        if leaf.isdigit():
            parent[int(leaf)] = quantized
        else:
            setattr(parent, leaf, quantized)
    return len(names)


def record_maxima(transformer: nn.Module, run) -> dict[str, float]:
    """``max(abs(input))`` of every recipe projection of a split ``transformer`` during ``run()``."""
    maxima: dict[str, torch.Tensor] = {}
    hooks = []
    for name in projection_names(transformer.config):

        def record(_, args, name=name):
            value = args[0].detach().abs().amax().float()
            maxima[name] = value if name not in maxima else torch.maximum(maxima[name], value)

        hooks.append(transformer.get_submodule(name).register_forward_pre_hook(record))
    try:
        with torch.inference_mode():
            run()
    finally:
        for hook in hooks:
            hook.remove()
    return {name: float(value) for name, value in maxima.items()}


def _scene(rng: np.random.Generator):
    from PIL import Image, ImageDraw

    image = Image.fromarray((rng.random((6, 6, 3)) * 255).astype(np.uint8))
    image = image.resize((384, 384), Image.BICUBIC)
    draw = ImageDraw.Draw(image)
    for _ in range(int(rng.integers(3, 8))):
        x, y = sorted(rng.integers(0, 384, 2)), sorted(rng.integers(0, 384, 2))
        color = tuple(int(value) for value in rng.integers(0, 256, 3))
        shape = draw.ellipse if rng.random() < 0.5 else draw.rectangle
        shape((int(x[0]), int(y[0]), int(x[1]) + 8, int(y[1]) + 8), fill=color)
    noisy = np.asarray(image).astype(np.float32) + rng.normal(0, 8, (384, 384, 3))
    return Image.fromarray(noisy.clip(0, 255).astype(np.uint8))


def _pair(kind: str, image):
    from PIL import Image, ImageFilter, ImageOps

    if kind == "gray":
        return ImageOps.grayscale(image).convert("RGB"), image
    if kind == "mirror":
        return image, ImageOps.mirror(image)
    if kind == "pixel":
        return image.resize((24, 24), Image.NEAREST).resize((384, 384), Image.NEAREST), image
    if kind == "warm":
        warm = np.asarray(image).astype(np.float32) * np.array([1.15, 1.0, 0.75])
        return image, Image.fromarray(warm.clip(0, 255).astype(np.uint8))
    if kind == "outline":
        edges = ImageOps.invert(ImageOps.grayscale(image).filter(ImageFilter.FIND_EDGES))
        return image, edges.convert("RGB")
    if kind == "blur":
        return image.filter(ImageFilter.GaussianBlur(5)), image
    if kind == "dark":
        return Image.fromarray((np.asarray(image) * 0.35).astype(np.uint8)), image
    return image, ImageOps.posterize(image, 2)


def calibration_cases() -> list[dict]:
    """Eight deterministic example tasks: generated 384x384 images and fixed prompts."""
    rng = np.random.default_rng(20261231)
    cases = []
    for index, (task, kind) in enumerate(_TASKS):
        example, query = _pair(kind, _scene(rng)), _pair(kind, _scene(rng))
        cases.append(
            {
                "task_prompt": task,
                "content_prompt": _SUBJECTS[index],
                "image": [[example[0], example[1]], [query[0], None]],
                "seed": index,
            }
        )
    return cases


def _generate(pipeline) -> None:
    for case in calibration_cases():
        pipeline(
            task_prompt=case["task_prompt"],
            content_prompt=case["content_prompt"],
            image=case["image"],
            num_inference_steps=CALIBRATION_STEPS,
            guidance_scale=30.0,
            max_sequence_length=512,
            generator=torch.Generator("cuda").manual_seed(case["seed"]),
            output_type="latent",
        )


def calibrate(directory: Path) -> dict[str, float]:
    """Run the BF16 Diffusers pipeline over ``calibration_cases`` and return the input maxima."""
    from diffusers import VisualClozePipeline

    if not torch.cuda.is_available():
        raise RuntimeError("visualcloze fp8 calibrates on a CUDA GPU while it builds")
    pipeline = VisualClozePipeline.from_pretrained(
        directory, local_files_only=True, torch_dtype=torch.bfloat16, resolution=384
    ).generation_pipe.to("cuda")
    pipeline.set_progress_bar_config(disable=True)
    split_projections(pipeline.transformer)
    try:
        return record_maxima(pipeline.transformer, partial(_generate, pipeline))
    finally:
        del pipeline
        torch.cuda.empty_cache()
