# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Kandinsky 5 image transformer feed-forward inputs.

No FP8 checkpoint of Kandinsky 5 T2I Lite exists, so ``quantization="fp8"`` quantizes the
checkpoint at build time, one projection at a time, on top of the BF16 build:
``weight_scale = max(max(abs(weight)) / 448, 2**-24)`` (448 is the largest finite e4m3
value), rounded to BF16. FP8 weights are never stored. The static input scale of each
projection was calibrated once offline with ``calibrate_fp8_scales.py`` (max of
``abs(input)`` / 448 over real prompts and all 50 guided steps of the BF16 pipeline) and is
read from ``fp8_activation_scales.json``.

Recipe: the feed-forward input projection (``feed_forward.in_layer``) of the 50 image
blocks, listed by ``projection_names``. The feed-forward output projection (after GELU), the
attention projections, the text blocks, the embeddings, the text encoders and the VAE stay as
in the BF16 build. A table that does not match the recipe is an error: there is no silent
unquantized fallback.

Each quantized projection becomes::

    activation -> Quantize -> Dequantize(BF16) -> MatMul (BF16 output)
    FP8 weight -> Dequantize(BF16) ----------------^
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

FP8_E4M3_MAX = 448.0
# Smallest weight scale: keeps an all-zero weight finite after the division.
WEIGHT_SCALE_FLOOR = 2.0**-24
QUANTIZATIONS = ("fp8",)
BLOCKS = 50
MODEL_KEY = "kandinsky5-t2i-lite"
SCALES_PATH = Path(__file__).with_name("fp8_activation_scales.json")
CALIBRATION_TOOL = "python -m families.kandinsky5.calibrate_fp8_scales"
# FP8 of the feed-forward output projection (after GELU) or of the attention projections
# moved the images by LPIPS 0.15 or more against BF16 (README).
_LAYER = re.compile(r"/visual_transformer_blocks\.(\d+)/feed_forward/in_layer/MatMul$")


def projection_names() -> tuple[str, ...]:
    """Module names of every image transformer projection in the recipe."""
    return tuple(
        f"visual_transformer_blocks.{block}.feed_forward.in_layer" for block in range(BLOCKS)
    )


def bfloat16_value(value: float) -> float:
    """``value`` rounded to the nearest BF16, so FP32 and BF16 scale constants agree."""
    import torch

    return float(torch.tensor(value, dtype=torch.float32).to(torch.bfloat16).float())


def quantize_fp8_weight(weight) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` ``[out, in]`` and its BF16 per-tensor dequantize scale."""
    import torch

    tensor = torch.as_tensor(np.ascontiguousarray(np.asarray(weight, dtype=np.float32)))
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    amax = float(tensor.abs().max())
    if not math.isfinite(amax):
        raise ValueError("Kandinsky 5 weight has a non-finite value and cannot be quantized")
    scale = bfloat16_value(max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR))
    scaled = (tensor / torch.tensor(scale, dtype=torch.float32, device=tensor.device)).clamp_(
        -FP8_E4M3_MAX, FP8_E4M3_MAX
    )
    packed = scaled.to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy()
    return np.ascontiguousarray(packed), scale


def load_activation_scales(path: Path = SCALES_PATH) -> dict[str, float]:
    """The calibrated input scale of every recipe projection."""
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(f"Kandinsky 5 FP8 build requires {path}") from error
    if MODEL_KEY not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {MODEL_KEY!r}; available: {sorted(table)}. "
            f"Run `{CALIBRATION_TOOL}` for this model config."
        )
    scales = table[MODEL_KEY]
    names = set(projection_names())
    missing, unused = sorted(names - set(scales)), sorted(set(scales) - names)
    if missing or unused:
        raise ValueError(
            f"FP8 scale table {MODEL_KEY!r} does not match the recipe: {len(missing)} "
            f"projections without an entry (first: {missing[:3]}), {len(unused)} entries "
            f"without a projection (first: {unused[:3]}). Re-run `{CALIBRATION_TOOL}`."
        )
    for name, value in scales.items():
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name}: FP8 activation scale {value!r} is not finite and positive")
    return scales


def denoiser_fp8(quantization: str | None, transformer) -> dict[str, tuple[np.ndarray, float]]:
    """FP32 weight and input scale of each projection that the build quantizes."""
    if quantization in (None, "none"):
        return {}
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"Kandinsky 5 quantization must be none or fp8, not {quantization!r}")
    scales = load_activation_scales()
    modules = dict(transformer.named_modules())
    # Keep the FP32 weights: the BF16 build casts the module parameters afterwards.
    return {name: (modules[name].weight.detach().float().numpy(), scales[name]) for name in scales}


def bind_fp8(network, projections: dict[str, tuple[np.ndarray, float]]) -> list[np.ndarray]:
    """Replace each recipe MatMul with an FP8 GEMM; return the arrays TensorRT must keep."""
    import tensorrt as trt

    anchors: list[np.ndarray] = []

    def scalar(value, dtype):
        array = np.asarray([value], dtype=np.float32)
        anchors.append(array)
        tensor = network.add_constant((1,), array).get_output(0)
        return tensor if dtype == trt.float32 else network.add_cast(tensor, dtype).get_output(0)

    layers = [network.get_layer(i) for i in range(network.num_layers)]
    consumers: dict[str, list] = {}
    for layer in layers:
        for index in range(layer.num_inputs):
            tensor = layer.get_input(index)
            if tensor is not None:
                consumers.setdefault(tensor.name, []).append((layer, index))
    done = set()
    for layer in layers:
        match = _LAYER.search(layer.name)
        if layer.type != trt.LayerType.MATRIX_MULTIPLY or match is None:
            continue
        name = f"visual_transformer_blocks.{match.group(1)}.feed_forward.in_layer"
        if name not in projections or name in done:
            continue
        weight, input_scale = projections[name]
        if not math.isfinite(input_scale) or input_scale <= 0:
            raise ValueError(f"Kandinsky 5 FP8 input scale must be positive, got {input_scale!r}")
        x = layer.get_input(0)
        if x.dtype != trt.bfloat16:
            raise ValueError(f"Kandinsky 5 FP8 projection {name} expects a BF16 input")
        packed, weight_scale = quantize_fp8_weight(weight)
        anchors.append(packed)
        rank = len(x.shape)
        shape = (1,) * (rank - 2) + tuple(packed.shape)
        constant = network.add_constant(
            shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        w = network.add_dequantize(
            constant, scalar(weight_scale, trt.bfloat16), trt.bfloat16
        ).get_output(0)
        input_scale = bfloat16_value(input_scale)
        q = network.add_quantize(x, scalar(input_scale, trt.float32), trt.DataType.FP8)
        a = network.add_dequantize(
            q.get_output(0), scalar(input_scale, trt.bfloat16), trt.bfloat16
        ).get_output(0)
        product = network.add_matrix_multiply(
            a, trt.MatrixOperation.NONE, w, trt.MatrixOperation.TRANSPOSE
        )
        product.name = layer.name + "/fp8"
        old = layer.get_output(0)
        for consumer, index in consumers.get(old.name, []):
            consumer.set_input(index, product.get_output(0))
        done.add(name)
    missing = sorted(set(projections) - done)
    if missing:
        raise ValueError(
            f"Kandinsky 5 FP8 found no GEMM for {len(missing)} projections: {missing[:3]}"
        )
    return anchors
