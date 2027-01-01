# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TimeSformer-owned FP8 self-quantization with build-time calibration.

``quantization="fp8"`` quantizes the original checkpoint while the engine is built; no FP8
weight and no scale computed from the checkpoint is stored. No ModelOpt FP8 checkpoint
of TimeSformer exists.

- Weights: one per-tensor scale per projection, ``max(max(abs(weight)) / 448, 2**-24)``
  (448 is the largest finite e4m3 value; the floor keeps a near-zero weight from a zero scale).
- Activations: one static per-tensor scale per projection input, ``max(abs(input)) / 448``
  (the statistic of ModelOpt ``FP8_DEFAULT_CFG`` max calibration). The build measures it by
  running the checkpoint in float32 PyTorch over the family's own eight-frame clip
  (``tests/data``), in order, reversed and mirrored.

Recipe (the public ViT recipes of ModelOpt and TensorRT): the ``qkv`` and output projections
of the temporal and the spatial attention, ``temporal_dense`` and both MLP projections of
every layer (84 projections). The patch embedding, position and time tables, layer norms,
attention matmuls, final norm and classifier are not quantized. Each quantized projection is
``activation -> Quantize -> Dequantize -> MatMul`` with ``FP8 weight -> Dequantize`` on the
other input; Dequantize and the matmul run in the work type of the engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
WEIGHT_SCALE_FLOOR = 2.0**-24
LAYER_PROJECTIONS = (
    "temporal_attention.attention.qkv",
    "temporal_attention.output.dense",
    "temporal_dense",
    "attention.attention.qkv",
    "attention.output.dense",
    "intermediate.dense",
    "output.dense",
)
CALIBRATION_FRAMES = tuple(
    Path(__file__).parent / "tests" / "data" / f"poi-{index:02}.png" for index in range(1, 9)
)


def projections(config):
    """Checkpoint names (without ``.weight``) of every quantized projection."""
    return [
        f"timesformer.encoder.layer.{index}.{stem}"
        for index in range(config["num_hidden_layers"])
        for stem in LAYER_PROJECTIONS
    ]


def quantize_fp8_weight(weight):
    """Raw e4m3 bytes of ``weight`` and its scale ``max(amax / 448, 2**-24)``."""
    import ml_dtypes

    weight = np.asarray(weight, dtype=np.float32)
    amax = float(np.abs(weight).max())
    if not np.isfinite(amax):
        raise ValueError("weight tensor has no finite amax to scale from")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = np.clip(weight / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    return np.ascontiguousarray(scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)), scale


def _scale_constant(network, value, dtype):
    data = np.asarray([value], dtype=np.float16 if dtype == trt.float16 else np.float32)
    return network.add_constant((1,), trt.Weights(data)).get_output(0)


@dataclass
class QuantContext:
    """Static input scale per quantized projection; weights are quantized in ``matmul``."""

    input_scales: dict
    keep_alive: list = field(default_factory=list)

    def should_quantize(self, name):
        return name in self.input_scales

    def matmul(self, network, activation, name, weight):
        """``activation @ weight.T`` with an FP8 weight and the static input scale of ``name``."""
        dtype = activation.dtype
        packed, weight_scale = quantize_fp8_weight(weight)
        rows, columns = packed.shape
        shape = (1,) * (len(activation.shape) - 2) + (rows, columns)
        # trt.Weights keeps a raw pointer: the buffer must outlive the build.
        self.keep_alive.append(packed)
        weights = trt.Weights(trt.DataType.FP8, packed.ctypes.data, rows * columns)
        kernel = network.add_dequantize(
            network.add_constant(shape, weights).get_output(0),
            _scale_constant(network, weight_scale, dtype),
            dtype,
        ).get_output(0)
        scale = _scale_constant(network, self.input_scales[name], dtype)
        quantized = network.add_quantize(activation, scale, trt.DataType.FP8).get_output(0)
        activation = network.add_dequantize(quantized, scale, dtype).get_output(0)
        return network.add_matrix_multiply(
            activation, trt.MatrixOperation.NONE, kernel, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)


def load_clip(paths, config, processor):
    """``[frames, 3, size, size]`` float32 pixels of RGB frames, as the reference processor."""
    from PIL import Image

    size = config["image_size"]
    mean = np.asarray(processor["image_mean"], np.float32).reshape(3, 1, 1)
    std = np.asarray(processor["image_std"], np.float32).reshape(3, 1, 1)
    frames = []
    for path in paths:
        with Image.open(path) as image:
            image = image.convert("RGB")
            width, height = image.size
            ratio = size / min(width, height)
            resized = (max(size, round(width * ratio)), max(size, round(height * ratio)))
            image = image.resize(resized, Image.Resampling.BILINEAR)
            left, top = (resized[0] - size) // 2, (resized[1] - size) // 2
            image = image.crop((left, top, left + size, top + size))
            pixels = np.asarray(image, np.float32).transpose(2, 0, 1) / 255.0
            frames.append((pixels - mean) / std)
    return np.stack(frames)


def _forward(weights, config, pixels, record):
    """Float32 TimeSformer up to the last layer; ``record(name, x)`` sees each projection input."""
    import torch
    import torch.nn.functional as F

    frames, width = config["num_frames"], config["hidden_size"]
    heads, eps = config["num_attention_heads"], config["layer_norm_eps"]
    device = pixels.device

    def tensor(name):
        return torch.from_numpy(np.asarray(weights[name], np.float32)).to(device)

    def linear(x, name):
        record(name, x)
        return F.linear(x, tensor(name + ".weight"), tensor(name + ".bias"))

    def norm(x, name):
        return F.layer_norm(x, (width,), tensor(name + ".weight"), tensor(name + ".bias"), eps)

    def attention(x, name):
        groups, tokens, _ = x.shape
        qkv = linear(x, name + ".attention.qkv").reshape(groups, tokens, 3, heads, -1)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        context = torch.softmax(q @ k.transpose(-1, -2) * q.shape[-1] ** -0.5, -1) @ v
        return linear(
            context.transpose(1, 2).reshape(groups, tokens, width), name + ".output.dense"
        )

    prefix = "timesformer.embeddings."
    patch = config["patch_size"]
    projected = F.conv2d(
        pixels,
        tensor(prefix + "patch_embeddings.projection.weight"),
        tensor(prefix + "patch_embeddings.projection.bias"),
        stride=patch,
    )
    positions = tensor(prefix + "position_embeddings")
    patches = projected.flatten(2).transpose(1, 2) + positions[:, 1:]
    patches = patches.transpose(0, 1) + tensor(prefix + "time_embeddings")
    cls = tensor(prefix + "cls_token") + positions[:, :1]
    count = patches.shape[0]
    for index in range(config["num_hidden_layers"]):
        name = f"timesformer.encoder.layer.{index}"
        temporal = attention(
            norm(patches, name + ".temporal_layernorm"), name + ".temporal_attention"
        )
        patches = patches + linear(temporal, name + ".temporal_dense")
        spatial = torch.cat([cls.expand(frames, 1, width), patches.transpose(0, 1)], 1)
        spatial = attention(norm(spatial, name + ".layernorm_before"), name + ".attention")
        cls = cls + spatial[:, :1].mean(0, keepdim=True)
        patches = patches + spatial[:, 1:].transpose(0, 1)
        tokens = torch.cat([cls, patches.reshape(1, count * frames, width)], 1)
        hidden = F.gelu(
            linear(norm(tokens, name + ".layernorm_after"), name + ".intermediate.dense")
        )
        tokens = tokens + linear(hidden, name + ".output.dense")
        cls, patches = tokens[:, :1], tokens[:, 1:].reshape(count, frames, width)
    return cls


def calibrate(weights, config, processor, paths=CALIBRATION_FRAMES):
    """``max(abs(input)) / 448`` of every quantized projection over the calibration clips."""
    import torch

    pixels = load_clip(paths, config, processor)
    clips = (pixels, pixels[::-1], pixels[..., ::-1])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    names = set(projections(config))
    amax = {}

    def record(name, x):
        if name in names:
            amax[name] = max(amax.get(name, 0.0), float(x.abs().max()))

    matmul_precision = torch.get_float32_matmul_precision()
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        with torch.inference_mode():
            for clip in clips:
                _forward(weights, config, torch.from_numpy(clip.copy()).to(device), record)
    finally:
        torch.set_float32_matmul_precision(matmul_precision)
        torch.backends.cudnn.allow_tf32 = cudnn_tf32
    if amax.keys() != names or not all(np.isfinite(v) and v > 0 for v in amax.values()):
        raise RuntimeError("timesformer FP8 calibration did not measure every projection input")
    return {name: value / FP8_E4M3_MAX for name, value in amax.items()}


def make_quant_context(weights, config, processor, quantization):
    """The FP8 context of a build; scales are measured from the checkpoint now."""
    if quantization != "fp8":
        raise NotImplementedError(
            f"timesformer supports quantization fp8 or none, not {quantization!r}"
        )
    return QuantContext(calibrate(weights, config, processor))
