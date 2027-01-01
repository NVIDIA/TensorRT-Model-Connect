# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the I-JEPA encoder.

``quantization="fp8"`` quantizes the original checkpoint while the engine is built, because
no FP8 checkpoint of it exists. Every scale is computed at build time from the checkpoint;
no FP8 weight and no scale is stored in the repository or in a model file.

* Weight scale of each projection: ``max(abs(weight)) / 448`` (448 is the largest finite
  e4m3 value). The FP8 bytes are fed to the engine as constants.
* Input (activation) scale of each projection: ``max(abs(input)) / 448`` over a fixed set of
  seeded synthetic images (:func:`calibration_pixels`) that :func:`calibrate_input_amax` runs
  through an FP32 PyTorch copy of the encoder.

Each quantized projection becomes::

    activation -> Quantize -> Dequantize(fp16) -> MatMul
    FP8 weight -> Dequantize(fp16) -----------------^

Quantized: query, key and value (one shared Quantize with the largest of their input
scales; each keeps its own weight scale), the attention output projection,
``intermediate.dense`` and ``output.dense`` of every encoder layer. The patch embedding,
position embeddings, layer norms, attention matmuls, GELU (FP32) and the residual stream
stay as in the fp16 build. The calibration images are synthetic because the per-tensor
scales follow the checkpoint's outlier channels, not the image content: scales from 128
COCO validation images or from the test image gave the same quality (see README).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import ml_dtypes
import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
SUPPORTED = ("fp8",)
# Smallest normal fp16 value; a smaller Q/DQ scale would lose precision as an fp16 constant.
_FP16_MIN_NORMAL = 2.0**-14
ENCODER = "encoder.layer"
ATTENTION = ("attention.attention.query", "attention.attention.key", "attention.attention.value")
# Quantized projections of one encoder layer, as named below ``encoder.layer.N``.
PROJECTIONS = (
    *ATTENTION,
    "attention.output.dense",
    "intermediate.dense",
    "output.dense",
)
_CALIBRATION_SEED = 20261231
_CALIBRATION_IMAGES = 32


def module_names(layers: int, stems=PROJECTIONS) -> list[str]:
    """Names of every quantized projection of this model config."""
    return [f"{ENCODER}.{layer}.{stem}" for layer in range(layers) for stem in stems]


@dataclass(frozen=True)
class _Projection:
    """FP8 weight bytes ``[in, out]``, weight scale and input scale of one projection."""

    packed: np.ndarray
    weight_scale: float
    input_scale: float


def _scale_const(network, value: float, keep_alive: list):
    """One-element fp16 constant holding a Q/DQ scale (the Dequantize output type)."""
    data = np.asarray([value], dtype=np.float16)
    keep_alive.append(data)
    return network.add_constant((1,), trt.Weights(data)).get_output(0)


@dataclass(frozen=True)
class QuantContext:
    """Routes the quantized projections through Q/DQ; other projections stay fp16."""

    projections: dict[str, _Projection]
    # trt.Weights holds raw pointers, so every buffer must outlive the engine build.
    keep_alive: list = field(default_factory=list)

    def should_quantize(self, name: str) -> bool:
        return name in self.projections

    def quantize_input(self, network, activation, names):
        """One Quantize/Dequantize on the input shared by ``names``, or None when none is FP8."""
        scales = [self.projections[name].input_scale for name in names if name in self.projections]
        if not scales:
            return None
        if activation.dtype != trt.float16:
            raise ValueError(f"I-JEPA FP8 needs an fp16 activation, got {activation.dtype}")
        scale = _scale_const(network, max(scales), self.keep_alive)
        quantized = network.add_quantize(activation, scale, trt.DataType.FP8).get_output(0)
        return network.add_dequantize(quantized, scale, trt.float16).get_output(0)

    def matmul(self, network, dequantized_activation, name: str):
        """``activation @ weight`` for the FP8 weight of ``name`` (fp16 output, no bias)."""
        projection = self.projections[name]
        self.keep_alive.append(projection.packed)
        constant = network.add_constant(
            projection.packed.shape,
            trt.Weights(trt.DataType.FP8, projection.packed.ctypes.data, projection.packed.size),
        ).get_output(0)
        weight = network.add_dequantize(
            constant, _scale_const(network, projection.weight_scale, self.keep_alive), trt.float16
        ).get_output(0)
        return network.add_matrix_multiply(
            dequantized_activation, trt.MatrixOperation.NONE, weight, trt.MatrixOperation.NONE
        ).get_output(0)

    def configure_build(self, config) -> None:
        """Keep per-layer tactic names in a quantized plan so FP8 lowering can be inspected."""
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED


def quantize_fp8_weight(weight: np.ndarray) -> tuple[np.ndarray, float]:
    """Quantize one weight to FP8 e4m3 with ``scale = max(abs(weight)) / 448``.

    Returns the raw fp8 bytes and the scale, which is also the dequantize scale.
    """
    amax = float(np.abs(weight).max())
    if not np.isfinite(amax) or amax <= 0:
        raise ValueError("weight tensor has no finite positive amax to scale from")
    scale = amax / FP8_E4M3_MAX
    scaled = np.clip(weight / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    return np.ascontiguousarray(scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)), scale


def calibration_pixels(cfg: dict, count: int = _CALIBRATION_IMAGES) -> np.ndarray:
    """Seeded synthetic images of the build-time calibration, as model inputs ``[n, 3, h, w]``.

    Each image is a sum of smooth color fields at a few spatial scales (blurred random grids
    upsampled to the input size), plus fine noise, so that it has flat regions, edges and
    texture. Values are 8-bit pixels normalized like the runtime does.
    """
    rng = np.random.default_rng(_CALIBRATION_SEED)
    height, width = cfg["input_image_h"], cfg["input_image_w"]
    images = np.empty((count, 3, height, width), dtype=np.float32)
    for index in range(count):
        image = np.zeros((3, height, width), dtype=np.float64)
        for cells in (2, 4, 8, 16, 32):
            grid = rng.standard_normal((3, cells, cells)) * rng.uniform(0.1, 1.0)
            rows = np.minimum(np.arange(height) * cells // height, cells - 1)
            cols = np.minimum(np.arange(width) * cells // width, cells - 1)
            image += grid[:, rows][:, :, cols]
        image += rng.standard_normal((3, height, width)) * rng.uniform(0.0, 0.3)
        image = (image - image.min()) / max(image.max() - image.min(), 1e-6)
        pixels = np.round(image * 255.0) / 255.0
        mean = np.asarray(cfg["image_mean"], dtype=np.float64)[:, None, None]
        std = np.asarray(cfg["image_std"], dtype=np.float64)[:, None, None]
        images[index] = ((pixels - mean) / std).astype(np.float32)
    return images


def calibrate_input_amax(cfg: dict, weights: dict, pixels: np.ndarray) -> dict[str, float]:
    """Largest absolute input of every quantized projection over ``pixels`` ``[n, 3, h, w]``.

    Runs the FP32 encoder in PyTorch (GPU when visible, else CPU), one image at a time.
    """
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cache: dict = {}

    def tensor(name):
        if name not in cache:
            cache[name] = torch.as_tensor(
                np.asarray(weights[name], dtype=np.float32), device=device
            )
        return cache[name]

    def linear(x, name, bias=True):
        return torch.nn.functional.linear(
            x, tensor(f"{name}.weight"), tensor(f"{name}.bias") if bias else None
        )

    def norm(x, name):
        return torch.nn.functional.layer_norm(
            x,
            (cfg["hidden_size"],),
            tensor(f"{name}.weight"),
            tensor(f"{name}.bias"),
            cfg["layer_norm_eps"],
        )

    heads, width = cfg["num_attention_heads"], cfg["head_dim"]
    amax = dict.fromkeys(module_names(cfg["num_hidden_layers"]), 0.0)

    def record(names, x):
        value = float(x.abs().max())
        for name in names:
            amax[name] = max(amax[name], value)

    with torch.inference_mode():
        for image in pixels:
            x = torch.nn.functional.conv2d(
                torch.as_tensor(image[None], device=device),
                tensor("embeddings.patch_embeddings.projection.weight"),
                tensor("embeddings.patch_embeddings.projection.bias"),
                stride=(cfg["patch_h"], cfg["patch_w"]),
            )
            x = x.flatten(2)[0].transpose(0, 1) + tensor("embeddings.position_embeddings")[0]
            for layer in range(cfg["num_hidden_layers"]):
                prefix = f"{ENCODER}.{layer}"
                normed = norm(x, f"{prefix}.layernorm_before")
                record([f"{prefix}.{stem}" for stem in ATTENTION], normed)
                query, key, value = (
                    linear(normed, f"{prefix}.{stem}", cfg["qkv_bias"])
                    .view(-1, heads, width)
                    .transpose(0, 1)
                    for stem in ATTENTION
                )
                scores = (query * width**-0.5) @ key.transpose(1, 2)
                context = (scores.softmax(-1) @ value).transpose(0, 1).reshape(-1, heads * width)
                record([f"{prefix}.attention.output.dense"], context)
                x = x + linear(context, f"{prefix}.attention.output.dense")
                normed = norm(x, f"{prefix}.layernorm_after")
                record([f"{prefix}.intermediate.dense"], normed)
                hidden = torch.nn.functional.gelu(linear(normed, f"{prefix}.intermediate.dense"))
                record([f"{prefix}.output.dense"], hidden)
                x = x + linear(hidden, f"{prefix}.output.dense")
    return amax


def refuse_quantized_checkpoint(tensor_names) -> None:
    """Raise when the checkpoint is already quantized (scale tensors)."""
    if any(str(name).endswith((".weight_scale", ".input_scale")) for name in tensor_names):
        raise ValueError(
            "the checkpoint is already quantized; FP8 self-quantization needs the original"
        )


def build_quant_context(
    cfg: dict,
    weights: dict,
    quantization: str,
    *,
    stems=PROJECTIONS,
    pixels: np.ndarray | None = None,
    input_scale_multiplier: float = 1.0,
):
    """Quantize the projection weights and calibrate their input scales at build time.

    Returns the context and the calibrated input amax of every projection. ``stems`` and
    ``pixels`` select other projections or calibration images (measurements only);
    ``input_scale_multiplier`` only exists for tests that check a mis-scaled build is detected.
    """
    if quantization not in SUPPORTED:
        raise NotImplementedError(
            f"I-JEPA supports quantization {list(SUPPORTED)} or none; got {quantization!r}"
        )
    refuse_quantized_checkpoint(weights)
    if pixels is None:
        pixels = calibration_pixels(cfg)
    amax = calibrate_input_amax(cfg, weights, pixels)
    projections = {}
    for name in module_names(cfg["num_hidden_layers"], stems):
        input_scale = amax[name] / FP8_E4M3_MAX * input_scale_multiplier
        if not np.isfinite(input_scale) or input_scale <= 0:
            raise ValueError(f"calibration gave no finite positive input scale for {name}")
        matrix = np.asarray(weights[f"{name}.weight"], dtype=np.float32)
        packed, weight_scale = quantize_fp8_weight(np.ascontiguousarray(matrix.T))
        if min(input_scale, weight_scale) < _FP16_MIN_NORMAL:
            raise ValueError(f"FP8 scale of {name} is below the smallest normal fp16 value")
        projections[name] = _Projection(packed, weight_scale, input_scale)
    return QuantContext(projections), amax
