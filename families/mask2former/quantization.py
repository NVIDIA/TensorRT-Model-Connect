# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mask2Former-owned FP8 weight-only self-quantization and its TensorRT graph context.

FP8 (``quantization="fp8"``, fp16 precision only) quantizes the original checkpoint weights at
build time, because no FP8 Mask2Former checkpoint exists. FP8 weights are never stored:

- linears: one weight scale per projection, ``max(abs(weight)) / 448`` (448 is the largest
  finite e4m3 value);
- convolutions: one weight scale per output channel, ``max(abs(channel)) / 448``.

Activations stay fp16 (weight-only FP8, W8A16): a static FP8 activation scale needs calibration
data, and a scale computed in the graph for each input costs more than the FP8 kernels save.
Each quantized layer becomes::

    fp16 activation ----------------------> MatMul or Convolution (+ bias)
    FP8 weight -> Dequantize(fp16) -------^

Quantized (named as in the checkpoint):

- every Swin block: ``attention.self.query``, ``attention.self.key``, ``attention.self.value``,
  ``intermediate.dense`` and ``output.dense``, and the patch-merging ``downsample.reduction``;
- every pixel-decoder encoder layer: ``self_attn.value_proj``, ``self_attn.output_proj``, ``fc1``
  and ``fc2``;
- the dense pixel-decoder convolutions: ``input_projections.N.0`` and ``adapter_1.0`` (1x1),
  ``layer_1.0`` (3x3) and ``mask_projection`` (1x1).

Kept in fp16: the patch embedding, layer norms, group norms, window attention (matmul, bias,
softmax), the Swin attention output projection, both deformable-attention sampling projections
(``sampling_offsets``, ``attention_weights``: they place the samples), the transformer decoder
(100 queries), the mask embedder and the class predictor.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import ml_dtypes
import numpy as np
import tensorrt as trt

from .config import FEATURE_LEVELS, Mask2FormerConfig

FP8_E4M3_MAX = 448.0
# Smallest normal fp16 value; a smaller per-projection weight scale would lose precision as an
# fp16 constant (the per-channel convolution weight scales are fp32 constants).
FP16_MIN_NORMAL = 2.0**-14

_SUPPORTED = ("fp8",)
SWIN_PREFIX = "model.pixel_level_module.encoder.encoder.layers"
PIXEL_PREFIX = "model.pixel_level_module.decoder"
BLOCK_LINEARS = (
    "attention.self.query",
    "attention.self.key",
    "attention.self.value",
    "intermediate.dense",
    "output.dense",
)
ENCODER_LINEARS = ("self_attn.value_proj", "self_attn.output_proj", "fc1", "fc2")


@dataclass(frozen=True)
class _FP8Weight:
    """One weight as raw fp8_e4m3 bytes with its scale (one value, or one per output channel)."""

    packed: np.ndarray
    weight_scale: np.ndarray  # float32, shape [1] (linear) or [out] (convolution)


def _constant(network, values, keep_alive: list):
    data = np.ascontiguousarray(np.atleast_1d(values))
    # trt.Weights holds a raw pointer, so the buffer must outlive the build.
    keep_alive.append(data)
    return network.add_constant(data.shape, trt.Weights(data)).get_output(0)


def _fp8_constant(network, packed: np.ndarray, shape, keep_alive: list):
    keep_alive.append(packed)
    return network.add_constant(
        tuple(int(dim) for dim in shape),
        trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size),
    ).get_output(0)


@dataclass(frozen=True)
class Mask2FormerQuantContext:
    """Routes the quantized layers through FP8 weights; the others stay unquantized."""

    weights: dict[str, _FP8Weight]
    keep_alive: list = field(default_factory=list)

    def should_quantize(self, module: str) -> bool:
        """True when ``module`` (for example ``model.pixel_level_module.decoder.layer_1.0``) runs as FP8."""
        return module in self.weights

    @staticmethod
    def _check_input(activation):
        if activation.dtype != trt.float16:
            raise ValueError(f"mask2former FP8 needs an fp16 activation, got {activation.dtype}")
        return activation

    def linear(self, network, activation, module: str, bias=None):
        """``activation @ weight.T + bias`` for the FP8 weight of the linear ``module``."""
        weight = self.weights[module]
        rank = len(tuple(activation.shape))
        packed = weight.packed  # [in, out]
        shape = (1,) * (rank - 2) + tuple(packed.shape)
        w_const = _fp8_constant(network, packed, shape, self.keep_alive)
        w_scale = _constant(network, weight.weight_scale.astype(np.float16), self.keep_alive)
        w_dequant = network.add_dequantize(w_const, w_scale, trt.float16).get_output(0)
        out = network.add_matrix_multiply(
            self._check_input(activation),
            trt.MatrixOperation.NONE,
            w_dequant,
            trt.MatrixOperation.NONE,
        ).get_output(0)
        if bias is None:
            return out
        bias = np.asarray(bias, dtype=np.float16).reshape((1,) * (rank - 1) + (-1,))
        return network.add_elementwise(
            out, _constant(network, bias, self.keep_alive), trt.ElementWiseOperation.SUM
        ).get_output(0)

    def convolution(self, network, activation, module: str, bias=None, *, stride=1, padding=0):
        """The convolution ``module`` with its FP8 weight (one scale per output channel)."""
        weight = self.weights[module]
        packed = weight.packed  # [out, in, kh, kw]
        w_const = _fp8_constant(network, packed, packed.shape, self.keep_alive)
        # fp32 scales: a per-channel weight scale can be below the smallest normal fp16 value.
        w_scale = _constant(network, weight.weight_scale, self.keep_alive)
        w_dequant = network.add_dequantize(w_const, w_scale, trt.float16)
        w_dequant.axis = 0
        bias_weights = trt.Weights()
        if bias is not None:
            bias = np.ascontiguousarray(bias, dtype=np.float16)
            self.keep_alive.append(bias)
            bias_weights = trt.Weights(bias)
        conv = network.add_convolution_nd(
            self._check_input(activation),
            int(packed.shape[0]),
            (int(packed.shape[2]), int(packed.shape[3])),
            trt.Weights(),
            bias_weights,
        )
        if conv is None:
            raise RuntimeError(f"TensorRT rejected the FP8 Mask2Former convolution {module}")
        conv.set_input(1, w_dequant.get_output(0))
        conv.stride_nd = (int(stride), int(stride))
        conv.padding_nd = (int(padding), int(padding))
        return conv.get_output(0)


def configure_fp8_build(builder_config, quant_ctx) -> None:
    """Keep per-layer tactic names in a quantized plan so FP8 lowering can be inspected."""
    if quant_ctx is None:
        return
    builder_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED


def layer_names(config: Mask2FormerConfig) -> list[str]:
    """Checkpoint module names of every quantized layer of this model config."""
    names = []
    for stage, depth in enumerate(config.depths):
        for block in range(depth):
            names.extend(f"{SWIN_PREFIX}.{stage}.blocks.{block}.{leaf}" for leaf in BLOCK_LINEARS)
        if stage + 1 < len(config.depths):
            names.append(f"{SWIN_PREFIX}.{stage}.downsample.reduction")
    for layer in range(config.encoder_layers):
        names.extend(f"{PIXEL_PREFIX}.encoder.layers.{layer}.{leaf}" for leaf in ENCODER_LINEARS)
    names.extend(f"{PIXEL_PREFIX}.input_projections.{index}.0" for index in range(FEATURE_LEVELS))
    names.extend(
        f"{PIXEL_PREFIX}.{leaf}" for leaf in ("adapter_1.0", "layer_1.0", "mask_projection")
    )
    return names


def quantize_fp8_weight(
    weight_fp32: np.ndarray, *, per_channel: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize one weight to FP8 e4m3.

    Returns the raw fp8 bytes and the scale (``max(abs) / 448`` over the tensor, or over each
    output channel along axis 0); the same scale is the dequantize scale in the engine.
    """
    weight = np.asarray(weight_fp32, dtype=np.float32)
    if per_channel:
        amax = np.abs(weight).reshape(weight.shape[0], -1).max(axis=1)
    else:
        amax = np.atleast_1d(np.abs(weight).max())
    if not np.isfinite(amax).all() or not (amax > 0).all():
        raise ValueError("weight tensor has no finite positive amax to scale from")
    scale = (amax / FP8_E4M3_MAX).astype(np.float32)
    divisor = scale.reshape((-1,) + (1,) * (weight.ndim - 1)) if per_channel else scale[0]
    scaled = np.clip(weight / divisor, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    return np.ascontiguousarray(packed), scale


def quantize_mask2former(
    config: Mask2FormerConfig, weights, quantization: str, *, precision: str
) -> Mask2FormerQuantContext:
    """Quantize the weight of every quantized layer of this model config to FP8."""
    if quantization not in _SUPPORTED:
        raise NotImplementedError(
            f"mask2former supports quantization {list(_SUPPORTED)} or none; got {quantization!r}"
        )
    if precision != "fp16":
        raise ValueError(f"mask2former FP8 needs precision fp16, got {precision!r}")
    if any(str(key).endswith((".weight_scale", ".input_scale")) for key in weights):
        raise ValueError(
            "the checkpoint is already quantized; FP8 self-quantization needs the original"
        )
    fp8_weights: dict[str, _FP8Weight] = {}
    for name in layer_names(config):
        if f"{name}.weight" not in weights:
            raise ValueError(f"checkpoint has no {name}.weight")
        weight = np.asarray(weights[f"{name}.weight"], dtype=np.float32)
        if weight.ndim == 4:
            packed, weight_scale = quantize_fp8_weight(weight, per_channel=True)
        else:
            packed, weight_scale = quantize_fp8_weight(weight.T, per_channel=False)  # [in, out]
            if weight_scale[0] < FP16_MIN_NORMAL:
                raise ValueError(f"weight scale of {name} is below the smallest normal fp16 value")
        fp8_weights[name] = _FP8Weight(packed, weight_scale)
    return Mask2FormerQuantContext(weights=fp8_weights)
