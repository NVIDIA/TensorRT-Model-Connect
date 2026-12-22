# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Stable Video Diffusion UNet (convolution and linear layers).

``quantization="fp8"`` quantizes the original UNet weights at build time; no FP8 checkpoint
is needed or written. Each weight gets one scale, ``max(abs(weight)) / 448`` (448 is the
largest finite e4m3 value), and its FP8 bytes go into the engine as a constant. The input of
each quantized layer has a static per-tensor scale that was calibrated once offline with
``calibrate_fp8_scales.py`` (max over real start images and the whole 25-step schedule) and
is read from ``fp8_activation_scales.json``. Users do not run calibration.

Each quantized layer becomes::

    activation -> Quantize -> Dequantize -> MatMul or Convolution -> + bias
    FP8 weight -> Dequantize --------------^

TensorRT fuses the pattern into an FP8 GEMM or convolution, which accumulates in FP32. The
Dequantize layers output ``DEQUANTIZE_TYPE``; the layer result is cast to the network's
working type afterwards, as the unquantized layers of this family do.

Only the layers that match ``QUANTIZED`` go to FP8: the temporal residual convolutions,
the down- and upsampling convolutions, the second linear layer of each spatial feed-forward
and both linear layers of each temporal feed-forward (``ff_in`` and ``ff``). A per-group study
on held-out images showed these groups add the least error to the final video. The other
layers stay as in the unquantized FP16 build (see ``graph``):

- spatial self-attention q/k/v: FP8 here alone gives most of the video error;
- spatial residual convolutions, transformer input/output projections, the first spatial
  feed-forward layer and temporal self-attention q/k/v: each adds visible error, and
  together they double it for about 10% more speed;
- self-attention output projections: TensorRT 11.5 finds no implementation when an FP8
  Quantize follows its fused attention (it tries to run the softmax in FP8);
- cross-attention (one context token per sample), the first and last convolutions, the
  1x1 skip convolutions and the time, frame-position and added-time embeddings: small or
  sensitive layers with no speed gain.

The VAE and the image encoder are not quantized.

Only the img2vid-xt UNet config is calibrated (see ``scale_key``).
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
# Output type of every Dequantize; the GEMM or convolution writes this type.
DEQUANTIZE_TYPE = trt.float16
_MIN_ACTIVATION_SCALE = 1e-4 / FP8_E4M3_MAX

# Layers that go to FP8, matched against the module name (the weight key without ".weight").
# A leading "." keeps "transformer_blocks" from matching "temporal_transformer_blocks".
QUANTIZED = (
    r"\.temporal_res_block\.conv[12]$",
    r"\.(down|up)samplers\.0\.conv$",
    r"\.transformer_blocks\.0\.ff\.net\.2$",
    r"\.temporal_transformer_blocks\.0\.(ff|ff_in)\.net\.(0\.proj|2)$",
)
_QUANTIZED = tuple(re.compile(pattern) for pattern in QUANTIZED)
# Linear weights have 2 dimensions, Conv2d weights 4 and the temporal Conv3d weights 5.
_QUANTIZABLE_RANKS = (2, 4, 5)


def is_quantized(name: str, weight_rank: int) -> bool:
    """True when the UNet module ``name`` with a weight of ``weight_rank`` dimensions is FP8."""
    return weight_rank in _QUANTIZABLE_RANKS and any(p.search(name) for p in _QUANTIZED)


def quantized_names(weights) -> list[str]:
    """Module names of the UNet layers of a checkpoint that go to FP8."""
    return sorted(
        key[: -len(".weight")]
        for key, value in weights.items()
        if key.endswith(".weight") and is_quantized(key[: -len(".weight")], np.ndim(value))
    )


def scale_key(unet_cfg: dict) -> str:
    """Key of this UNet config in the activation-scale file, or raise when it is not covered."""
    is_xt = (
        unet_cfg["block_out_channels"] == [320, 640, 1280, 1280]
        and unet_cfg["layers_per_block"] == 2
        and unet_cfg["cross_attention_dim"] == 1024
        and unet_cfg["num_frames"] == 25
    )
    if not is_xt:
        raise NotImplementedError(
            "stable_video_diffusion FP8 quantization covers the img2vid-xt UNet only; "
            "other model configs have no calibrated activation scales"
        )
    return "svd-xt-f25"


def quantize_fp8_weight(weight_fp32: np.ndarray) -> tuple[np.ndarray, float]:
    """Quantize one weight to FP8 e4m3 with a single scale.

    Returns the raw FP8 bytes and ``scale = max(abs(weight)) / 448``, which is also the
    Dequantize scale in the engine.
    """
    weight = np.asarray(weight_fp32, dtype=np.float32)
    amax = float(np.abs(weight).max())
    if not np.isfinite(amax) or amax <= 0:
        raise ValueError("weight tensor has no finite positive amax to scale from")
    scale = amax / FP8_E4M3_MAX
    scaled = np.clip(weight / np.float32(scale), -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    return np.ascontiguousarray(packed), scale


def load_activation_scales(key: str) -> dict[str, float]:
    """The committed activation scales of this model config, or raise."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(
            f"stable_video_diffusion FP8 builds require {path}, which was not found"
        ) from error
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: {sorted(table)}. "
            "Run calibrate_fp8_scales.py for this model."
        )
    return table[key]


def _scale_const(network, value: float, dtype=trt.float32):
    constant = network.add_constant(
        (1,), trt.Weights(np.asarray([value], dtype=np.float32))
    ).get_output(0)
    if dtype != trt.float32:
        constant = network.add_cast(constant, dtype).get_output(0)
    return constant


def _numpy(dtype):
    return np.float32 if dtype == trt.float32 else np.float16


class UNetQuantContext:
    """Routes the calibrated UNet layers through FP8 Q/DQ; every other layer is unchanged."""

    def __init__(self, scales: dict[str, float], dequantize_type=DEQUANTIZE_TYPE) -> None:
        self.scales = dict(scales)
        self.dequantize_type = dequantize_type
        # trt.Weights keeps a raw pointer, so the buffers must outlive the build.
        self.keep_alive: list = []

    def should_quantize(self, name: str | None) -> bool:
        return name is not None and name in self.scales

    def _weight(self, network, weight):
        packed, scale = quantize_fp8_weight(weight)
        self.keep_alive.append(packed)
        constant = network.add_constant(
            tuple(packed.shape), trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        return network.add_dequantize(
            constant, _scale_const(network, scale, self.dequantize_type), self.dequantize_type
        ).get_output(0)

    def _activation(self, network, x, name: str):
        scale = max(float(self.scales[name]), _MIN_ACTIVATION_SCALE)
        quantized = network.add_quantize(x, _scale_const(network, scale), trt.DataType.FP8)
        return network.add_dequantize(
            quantized.get_output(0),
            _scale_const(network, scale, self.dequantize_type),
            self.dequantize_type,
        ).get_output(0)

    def _constant(self, network, values, shape):
        array = np.ascontiguousarray(
            np.asarray(values, dtype=np.float32).reshape(shape).astype(_numpy(self.dequantize_type))
        )
        self.keep_alive.append(array)
        return network.add_constant(shape, trt.Weights(array)).get_output(0)

    def linear(self, network, x, weight, bias, name: str, work, output_scale=None):
        """``(x @ weight.T + bias) * output_scale`` over the last axis, in the working type."""
        weight = np.asarray(weight, dtype=np.float32)
        out_features, in_features = (int(v) for v in weight.shape)
        rank = len(tuple(x.shape))
        rhs = np.ascontiguousarray(weight.T).reshape(
            (1,) * (rank - 2) + (in_features, out_features)
        )
        product = network.add_matrix_multiply(
            self._activation(network, x, name),
            trt.MatrixOperation.NONE,
            self._weight(network, rhs),
            trt.MatrixOperation.NONE,
        ).get_output(0)
        if bias is not None:
            bias_t = self._constant(network, bias, (1,) * (rank - 1) + (out_features,))
            product = network.add_elementwise(
                product, bias_t, trt.ElementWiseOperation.SUM
            ).get_output(0)
        if output_scale is not None:
            factor = self._constant(network, [output_scale], (1,) * rank)
            product = network.add_elementwise(
                product, factor, trt.ElementWiseOperation.PROD
            ).get_output(0)
        if product.dtype != work:
            product = network.add_cast(product, work).get_output(0)
        return product

    def conv(
        self,
        network,
        x,
        weight,
        bias,
        name: str,
        work,
        stride=None,
        padding=None,
        post_padding=None,
    ):
        """Convolution over the trailing 2 or 3 axes; ``weight`` is [out, in, *kernel]."""
        weight = np.asarray(weight, dtype=np.float32)
        kernel = tuple(int(v) for v in weight.shape[2:])
        bias_w = trt.Weights()
        if bias is not None:
            bias_np = np.ascontiguousarray(
                np.asarray(bias, dtype=np.float32).astype(_numpy(self.dequantize_type))
            )
            self.keep_alive.append(bias_np)
            bias_w = trt.Weights(bias_np)
        layer = network.add_convolution_nd(
            self._activation(network, x, name), int(weight.shape[0]), kernel, trt.Weights(), bias_w
        )
        layer.set_input(1, self._weight(network, weight))
        layer.stride_nd = tuple(stride or (1,) * len(kernel))
        if post_padding is None:
            layer.padding_nd = tuple(padding or (0,) * len(kernel))
        else:
            layer.pre_padding = tuple(padding or (0,) * len(kernel))
            layer.post_padding = tuple(post_padding)
        out = layer.get_output(0)
        if out.dtype != work:
            out = network.add_cast(out, work).get_output(0)
        return out


def configure_build(builder_config) -> None:
    """Keep layer names and kernel names in the plan for inspection."""
    builder_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED


def unet_quant_context(weights, unet_cfg: dict, *, quantization: str) -> UNetQuantContext:
    """Pair the committed activation scales with the checkpoint after validating both."""
    if quantization not in SUPPORTED_QUANTIZATIONS:
        raise NotImplementedError(
            f"stable_video_diffusion supports quantization {list(SUPPORTED_QUANTIZATIONS)} or "
            f"none; got {quantization!r}"
        )
    activation_scales = load_activation_scales(scale_key(unet_cfg))
    names = quantized_names(weights)
    missing = [name for name in names if name not in activation_scales]
    if missing:
        raise ValueError(
            f"no activation scale for {len(missing)} UNet layers, e.g. {missing[:3]}; "
            "run calibrate_fp8_scales.py again"
        )
    unknown = sorted(set(activation_scales) - set(names))
    if unknown:
        raise ValueError(
            f"activation scales for layers the checkpoint does not quantize, e.g. {unknown[:3]}"
        )
    for name in names:
        scale = activation_scales[name]
        if not isinstance(scale, (int, float)) or not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"activation scale of {name} must be finite and positive")
    return UNetQuantContext({name: float(activation_scales[name]) for name in names})
