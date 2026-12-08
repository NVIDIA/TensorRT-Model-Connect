# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""timm_mobilenetv4-owned FP8 self-quantization of the pointwise convolutions.

FP8 (``quantization="fp8"``) quantizes the original checkpoint at build time, because no
FP8 checkpoint exists for the timm MobileNetV4 classifiers. FP8 weights are never stored.

Recipe: every 1x1 convolution inside the blocks runs as an FP8 convolution (the expand and
project convolutions of the universal inverted bottlenecks, the project convolution of the
edge residual, and the 1x1 plain convolution of the last stage). They hold most of the
weights and of the convolution time. The stem, the 3x3 convolution of the edge residual,
every depthwise convolution, the head convolution (it runs on the pooled 1x1 map) and the
classifier stay in the work precision. Measured on TensorRT 11.4: an FP8 depthwise
convolution is not a single kernel (TensorRT splits it into one convolution per channel group
and the engine gets many times slower), and quantizing the stem and the 3x3 convolution
too was no faster at batch 1, slower at larger batches, and doubled the error.

Each quantized convolution becomes::

    activation -> Quantize -> Dequantize(fp16) -> Convolution(+ bias) -> ...
    FP8 weight -> Dequantize(fp16, per output channel) -^

The batch norm after the convolution is folded into the weight and a bias first (the norm
statistics are constant at inference), then the folded weight is quantized with one scale
per output channel: ``scale[c] = max(abs(weight[c])) / 448`` (448 is the largest finite e4m3
value). The activation scale of each convolution input is static and per tensor; it needs
real data, so it was calibrated once offline with ``calibrate_fp8_scales.py`` (ModelOpt
``FP8_DEFAULT_CFG``, max calibration, ImageNet validation images) and is read from
``fp8_activation_scales.json``. Users do not run calibration.

A convolution whose calibrated input scale is more than 20 times the median of the others
has a massive activation: its entry in the scale file is ``null`` and it stays in fp16 on
purpose. A quantized convolution missing from the file is an error.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
_SUPPORTED = ("fp8",)


@dataclass(frozen=True)
class _FP8Convolution:
    """One BN-folded 1x1 convolution: raw fp8_e4m3 weight bytes, per-channel scales, bias."""

    packed: np.ndarray  # [out, in, 1, 1] raw fp8_e4m3 bytes
    weight_scales: np.ndarray  # [out] float32
    bias: np.ndarray  # [out] float32, the folded batch norm shift
    input_scale: float


def pointwise_convolutions(blocks: list[dict], weights) -> list[str]:
    """Checkpoint module names of the 1x1 convolutions inside the blocks, in build order.

    Each name is the weight key without ``.weight`` (for example
    ``blocks.2.0.pw_exp.conv``). Depthwise convolutions (one input channel per group) and
    kernels larger than 1x1 are not pointwise.
    """
    names = []
    for block in blocks:
        prefix = block["prefix"]
        if block["kind"] == "conv_bn_act":
            candidates = [f"{prefix}.conv"]
        elif block["kind"] == "edge_residual":
            candidates = [f"{prefix}.conv_exp", f"{prefix}.conv_pwl"]
        else:
            leaves = set(block["leaves"])
            candidates = [
                f"{prefix}.{leaf}.conv"
                for leaf in ("dw_start", "pw_exp", "dw_mid", "pw_proj", "dw_end")
                if leaf in leaves
            ]
        for name in candidates:
            shape = tuple(np.shape(weights[f"{name}.weight"]))
            if shape[2:] == (1, 1) and shape[1] > 1:
                names.append(name)
    return names


def _norm_prefix(module: str) -> str:
    """Batch-norm prefix that follows a quantized convolution, as the builder pairs them."""
    if module.endswith(".conv_pwl"):
        return module.removesuffix("conv_pwl") + "bn2"
    if module.endswith(".conv_exp"):
        return module.removesuffix("conv_exp") + "bn1"
    if module.endswith(".pw_exp.conv") or module.endswith(".pw_proj.conv"):
        return module.removesuffix(".conv") + ".bn"
    if module.endswith(".conv"):
        return module.removesuffix("conv") + "bn1"
    raise ValueError(f"{module} is not a quantizable MobileNetV4 convolution")


def _abs_sum(array) -> float:
    return float(np.abs(np.asarray(array, dtype=np.float32)).sum(dtype=np.float64))


def scale_key(architecture: str, image_size: tuple[int, int], blocks: list[dict], weights) -> str:
    """Key of this model's entry in the activation-scale file.

    The key holds the architecture, the input size and the number of blocks. Checkpoints of
    the same architecture differ in training, so the key also holds two numeric weight sums
    (sum of absolute values, 5 significant digits): the stem and the first quantized
    convolution.
    """
    names = pointwise_convolutions(blocks, weights)
    if not names:
        raise ValueError("MobileNetV4 checkpoint has no pointwise convolution")
    return (
        f"{architecture}-s{image_size[0]}x{image_size[1]}-b{len(blocks)}"
        f"-w{_abs_sum(weights['conv_stem.weight']):.4e}"
        f"-{_abs_sum(weights[names[0] + '.weight']):.4e}"
    )


def quantize_fp8_weight_per_channel(weight_fp32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize a ``[out, ...]`` weight to FP8 e4m3 with one scale per output channel.

    Returns the raw fp8 bytes (same shape) and ``scale[c] = max(abs(weight[c])) / 448``,
    which is also the dequantize scale in the engine. An all-zero channel gets scale 1.
    """
    weight_fp32 = np.asarray(weight_fp32, dtype=np.float32)
    if not np.all(np.isfinite(weight_fp32)):
        raise ValueError("weight tensor has non-finite values")
    rows = weight_fp32.reshape(weight_fp32.shape[0], -1)
    amax = np.abs(rows).max(axis=1)
    if not np.any(amax > 0):
        raise ValueError("weight tensor is all zero; nothing to scale from")
    scales = np.where(amax > 0, amax / FP8_E4M3_MAX, 1.0).astype(np.float32)
    scaled = np.clip(rows / scales[:, None], -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8).reshape(weight_fp32.shape)
    return np.ascontiguousarray(packed), scales


def fold_batch_norm(weight, gamma, beta, running_mean, running_var, eps: float):
    """Fold an inference batch norm into the preceding convolution.

    Returns ``(weight * s[c], beta - mean * s)`` with ``s = gamma / sqrt(var + eps)``, the
    same arithmetic as the unquantized build's per-channel scale layer.
    """
    scale = np.asarray(gamma, np.float32) / np.sqrt(np.asarray(running_var, np.float32) + eps)
    shift = np.asarray(beta, np.float32) - np.asarray(running_mean, np.float32) * scale
    folded = np.asarray(weight, np.float32) * scale.reshape(-1, *([1] * (np.ndim(weight) - 1)))
    return folded.astype(np.float32), shift.astype(np.float32)


def _constant(network, values: np.ndarray, keep_alive: list):
    values = np.ascontiguousarray(values, dtype=np.float32)
    keep_alive.append(values)
    return network.add_constant(values.shape, trt.Weights(values)).get_output(0)


@dataclass(frozen=True)
class Mobilenetv4QuantContext:
    """Routes the quantized convolutions through Q/DQ; the others stay unquantized."""

    convolutions: dict[str, _FP8Convolution]
    keep_alive: list = None  # type: ignore[assignment]

    def __post_init__(self):
        """Create the list that keeps weight buffers alive during the build."""
        if self.keep_alive is None:
            object.__setattr__(self, "keep_alive", [])

    def should_quantize(self, module: str) -> bool:
        """True when ``module`` (for example ``blocks.2.0.pw_exp.conv``) runs as FP8."""
        return module in self.convolutions

    def convolution(self, network, activation, module: str):
        """FP8 1x1 convolution of ``module`` with its batch norm folded in (fp16 output)."""
        if activation.dtype != trt.float16:
            raise ValueError(
                f"timm_mobilenetv4 FP8 needs an fp16 activation, got {activation.dtype}"
            )
        conv = self.convolutions[module]
        act_scale = _constant(network, np.asarray([conv.input_scale]), self.keep_alive)
        quant = network.add_quantize(activation, act_scale, trt.DataType.FP8)
        dequant = network.add_dequantize(quant.get_output(0), act_scale, trt.float16)

        # trt.Weights holds a raw pointer, so the buffers must outlive the build.
        self.keep_alive.append(conv.packed)
        w_fp8 = trt.Weights(trt.DataType.FP8, conv.packed.ctypes.data, conv.packed.size)
        w_const = network.add_constant(conv.packed.shape, w_fp8).get_output(0)
        w_scales = _constant(network, conv.weight_scales, self.keep_alive)
        w_dequant = network.add_dequantize(w_const, w_scales, trt.float16)
        w_dequant.axis = 0

        bias = np.ascontiguousarray(conv.bias, dtype=np.float16)
        self.keep_alive.append(bias)
        out_channels = int(conv.packed.shape[0])
        layer = network.add_convolution_nd(
            dequant.get_output(0),
            num_output_maps=out_channels,
            kernel_shape=(1, 1),
            kernel=trt.Weights(),
            bias=trt.Weights(bias),
        )
        layer.set_input(1, w_dequant.get_output(0))
        return layer.get_output(0)


def configure_fp8_build(builder_config, quant_ctx) -> None:
    """Keep per-layer tactic names in a quantized plan so FP8 lowering can be inspected."""
    if quant_ctx is None:
        return
    builder_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED


def load_activation_scales(key: str) -> dict[str, float | None]:
    """Return the committed activation scales for this model config, or raise when none exist.

    An entry of ``None`` marks a convolution the calibration left unquantized on purpose.
    """
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(
            f"timm_mobilenetv4 FP8 build requires {path}, which was not found"
        ) from error
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: "
            f"{sorted(table)}. Run calibrate_fp8_scales.py for this model config."
        )
    return table[key]


def calibrate_timm_mobilenetv4(
    architecture: str,
    image_size: tuple[int, int],
    blocks: list[dict],
    weights,
    quantization: str,
    *,
    precision: str,
    eps: float,
) -> Mobilenetv4QuantContext:
    """Fold, quantize and pair every pointwise convolution with its stored activation scale.

    A convolution with no stored scale, or a stored scale for a convolution this model config
    does not quantize, is an error.
    """
    if quantization not in _SUPPORTED:
        raise NotImplementedError(
            f"timm_mobilenetv4 supports quantization {list(_SUPPORTED)} or none; "
            f"got {quantization!r}"
        )
    if precision != "fp16":
        raise ValueError(f"timm_mobilenetv4 FP8 needs precision fp16, got {precision!r}")
    if any(str(key).endswith((".weight_scale", ".input_scale")) for key in weights):
        raise ValueError(
            "the checkpoint is already quantized; FP8 self-quantization needs the original"
        )
    names = pointwise_convolutions(blocks, weights)
    activation_scales = load_activation_scales(scale_key(architecture, image_size, blocks, weights))
    unexpected = sorted(set(activation_scales) - set(names))
    if unexpected:
        raise ValueError(
            f"{ACTIVATION_SCALES_FILENAME} has scales for convolutions that are not quantized, "
            f"for example {unexpected[0]}; run calibrate_fp8_scales.py for this model config"
        )
    convolutions: dict[str, _FP8Convolution] = {}
    for name in names:
        if name not in activation_scales:
            raise ValueError(
                f"{name} has no activation scale in {ACTIVATION_SCALES_FILENAME}; "
                "run calibrate_fp8_scales.py"
            )
        input_scale = activation_scales[name]
        if input_scale is None:
            continue  # massive activation, left in fp16 by the calibration
        if not np.isfinite(input_scale) or input_scale <= 0:
            raise ValueError(f"activation scale of {name} must be finite and positive")
        norm = _norm_prefix(name)
        folded, bias = fold_batch_norm(
            weights[f"{name}.weight"],
            weights[f"{norm}.weight"],
            weights[f"{norm}.bias"],
            weights[f"{norm}.running_mean"],
            weights[f"{norm}.running_var"],
            eps,
        )
        packed, weight_scales = quantize_fp8_weight_per_channel(folded)
        convolutions[name] = _FP8Convolution(packed, weight_scales, bias, float(input_scale))
    if not convolutions:
        raise RuntimeError(
            "timm_mobilenetv4 FP8 self-quantization matched no convolution in the checkpoint"
        )
    return Mobilenetv4QuantContext(convolutions=convolutions)
