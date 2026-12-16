# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""timm_resnest-owned FP8 self-quantization of the residual-stage convolutions.

No FP8 checkpoint exists for the timm ResNeSt classifiers, so ``quantization="fp8"``
quantizes the original checkpoint at build time. Each quantized convolution has its batch
norm folded in first (as in the unquantized build); the folded weight is then quantized
with one scale per output channel, ``scale = max(abs(weight[c])) / 448`` (448 is the
largest finite e4m3 value), and the FP8 bytes are fed to the engine as a constant. FP8
weights are never stored. The input scale of each convolution needs real data, so it was
calibrated once offline with ``calibrate_fp8_scales.py`` (ModelOpt ``FP8_DEFAULT_CFG``,
max calibration, ImageNet validation images) and is read from
``fp8_activation_scales.json``. Users do not run calibration.

Each quantized convolution becomes::

    activation -> Quantize -> Dequantize(fp16) -> Convolution(+ folded bias)
    FP8 weight -> Dequantize(fp16, one fp32 scale per output channel) --^

Quantized: in the stages ``layer2`` to ``layer4``, the block ``conv1``, the grouped
split-attention convolution ``conv2.conv``, ``conv3`` and the downsample projection
(42 of 87 convolutions of ResNeSt-50d). Kept in fp16: the three deep-stem convolutions,
the whole first stage ``layer1``, the split-attention gate convolutions ``conv2.fc1`` and
``conv2.fc2`` (1x1 convolutions on the pooled 1x1 map) and the classifier. With every
block convolution in FP8 the engine is slower at batch 1 (0.91x to 0.94x of fp16) and
loses about 1 point of ImageNet top-1 (KL 0.013 against the PyTorch model); the gates
add Quantize kernels for no convolution time, and ``layer1`` carries most of the error.

A convolution whose calibrated input scale is more than 20 times the median of all
quantized convolution inputs would be stored as ``null`` and left in fp16; a convolution
missing from the file is an error.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt

from .checkpoint import Checkpoint


FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
# Smallest normal fp16 value: the activation scales are fp16 constants (the Dequantize
# output type), so an activation scale must not be smaller.
FP16_MIN_NORMAL = 2.0**-14
SUPPORTED_QUANTIZATIONS = ("fp8",)
# Smallest weight scale: the smallest fp16 subnormal. A channel whose amax / 448 is below it
# dequantizes to fp16 values that the fp16 engine would also hold as zero or subnormal.
WEIGHT_SCALE_MIN = 2.0**-24
# Stages whose convolutions run as FP8; the stem, layer1, the gates and the head stay fp16.
QUANTIZED_STAGES = ("layer2", "layer3", "layer4")
_STAGES = ("layer1", "layer2", "layer3", "layer4")
BLOCK_CONVOLUTIONS = ("conv1", "conv2.conv", "conv3")


@dataclass(frozen=True)
class _FP8Convolution:
    """One convolution weight as raw fp8_e4m3 bytes with one scale per output channel."""

    packed: np.ndarray  # [out, in, kernel_h, kernel_w] raw fp8_e4m3 bytes
    weight_scales: np.ndarray  # [out] float32
    bias: np.ndarray  # [out] float32, the folded batch-norm shift
    input_scale: float


def _constant(network, values, dtype):
    """A constant holding Q/DQ scales; returns the buffer (kept alive) and the tensor."""
    data = np.ascontiguousarray(np.asarray(values, dtype=dtype).reshape(-1))
    return data, network.add_constant(data.shape, trt.Weights(data)).get_output(0)


@dataclass
class ResnestQuantContext:
    """Routes the quantized convolutions through Q/DQ; other convolutions stay fp16."""

    convolutions: dict[str, _FP8Convolution]
    keep_alive: list = field(default_factory=list)
    _dequantized: dict = field(default_factory=dict)

    def should_quantize(self, name: str) -> bool:
        """True when convolution ``name`` (for example ``layer2.0.conv2.conv``) is FP8."""
        return name in self.convolutions

    def dequantized_input(self, network, tensor, name: str):
        """``tensor -> Quantize -> Dequantize(fp16)`` with the input scale of ``name``.

        Shared by every consumer of ``tensor`` that uses the same scale, so one tensor gets
        one Quantize.
        """
        if tensor.dtype != trt.float16:
            raise ValueError(f"timm_resnest FP8 needs an fp16 activation, got {tensor.dtype}")
        scale = self.convolutions[name].input_scale
        key = (tensor.name, scale)
        if key not in self._dequantized:
            data, scale_tensor = _constant(network, [scale], np.float16)
            self.keep_alive.append(data)
            quantized = network.add_quantize(tensor, scale_tensor, trt.DataType.FP8)
            dequantized = network.add_dequantize(quantized.get_output(0), scale_tensor, trt.float16)
            self._dequantized[key] = dequantized.get_output(0)
        return self._dequantized[key]

    def convolution(
        self, network, tensor, name: str, *, stride: int = 1, padding: int = 0, groups: int = 1
    ):
        """The FP8 convolution ``name`` of the fp16 ``tensor``; returns its output tensor."""
        conv = self.convolutions[name]
        # trt.Weights holds raw pointers, so the buffers must outlive the build.
        bias = np.ascontiguousarray(conv.bias, dtype=np.float16)
        self.keep_alive += [conv.packed, bias]
        weight = network.add_constant(
            tuple(int(value) for value in conv.packed.shape),
            trt.Weights(trt.DataType.FP8, conv.packed.ctypes.data, conv.packed.size),
        ).get_output(0)
        # fp32 scales: a per-channel weight scale can be below the smallest normal fp16 value.
        data, weight_scale = _constant(network, conv.weight_scales, np.float32)
        self.keep_alive.append(data)
        weight = network.add_dequantize(weight, weight_scale, trt.float16)
        weight.axis = 0
        layer = network.add_convolution_nd(
            self.dequantized_input(network, tensor, name),
            num_output_maps=int(conv.packed.shape[0]),
            kernel_shape=(int(conv.packed.shape[2]), int(conv.packed.shape[3])),
            kernel=trt.Weights(),
            bias=trt.Weights(bias),
        )
        if layer is None:
            raise RuntimeError(f"TensorRT rejected the FP8 convolution {name}")
        layer.set_input(1, weight.get_output(0))
        layer.stride_nd = (stride, stride)
        layer.padding_nd = (padding, padding)
        layer.num_groups = groups
        return layer.get_output(0)


def configure_fp8_build(builder_config, quant_ctx) -> None:
    """Keep per-layer tactic names in a quantized plan so FP8 lowering can be inspected."""
    if quant_ctx is not None:
        builder_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED


def quantized_convolutions(depths: list[int], checkpoint: Checkpoint) -> list[str]:
    """Names of every convolution this model quantizes, in block order."""
    names = []
    for stage, depth in zip(_STAGES, depths):
        if stage not in QUANTIZED_STAGES:
            continue
        for index in range(depth):
            prefix = f"{stage}.{index}"
            names.extend(f"{prefix}.{leaf}" for leaf in BLOCK_CONVOLUTIONS)
            if f"{prefix}.downsample.1.weight" in checkpoint.names:
                names.append(f"{prefix}.downsample")
    return names


def checkpoint_tensors(name: str) -> tuple[str, str]:
    """Checkpoint convolution weight and batch-norm prefix of quantized convolution ``name``."""
    block, leaf = name.rsplit(".", 1)
    if leaf == "conv" and block.endswith(".conv2"):
        return f"{name}.weight", f"{block}.bn0"
    if leaf in ("conv1", "conv3"):
        return f"{name}.weight", f"{block}.bn{leaf[-1]}"
    if leaf == "downsample":
        return f"{name}.1.weight", f"{name}.2"
    raise ValueError(f"timm_resnest does not quantize convolution {name}")


def _abs_sum(array) -> float:
    return float(np.abs(np.asarray(array, dtype=np.float32)).sum(dtype=np.float64))


def scale_key(config: dict, depths: list[int], checkpoint: Checkpoint) -> str:
    """Key of this model's entry in the activation-scale file.

    The key holds the model config values that change the activation ranges (blocks per
    stage, number of quantized convolutions, input size). Checkpoints of the same
    architecture differ in training, so the key also holds numeric weight sums (sum of
    absolute values, 5 significant digits) of the first stem convolution and of the
    first quantized convolution.
    """
    names = quantized_convolutions(depths, checkpoint)
    if not names:
        raise ValueError("ResNeSt checkpoint has no convolution to quantize")
    return (
        f"resnest-b{'x'.join(str(depth) for depth in depths)}-n{len(names)}"
        f"-s{config['image_height']}x{config['image_width']}"
        f"-w{_abs_sum(checkpoint.tensor('conv1.0.weight')):.4e}"
        f"-{_abs_sum(checkpoint.tensor(checkpoint_tensors(names[0])[0])):.4e}"
    )


def quantize_fp8_weight(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize a convolution weight ``[out, ...]`` to FP8 e4m3, one scale per output channel.

    Returns the raw fp8 bytes and the float32 scales ``max(abs(weight[channel])) / 448``;
    the same scales are the dequantize scales in the engine. An all-zero channel gets
    scale 1, and a scale is never below ``WEIGHT_SCALE_MIN``.
    """
    weight = np.asarray(weight, dtype=np.float32)
    if not np.all(np.isfinite(weight)):
        raise ValueError("weight tensor has non-finite values")
    amax = np.abs(weight.reshape(weight.shape[0], -1)).max(axis=1)
    if not np.any(amax > 0):
        raise ValueError("weight tensor has no finite positive amax to scale from")
    # A channel with a tiny amax (one that died in training) would get a scale that
    # underflows to zero in float32 and turns its weights into NaN; the floor keeps the
    # division finite.
    scales = np.maximum(np.where(amax > 0, amax / FP8_E4M3_MAX, 1.0), WEIGHT_SCALE_MIN)
    scales = scales.astype(np.float32)
    shape = (-1,) + (1,) * (weight.ndim - 1)
    scaled = np.clip(weight / scales.reshape(shape), -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    return np.ascontiguousarray(packed), scales


def load_activation_scales(key: str) -> dict[str, float | None]:
    """Return the committed activation scales for this model config, or raise when none exist.

    An entry of ``None`` marks a convolution the calibration left unquantized on purpose.
    """
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(
            f"timm_resnest FP8 build requires {path}, which was not found"
        ) from error
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: "
            f"{sorted(table)}. Run calibrate_fp8_scales.py for this model config."
        )
    return table[key]


def check_not_quantized(model_dir: Path, raw: dict, checkpoint: Checkpoint) -> None:
    """Refuse a checkpoint that is already quantized: self-quantization needs the original."""
    if (
        "quantization_config" in raw
        or (Path(model_dir) / "hf_quant_config.json").is_file()
        or any(name.endswith((".weight_scale", ".input_scale")) for name in checkpoint.names)
    ):
        raise ValueError(
            "the checkpoint is already quantized; FP8 self-quantization needs the original"
        )


def create_quant_context(
    config: dict,
    depths: list[int],
    checkpoint: Checkpoint,
    fold: Callable[[str], tuple[np.ndarray, np.ndarray]],
    quantization: str,
    *,
    precision: str,
) -> ResnestQuantContext:
    """Quantize the folded convolution weights one at a time and pair them with their scales.

    ``fold(name)`` returns the float32 weight and bias of convolution ``name`` with its
    batch norm folded in. A convolution with no stored scale, or a stored scale for a
    convolution this model does not quantize, is an error.
    """
    if quantization not in SUPPORTED_QUANTIZATIONS:
        raise NotImplementedError(
            f"timm_resnest supports quantization {list(SUPPORTED_QUANTIZATIONS)} or none; "
            f"got {quantization!r}"
        )
    if precision != "fp16":
        raise ValueError(f"timm_resnest FP8 needs precision fp16, got {precision!r}")
    activation_scales = load_activation_scales(scale_key(config, depths, checkpoint))
    names = quantized_convolutions(depths, checkpoint)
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
            continue  # outlier input, left in fp16 by the calibration
        if not np.isfinite(input_scale) or input_scale < FP16_MIN_NORMAL:
            raise ValueError(
                f"activation scale of {name} must be finite and at least {FP16_MIN_NORMAL}"
            )
        weight, bias = fold(name)
        packed, weight_scales = quantize_fp8_weight(weight)
        convolutions[name] = _FP8Convolution(
            packed, weight_scales, np.asarray(bias, dtype=np.float32), float(np.float16(input_scale))
        )
    if not convolutions:
        raise RuntimeError(
            "timm_resnest FP8 self-quantization matched no convolution in the checkpoint"
        )
    return ResnestQuantContext(convolutions)
