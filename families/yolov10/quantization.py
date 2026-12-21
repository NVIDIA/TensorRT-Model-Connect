# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the YOLOv10 convolutions.

``quantization="fp8"`` quantizes the original checkpoint at build time; no FP8 checkpoint
exists or is written. Each quantized convolution becomes::

    activation -> Quantize -> Dequantize(fp16) -> Convolution (+ bias)
    FP8 weight -> Dequantize(fp16, per output channel) -^

The weight is the batch-norm folded kernel the unquantized build uses, quantized one
convolution at a time with one scale per output channel, ``amax / 448`` (448 is the largest
finite e4m3 value). Folding multiplies every output channel by its own norm scale, so the
channels of one kernel span very different ranges; on yolov10x a single scale per kernel
lost 0.3 to 0.4 more COCO AP points than per-channel scales (0.9 to 1.2 on yolov10n). The FP8
bytes are fed to the engine as a constant and never stored. The input of each convolution
has one static scale, calibrated once offline with ``calibrate_fp8_scales.py`` (ModelOpt
``FP8_DEFAULT_CFG``, max calibration over COCO validation images) and read from
``fp8_activation_scales.json``. Users do not run calibration.

Both Dequantize layers output fp16, so the convolution writes fp16 and its output stays in
the fp16 graph; no non-finite value was seen on real or stress inputs.

Recipe (no official config exists for a YOLO detector): every convolution TensorRT can run
as an FP8 implicit GEMM. That is every dense (ungrouped) convolution whose input and output
channels are multiples of 16, including the 1x1 projections of the attention block and the
last convolution of each head branch. Stays fp16:

  stem convolution         3 input channels, no FP8 kernel.
  depthwise convolutions   TensorRT 11.4 finds no FP8 implementation for them (the build
                           fails); this covers the depthwise steps of the CIB blocks, the
                           large-kernel reparameterised pair, the SCDown stride convolution,
                           the attention position convolution and the head's depthwise steps.
  attention matmuls, softmax, the distribution (DFL) decode, anchors and the end-to-end
  top-k selection: unchanged, in the precision of the unquantized build.

Only the model configs listed in ``fp8_activation_scales.json`` are supported; any other
config raises (see ``scale_key``). Only yolov10x is listed. What FP8 buys there is a plan
about 43% smaller at the speed of the fp16 plan: the FP8 convolutions are about 11% faster,
but TensorRT does not fuse the bias, SiLU and the next Quantize into them, and the extra
pointwise kernels take that time back. On yolov10n and yolov10s the FP8 plan was slower than
fp16 (0.88x to 0.97x) and lost 0.4 to 0.9 AP points, so they are not calibrated.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import tensorrt as trt

from . import graph

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
SUPPORTED = ("fp8",)
_CHANNEL_MULTIPLE = 16


def dequantize_type():
    """Output type of every Dequantize; the convolution runs and writes in this type."""
    return trt.float16


def is_quantized(weight_shape: tuple[int, ...], groups: int) -> bool:
    """True when a convolution with this ``[out, in / groups, kh, kw]`` kernel goes to FP8."""
    out_channels, group_inputs = int(weight_shape[0]), int(weight_shape[1])
    return (
        int(groups) == 1
        and group_inputs % _CHANNEL_MULTIPLE == 0
        and out_channels % _CHANNEL_MULTIPLE == 0
    )


def scale_key(raw: dict[str, Any], checkpoint) -> str:
    """Key of this model config in the activation-scale file.

    The architecture name, the class count and the input size, then two numeric weight sums
    (the stem convolution and the first class-score output convolution), so a fine-tuned
    checkpoint of the same architecture does not reuse scales calibrated for other weights.
    """
    model = str(raw["model"]).removesuffix(".yaml")
    size = raw.get("imgsz", 640)
    if isinstance(size, list):
        height, width = int(size[-2]), int(size[-1])
    else:
        height = width = int(size)
    stem = float(np.abs(checkpoint.tensor("model.model.0.conv.weight")).sum())
    head = float(np.abs(checkpoint.tensor("model.model.23.one2one_cv3.0.2.weight")).sum())
    return f"{model}-k{len(raw['names'])}-s{height}x{width}-w{stem:.4e}-{head:.4e}"


def quantize_fp8_weight(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize one ``[out, ...]`` kernel to FP8 e4m3 with one scale per output channel.

    Returns the raw e4m3 bytes and the per-channel scales ``amax / 448``; the same scales
    are the Dequantize scales in the engine. An all-zero channel gets scale ``1 / 448`` and
    all-zero bytes.
    """
    import ml_dtypes

    values = np.asarray(weight, dtype=np.float32)
    if not np.all(np.isfinite(values)):
        raise ValueError("convolution weight has non-finite values")
    out_channels = values.shape[0]
    amax = np.abs(values.reshape(out_channels, -1)).max(axis=1)
    if not np.any(amax > 0):
        raise ValueError("convolution weight is all zero; nothing to scale from")
    amax = np.where(amax > 0, amax, 1.0)
    scales = (amax / FP8_E4M3_MAX).astype(np.float32)
    shape = (out_channels,) + (1,) * (values.ndim - 1)
    scaled = np.clip(values / scales.reshape(shape), -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    return np.ascontiguousarray(packed), scales


def load_activation_scales(key: str) -> dict[str, float | None]:
    """Return the committed activation scales of this model config, or raise."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    if key not in table:
        raise NotImplementedError(
            f"no calibrated YOLOv10 FP8 activation scales for {key!r}; available: "
            f"{sorted(table)}. Run calibrate_fp8_scales.py for this model config."
        )
    return table[key]


def _is_already_quantized(model_dir: Path, raw: dict[str, Any]) -> bool:
    return "quantization_config" in raw or (model_dir / "hf_quant_config.json").is_file()


def _scale_constant(network, values, scale_type) -> Any:
    array = np.ascontiguousarray(np.asarray(values, dtype=np.float32).reshape(-1))
    layer = network.add_constant((int(array.size),), trt.Weights(array))
    if layer is None:
        raise RuntimeError("TensorRT rejected a YOLOv10 FP8 scale constant")
    output = layer.get_output(0)
    if scale_type != trt.float32:
        output = network.add_cast(output, scale_type).get_output(0)
    return output, array


class ConvQuantContext:
    """Routes the selected convolutions through FP8 Q/DQ; every other one stays fp16."""

    def __init__(self, scales: dict[str, float | None]) -> None:
        for name, scale in scales.items():
            if scale is not None and (not np.isfinite(scale) or scale <= 0):
                raise ValueError(f"activation scale of {name} must be finite and positive")
        self.scales = dict(scales)
        self.quantized: list[str] = []
        self.eligible: set[str] = set()
        # trt.Weights holds a raw pointer, so the buffers must outlive the build.
        self._keep_alive: list[np.ndarray] = []

    def convolution(
        self,
        network,
        tensor,
        weight: np.ndarray,
        bias: np.ndarray,
        name: str,
        *,
        stride: int = 1,
        padding: int = 0,
        groups: int = 1,
        dtype: np.dtype,
    ):
        """One convolution named ``name``: FP8 when selected and scaled, else as unquantized."""
        if not is_quantized(tuple(weight.shape), groups):
            return graph.convolution(
                network,
                tensor,
                weight,
                bias,
                stride=stride,
                padding=padding,
                groups=groups,
                dtype=dtype,
            )
        if name not in self.scales:
            raise ValueError(
                f"YOLOv10 convolution {name} has no activation scale in "
                f"{ACTIVATION_SCALES_FILENAME}; run calibrate_fp8_scales.py"
            )
        self.eligible.add(name)
        scale = self.scales[name]
        if scale is None:
            # An outlier input recorded on purpose: this convolution stays fp16.
            return graph.convolution(
                network,
                tensor,
                weight,
                bias,
                stride=stride,
                padding=padding,
                groups=groups,
                dtype=dtype,
            )
        self.quantized.append(name)
        packed, weight_scales = quantize_fp8_weight(weight)
        self._keep_alive.append(packed)
        constant = network.add_constant(
            tuple(packed.shape), trt.Weights(trt.DataType.FP8, packed.ctypes.data, int(packed.size))
        )
        output_type = dequantize_type()
        weight_scale, kept = _scale_constant(network, weight_scales, output_type)
        self._keep_alive.append(kept)
        weight_dq = network.add_dequantize(constant.get_output(0), weight_scale, output_type)
        weight_dq.axis = 0

        quantize_scale, kept = _scale_constant(network, [scale], trt.float32)
        self._keep_alive.append(kept)
        dequantize_scale, kept = _scale_constant(network, [scale], output_type)
        self._keep_alive.append(kept)
        quantized = network.add_quantize(tensor, quantize_scale, trt.DataType.FP8)
        activation = network.add_dequantize(
            quantized.get_output(0), dequantize_scale, output_type
        ).get_output(0)

        bias_values = np.ascontiguousarray(np.asarray(bias, dtype=np.float16))
        self._keep_alive.append(bias_values)
        layer = network.add_convolution_nd(
            activation,
            num_output_maps=int(weight.shape[0]),
            kernel_shape=(int(weight.shape[2]), int(weight.shape[3])),
            kernel=trt.Weights(),
            bias=trt.Weights(bias_values),
        )
        if layer is None:
            raise RuntimeError(f"TensorRT rejected the YOLOv10 FP8 convolution {name}")
        layer.set_input(1, weight_dq.get_output(0))
        layer.stride_nd = (stride, stride)
        layer.padding_nd = (padding, padding)
        layer.num_groups = groups
        output = layer.get_output(0)
        if output.dtype != tensor.dtype:
            output = network.add_cast(output, tensor.dtype).get_output(0)
        return output

    def check_complete(self) -> None:
        """Every stored scale must belong to a convolution this build can quantize."""
        unused = sorted(name for name in self.scales if name not in self.eligible)
        if unused:
            raise ValueError(
                f"{ACTIVATION_SCALES_FILENAME} has scales for convolutions this model does not "
                f"build, for example {unused[0]}; run calibrate_fp8_scales.py for this config"
            )


def quant_context(
    model_dir: Path, raw: dict[str, Any], checkpoint, quantization: str, *, precision: str
) -> ConvQuantContext:
    """Validate an FP8 request and pair the checkpoint with its committed scales."""
    if quantization not in SUPPORTED:
        raise NotImplementedError(
            f"yolov10 supports quantization {list(SUPPORTED)} or none; got {quantization!r}"
        )
    if precision != "fp16":
        raise ValueError(f"yolov10 FP8 needs precision fp16, got {precision!r}")
    if _is_already_quantized(model_dir, raw):
        raise ValueError(
            "the checkpoint is already quantized; FP8 self-quantization needs the original"
        )
    return ConvQuantContext(load_activation_scales(scale_key(raw, checkpoint)))


def configure_build(builder_config) -> None:
    """Keep layer names and tactics in the plan so the FP8 kernels can be inspected."""
    builder_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
