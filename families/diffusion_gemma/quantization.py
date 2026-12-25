# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of DiffusionGemma's routed experts.

``quantization="fp8"`` quantizes the original BF16 checkpoint while each layer
engine is built; FP8 weights are never stored.

Recipe (W8A8, per-tensor scales), taken from NVIDIA's ModelOpt NVFP4 export of
this checkpoint, which quantizes the routed experts and excludes the attention,
the shared MLP, the router and self-conditioning: the packed expert gate/up and
down weights of every layer (96% of the weights). Each packed ``[experts, out,
in]`` weight has one scale ``amax / 448``; a scale per expert needs a per-axis
Dequantize, which TensorRT 11.5 does not fuse into the FP8 GEMM (the weights
are then dequantized on every call). Each packed product has one calibrated
input scale from ``fp8_activation_scales.json`` (see ``calibrate_scales.py``).
Rows outside that range are rescaled around the FP8 product to avoid clipping.
Each expert product also quantizes the activation's rounding residual and adds
its contribution using the same packed weights.
The attention, the shared MLP, the router, embeddings, norms and self-conditioning
keep the build precision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
# Smallest weight scale: an all-zero weight never gets scale 0.
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
QUANTIZATIONS = ("fp8",)
IDENTITY_VALUES = 8
# Scale-file stems of the packed expert products of one layer.
PROJECTIONS = ("experts_gate_up", "experts_down")


def scale_key(text_config) -> str:
    """Key of one text config in the activation-scale file."""
    return (
        f"diffusion_gemma-h{text_config['hidden_size']}-l{text_config['num_hidden_layers']}"
        f"-e{text_config['num_experts']}-i{text_config['moe_intermediate_size']}"
    )


def final_norm_head(norm) -> list[float]:
    """The first 8 values of the final norm weight (float32), which tell checkpoints apart."""
    values = np.asarray(norm, dtype=np.float32).reshape(-1)
    return [float(value) for value in values[:IDENTITY_VALUES]]


def load_activation_scales(text_config, norm) -> dict[str, float]:
    """The committed FP8 input scales of this checkpoint, or raise."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(text_config)
    entry = table.get(key)
    if entry is None or entry["final_norm_head"] != final_norm_head(norm):
        raise NotImplementedError(
            f"diffusion_gemma has no calibrated FP8 activation scales for this checkpoint ({key}); "
            f"calibrated configs: {sorted(table)}. Run calibrate_scales.py for it."
        )
    scales = {}
    for layer in range(text_config["num_hidden_layers"]):
        for stem in PROJECTIONS:
            name = f"layer.{layer}.{stem}"
            value = entry["scales"].get(name)
            if isinstance(value, bool) or not (
                isinstance(value, (int, float)) and np.isfinite(value) and value > 0
            ):
                raise ValueError(
                    f"diffusion_gemma FP8 input scale of {name} must be finite and positive"
                )
            scales[name] = float(value)
    return scales


def quantize_fp8_weight(weight) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` and its per-tensor scale ``amax / 448``."""
    import torch

    array = np.ascontiguousarray(weight)
    if not array.flags.writeable:
        # Checkpoint memory maps are read-only; torch.from_numpy needs a writable array.
        array = array.copy()
    if array.dtype.name == "bfloat16":
        tensor = torch.from_numpy(array.view(np.int16)).view(torch.bfloat16)
    else:
        tensor = torch.from_numpy(array)
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    tensor = tensor.float()
    amax = float(tensor.abs().max())
    if not np.isfinite(amax):
        raise ValueError(
            "diffusion_gemma expert weight has a nonfinite value and cannot be quantized"
        )
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = (tensor / scale).clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy()
    return np.ascontiguousarray(packed), scale


@dataclass
class LayerQuantization:
    """Calibrated FP8 input scales of one layer's packed expert products."""

    gate_up_scale: float
    down_scale: float
    keep_alive: list = field(default_factory=list)

    def configure(self, config) -> None:
        """Keep layer names and kernel names in the plan for inspection."""
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

    def _constant(self, network, array, dtype=None):
        array = np.ascontiguousarray(array)
        self.keep_alive.append(array)
        if dtype is None:
            return network.add_constant(array.shape, trt.Weights(array)).get_output(0)
        return network.add_constant(
            array.shape, trt.Weights(dtype, array.ctypes.data, array.size)
        ).get_output(0)

    def _activation_factor(self, network, x, input_scale):
        # Shift only overflowing rows by powers of two, retaining the calibrated
        # FP8 rounding grid for the remaining rows. Q/DQ still uses a constant
        # scale so TensorRT can lower the product to an FP8 GEMM.
        shape = (1,) * len(x.shape)
        limit = self._constant(network, np.full(shape, FP8_E4M3_MAX * input_scale, np.float32))
        one = self._constant(network, np.ones(shape, np.float32))
        two = self._constant(network, np.full(shape, 2.0, np.float32))
        log_two = self._constant(network, np.full(shape, np.log(2.0), np.float32))
        magnitude = network.add_unary(x, trt.UnaryOperation.ABS).get_output(0)
        maximum = network.add_reduce(
            magnitude, trt.ReduceOperation.MAX, 1 << (len(shape) - 1), True
        ).get_output(0)
        ratio = network.add_elementwise(maximum, limit, trt.ElementWiseOperation.DIV).get_output(0)
        ratio = network.add_elementwise(ratio, one, trt.ElementWiseOperation.MAX).get_output(0)
        log_ratio = network.add_unary(ratio, trt.UnaryOperation.LOG).get_output(0)
        log2_ratio = network.add_elementwise(log_ratio, log_two, trt.ElementWiseOperation.DIV).get_output(0)
        exponent = network.add_unary(log2_ratio, trt.UnaryOperation.CEIL).get_output(0)
        return network.add_elementwise(two, exponent, trt.ElementWiseOperation.POW).get_output(0)

    def matmul(self, network, x, weight, input_scale):
        """``x @ weight.T`` over the last two axes using FP8 GEMMs."""
        packed, weight_scale = quantize_fp8_weight(weight)
        constant = self._constant(network, packed, trt.DataType.FP8)
        w_scale = self._constant(network, np.asarray([weight_scale], np.float32))
        w = network.add_dequantize(constant, w_scale, x.dtype).get_output(0)
        a_scale = self._constant(network, np.asarray([input_scale], np.float32))
        # E4M3 rounding error is at most 16 units of the calibrated scale.
        # Scaling the residual by 16 retains smaller differences and stays
        # well inside the [-448, 448] quantized range.
        residual_scale = self._constant(network, np.full((1,) * len(x.shape), 16.0, np.float32))
        activation = network.add_cast(x, trt.float32).get_output(0)

        def elementwise(left, right, operation):
            return network.add_elementwise(left, right, operation).get_output(0)

        def quantize_dequantize(value):
            value = network.add_cast(value, x.dtype).get_output(0)
            quantized = network.add_quantize(value, a_scale, trt.DataType.FP8).get_output(0)
            return network.add_dequantize(quantized, a_scale, x.dtype).get_output(0)

        def multiply(value):
            product = network.add_matrix_multiply(
                value, trt.MatrixOperation.NONE, w, trt.MatrixOperation.TRANSPOSE
            ).get_output(0)
            return network.add_cast(product, trt.float32).get_output(0)

        factor = self._activation_factor(network, activation, input_scale)
        scaled = elementwise(activation, factor, trt.ElementWiseOperation.DIV)
        rounded = quantize_dequantize(scaled)
        rounded_fp32 = network.add_cast(rounded, trt.float32).get_output(0)
        residual = elementwise(scaled, rounded_fp32, trt.ElementWiseOperation.SUB)
        scaled_residual = elementwise(residual, residual_scale, trt.ElementWiseOperation.PROD)
        correction = quantize_dequantize(scaled_residual)
        main_product = multiply(rounded)
        correction_product = elementwise(multiply(correction), residual_scale,
                                         trt.ElementWiseOperation.DIV)
        product = elementwise(main_product, correction_product, trt.ElementWiseOperation.SUM)
        restored = elementwise(product, factor, trt.ElementWiseOperation.PROD)
        return network.add_cast(restored, x.dtype).get_output(0)


def layer_quantization(scales: dict[str, float], layer: int) -> LayerQuantization:
    return LayerQuantization(
        scales[f"layer.{layer}.experts_gate_up"], scales[f"layer.{layer}.experts_down"]
    )
