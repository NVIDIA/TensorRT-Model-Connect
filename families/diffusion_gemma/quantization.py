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
are then dequantized on every call). Each packed product has one static input
scale from ``fp8_activation_scales.json`` (see ``calibrate_scales.py``). The
attention, the shared MLP, the router, embeddings, norms and self-conditioning
keep the build precision. Each quantized product becomes::

    activation -> Quantize -> Dequantize -> MatMul (build precision)
    FP8 weight -> Dequantize -------------^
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
    """Static FP8 input scales of one layer's packed expert products."""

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

    def matmul(self, network, x, weight, input_scale):
        """``x @ weight.T`` over the last two axes as an FP8 GEMM in ``x.dtype``."""
        packed, weight_scale = quantize_fp8_weight(weight)
        constant = self._constant(network, packed, trt.DataType.FP8)
        w_scale = self._constant(network, np.asarray([weight_scale], np.float32))
        w = network.add_dequantize(constant, w_scale, x.dtype).get_output(0)
        a_scale = self._constant(network, np.asarray([input_scale], np.float32))
        q = network.add_quantize(x, a_scale, trt.DataType.FP8).get_output(0)
        a = network.add_dequantize(q, a_scale, x.dtype).get_output(0)
        return network.add_matrix_multiply(
            a, trt.MatrixOperation.NONE, w, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)


def layer_quantization(scales: dict[str, float], layer: int) -> LayerQuantization:
    return LayerQuantization(
        scales[f"layer.{layer}.experts_gate_up"], scales[f"layer.{layer}.experts_down"]
    )
