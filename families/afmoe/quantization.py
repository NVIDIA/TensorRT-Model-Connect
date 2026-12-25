# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the AFMoE feed-forward blocks.

Recipe (W8A8, per-tensor scales): the gate, up and down projections of the
dense MLP layers, the shared experts and all routed experts. This is the layer
list of the publisher's FP8 checkpoint (``arcee-ai/Trinity-Mini-FP8-Block``):
attention (q, k, v, o and the output gate), the router, the embedding,
``lm_head`` and the norms keep their build precision. The feed-forward weights
are 95% of the checkpoint, and the engine runs every routed expert on every row,
so decode reads all of them each step.

The published FP8 checkpoint uses 128x128 block weight scales and dynamic
activations, which TensorRT runs only as a slow weight-only Dequantize. So
``quantization="fp8"`` quantizes the original BF16 checkpoint while the engine
is built, one projection at a time, with a per-tensor scale ``amax / 448`` (one
per expert for the routed experts). FP8 weights are never stored. Weight scales
have a ``2**-24`` floor.

The routed experts are one batched product over all experts. Each expert's
weight scale multiplies its product output, so the GEMM itself has one scalar
weight scale. The input scales are static, calibrated once offline by
``calibrate_scales.py`` (``max(abs(input)) / 448`` over real text, the ModelOpt
``FP8_DEFAULT_CFG`` max statistic; for the routed experts the largest over the
layer's experts, each over the tokens routed to it) and read from
``fp8_activation_scales.json``. Users do not run calibration; a checkpoint
without scales raises. Each quantized product becomes::

    activation -> Quantize -> Dequantize(bf16) -> MatMul (bf16) [-> x expert scale]
    FP8 weight -> Dequantize(bf16) ------------^
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
# Smallest weight scale: an all-zero or near-zero weight never gets scale 0.
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
QUANTIZATIONS = ("fp8",)
IDENTITY_VALUES = 8
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
_DUAL_GEMM_KNOB = "peep:match_dual_gemm"
_NONE = trt.MatrixOperation.NONE
_TRANSPOSE = trt.MatrixOperation.TRANSPOSE


def mlp_prefixes(cfg) -> list[str]:
    """Checkpoint prefixes of every quantized feed-forward block."""
    prefixes = []
    for layer in range(cfg.num_hidden_layers):
        mlp = f"model.layers.{layer}.mlp"
        if layer < cfg.num_dense_layers:
            prefixes.append(mlp)
        else:
            prefixes += [f"{mlp}.shared_experts", f"{mlp}.experts"]
    return prefixes


def quantized_keys(cfg) -> list[str]:
    """Weight keys (``<prefix>.<projection>.weight``) the recipe quantizes."""
    return [f"{prefix}.{p}.weight" for prefix in mlp_prefixes(cfg) for p in PROJECTIONS]


def scale_name(key: str) -> str:
    """Weight key -> activation-scale name; the gate and up projections share their input."""
    prefix, projection, _ = key.rsplit(".", 2)
    return f"{prefix}.{'down' if projection == 'down_proj' else 'in'}"


def scale_names(cfg) -> list[str]:
    return sorted({scale_name(key) for key in quantized_keys(cfg)})


def scale_key(cfg) -> str:
    """Key of one decoder config in the activation-scale file."""
    return (
        f"afmoe-h{cfg.hidden_size}-l{cfg.num_hidden_layers}-e{cfg.num_experts}"
        f"-i{cfg.moe_intermediate_size}"
    )


def final_norm_head(norm) -> list[float]:
    """The first 8 values of the final norm weight (float32), which tell checkpoints apart."""
    values = np.asarray(norm, dtype=np.float32).reshape(-1)
    return [float(value) for value in values[:IDENTITY_VALUES]]


def load_activation_scales(cfg, norm) -> dict[str, float]:
    """The committed FP8 activation scales of this checkpoint, or raise."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(cfg)
    entry = table.get(key)
    if entry is None or entry["final_norm_head"] != final_norm_head(norm):
        raise NotImplementedError(
            f"AFMoE has no calibrated FP8 activation scales for this checkpoint ({key}); "
            f"calibrated configs: {sorted(table)}. Run calibrate_scales.py for it."
        )
    scales = entry["scales"]
    result = {}
    for name in scale_names(cfg):
        value = scales.get(name)
        if isinstance(value, bool) or not (
            isinstance(value, (int, float)) and np.isfinite(value) and value > 0
        ):
            raise ValueError(f"AFMoE activation scale of {name} must be finite and positive")
        result[name] = float(value)
    return result


def quantize_fp8_weight(weight) -> tuple[np.ndarray, np.ndarray]:
    """Raw e4m3 bytes of ``weight`` and its scales: one per tensor, or one per expert for 3-D."""
    import torch

    tensor = torch.as_tensor(np.ascontiguousarray(weight).astype(np.float32))
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    axes = tuple(range(1, tensor.ndim)) if tensor.ndim == 3 else tuple(range(tensor.ndim))
    amax = tensor.abs().amax(dim=axes, keepdim=True)
    if not bool(torch.isfinite(amax).all()):
        raise ValueError("AFMoE weight has a nonfinite value and cannot be quantized")
    scale = (amax / FP8_E4M3_MAX).clamp_(min=WEIGHT_SCALE_FLOOR)
    scaled = (tensor / scale).clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy()
    return np.ascontiguousarray(packed), scale.reshape(-1).cpu().numpy().astype(np.float32)


@dataclass
class QuantContext:
    """Static FP8 input scale of each quantized feed-forward input (``scale_name``)."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    def configure(self, config) -> None:
        """Keep layer names in the plan and turn the fused gate/up kernel off when listed."""
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if _DUAL_GEMM_KNOB in getattr(config, "all_build_routes", ""):
            config.build_route = f"-{_DUAL_GEMM_KNOB}=off"

    def _constant(self, network, array, dtype=None) -> trt.ITensor:
        """A constant over ``array``'s bytes; TensorRT keeps only the pointer."""
        array = np.ascontiguousarray(array)
        self.keep_alive.append(array)
        if dtype is None:
            weights = trt.Weights(array)
        else:
            weights = trt.Weights(dtype, array.ctypes.data, array.size)
        return network.add_constant(array.shape, weights).get_output(0)

    def matmul(self, graph, x: trt.ITensor, weight, key: str) -> trt.ITensor:
        """``x @ weight.T`` over the last two axes as an FP8 GEMM, BF16 result."""
        network = graph.net
        packed, scales = quantize_fp8_weight(weight)
        experts = packed.ndim == 3
        constant = self._constant(network, packed, trt.DataType.FP8)
        weight_scale = np.asarray([1.0 if experts else scales[0]], np.float32)
        w = network.add_dequantize(
            constant, self._constant(network, weight_scale), trt.bfloat16
        ).get_output(0)
        a_scale = self._constant(
            network, np.asarray([self.input_scales[scale_name(key)]], np.float32)
        )
        q = network.add_quantize(graph.cast(x, trt.bfloat16), a_scale, trt.DataType.FP8)
        a = network.add_dequantize(q.get_output(0), a_scale, trt.bfloat16).get_output(0)
        product = network.add_matrix_multiply(a, _NONE, w, _TRANSPOSE).get_output(0)
        if not experts:
            return product
        # [experts, rows, out] times each expert's weight scale.
        expert_scale = self._constant(network, scales.reshape(-1, 1, 1))
        scaled = graph.ew(
            graph.cast(product, trt.float32), expert_scale, trt.ElementWiseOperation.PROD
        )
        return graph.cast(scaled, trt.bfloat16)


def decoder_quantization(cfg, norm, quantization: str) -> QuantContext:
    """The FP8 recipe for this checkpoint: one static input scale per quantized input."""
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"AFMoE quantization must be none or fp8, not {quantization!r}")
    return QuantContext(load_activation_scales(cfg, norm))
