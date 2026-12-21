# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the privacy-filter expert GEMMs.

No FP8 checkpoint of ``OpenMed/privacy-filter-nemotron-v2`` is published, so
``quantization="fp8"`` quantizes the original checkpoint while the engine is
built. FP8 weights are never stored.

Recipe (W8A8): the all-experts gate/up GEMM of every layer, which holds 60% of
the weights and most of the work. Its weight ``[hidden, experts * 2 * inner]``
gets one scale ``amax / 448`` per output column (per expert and channel) and its
input one static per-layer scale. The expert down projection, the attention
projections, the router, the embedding, the norms and the ``score`` head keep the
build precision: in FP8 they cost more quality than they save time (see README).
Weight scales have a ``2**-24`` floor.

The input scales are calibrated once offline by ``calibrate_scales.py``
(``max(abs(input)) / 448`` over real text, the ModelOpt ``FP8_DEFAULT_CFG`` max
statistic) and read from ``fp8_activation_scales.json``. Users do not run
calibration; a checkpoint without scales raises. Each quantized GEMM becomes::

    activation -> Quantize -> Dequantize(dtype) -> MatMul (dtype)
    FP8 weight -> Dequantize(dtype, per column) --^

with ``dtype`` the build precision (fp16 or bf16).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
# Smallest weight scale: an all-zero or near-zero column never gets scale 0.
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
QUANTIZATIONS = ("fp8",)
IDENTITY_VALUES = 8
# Quantized GEMMs, as ``layer.N.<stem>`` in the scale file.
STEMS = ("expert_gate_up",)


def scale_key(config) -> str:
    """Key of one model config in the activation-scale file."""
    return (
        f"openai_privacy_filter-h{config.hidden_size}-l{config.num_hidden_layers}"
        f"-e{config.num_local_experts}-i{config.intermediate_size}"
    )


def final_norm_head(norm) -> list[float]:
    """The first 8 values of the final norm weight (float32), which tell checkpoints apart."""
    values = np.asarray(norm, dtype=np.float32).reshape(-1)
    return [float(value) for value in values[:IDENTITY_VALUES]]


def load_activation_scales(config, norm, path: Path | None = None) -> dict:
    """The committed FP8 activation scales of this checkpoint, or raise."""
    path = path or Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(config)
    entry = table.get(key)
    if entry is None or entry["final_norm_head"] != final_norm_head(norm):
        raise NotImplementedError(
            f"openai_privacy_filter has no calibrated FP8 activation scales for this checkpoint "
            f"({key}); calibrated configs: {sorted(table)}. Run calibrate_scales.py for it."
        )
    return entry["scales"]


def quantize_fp8_columns(weight) -> tuple[np.ndarray, np.ndarray]:
    """Raw e4m3 bytes of ``weight [in, out]`` and its float32 scale per output column."""
    values = np.asarray(weight, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError(f"expected a 2-D weight, got shape {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("openai_privacy_filter weight has a nonfinite value")
    import torch

    tensor = torch.from_numpy(np.ascontiguousarray(values))
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    scale = (tensor.abs().amax(dim=0) / FP8_E4M3_MAX).clamp_(min=WEIGHT_SCALE_FLOOR)
    scaled = (tensor / scale).clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy()
    return np.ascontiguousarray(packed), scale.cpu().numpy().astype(np.float32)


@dataclass
class QuantContext:
    """Static FP8 input scale of each quantized GEMM (``layer.N.expert_gate_up``)."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    def configure(self, builder_config) -> None:
        """Keep layer names in the plan, so the FP8 kernels can be inspected."""
        builder_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

    def quantized(self, name: str) -> bool:
        return name in self.input_scales

    def _constant(self, network, array, dtype=None):
        array = np.ascontiguousarray(array)
        self.keep_alive.append(array)
        weights = (
            trt.Weights(array)
            if dtype is None
            else trt.Weights(dtype, array.ctypes.data, array.size)
        )
        return network.add_constant(array.shape, weights).get_output(0)

    def matmul(self, network, x, weight, name: str, dtype):
        """``x @ weight`` (``weight [in, out]``) as an FP8 GEMM with ``dtype`` output."""
        packed, weight_scale = quantize_fp8_columns(weight)
        constant = self._constant(network, packed, trt.DataType.FP8)
        dequantize = network.add_dequantize(constant, self._constant(network, weight_scale), dtype)
        dequantize.axis = 1
        input_scale = self._constant(network, np.asarray(self.input_scales[name], np.float32))
        quantized = network.add_quantize(x, input_scale, trt.DataType.FP8).get_output(0)
        activation = network.add_dequantize(quantized, input_scale, dtype).get_output(0)
        return network.add_matrix_multiply(
            activation,
            trt.MatrixOperation.NONE,
            dequantize.get_output(0),
            trt.MatrixOperation.NONE,
        ).get_output(0)


def fp8_recipe(config, norm, path: Path | None = None) -> QuantContext:
    """The FP8 recipe for this checkpoint: one input scale per quantized GEMM."""
    scales = load_activation_scales(config, norm, path)
    input_scales = {}
    for layer in range(config.num_hidden_layers):
        for stem in STEMS:
            name = f"layer.{layer}.{stem}"
            scale = scales.get(name)
            if isinstance(scale, bool) or not (
                isinstance(scale, (int, float)) and np.isfinite(scale) and scale > 0
            ):
                raise ValueError(
                    f"openai_privacy_filter FP8 activation scale of {name} must be finite and "
                    f"positive, got {scale!r}"
                )
            input_scales[name] = float(scale)
    return QuantContext(input_scales)
