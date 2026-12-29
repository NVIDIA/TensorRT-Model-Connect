# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 self-quantization of the MiniCPM3 decoder.

No ModelOpt FP8 checkpoint of ``openbmb/MiniCPM3-4B`` exists, so ``quantization="fp8"``
quantizes the original BF16 checkpoint while the engine is built, one projection at a time.
FP8 weights are never stored.

Recipe (``FP8_RECIPE``, W8A8 with per-tensor scales): the low-rank attention projections
(``q_a``, ``q_b``, ``kv_a``, ``kv_b``, ``o``) and the gate, up and down projections of every
layer. The weight scale is ``amax / 448`` (floor ``2**-24``) and the input has one static scale
``input_amax / 448``. A projection whose calibrated input maximum is ``null`` (more than 20 times
the median of its kind: the down projections of layers 14 and 59) stays fp16. The embedding,
the language head, the norms, the attention core and the cache keep their build precision.

The FP8 GEMMs dequantize to float32 and write float32, like the float32 residual stream: a
float16 Dequantize gives nonfinite logits for every token on TensorRT 11.5.

The input maxima are calibrated once offline by ``calibrate_scales.py`` and read from
``activation_amax.json`` (keyed by model config and the first values of the final norm weight).
Users do not run calibration; an unknown checkpoint raises. Each quantized product becomes::

    activation -> Quantize -> Dequantize(fp32) -> MatMul (fp32)
    FP8 weight -> Dequantize(fp32) -------------^
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
# Smallest FP8 weight scale: an all-zero or near-zero weight never gets scale 0.
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_AMAX_FILENAME = "activation_amax.json"
QUANTIZATIONS = ("fp8",)
IDENTITY_VALUES = 8
_DUAL_GEMM_KNOB = "peep:match_dual_gemm"
# Checkpoint projection stems under ``model.layers.N.``.
ATTENTION = (
    "self_attn.q_a_proj",
    "self_attn.q_b_proj",
    "self_attn.kv_a_proj_with_mqa",
    "self_attn.kv_b_proj",
    "self_attn.o_proj",
)
FEED_FORWARD = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
PROJECTIONS = ATTENTION + FEED_FORWARD
FP8_RECIPE = PROJECTIONS


def scale_key(config) -> str:
    """Key of one decoder config in the activation file."""
    return (
        f"minicpm3-h{config['hidden_size']}-l{config['num_hidden_layers']}"
        f"-i{config['intermediate_size']}"
    )


def final_norm_head(norm) -> list[float]:
    """The first values of the final norm weight (float32), which tell checkpoints apart."""
    values = np.asarray(norm, dtype=np.float32).reshape(-1)
    return [float(value) for value in values[:IDENTITY_VALUES]]


def load_activation_amax(config, norm) -> dict[str, float | None]:
    """The committed calibrated input maxima of this checkpoint, or raise."""
    table = json.loads((Path(__file__).parent / ACTIVATION_AMAX_FILENAME).read_text("utf-8"))
    key = scale_key(config)
    entry = table.get(key)
    if entry is None or entry["final_norm_head"] != final_norm_head(norm):
        raise NotImplementedError(
            f"minicpm3 has no calibrated activation scales for this checkpoint ({key}); "
            f"calibrated configs: {sorted(table)}. Run calibrate_scales.py for it."
        )
    return entry["input_amax"]


def quantize_fp8_weight(weight) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` and its per-tensor scale."""
    import torch

    tensor = torch.as_tensor(np.ascontiguousarray(weight)).float()
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    amax = float(tensor.abs().max())
    if not np.isfinite(amax):
        raise ValueError("minicpm3 weight has a nonfinite value and cannot be quantized")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = (tensor / scale).clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy()
    return np.ascontiguousarray(packed), scale


@dataclass
class QuantContext:
    """Calibrated input maximum of each FP8 projection (``model.layers.N.mlp.up_proj``)."""

    input_amax: dict[str, float]
    keep_alive: list = field(default_factory=list)

    def configure(self, config) -> None:
        """Keep layer names in the plan and turn the fused gate/up kernel off when listed."""
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if _DUAL_GEMM_KNOB in getattr(config, "all_build_routes", ""):
            config.build_route = f"-{_DUAL_GEMM_KNOB}=off"

    def quantized(self, name) -> bool:
        return name in self.input_amax

    def _constant(self, network, array, dtype=None):
        # TensorRT keeps only a pointer to the host data; every array must outlive the build.
        array = np.ascontiguousarray(array)
        self.keep_alive.append(array)
        if dtype is None:
            return network.add_constant(array.shape, trt.Weights(array)).get_output(0)
        weights = trt.Weights(dtype, array.ctypes.data, array.size)
        return network.add_constant(array.shape, weights).get_output(0)

    def _scale(self, network, value):
        return self._constant(network, np.asarray([value], np.float32))

    def matmul(self, graph, x, weight, name):
        """``x @ weight.T`` over the last axis as an FP8 GEMM; the result has the dtype of ``x``."""
        network, dtype = graph.n, x.dtype
        packed, weight_scale = quantize_fp8_weight(weight)
        constant = self._constant(network, packed, trt.DataType.FP8)
        w = network.add_dequantize(constant, self._scale(network, weight_scale), dtype).get_output(
            0
        )
        w = graph.reshape(w, (1,) * (len(x.shape) - 2) + tuple(weight.shape))
        a_scale = self._scale(network, self.input_amax[name] / FP8_E4M3_MAX)
        q = network.add_quantize(x, a_scale, trt.DataType.FP8).get_output(0)
        a = network.add_dequantize(q, a_scale, dtype).get_output(0)
        return network.add_matrix_multiply(
            a, trt.MatrixOperation.NONE, w, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)


def decoder_quantization(config, norm, quantization: str) -> QuantContext:
    """The FP8 recipe for this checkpoint: one input maximum per quantized projection."""
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"minicpm3 quantization must be none or fp8, not {quantization!r}")
    table = load_activation_amax(config, norm)
    input_amax = {}
    for layer in range(config["num_hidden_layers"]):
        for stem in FP8_RECIPE:
            name = f"model.layers.{layer}.{stem}"
            if name not in table:
                raise ValueError(f"minicpm3 activation file has no entry for {name}")
            amax = table[name]
            if amax is None:
                continue
            if isinstance(amax, bool) or not (
                isinstance(amax, (int, float)) and np.isfinite(amax) and amax > 0
            ):
                raise ValueError(f"minicpm3 input maximum of {name} must be finite and positive")
            input_amax[name] = float(amax)
    return QuantContext(input_amax)
