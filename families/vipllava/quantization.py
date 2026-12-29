# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 self-quantization of the VIP-LLaVA multimodal projector.

No FP8 checkpoint of VIP-LLaVA exists, so ``quantization="fp8"`` quantizes the
original checkpoint while the plan is built. FP8 weights are never stored.

Recipe (W8A8, per-tensor scales): the two projector linears (``PROJECTOR``).
The CLIP tower keeps the build precision: FP8 on its attention and MLP linears
moves the features about 35% (relative L2) from the fp32 model, seven times the
16-bit drift, while the FP8 projector stays near the 16-bit drift.

Weight scale ``max(amax(W) / 448, 2**-24)``; the activation scale is static,
``amax / 448`` of the projection input, calibrated once offline by
``calibrate_scales.py`` and read from ``fp8_activation_scales.json``. Users do not
run calibration; a checkpoint without scales raises. Each projection becomes::

    activation -> Quantize -> Dequantize -> MatMul (build-type output)
    FP8 weight -> Dequantize ----------------^
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
PROJECTOR = ("multi_modal_projector.linear_1", "multi_modal_projector.linear_2")
# The weight whose sum, with the model config, tells checkpoints apart.
FINGERPRINT = "vision_model.encoder.layers.0.self_attn.q_proj.weight"


def scale_key(cfg: dict, weights: dict) -> str:
    """Model config plus the five-digit sum of one fixed weight."""
    if FINGERPRINT not in weights:
        raise ValueError(f"vipllava checkpoint has no {FINGERPRINT}")
    total = float(np.asarray(weights[FINGERPRINT], dtype=np.float64).sum())
    return (
        f"vipllava-h{cfg['hidden_size']}-l{cfg['num_hidden_layers']}"
        f"-s{cfg['image_size']}-proj{cfg['projection_dim']}-w{total:.4e}"
    )


def quantize_fp8_weight(weight) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` ``[out, in]`` and its per-tensor scale."""
    weight = np.asarray(weight, dtype=np.float32)
    amax = float(np.abs(weight).max())
    if not np.isfinite(amax):
        raise ValueError("vipllava weight has a nonfinite value and cannot be quantized")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = np.clip(weight / np.float32(scale), -FP8_E4M3_MAX, FP8_E4M3_MAX)
    return np.ascontiguousarray(scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)), scale


@dataclass
class QuantContext:
    """Static activation scale and FP8 weight of each quantized projection."""

    input_scales: dict[str, float]
    weights: dict
    keep_alive: list = field(default_factory=list)

    def configure(self, settings) -> None:
        """Keep per-layer names in the plan so the FP8 kernels can be inspected."""
        settings.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

    def _scalar(self, network, value, dtype):
        array = np.asarray([value], dtype=np.float16 if dtype == trt.float16 else np.float32)
        self.keep_alive.append(array)
        output = network.add_constant((1,), array).get_output(0)
        if output.dtype != dtype:
            output = network.add_cast(output, dtype).get_output(0)
        return output

    def matmul(self, name):
        """``(network, x) -> x @ W.T`` with an FP8 weight for ``name``, or None."""
        if name not in self.input_scales:
            return None

        def run(network, x):
            packed, weight_scale = quantize_fp8_weight(self.weights[name + ".weight"])
            # trt.Weights keep raw pointers: the bytes must outlive the build.
            self.keep_alive.append(packed)
            dtype = x.dtype
            rank = len(x.shape)
            shape = (1,) * (rank - 2) + packed.shape
            constant = network.add_constant(
                shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
            ).get_output(0)
            w = network.add_dequantize(constant, self._scalar(network, weight_scale, dtype), dtype)
            a_scale = self._scalar(network, self.input_scales[name], dtype)
            q = network.add_quantize(x, a_scale, trt.DataType.FP8).get_output(0)
            a = network.add_dequantize(q, a_scale, dtype).get_output(0)
            return network.add_matrix_multiply(
                a, trt.MatrixOperation.NONE, w.get_output(0), trt.MatrixOperation.TRANSPOSE
            ).get_output(0)

        return run


def fp8_quantization(cfg: dict, weights: dict, scales=None) -> QuantContext:
    """The FP8 recipe for this checkpoint, from the committed scale file unless ``scales``."""
    if scales is None:
        table = json.loads((Path(__file__).parent / ACTIVATION_SCALES_FILENAME).read_text())
        key = scale_key(cfg, weights)
        if key not in table:
            raise NotImplementedError(
                f"vipllava has no calibrated FP8 activation scales for this checkpoint ({key}); "
                f"calibrated: {sorted(table)}. Run calibrate_scales.py for it."
            )
        scales = table[key]
    input_scales = {}
    for name in PROJECTOR:
        if name not in scales:
            raise ValueError(f"vipllava activation scale file has no entry for {name}")
        scale = scales[name]
        if scale is None:
            continue
        if isinstance(scale, bool) or not (
            isinstance(scale, (int, float)) and np.isfinite(scale) and scale > 0
        ):
            raise ValueError(f"vipllava activation scale of {name} must be finite and positive")
        input_scales[name] = float(scale)
    return QuantContext(input_scales, weights)
