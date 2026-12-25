# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the CogVideoX 3D transformer.

No ModelOpt FP8 or NVFP4 checkpoint and no official quantization config exist for
CogVideoX, so ``quantization="fp8"`` quantizes the original checkpoint while the
transformer engine is built, one projection at a time. FP8 weights are never stored.

Recipe (W8A8, per-tensor scales; public video DiT recipes): ``RECIPE`` names the projections
quantized in each transformer block from ``EDGE_BLOCKS`` to ``num_layers - EDGE_BLOCKS - 1``.
The attention output projections (TensorRT 11.5 cannot build an FP8 Quantize right after a
fused attention), the AdaLN modulation (one row), the patch, text and time embeddings, the
output projection, the text encoder and the VAE keep the build precision. The weight scale is
``amax / 448`` of the checkpoint weight; the input scale is static, calibrated once offline by
``calibrate_fp8_scales.py`` (``max(abs(input)) / 448`` over every denoising step of real
prompts, the ModelOpt ``FP8_DEFAULT_CFG`` max statistic) and read from
``fp8_activation_scales.json``. Users do not run calibration; an unknown checkpoint raises.
A projection whose scale is ``null`` keeps the build precision. Each quantized projection
becomes::

    activation -> Quantize -> Dequantize(t) -> MatMul (t) -> + bias
    FP8 weight -> Dequantize(t) -------------^

where ``t`` is the build precision (``fp16`` or ``bf16``), the type the unquantized projection
computes in.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
# Smallest weight scale: an all-zero weight never gets scale 0.
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
QUANTIZATIONS = ("fp8",)
# The first and last EDGE_BLOCKS transformer blocks keep the build precision.
EDGE_BLOCKS = 0
# A calibrated input above this multiple of the median of its kind keeps the build precision.
OUTLIER_RATIO = 20.0
IDENTITY_VALUES = 8
IDENTITY_TENSOR = "patch_embed.text_proj.bias"
# Projections quantized in each quantized block (diffusers names under ``transformer_blocks.N.``).
RECIPE = (
    "attn1.to_q",
    "attn1.to_k",
    "attn1.to_v",
    "ff.net.0.proj",
    "ff.net.2",
)


def quantized_blocks(num_layers: int) -> range:
    return range(EDGE_BLOCKS, int(num_layers) - EDGE_BLOCKS)


def projections(num_layers: int, recipe=RECIPE) -> list[str]:
    """Every projection the recipe quantizes (``transformer_blocks.N.<stem>``)."""
    return [
        f"transformer_blocks.{index}.{stem}"
        for index in quantized_blocks(num_layers)
        for stem in recipe
    ]


def kind(name: str) -> str:
    """Projection kind: the name with its block index replaced."""
    return re.sub(r"\.\d+\.", ".N.", name)


def scale_key(num_heads: int, head_dim: int, num_layers: int) -> str:
    """Key of one transformer config in the activation-scale file."""
    return f"cogvideo-h{int(num_heads) * int(head_dim)}-l{int(num_layers)}"


def checkpoint_identity(values) -> list[float]:
    """The first values of ``patch_embed.text_proj.bias``, which tell checkpoints apart."""
    flat = np.asarray(values, dtype=np.float32).reshape(-1)
    return [float(value) for value in flat[:IDENTITY_VALUES]]


def load_activation_scales(key: str, identity) -> dict[str, float | None]:
    """The committed activation scales of this checkpoint, or raise."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    entry = table.get(key)
    if entry is None or entry["identity"] != checkpoint_identity(identity):
        raise NotImplementedError(
            f"cogvideo has no calibrated FP8 activation scales for this checkpoint ({key}); "
            f"calibrated: {sorted(table)}. Run calibrate_fp8_scales.py for it."
        )
    return entry["scales"]


def quantize_fp8_weight(weight) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` and its per-tensor scale ``amax / 448``."""
    values = np.asarray(weight, dtype=np.float32)
    amax = float(np.abs(values).max())
    if not np.isfinite(amax):
        raise ValueError("cogvideo weight has a nonfinite value and cannot be quantized")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = np.clip(values / np.float32(scale), -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    return np.ascontiguousarray(packed), scale


@dataclass
class QuantContext:
    """Static FP8 input scale of each quantized projection (``transformer_blocks.N.<stem>``)."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    def configure(self, config) -> None:
        """Keep layer names and kernel names in the plan."""
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

    def quantized(self, name: str) -> bool:
        return name in self.input_scales

    def _scalar(self, network, value: float):
        array = np.asarray([value], dtype=np.float32)
        self.keep_alive.append(array)
        return network.add_constant((1,), trt.Weights(array)).get_output(0)

    def linear(self, graph, x, weight, bias, name: str, weight_multiplier: float = 1.0):
        """``x @ (weight_multiplier * weight).T + bias`` as an FP8 GEMM in the type of ``x``."""
        network = graph.network
        target = x.dtype
        rank = len(x.shape)
        packed, weight_scale = quantize_fp8_weight(weight)
        self.keep_alive.append(packed)
        shape = (1,) * (rank - 2) + tuple(packed.shape)
        constant = network.add_constant(
            shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        w = network.add_dequantize(
            constant, self._scalar(network, weight_scale * weight_multiplier), target
        )
        a_scale = self._scalar(network, self.input_scales[name])
        q = network.add_quantize(x, a_scale, trt.DataType.FP8).get_output(0)
        a = network.add_dequantize(q, a_scale, target).get_output(0)
        product = network.add_matrix_multiply(
            a, trt.MatrixOperation.NONE, w.get_output(0), trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        if bias is None:
            return product
        lead = (1,) * (rank - 1)
        return graph.add(product, graph.constant(np.asarray(bias).reshape(*lead, -1), target))


def transformer_quantization(weights, config, quantization: str) -> QuantContext:
    """The FP8 recipe for this checkpoint: one input scale per quantized projection."""
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"cogvideo quantization must be none or fp8, not {quantization!r}")
    if any(str(key).endswith((".weight_scale", ".input_scale")) for key in weights.names()):
        raise ValueError(
            "the cogvideo transformer is already quantized; fp8 self-quantization "
            "needs the original checkpoint"
        )
    key = scale_key(config.num_heads, config.head_dim, config.num_layers)
    scales = load_activation_scales(key, weights[IDENTITY_TENSOR])
    input_scales = {}
    for name in projections(config.num_layers):
        if name not in scales:
            raise ValueError(f"cogvideo activation scale file has no entry for {name}")
        scale = scales[name]
        if scale is None:
            continue
        if isinstance(scale, bool) or not (
            isinstance(scale, (int, float)) and np.isfinite(scale) and scale > 0
        ):
            raise ValueError(f"cogvideo activation scale of {name} must be finite and positive")
        if f"{name}.weight" not in weights:
            raise ValueError(f"cogvideo checkpoint has no {name}.weight")
        input_scales[name] = float(scale)
    if not input_scales:
        raise RuntimeError("cogvideo FP8 recipe matched no projection")
    return QuantContext(input_scales)
