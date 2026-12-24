# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 and NVFP4 self-quantization of the Allegro diffusion transformer.

No ModelOpt FP8 or NVFP4 checkpoint and no official quantization config exist for
Allegro, so ``quantization="fp8"`` and ``quantization="nvfp4"`` quantize the BF16 checkpoint
while the transformer engine is built, one projection at a time. Quantized weights are
never stored.

Recipe (W8A8, per-tensor scales; public video DiT recipes): ``RECIPE`` names the projections
quantized in each transformer block from ``EDGE_BLOCKS`` to ``BLOCKS - EDGE_BLOCKS - 1``.
The attention output projections (TensorRT 11.5 cannot build an FP8 Quantize right after a
fused attention), the patch embedding, the caption projection, the timestep embedder, the
adaLN modulation, the final projection, the text encoder and the VAE keep their precision.
The weight scale is ``amax / 448`` of the checkpoint weight; the input scale is static,
calibrated once offline by ``calibrate_fp8_scales.py`` (``max(abs(input)) / 448`` over every
denoising step of real prompts, the ModelOpt ``FP8_DEFAULT_CFG`` max statistic) and read
from ``fp8_activation_scales.json``. Users do not run calibration; an unknown checkpoint
raises. A projection whose scale is ``null`` stays BF16. Each quantized projection becomes::

    activation -> Quantize -> Dequantize(bf16) -> MatMul (bf16) -> + bias
    FP8 weight -> Dequantize(bf16) -------------^

``nvfp4`` (Blackwell) makes the feed-forward projections of ``NVFP4_RECIPE`` NVFP4 and keeps
the other recipe projections FP8. An NVFP4 weight has 16-element blocks along the input
axis: a per-tensor scale ``weight_scale_2 = amax / (6 * 448)``, one e4m3 block scale
``block_amax / 6 / weight_scale_2`` per block and E2M1 values, two per byte with the first in
the low nibble (the ModelOpt export layout). The activation goes through a dynamic block
quantize with the per-tensor scale ``input amax / (6 * 448)`` from the same calibration::

    activation -> DynamicQuantize(FP4, block 16) -> Dequantize(bf16) -> MatMul -> + bias
    FP4 weight -> Dequantize(block scales) ----------------------------^
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt

from .transformer_builder import BLOCKS, WIDTH

FP8_E4M3_MAX = 448.0
# Smallest weight scale: an all-zero weight never gets scale 0.
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
QUANTIZATIONS = ("fp8", "nvfp4")
E2M1_MAX = 6.0
NVFP4_BLOCK = 16
# E2M1 magnitudes and the midpoints between them; a midpoint rounds to the even code.
_E2M1_BOUNDS = np.asarray((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0), dtype=np.float32)
_E2M1_TIES_UP = np.asarray((0.75, 1.75, 3.5), dtype=np.float32)
SCALE_KEY = f"allegro-h{WIDTH}-l{BLOCKS}"
# The first and last EDGE_BLOCKS transformer blocks stay BF16.
EDGE_BLOCKS = 0
# A calibrated input above this multiple of the median of its kind keeps the projection BF16.
OUTLIER_RATIO = 20.0
IDENTITY_VALUES = 8
IDENTITY_TENSOR = "pos_embed.proj.bias"
_DUAL_GEMM_KNOB = "peep:match_dual_gemm"
# Projections quantized in each quantized block (diffusers names under ``transformer_blocks.N.``).
RECIPE = (
    "attn1.to_q",
    "attn1.to_k",
    "attn1.to_v",
    "attn2.to_q",
    "ff.net.0.proj",
    "ff.net.2",
)
# Projections that ``nvfp4`` quantizes to NVFP4 instead of FP8.
NVFP4_RECIPE = ("ff.net.0.proj", "ff.net.2")


def quantized_blocks(blocks: int = BLOCKS, edge: int | None = None) -> range:
    edge = EDGE_BLOCKS if edge is None else edge
    return range(edge, blocks - edge)


def projections(recipe=RECIPE, blocks: int = BLOCKS, edge: int | None = None) -> list[str]:
    """Every projection the recipe quantizes (``transformer_blocks.N.<stem>``)."""
    return [
        f"transformer_blocks.{index}.{stem}"
        for index in quantized_blocks(blocks, edge)
        for stem in recipe
    ]


def kind(name: str) -> str:
    """Projection kind: the name with its block index replaced."""
    return re.sub(r"\.\d+\.", ".N.", name)


def checkpoint_identity(values) -> list[float]:
    """The first values of ``pos_embed.proj.bias``, which tell checkpoints apart."""
    flat = np.asarray(values, dtype=np.float32).reshape(-1)
    return [float(value) for value in flat[:IDENTITY_VALUES]]


def load_activation_scales(identity) -> dict[str, float | None]:
    """The committed activation scales of this checkpoint, or raise."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    entry = table.get(SCALE_KEY)
    if entry is None or entry["identity"] != checkpoint_identity(identity):
        raise NotImplementedError(
            f"Allegro has no calibrated FP8 activation scales for this checkpoint "
            f"({SCALE_KEY}); calibrated: {sorted(table)}. Run calibrate_fp8_scales.py for it."
        )
    return entry["scales"]


def quantize_fp8_weight(weight) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` and its per-tensor scale ``amax / 448``."""
    values = np.asarray(weight, dtype=np.float32)
    amax = float(np.abs(values).max())
    if not np.isfinite(amax):
        raise ValueError("Allegro weight has a nonfinite value and cannot be quantized")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = np.clip(values / np.float32(scale), -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    return np.ascontiguousarray(packed), scale


def quantize_nvfp4_weight(weight) -> tuple[np.ndarray, np.ndarray, float]:
    """Packed E2M1 bytes ``[out, in / 2]``, e4m3 block scales ``[out, in / 16]`` and the
    per-tensor scale of ``weight`` (ModelOpt NVFP4 layout)."""
    values = np.asarray(weight, dtype=np.float32)
    rows, columns = values.shape
    if columns % NVFP4_BLOCK:
        raise ValueError(f"NVFP4 needs an input width divisible by {NVFP4_BLOCK}, not {columns}")
    amax = np.float32(np.abs(values).max())
    if not np.isfinite(amax):
        raise ValueError("Allegro weight has a nonfinite value and cannot be quantized")
    global_scale = max(
        float(amax * np.float32(1.0 / (E2M1_MAX * FP8_E4M3_MAX))), WEIGHT_SCALE_FLOOR
    )
    blocks = values.reshape(rows, columns // NVFP4_BLOCK, NVFP4_BLOCK)
    block_scale = np.minimum(
        np.abs(blocks).max(axis=-1) / np.float32(E2M1_MAX) / np.float32(global_scale),
        np.float32(FP8_E4M3_MAX),
    ).astype(ml_dtypes.float8_e4m3fn)
    divisor = block_scale.astype(np.float32)
    divisor[divisor == 0] = 1.0
    scaled = blocks / (divisor[..., None] * np.float32(global_scale))
    magnitude = np.abs(scaled)
    code = np.searchsorted(_E2M1_BOUNDS, magnitude, side="left")
    code = code + np.isin(magnitude, _E2M1_TIES_UP)
    code = code.astype(np.uint8) | ((scaled < 0).astype(np.uint8) << 3)
    code = code.reshape(rows, columns)
    packed = code[:, 0::2] | (code[:, 1::2] << 4)
    return (
        np.ascontiguousarray(packed),
        np.ascontiguousarray(block_scale.view(np.uint8)),
        global_scale,
    )


@dataclass
class QuantContext:
    """Static FP8 input scale of each quantized projection (``transformer_blocks.N.<stem>``)."""

    input_scales: dict[str, float]
    nvfp4: frozenset[str] = frozenset()
    keep_alive: list = field(default_factory=list)

    def configure(self, config) -> None:
        """Keep layer names in the plan and turn the fused dual-GEMM kernel off when listed."""
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if _DUAL_GEMM_KNOB in getattr(config, "all_build_routes", ""):
            config.build_route = f"-{_DUAL_GEMM_KNOB}=off"

    def quantized(self, name: str) -> bool:
        return name in self.input_scales

    def _scalar(self, network, value: float):
        array = np.asarray([value], dtype=np.float32)
        self.keep_alive.append(array)
        return network.add_constant((1,), trt.Weights(array)).get_output(0)

    def linear(self, graph, x, weight, bias, name: str):
        """``x @ weight.T + bias`` as an FP8 or NVFP4 GEMM with a BF16 result."""
        if name in self.nvfp4:
            return self._nvfp4_linear(graph, x, weight, bias, name)
        network = graph.network
        x = graph.cast(x, trt.bfloat16)
        rank = len(x.shape)
        packed, weight_scale = quantize_fp8_weight(weight)
        self.keep_alive.append(packed)
        shape = (1,) * (rank - 2) + tuple(packed.shape)
        constant = network.add_constant(
            shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        w = network.add_dequantize(constant, self._scalar(network, weight_scale), trt.bfloat16)
        a_scale = self._scalar(network, self.input_scales[name])
        q = network.add_quantize(x, a_scale, trt.DataType.FP8).get_output(0)
        a = network.add_dequantize(q, a_scale, trt.bfloat16).get_output(0)
        product = network.add_matrix_multiply(
            a, trt.MatrixOperation.NONE, w.get_output(0), trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        if bias is None:
            return product
        lead = (1,) * (rank - 1)
        return graph.add(product, graph.constant(np.asarray(bias).reshape(*lead, -1), trt.bfloat16))

    def _nvfp4_linear(self, graph, x, weight, bias, name: str):
        network = graph.network
        x = graph.cast(x, trt.bfloat16)
        lead = tuple(x.shape[:-1])
        out_features, in_features = weight.shape
        rows = int(np.prod(lead))
        packed, block_scale, global_scale = quantize_nvfp4_weight(weight)
        self.keep_alive += [packed, block_scale]
        codes = network.add_constant(
            (out_features, in_features),
            trt.Weights(trt.DataType.FP4, packed.ctypes.data, out_features * in_features),
        ).get_output(0)
        scales = network.add_constant(
            (out_features, in_features // NVFP4_BLOCK),
            trt.Weights(trt.DataType.FP8, block_scale.ctypes.data, block_scale.size),
        ).get_output(0)
        scales = network.add_dequantize(
            scales, self._scalar(network, global_scale), trt.float32
        ).get_output(0)
        w = network.add_dequantize(codes, scales, trt.float32)
        w.axis = 1
        w = graph.cast(w.get_output(0), trt.bfloat16)
        a_scale = self._scalar(network, self.input_scales[name] / E2M1_MAX)
        flat = graph.reshape(x, (rows, in_features))
        quantized = network.add_dynamic_quantize(
            flat, 1, NVFP4_BLOCK, trt.DataType.FP4, trt.DataType.FP8
        )
        quantized.set_input(1, a_scale)
        a_blocks = network.add_dequantize(
            quantized.get_output(1), graph.cast(a_scale, trt.bfloat16), trt.bfloat16
        ).get_output(0)
        a = network.add_dequantize(quantized.get_output(0), a_blocks, trt.bfloat16)
        a.axis = 1
        product = network.add_matrix_multiply(
            a.get_output(0), trt.MatrixOperation.NONE, w, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        if bias is not None:
            product = graph.add(
                product, graph.constant(np.asarray(bias).reshape(1, -1), trt.bfloat16)
            )
        return graph.reshape(product, lead + (out_features,))


def transformer_quantization(weights, quantization: str) -> QuantContext:
    """The recipe for this checkpoint: one input scale per quantized projection."""
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"Allegro quantization must be none, fp8 or nvfp4, not {quantization!r}")
    if any(str(key).endswith((".weight_scale", ".input_scale")) for key in weights.names()):
        raise ValueError(
            "the Allegro transformer is already quantized; fp8 self-quantization "
            "needs the original checkpoint"
        )
    scales = load_activation_scales(weights[IDENTITY_TENSOR])
    input_scales = {}
    for name in projections():
        if name not in scales:
            raise ValueError(f"Allegro activation scale file has no entry for {name}")
        scale = scales[name]
        if scale is None:
            continue
        if isinstance(scale, bool) or not (
            isinstance(scale, (int, float)) and np.isfinite(scale) and scale > 0
        ):
            raise ValueError(f"Allegro activation scale of {name} must be finite and positive")
        input_scales[name] = float(scale)
    if not input_scales:
        raise RuntimeError("Allegro FP8 recipe matched no projection")
    nvfp4 = frozenset()
    if quantization == "nvfp4":
        nvfp4 = frozenset(name for name in projections(NVFP4_RECIPE) if name in input_scales)
    return QuantContext(input_scales, nvfp4)
