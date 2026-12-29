# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Cosmos Transfer2.5 Edge denoiser.

No ModelOpt FP8 checkpoint and no official quantization config exist for Cosmos-Transfer2.5-2B,
so ``quantization="fp8"`` quantizes the BF16 transformer and Edge ControlNet while the velocity
engine is built, one projection at a time. Quantized weights are never stored.

Recipe (W8A8, per-tensor scales; public video DiT recipes): ``RECIPE`` names the projections
quantized in each of the 28 transformer blocks and the 4 ControlNet blocks. The attention output
projections (TensorRT 11.5 cannot build an FP8 Quantize right after a fused attention), the
cross-attention key and value projections of the 512 text tokens, the patch embeddings, the
time and text embedders, the adaptive norms, the ControlNet input and output projections, the
final layer, the prompt encoder and the VAE keep their precision. The weight scale is
``amax / 448`` of the checkpoint weight; the input scale is static, calibrated once offline by
``calibrate_fp8_scales.py`` (``max(abs(input)) / 448`` over every denoising step of real clips,
the ModelOpt ``FP8_DEFAULT_CFG`` max statistic) and read from ``fp8_activation_scales.json``.
Users do not run calibration; an unknown checkpoint raises. A projection whose scale is ``null``
stays BF16. Each quantized projection becomes::

    activation -> Quantize -> Dequantize(bf16) -> MatMul (bf16)
    FP8 weight -> Dequantize(bf16) -------------^

NVFP4 of the feed-forward projections was measured and not kept: 1-2% faster than FP8 on B200
and B300, but about 3.5x the FP8 LPIPS of the edited videos against the BF16 engine.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .denoiser_weights import HIDDEN

FP8_E4M3_MAX = 448.0
# Smallest weight scale: an all-zero weight never gets scale 0.
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
QUANTIZATIONS = ("fp8",)
TRANSFORMER_BLOCKS = 28
CONTROL_BLOCKS = 4
SCALE_KEY = f"cosmos2_5-h{HIDDEN}-l{TRANSFORMER_BLOCKS}-c{CONTROL_BLOCKS}"
# A calibrated input above this multiple of the median of its kind keeps the projection BF16.
OUTLIER_RATIO = 20.0
IDENTITY_VALUES = 8
# The first values of these tensors tell transformer and ControlNet releases apart (the
# ControlNet carries a copy of the transformer's text projection, so each role uses its own).
IDENTITY_TENSORS = {
    "transformer": "transformer_blocks.27.ff.net.2.weight",
    "controlnet": "control_blocks.0.before_proj.bias",
}
# Projections quantized in each block (Diffusers names under ``transformer_blocks.N.`` and
# ``control_blocks.N.``).
RECIPE = (
    "attn1.to_q",
    "attn1.to_k",
    "attn1.to_v",
    "attn2.to_q",
    "ff.net.0.proj",
    "ff.net.2",
)


def projections(recipe=RECIPE) -> list[str]:
    """Every projection the recipe quantizes, transformer blocks first."""
    blocks = [f"transformer_blocks.{index}" for index in range(TRANSFORMER_BLOCKS)]
    blocks += [f"control_blocks.{index}" for index in range(CONTROL_BLOCKS)]
    return [f"{block}.{stem}" for block in blocks for stem in recipe]


def kind(name: str) -> str:
    """Projection kind: the name with its block index replaced."""
    return re.sub(r"\.\d+\.", ".N.", name)


def bf16_to_float32(bits) -> np.ndarray:
    """Float32 values of raw BF16 storage (``uint16``)."""
    array = np.asarray(bits, dtype=np.uint16)
    return (array.astype(np.uint32) << 16).view(np.float32)


def checkpoint_identity(bits) -> list[float]:
    """The first values of an identity tensor (raw BF16 storage)."""
    flat = bf16_to_float32(bits).reshape(-1)
    return [float(value) for value in flat[:IDENTITY_VALUES]]


def load_activation_scales(identity: dict[str, list[float]]) -> dict[str, float | None]:
    """The committed activation scales of this checkpoint, or raise."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    entry = table.get(SCALE_KEY)
    if entry is None or entry["identity"] != identity:
        raise NotImplementedError(
            f"Cosmos Transfer2.5 has no calibrated FP8 activation scales for this checkpoint "
            f"({SCALE_KEY}); calibrated: {sorted(table)}. Run calibrate_fp8_scales.py for it."
        )
    return entry["scales"]


def quantize_fp8_weight(weight) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` and its per-tensor scale ``amax / 448``."""
    import ml_dtypes

    values = np.asarray(weight, dtype=np.float32)
    amax = float(np.abs(values).max())
    if not np.isfinite(amax):
        raise ValueError("Cosmos Transfer2.5 weight has a nonfinite value and cannot be quantized")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = np.clip(values / np.float32(scale), -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    return np.ascontiguousarray(packed), scale


@dataclass
class QuantContext:
    """Static input scale of each quantized projection (``<block>.N.<stem>``)."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    def configure(self, config) -> None:
        """Keep layer names in the plan so the quantized GEMMs can be inspected."""
        import tensorrt as trt

        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

    def quantized(self, name: str) -> bool:
        return name in self.input_scales

    def _scalar(self, network, value: float):
        import tensorrt as trt

        array = np.asarray([value], dtype=np.float32)
        self.keep_alive.append(array)
        return network.add_constant((1,), trt.Weights(array)).get_output(0)

    def linear(self, graph, x, weight_bits, name: str):
        """``x @ weight.T`` as an FP8 GEMM with a BF16 result."""
        import tensorrt as trt

        if len(x.shape) != 2:
            raise ValueError(f"Cosmos Transfer2.5 quantized projection {name} needs rows")
        weight = bf16_to_float32(weight_bits)
        x = graph.cast(x, trt.bfloat16)
        network = graph.network
        packed, weight_scale = quantize_fp8_weight(weight)
        self.keep_alive.append(packed)
        constant = network.add_constant(
            packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        w = network.add_dequantize(constant, self._scalar(network, weight_scale), trt.bfloat16)
        a_scale = self._scalar(network, self.input_scales[name])
        q = network.add_quantize(x, a_scale, trt.DataType.FP8).get_output(0)
        a = network.add_dequantize(q, a_scale, trt.bfloat16).get_output(0)
        return network.add_matrix_multiply(
            a, trt.MatrixOperation.NONE, w.get_output(0), trt.MatrixOperation.TRANSPOSE
        ).get_output(0)


def denoiser_quantization(transformer, controlnet, quantization: str) -> QuantContext:
    """The recipe for this checkpoint pair: one input scale per quantized projection.

    ``transformer`` and ``controlnet`` are open ``safetensors`` handles.
    """
    if quantization not in QUANTIZATIONS:
        raise ValueError(
            f"Cosmos Transfer2.5 quantization must be none or fp8, not {quantization!r}"
        )
    for handle in (transformer, controlnet):
        if any(str(key).endswith((".weight_scale", ".input_scale")) for key in handle.keys()):
            raise ValueError(
                "the Cosmos Transfer2.5 denoiser is already quantized; self-quantization "
                "needs the original BF16 checkpoint"
            )
    identity = {
        role: checkpoint_identity(
            handle.get_tensor(IDENTITY_TENSORS[role]).contiguous().view(_torch_uint16()).numpy()
        )
        for role, handle in (("transformer", transformer), ("controlnet", controlnet))
    }
    scales = load_activation_scales(identity)
    input_scales = {}
    for name in projections():
        if name not in scales:
            raise ValueError(f"Cosmos Transfer2.5 activation scale file has no entry for {name}")
        scale = scales[name]
        if scale is None:
            continue
        if isinstance(scale, bool) or not (
            isinstance(scale, (int, float)) and np.isfinite(scale) and scale > 0
        ):
            raise ValueError(
                f"Cosmos Transfer2.5 activation scale of {name} must be finite and positive"
            )
        input_scales[name] = float(scale)
    if not input_scales:
        raise RuntimeError("Cosmos Transfer2.5 FP8 recipe matched no projection")
    return QuantContext(input_scales)


def _torch_uint16():
    import torch

    return torch.uint16
