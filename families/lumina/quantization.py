# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Lumina-Next DiT linears.

No FP8 or NVFP4 checkpoint and no official quantization config exist for
Lumina-Next-SFT, so ``quantization="fp8"`` quantizes the original checkpoint
while the denoiser engine is built, one projection at a time. FP8 weights are
never stored.

Recipe (W8A8, per-tensor scales): the attention output projection
``attn2.to_out.0`` and the feed-forward output projection
``feed_forward.linear_2`` of DiT blocks 6 to 23 (``RECIPE`` and
``QUANTIZED_BLOCKS``, 36 linears). Blocks 0 to 5 stay BF16: the input maxima of
their linears fall from up to 43000x (feed-forward output projection of block 0:
4.3e6) to 2x to 6x (block 5) the median of blocks 6 to 23. The q/k/v and
feed-forward input projections stay BF16: each group alone cost more image
quality than both recipe projections together, for no measurable speed. The
cross-attention ``to_k`` and ``to_v`` see only the 256 caption tokens. The weight scale is ``amax / 448`` of
the checkpoint weight; the input scale is static, calibrated once offline by
``calibrate_fp8_scales.py`` (``max(abs(input)) / 448`` over real denoising
steps, the ModelOpt ``FP8_DEFAULT_CFG`` max statistic) and read from
``fp8_activation_scales.json``. Users do not run calibration; an unknown
checkpoint raises. A projection whose scale is ``null`` stays BF16. Each
quantized projection becomes::

    activation -> Quantize -> Dequantize(bf16) -> MatMul (bf16) -> + bias
    FP8 weight -> Dequantize(bf16) -------------^

The Gemma text encoder, the VAE decoder, the time and caption embedders, the
AdaLN modulation, the final projection and the attention core keep the build
precision.
"""

from __future__ import annotations

import json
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
BLOCKS = 24
WIDTH = 2304
IDENTITY_VALUES = 8
IDENTITY_TENSOR = "patch_embedder.proj.bias"
_DUAL_GEMM_KNOB = "peep:match_dual_gemm"
# Projections quantized in each quantized DiT block (diffusers names under ``layers.N.``).
RECIPE = ("attn2.to_out.0", "feed_forward.linear_2")
# Blocks 0 to 5 stay BF16 (activation outliers).
QUANTIZED_BLOCKS = range(6, BLOCKS)


def quantized_names(blocks=QUANTIZED_BLOCKS, recipe=RECIPE) -> list[str]:
    """Every projection the recipe quantizes (``layers.N.<stem>``)."""
    return [f"layers.{index}.{stem}" for index in blocks for stem in recipe]


def scale_key(hidden: int, blocks: int) -> str:
    """Key of one denoiser config in the activation-scale file."""
    return f"lumina-h{int(hidden)}-l{int(blocks)}"


def checkpoint_identity(values) -> list[float]:
    """The first values of ``patch_embedder.proj.bias``, which tell checkpoints apart."""
    flat = np.asarray(values, dtype=np.float32).reshape(-1)
    return [float(value) for value in flat[:IDENTITY_VALUES]]


def load_activation_scales(hidden: int, blocks: int, identity) -> dict[str, float | None]:
    """The committed activation scales of this checkpoint, or raise."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(hidden, blocks)
    entry = table.get(key)
    if entry is None or entry["identity"] != checkpoint_identity(identity):
        raise NotImplementedError(
            f"Lumina-Next has no calibrated FP8 activation scales for this checkpoint ({key}); "
            f"calibrated configs: {sorted(table)}. Run calibrate_fp8_scales.py for it."
        )
    return entry["scales"]


def quantize_fp8_weight(weight) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` and its per-tensor scale ``amax / 448``."""
    values = np.asarray(weight, dtype=np.float32)
    amax = float(np.abs(values).max())
    if not np.isfinite(amax):
        raise ValueError("Lumina-Next weight has a nonfinite value and cannot be quantized")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = np.clip(values / np.float32(scale), -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    return np.ascontiguousarray(packed), scale


@dataclass
class QuantContext:
    """Static FP8 input scale of each quantized projection (``layers.N.<stem>``)."""

    input_scales: dict[str, float]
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
        """``x @ weight.T + bias`` as an FP8 GEMM with a result in the graph compute type."""
        network = graph.network
        dtype = graph.dtype
        rank = len(x.shape)
        packed, weight_scale = quantize_fp8_weight(weight)
        self.keep_alive.append(packed)
        shape = (1,) * (rank - 2) + tuple(packed.shape)
        constant = network.add_constant(
            shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        w = network.add_dequantize(constant, self._scalar(network, weight_scale), dtype)
        a_scale = self._scalar(network, self.input_scales[name])
        q = network.add_quantize(x, a_scale, trt.DataType.FP8).get_output(0)
        a = network.add_dequantize(q, a_scale, dtype).get_output(0)
        product = network.add_matrix_multiply(
            a, trt.MatrixOperation.NONE, w.get_output(0), trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        if bias is None:
            return product
        out_features = weight.shape[0]
        return graph.add(
            product, graph.constant(bias.reshape((1,) * (rank - 1) + (out_features,)), dtype)
        )


def denoiser_quantization(weights, quantization: str) -> QuantContext:
    """The FP8 recipe for this checkpoint: one input scale per quantized projection."""
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"Lumina-Next quantization must be none or fp8, not {quantization!r}")
    if any(str(key).endswith((".weight_scale", ".input_scale")) for key in weights.files):
        raise ValueError(
            "the Lumina-Next transformer is already quantized; fp8 self-quantization needs the "
            "original checkpoint"
        )
    scales = load_activation_scales(WIDTH, BLOCKS, weights.get(IDENTITY_TENSOR, (WIDTH,)))
    input_scales = {}
    for name in quantized_names():
        if name not in scales:
            raise ValueError(f"Lumina-Next activation scale file has no entry for {name}")
        scale = scales[name]
        if scale is None:
            continue
        if isinstance(scale, bool) or not (
            isinstance(scale, (int, float)) and np.isfinite(scale) and scale > 0
        ):
            raise ValueError(f"Lumina-Next activation scale of {name} must be finite and positive")
        input_scales[name] = float(scale)
    if not input_scales:
        raise RuntimeError("Lumina-Next FP8 recipe matched no projection")
    return QuantContext(input_scales)
