# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Olmo Hybrid decoder.

No FP8 checkpoint of Olmo Hybrid 7B is published, so ``quantization="fp8"`` quantizes the
original BF16 checkpoint while the engine is built, one projection at a time. FP8 weights
are never stored.

FP8 recipe (W8A8, per-tensor scales): every large projection of every layer, that is the
SwiGLU gate, up and down projections, the q, k, v and output projections of the
full-attention layers, and the q, k, v, output-gate (``g_proj``) and output projections of
the gated DeltaNet layers. Weight scale ``max(amax(W) / 448, 2**-24)``; each Dequantize
writes BF16 and the GEMM writes BF16.

Not quantized: the DeltaNet ``a`` and ``b`` projections (one output per head), the
depthwise convolutions and the recurrent state, the embedding, the language-model head and
all norms. A projection whose calibrated scale is ``null`` (an input more than 20 times the
median of its kind) stays BF16.

The activation scales are static, calibrated once offline with ModelOpt ``FP8_DEFAULT_CFG``
(max) by ``calibrate_scales.py`` and read from ``fp8_activation_scales.json``. Users do
not run calibration; a checkpoint without scales raises. Each FP8 projection becomes::

    activation -> Quantize -> Dequantize(bf16) -> MatMul (bf16 output)
    FP8 weight -> Dequantize(bf16) -------------^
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
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
IDENTITY_VALUES = 8
_DUAL_GEMM_KNOB = "peep:match_dual_gemm"
MLP_PROJECTIONS = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
FULL_ATTENTION_PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
)
LINEAR_ATTENTION_PROJECTIONS = (
    "linear_attn.q_proj",
    "linear_attn.k_proj",
    "linear_attn.v_proj",
    "linear_attn.g_proj",
    "linear_attn.o_proj",
)


def layer_projections(kind: str) -> tuple[str, ...]:
    """Checkpoint module stems (under ``model.layers.N.``) quantized in a layer of this kind."""
    from .config import FULL_ATTENTION

    first = FULL_ATTENTION_PROJECTIONS if kind == FULL_ATTENTION else LINEAR_ATTENTION_PROJECTIONS
    return first + MLP_PROJECTIONS


def projection_names(cfg) -> list[str]:
    """``layers.N.<stem>`` of every projection the recipe quantizes, in layer order."""
    return [
        f"layers.{layer}.{stem}"
        for layer, kind in enumerate(cfg.layer_types)
        for stem in layer_projections(kind)
    ]


def scale_key(cfg) -> str:
    """Key of one decoder config in the activation-scale file."""
    return f"olmo_hybrid-h{cfg.hidden_size}-l{len(cfg.layer_types)}-i{cfg.intermediate_size}"


def final_norm_head(norm) -> list[float]:
    """The first 8 values of the final norm weight (float32), which tell checkpoints apart."""
    values = np.asarray(norm, dtype=np.float32).reshape(-1)
    return [float(value) for value in values[:IDENTITY_VALUES]]


def load_activation_scales(cfg, norm) -> dict[str, float | None]:
    """The committed FP8 activation scales of this checkpoint, or raise.

    Fine-tunes share the decoder config but not the activation ranges, so an entry also
    stores the first values of the final norm weight of the calibrated checkpoint, and
    another checkpoint is refused.
    """
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(cfg)
    entry = table.get(key)
    if entry is None or entry["final_norm_head"] != final_norm_head(norm):
        raise NotImplementedError(
            f"Olmo Hybrid has no calibrated activation scales for this checkpoint ({key}); "
            f"calibrated configs: {sorted(table)}. Run calibrate_scales.py for it."
        )
    return entry["scales"]


def _as_tensor(weight):
    import torch

    tensor = torch.as_tensor(np.ascontiguousarray(weight).astype(np.float32))
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    return tensor


def quantize_fp8_weight(weight) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` ``[out, in]`` and its per-tensor scale."""
    import torch

    tensor = _as_tensor(weight)
    amax = float(tensor.abs().max())
    if not np.isfinite(amax):
        raise ValueError("Olmo Hybrid weight has a nonfinite value and cannot be quantized")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = (tensor / torch.tensor(scale, dtype=torch.float32)).clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy()
    return np.ascontiguousarray(packed), scale


@dataclass
class QuantContext:
    """Static input scale and format of each quantized projection (``layers.N.<stem>``)."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    def configure(self, config) -> None:
        """Keep layer names in the plan and turn the fused gate/up kernel off.

        TensorRT fails to compile the fused gate/up (dual GEMM) kernel whose output feeds an
        FP8 Quantize in other families. The route is set only when this TensorRT build lists
        the knob.
        """
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if _DUAL_GEMM_KNOB in getattr(config, "all_build_routes", ""):
            config.build_route = f"-{_DUAL_GEMM_KNOB}=off"

    def quantized(self, name) -> bool:
        return name in self.input_scales

    def _scalar(self, net, value):
        array = np.asarray([value], dtype=np.float32)
        self.keep_alive.append(array)
        return net.add_constant((1,), array).get_output(0)

    def linear(self, net, x, weight, name):
        """``x @ weight.T`` as an FP8 GEMM whose Dequantize writes the dtype of ``x``."""
        packed, weight_scale = quantize_fp8_weight(weight)
        # trt.Weights keep raw pointers: the bytes must outlive the build.
        self.keep_alive.append(packed)
        constant = net.add_constant(
            packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        w = net.add_dequantize(constant, self._scalar(net, weight_scale), x.dtype).get_output(0)
        a_scale = self._scalar(net, self.input_scales[name])
        q = net.add_quantize(x, a_scale, trt.DataType.FP8).get_output(0)
        a = net.add_dequantize(q, a_scale, x.dtype).get_output(0)
        return net.add_matrix_multiply(
            a, trt.MatrixOperation.NONE, w, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)


def decoder_quantization(cfg, norm, quantization: str) -> QuantContext:
    """The recipe for this checkpoint: one activation scale per quantized projection."""
    if quantization != "fp8":
        raise ValueError(f"Olmo Hybrid quantization must be none or fp8, not {quantization!r}")
    scales = load_activation_scales(cfg, norm)
    expected = projection_names(cfg)
    unexpected = sorted(set(scales) - set(expected))
    if unexpected:
        raise ValueError(f"Olmo Hybrid activation scale file has unknown entries: {unexpected[:4]}")
    input_scales = {}
    for name in expected:
        if name not in scales:
            raise ValueError(f"Olmo Hybrid activation scale file has no entry for {name}")
        scale = scales[name]
        if scale is None:
            continue
        if isinstance(scale, bool) or not (
            isinstance(scale, (int, float)) and np.isfinite(scale) and scale > 0
        ):
            raise ValueError(f"Olmo Hybrid activation scale of {name} must be finite and positive")
        input_scales[name] = float(scale)
    return QuantContext(input_scales)
