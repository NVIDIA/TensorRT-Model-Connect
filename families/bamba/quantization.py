# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Bamba hybrid decoder.

No FP8 checkpoint of Bamba-9B-v1 is published, so ``quantization="fp8"``
quantizes the original BF16 checkpoint while the engine is built, one
projection at a time. FP8 weights are never stored.

Recipe (W8A8, per-tensor scales), following the published FP8 recipe of the
closest hybrid Mamba2 model (NVIDIA Nemotron-H / Nano-9B-v2): the Mamba
``in_proj`` and ``out_proj`` and the feed-forward ``gate_proj``, ``up_proj``
and ``down_proj`` of every layer. The attention projections, the causal
depthwise convolution, the state recurrence (``A_log``, ``D``, ``dt_bias``),
the norms and the embedding stay FP32. A projection whose calibrated scale is
``null`` (an input more than 20 times the median of its kind) stays FP32.

Weight scale ``max(amax(W) / 448, 2**-24)``; the activation scale is static,
calibrated once offline with ModelOpt ``FP8_DEFAULT_CFG`` (max) by
``calibrate_scales.py`` and read from ``fp8_activation_scales.json``. Users do
not run calibration; another checkpoint raises. Each quantized projection
becomes, inside the FP32 graph::

    activation -> Quantize -> Dequantize(fp32) -> MatMul (fp32 output)
    FP8 weight -> Dequantize(fp32) ------------^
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
_DUAL_GEMM_KNOB = "peep:match_dual_gemm"
MAMBA_PROJECTIONS = ("mamba.in_proj", "mamba.out_proj")
ATTENTION_PROJECTIONS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
FEED_FORWARD_PROJECTIONS = ("feed_forward.gate_proj", "feed_forward.up_proj", "feed_forward.down_proj")
# Projections the recipe quantizes; the attention projections stay FP32.
RECIPE = MAMBA_PROJECTIONS + FEED_FORWARD_PROJECTIONS


def scale_key(cfg) -> str:
    """Key of one decoder config in the activation-scale file."""
    return f"bamba-h{cfg['hidden_size']}-l{cfg['num_hidden_layers']}-i{cfg['intermediate_size']}"


def final_norm_head(norm) -> list[float]:
    """The first 8 values of the final norm weight (float32), which tell checkpoints apart."""
    values = np.asarray(norm, dtype=np.float32).reshape(-1)
    return [float(value) for value in values[:IDENTITY_VALUES]]


def projection_names(cfg, stems=None) -> list[str]:
    """Graph names (``layers.N.<stem>``) of the projections of every layer."""
    names = []
    for layer in range(cfg["num_hidden_layers"]):
        mixer = ATTENTION_PROJECTIONS if layer in cfg["attn_layer_indices"] else MAMBA_PROJECTIONS
        for stem in mixer + FEED_FORWARD_PROJECTIONS:
            if stems is None or stem in stems:
                names.append(f"layers.{layer}.{stem}")
    return names


def load_activation_scales(cfg, norm) -> dict[str, float | None]:
    """The committed FP8 activation scales of this checkpoint, or raise.

    Fine-tunes share the decoder config but not the activation ranges, so an
    entry also stores the first values of the final norm weight of the
    calibrated checkpoint, and another checkpoint is refused.
    """
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(cfg)
    entry = table.get(key)
    if entry is None or entry["final_norm_head"] != final_norm_head(norm):
        raise NotImplementedError(
            f"bamba has no calibrated FP8 activation scales for this checkpoint ({key}); "
            f"calibrated configs: {sorted(table)}. Run calibrate_scales.py for it."
        )
    return entry["scales"]


def quantize_fp8_weight(weight) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` ``[out, in]`` and its per-tensor scale."""
    import torch

    tensor = torch.as_tensor(np.ascontiguousarray(weight).astype(np.float32))
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    amax = float(tensor.abs().max())
    if not np.isfinite(amax):
        raise ValueError("bamba weight has a nonfinite value and cannot be quantized")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = (tensor / torch.tensor(scale, dtype=torch.float32)).clamp_(
        -FP8_E4M3_MAX, FP8_E4M3_MAX
    )
    packed = scaled.to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy()
    return np.ascontiguousarray(packed), scale


@dataclass
class QuantContext:
    """Static FP8 activation scale of each quantized projection (``layers.N.mamba.in_proj``)."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    def configure(self, config) -> None:
        """Keep layer names in the plan and turn the fused gate/up kernel off.

        TensorRT 11.1 fails to compile the fused gate/up (dual GEMM) kernel
        whose output feeds an FP8 Quantize in other families; the route is set
        only when this TensorRT build lists the knob.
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
        """``x @ weight.T`` for ``x`` ``[1, T, in]`` as an FP8 GEMM, FP32 in and out."""
        if len(x.shape) != 3 or np.ndim(weight) != 2:
            raise ValueError(f"bamba FP8 projection {name} expects [1, T, in] and [out, in]")
        out_features, in_features = np.shape(weight)
        packed, weight_scale = quantize_fp8_weight(weight)
        # trt.Weights keep raw pointers: the bytes must outlive the build.
        self.keep_alive.append(packed)
        constant = net.add_constant(
            packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        w = net.add_dequantize(constant, self._scalar(net, weight_scale), x.dtype).get_output(0)
        rows = net.add_shuffle(x)
        rows.reshape_dims = (-1, in_features)
        a_scale = self._scalar(net, self.input_scales[name])
        q = net.add_quantize(rows.get_output(0), a_scale, trt.DataType.FP8).get_output(0)
        a = net.add_dequantize(q, a_scale, x.dtype).get_output(0)
        y = net.add_matrix_multiply(
            a, trt.MatrixOperation.NONE, w, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        restored = net.add_shuffle(y)
        restored.reshape_dims = (1, -1, out_features)
        return restored.get_output(0)


def decoder_quantization(cfg, norm, quantization: str, stems=RECIPE) -> QuantContext:
    """The FP8 recipe for this checkpoint: one activation scale per quantized projection."""
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"bamba quantization must be none or fp8, not {quantization!r}")
    scales = load_activation_scales(cfg, norm)
    input_scales = {}
    for name in projection_names(cfg, stems):
        if name not in scales:
            raise ValueError(f"bamba activation scale file has no entry for {name}")
        scale = scales[name]
        if scale is None:
            continue
        if isinstance(scale, bool) or not (
            isinstance(scale, (int, float)) and np.isfinite(scale) and scale > 0
        ):
            raise ValueError(f"bamba activation scale of {name} must be finite and positive")
        input_scales[name] = float(scale)
    return QuantContext(input_scales)
