# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the FlexOlmo decoder.

No ModelOpt FP8 or NVFP4 checkpoint of FlexOlmo-7x7B-1T exists, so
``quantization="fp8"`` quantizes the original FP32 checkpoint while the engines
are built, one projection at a time. FP8 weights are never stored.

Recipe (W8A8, per-tensor scales): the q, k, v and attention output projections
and the gate, up and down projections of all seven experts in every decoder
layer. The router, the language-model head, the norms and the host embedding
table are not quantized. A projection whose calibrated scale is ``null`` (an
input more than 20 times the median of its kind) stays BF16.

Weight scale ``max(amax(W) / 448, 2**-24)``; the activation scale is static,
calibrated once offline (max calibration) by ``calibrate_scales.py`` and read
from ``fp8_activation_scales.json``. The q, k and v projections share one input
and one scale, as do the gate and up projections of all experts (every expert
is active). Users do not run calibration; another checkpoint raises. Each
quantized projection becomes::

    activation (fp32) -> Quantize -> Dequantize(bf16) -> MatMul -> cast fp32
    FP8 weight -> Dequantize(bf16) ------------------------^
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re

import numpy as np

FP8_E4M3_MAX = 448.0
# Smallest weight scale: an all-zero or near-zero weight never gets scale 0.
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
QUANTIZATIONS = ("fp8",)
IDENTITY_VALUES = 8
_DUAL_GEMM_KNOB = "peep:match_dual_gemm"
_PROJECTION = re.compile(
    r"model\.layers\.(\d+)\.(?:self_attn\.(q|k|v|o)_proj|mlp\.experts\.(\d+)\.(gate|up|down)_proj)"
)


def scale_key(config) -> str:
    """Key of one decoder config in the activation-scale file."""
    return f"flex_olmo-h{config.width}-l{config.layers}-i{config.inner}-e{config.experts}"


def scale_name(projection: str) -> str | None:
    """Scale-file name of a projection (``model.layers.N....``), or None if it is never quantized.

    ``layer.N.attn_in`` (q, k, v), ``layer.N.o_proj``, ``layer.N.experts_in`` (gate and up of every
    expert) and ``layer.N.expert.E.down_proj``.
    """
    match = _PROJECTION.fullmatch(projection)
    if match is None:
        return None
    layer, attention, expert, mlp = match.groups()
    if attention in ("q", "k", "v"):
        return f"layer.{layer}.attn_in"
    if attention == "o":
        return f"layer.{layer}.o_proj"
    if mlp in ("gate", "up"):
        return f"layer.{layer}.experts_in"
    return f"layer.{layer}.expert.{expert}.down_proj"


def scale_names(config) -> list[str]:
    """Every scale name of the recipe, in layer order."""
    names = []
    for layer in range(config.layers):
        names += [f"layer.{layer}.attn_in", f"layer.{layer}.o_proj", f"layer.{layer}.experts_in"]
        names += [f"layer.{layer}.expert.{expert}.down_proj" for expert in range(config.experts)]
    return names


def final_norm_head(norm) -> list[float]:
    """The first 8 values of the final norm weight (float32), which tell checkpoints apart."""
    values = np.asarray(norm, dtype=np.float32).reshape(-1)
    return [float(value) for value in values[:IDENTITY_VALUES]]


def load_activation_scales(config, norm) -> dict[str, float | None]:
    """The committed FP8 activation scales of this checkpoint, or raise.

    Fine-tunes share the decoder config but not the activation ranges, so an
    entry also stores the first values of the final norm weight of the
    calibrated checkpoint, and another checkpoint is refused.
    """
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(config)
    entry = table.get(key)
    if entry is None or entry["final_norm_head"] != final_norm_head(norm):
        raise NotImplementedError(
            f"FlexOlmo has no calibrated FP8 activation scales for this checkpoint ({key}); "
            f"calibrated configs: {sorted(table)}. Run calibrate_scales.py for it."
        )
    return entry["scales"]


def quantize_fp8_weight(weight) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` ``[out, in]`` and its per-tensor scale."""
    import torch

    tensor = torch.as_tensor(np.ascontiguousarray(weight, dtype=np.float32))
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    amax = float(tensor.abs().max())
    if not np.isfinite(amax):
        raise ValueError("FlexOlmo weight has a nonfinite value and cannot be quantized")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = (tensor / torch.tensor(scale, dtype=torch.float32)).clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy()
    return np.ascontiguousarray(packed), scale


@dataclass
class QuantContext:
    """Static FP8 activation scale of each quantized input (``layer.N.attn_in``, ...)."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    def configure(self, options) -> None:
        """Keep layer names in the plan and turn the fused gate/up kernel off.

        TensorRT 11.1 fails to compile the fused gate/up (dual GEMM) kernel whose output feeds an
        FP8 Quantize in other families; the route is set only when this TensorRT build lists the
        knob.
        """
        import tensorrt as trt

        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if _DUAL_GEMM_KNOB in getattr(options, "all_build_routes", ""):
            options.build_route = f"-{_DUAL_GEMM_KNOB}=off"

    def _scalar(self, network, value):
        array = np.asarray([value], dtype=np.float32)
        self.keep_alive.append(array)
        return network.add_constant((1,), array).get_output(0)

    def linear(self, decoder, tensor, projection):
        """``tensor @ W.T`` as an FP8 GEMM, or None when this projection stays BF16.

        ``tensor`` is FP32; the Dequantize writes BF16 and the BF16 product is cast back to FP32.
        One Quantize per shared input (q/k/v, and gate/up of all experts).
        """
        import tensorrt as trt

        name = scale_name(projection)
        if name not in self.input_scales:
            return None
        network = decoder.network
        cache = decoder.__dict__.setdefault("_fp8_inputs", {})
        if name not in cache:
            scale = self._scalar(network, self.input_scales[name])
            quantized = network.add_quantize(tensor, scale, trt.DataType.FP8).get_output(0)
            cache[name] = network.add_dequantize(quantized, scale, trt.bfloat16).get_output(0)
        packed, weight_scale = quantize_fp8_weight(decoder.weights[projection + ".weight"])
        # trt.Weights keep raw pointers: the bytes must outlive the build.
        self.keep_alive.append(packed)
        constant = network.add_constant(
            packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        weight = network.add_dequantize(constant, self._scalar(network, weight_scale), trt.bfloat16)
        product = network.add_matrix_multiply(
            cache[name],
            trt.MatrixOperation.NONE,
            weight.get_output(0),
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)
        return network.add_cast(product, trt.float32).get_output(0)


def decoder_quantization(config, norm, quantization: str) -> QuantContext:
    """The FP8 recipe for this checkpoint: one activation scale per quantized input."""
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"FlexOlmo quantization must be none or fp8, not {quantization!r}")
    scales = load_activation_scales(config, norm)
    input_scales = {}
    for name in scale_names(config):
        if name not in scales:
            raise ValueError(f"FlexOlmo activation scale file has no entry for {name}")
        scale = scales[name]
        if scale is None:
            continue
        if isinstance(scale, bool) or not (
            isinstance(scale, (int, float)) and np.isfinite(scale) and scale > 0
        ):
            raise ValueError(f"FlexOlmo activation scale of {name} must be finite and positive")
        input_scales[name] = float(scale)
    return QuantContext(input_scales)
