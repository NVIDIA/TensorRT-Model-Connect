# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the LLaVA-NeXT Mistral decoder.

No ModelOpt FP8 checkpoint of LLaVA-NeXT Mistral 7B exists, so
``quantization="fp8"`` quantizes the original FP16 checkpoint while the decoder
engine is built, one projection at a time. FP8 weights are never stored.

Recipe (W8A8, per-tensor scales): the q, k, v, o, gate, up and down projections
of every decoder layer. The CLIP tower, the projector, the image newline, the
token embedding, the language-model head and the norms keep their precision. A
projection whose calibrated scale is ``null`` (an input more than 20 times the
median of its kind) stays unquantized.

Weight scale ``max(amax(W) / 448, 2**-24)``; the activation scale is static,
calibrated once offline with ModelOpt ``FP8_DEFAULT_CFG`` (max) by
``calibrate_scales.py`` and read from ``fp8_activation_scales.json``. Users do not
run calibration; a checkpoint without scales raises. Each quantized projection
becomes::

    activation -> Quantize -> Dequantize(fp16) -> MatMul (fp16 output)
    FP8 weight -> Dequantize(fp16) -------------^

like the FP16 GEMMs of the unquantized projections. An FP32 Dequantize (FP32
GEMM output) fails to build the decoder on TensorRT 11.4.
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
# Hugging Face stem under ``language_model.model.layers.N.`` -> scale-file stem.
PROJECTIONS = (
    ("self_attn.q_proj", "w_q"),
    ("self_attn.k_proj", "w_k"),
    ("self_attn.v_proj", "w_v"),
    ("self_attn.o_proj", "w_o"),
    ("mlp.gate_proj", "w_gate"),
    ("mlp.up_proj", "w_up"),
    ("mlp.down_proj", "w_down"),
)
STEMS = dict(PROJECTIONS)


def scale_key(config) -> str:
    """Key of one decoder config in the activation-scale file."""
    return f"llava_next-h{config.hidden}-l{config.layers}-i{config.intermediate}"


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
            f"LLaVA-NeXT has no calibrated FP8 activation scales for this checkpoint ({key}); "
            f"calibrated configs: {sorted(table)}. Run calibrate_scales.py for it."
        )
    return entry["scales"]


def quantize_fp8_weight(weight) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` ``[out, in]`` and its per-tensor scale."""
    import torch

    tensor = torch.as_tensor(np.ascontiguousarray(weight)).float()
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    amax = float(tensor.abs().max())
    if not np.isfinite(amax):
        raise ValueError("LLaVA-NeXT weight has a nonfinite value and cannot be quantized")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = (tensor / torch.tensor(scale, dtype=torch.float32)).clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy()
    return np.ascontiguousarray(packed), scale


@dataclass
class QuantContext:
    """Static FP8 activation scale of each quantized projection (``layer.N.w_q``)."""

    input_scales: dict[str, float]
    dequantize_dtype: trt.DataType = trt.float16
    keep_alive: list = field(default_factory=list)

    def configure(self, options) -> None:
        """Keep per-layer names in the plan and turn the fused gate/up kernel off.

        TensorRT 11.1 fails to compile the fused gate/up (dual GEMM) kernel whose
        output feeds an FP8 Quantize in other families. The route is set only
        when this TensorRT build lists the knob.
        """
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if _DUAL_GEMM_KNOB in getattr(options, "all_build_routes", ""):
            options.build_route = f"-{_DUAL_GEMM_KNOB}=off"

    def _scalar(self, net, value):
        array = np.asarray([value], dtype=np.float32)
        self.keep_alive.append(array)
        return net.add_constant((1,), array).get_output(0)

    def project(self, net, x, weight, name, output):
        """``x @ weight.T`` as an FP8 GEMM with an FP32 result cast to ``output``."""
        input_scale = self.input_scales[name]
        packed, weight_scale = quantize_fp8_weight(weight)
        # trt.Weights keep raw pointers: the bytes must outlive the build.
        self.keep_alive.append(packed)
        constant = net.add_constant(
            packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        dtype = self.dequantize_dtype
        w = net.add_dequantize(constant, self._scalar(net, weight_scale), dtype)
        a_scale = self._scalar(net, input_scale)
        q = net.add_quantize(x, a_scale, trt.DataType.FP8).get_output(0)
        a = net.add_dequantize(q, a_scale, dtype).get_output(0)
        value = net.add_matrix_multiply(
            a, trt.MatrixOperation.NONE, w.get_output(0), trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        return value if value.dtype == output else net.add_cast(value, output).get_output(0)

    def quantized(self, name) -> bool:
        return name in self.input_scales


def decoder_quantization(config, norm, quantization: str) -> QuantContext:
    """The FP8 recipe for this checkpoint: one activation scale per quantized projection."""
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"LLaVA-NeXT quantization must be none or fp8, not {quantization!r}")
    scales = load_activation_scales(config, norm)
    input_scales = {}
    for layer in range(config.layers):
        for _, stem in PROJECTIONS:
            name = f"layer.{layer}.{stem}"
            if name not in scales:
                raise ValueError(f"LLaVA-NeXT activation scale file has no entry for {name}")
            scale = scales[name]
            if scale is None:
                continue
            if isinstance(scale, bool) or not (
                isinstance(scale, (int, float)) and np.isfinite(scale) and scale > 0
            ):
                raise ValueError(
                    f"LLaVA-NeXT activation scale of {name} must be finite and positive"
                )
            input_scales[name] = float(scale)
    return QuantContext(input_scales)
