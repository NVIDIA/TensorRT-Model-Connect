# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the LLaVA-NeXT-Video Vicuna decoder.

No ModelOpt FP8 checkpoint of LLaVA-NeXT-Video 7B exists, so
``quantization="fp8"`` quantizes the original checkpoint while the text engine
is built, one projection at a time. FP8 weights are never stored.

Recipe (W8A8, per-tensor scales): the q, k, v, o, gate, up and down projections
of every decoder layer.
The CLIP tower, the projector, the token embedding, the language-model head and
the norms keep their precision. A projection whose calibrated scale is ``null``
(an input more than 20 times the median of its kind) stays FP16.

The activation scales are static, calibrated once offline with ModelOpt
``FP8_DEFAULT_CFG`` (max) by ``calibrate_scales.py`` and read from
``fp8_activation_scales.json`` (``amax / 448``). Users do not run calibration;
a checkpoint without scales raises.

Weight scale ``max(amax(W) / 448, 2**-24)``. Each quantized projection becomes::

    activation -> Quantize -> Dequantize(fp16) -> MatMul (fp16 out) -> cast fp32
    FP8 weight -> Dequantize(fp16) -------------^

like the FP16 GEMMs of the unquantized projections.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re

import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
# Smallest weight scale: an all-zero or near-zero weight never gets scale 0.
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
QUANTIZATIONS = ("fp8",)
IDENTITY_VALUES = 8
_DUAL_GEMM_KNOB = "peep:match_dual_gemm"
# Hugging Face stem under ``model.language_model.layers.N.`` -> scale-file stem.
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
_WEIGHT = re.compile(
    r"model\.language_model\.layers\.(\d+)\.("
    + "|".join(re.escape(hf) for hf, _ in PROJECTIONS)
    + r")$"
)


def scale_name(weight_prefix: str) -> str | None:
    """``layer.N.<stem>`` of a decoder projection (``model.language_model.layers.N.<hf>``)."""
    match = _WEIGHT.fullmatch(weight_prefix)
    return None if match is None else f"layer.{match.group(1)}.{STEMS[match.group(2)]}"


def scale_key(text_config: dict) -> str:
    """Key of one decoder config in the activation-scale file."""
    return (
        f"llava_next_video-h{text_config['hidden_size']}-l{text_config['num_hidden_layers']}"
        f"-i{text_config['intermediate_size']}"
    )


def final_norm_head(norm) -> list[float]:
    """The first 8 values of the final norm weight (float32), which tell checkpoints apart."""
    values = np.asarray(norm, dtype=np.float32).reshape(-1)
    return [float(value) for value in values[:IDENTITY_VALUES]]


def load_activation_scales(text_config: dict, norm) -> dict[str, float | None]:
    """The committed activation scales of this checkpoint, or raise.

    Fine-tunes share the decoder config but not the activation ranges, so an
    entry also stores the first values of the final norm weight of the
    calibrated checkpoint, and another checkpoint is refused.
    """
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(text_config)
    entry = table.get(key)
    if entry is None or entry["final_norm_head"] != final_norm_head(norm):
        raise NotImplementedError(
            f"LLaVA-NeXT-Video has no calibrated activation scales for this checkpoint ({key}); "
            f"calibrated configs: {sorted(table)}. Run calibrate_scales.py for it."
        )
    return entry["scales"]


def _finite_amax(tensor) -> float:
    amax = float(tensor.abs().max())
    if not np.isfinite(amax):
        raise ValueError("LLaVA-NeXT-Video weight has a nonfinite value and cannot be quantized")
    return amax


def quantize_fp8_weight(weight) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` ``[out, in]`` and its per-tensor scale."""
    import torch

    tensor = torch.as_tensor(np.ascontiguousarray(weight)).float()
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    scale = max(_finite_amax(tensor) / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = (tensor / torch.tensor(scale, dtype=torch.float32)).clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy()
    return np.ascontiguousarray(packed), scale


@dataclass
class QuantContext:
    """Static activation scale (``amax / 448``) of each quantized projection, by weight prefix."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    def configure(self, options) -> None:
        """Keep per-layer names in the plan and turn the fused gate/up kernel off.

        TensorRT fails to compile the fused gate/up (dual GEMM) kernel whose
        output feeds an FP8 Quantize in other families. The route is set only
        when this TensorRT build lists the knob.
        """
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if _DUAL_GEMM_KNOB in getattr(options, "all_build_routes", ""):
            options.build_route = f"-{_DUAL_GEMM_KNOB}=off"

    def quantized(self, prefix: str) -> bool:
        return prefix in self.input_scales

    def _scalar(self, net, value):
        array = np.asarray([value], dtype=np.float32)
        self.keep_alive.append(array)
        return net.add_constant((1,), array).get_output(0)

    def _constant(self, net, packed, shape):
        # trt.Weights keep raw pointers: the bytes must outlive the build.
        self.keep_alive.append(packed)
        return net.add_constant(
            shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        )

    def project(self, net, x, weight, prefix):
        """``x @ weight.T`` (FP32 ``x`` of rank 3) as an FP8 GEMM, FP32 result."""
        out, inputs = weight.shape
        rows = net.add_shuffle(x)
        rows.reshape_dims = (-1, inputs)
        packed, weight_scale = quantize_fp8_weight(weight)
        w = net.add_dequantize(
            self._constant(net, packed, (out, inputs)).get_output(0),
            self._scalar(net, weight_scale),
            trt.float16,
        ).get_output(0)
        a_scale = self._scalar(net, self.input_scales[prefix])
        q = net.add_quantize(rows.get_output(0), a_scale, trt.DataType.FP8).get_output(0)
        a = net.add_dequantize(q, a_scale, trt.float16).get_output(0)
        y = net.add_matrix_multiply(
            a, trt.MatrixOperation.NONE, w, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        shaped = net.add_shuffle(net.add_cast(y, trt.float32).get_output(0))
        shaped.reshape_dims = (*x.shape[:-1], out)
        return shaped.get_output(0)


def text_quantization(text_config: dict, norm, quantization: str) -> QuantContext:
    """The recipe for this checkpoint: one activation scale per quantized projection."""
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"LLaVA-NeXT-Video quantization must be none or fp8, not {quantization!r}")
    scales = load_activation_scales(text_config, norm)
    input_scales = {}
    for layer in range(text_config["num_hidden_layers"]):
        for hf, stem in PROJECTIONS:
            name = f"layer.{layer}.{stem}"
            if name not in scales:
                raise ValueError(f"LLaVA-NeXT-Video activation scale file has no entry for {name}")
            scale = scales[name]
            if scale is None:
                continue
            if isinstance(scale, bool) or not (
                isinstance(scale, (int, float)) and np.isfinite(scale) and scale > 0
            ):
                raise ValueError(
                    f"LLaVA-NeXT-Video activation scale of {name} must be finite and positive"
                )
            input_scales[f"model.language_model.layers.{layer}.{hf}"] = float(scale)
    return QuantContext(input_scales)
