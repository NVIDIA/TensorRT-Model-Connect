# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Qwen2-Audio language model.

No ModelOpt FP8 checkpoint of Qwen2-Audio-7B-Instruct exists, so
``quantization="fp8"`` quantizes the original BF16 checkpoint while the decoder
engine is built, one projection at a time. FP8 weights are never stored.

Recipe (W8A8, per-tensor scales): the q, k, v, o, gate, up and down projections
of every decoder layer. The audio encoder, the projector, the embedding, the
language-model head and the norms keep BF16. A projection whose calibrated scale
is ``null`` (an input more than 20 times the median of its kind) stays BF16.

Weight scale ``max(amax(W) / 448, 2**-24)``; the activation scale is static,
calibrated once offline with ModelOpt ``FP8_DEFAULT_CFG`` (max) by
``calibrate_scales.py`` and read from ``fp8_activation_scales.json``. Users do not
run calibration; a checkpoint without scales raises. Each quantized projection
becomes::

    activation -> Quantize -> Dequantize(bf16) -> MatMul (bf16) [+ bias in fp32]
    FP8 weight -> Dequantize(bf16) -------------^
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
    """Key of one language-model config in the activation-scale file."""
    text = config.text
    return f"qwen2_audio-h{text.hidden_size}-l{text.num_hidden_layers}-i{text.intermediate_size}"


def final_norm_head(norm) -> list[float]:
    """The first 8 values of the final norm weight (float32), which tell checkpoints apart."""
    values = np.asarray(norm, dtype=np.float32).reshape(-1)
    return [float(value) for value in values[:IDENTITY_VALUES]]


def load_activation_scales(config, norm) -> dict[str, float | None]:
    """The committed FP8 activation scales of this checkpoint, or raise.

    Fine-tunes share the config but not the activation ranges, so an entry also
    stores the first values of the final norm weight of the calibrated
    checkpoint, and another checkpoint is refused.
    """
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(config)
    entry = table.get(key)
    if entry is None or entry["final_norm_head"] != final_norm_head(norm):
        raise NotImplementedError(
            f"qwen2_audio has no calibrated FP8 activation scales for this checkpoint ({key}); "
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
        raise ValueError("qwen2_audio weight has a nonfinite value and cannot be quantized")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = (tensor / torch.tensor(scale, dtype=torch.float32)).clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy()
    return np.ascontiguousarray(packed), scale


@dataclass
class QuantContext:
    """Static FP8 activation scale of each quantized projection (``layer.N.w_q``)."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    def configure(self, settings) -> None:
        """Keep per-layer names in the plan and turn the fused gate/up kernel off.

        TensorRT 11.1 fails to compile the fused gate/up (dual GEMM) kernel whose
        output feeds an FP8 Quantize in other families. The route is set only
        when this TensorRT build lists the knob.
        """
        settings.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if _DUAL_GEMM_KNOB in getattr(settings, "all_build_routes", ""):
            settings.build_route = f"-{_DUAL_GEMM_KNOB}=off"

    def quantized(self, name) -> bool:
        return name in self.input_scales

    def _scalar(self, network, value):
        array = np.asarray([value], dtype=np.float32)
        self.keep_alive.append(array)
        return network.add_constant((1,), array).get_output(0)

    def linear(self, graph, x, weight, bias, name):
        """``x @ weight.T (+ bias)`` as an FP8 GEMM; the result has the dtype of ``x``."""
        network = graph.network
        packed, weight_scale = quantize_fp8_weight(weight)
        # trt.Weights keep raw pointers: the bytes must outlive the build.
        self.keep_alive.append(packed)
        constant = network.add_constant(
            packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        w = network.add_dequantize(constant, self._scalar(network, weight_scale), trt.bfloat16)
        a_scale = self._scalar(network, self.input_scales[name])
        q = network.add_quantize(x, a_scale, trt.DataType.FP8).get_output(0)
        a = network.add_dequantize(q, a_scale, trt.bfloat16).get_output(0)
        y = graph.matmul(a, w.get_output(0), transpose_b=True)
        if bias is not None:
            y = graph.add(
                graph.cast(y, trt.float32), graph.const(bias.reshape(1, -1), float32=True)
            )
        return graph.cast(y, x.dtype)


def decoder_quantization(config, norm, quantization: str) -> QuantContext:
    """The FP8 recipe for this checkpoint: one activation scale per quantized projection."""
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"qwen2_audio quantization must be none or fp8, not {quantization!r}")
    scales = load_activation_scales(config, norm)
    input_scales = {}
    for layer in range(config.text.num_hidden_layers):
        for _, stem in PROJECTIONS:
            name = f"layer.{layer}.{stem}"
            if name not in scales:
                raise ValueError(f"qwen2_audio activation scale file has no entry for {name}")
            scale = scales[name]
            if scale is None:
                continue
            if isinstance(scale, bool) or not (
                isinstance(scale, (int, float)) and np.isfinite(scale) and scale > 0
            ):
                raise ValueError(
                    f"qwen2_audio activation scale of {name} must be finite and positive"
                )
            input_scales[name] = float(scale)
    return QuantContext(input_scales)
