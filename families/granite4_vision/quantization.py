# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Granite Vision 4.1 language decoder.

No FP8 checkpoint of Granite Vision 4.1 4B is published, so
``quantization="fp8"`` quantizes the original BF16 checkpoint while the engine
is built, one projection at a time. FP8 weights are never stored.

Recipe (W8A8, per-tensor scales), like every published VLM recipe: the q, k,
v, o, gate, up and down projections of every decoder layer. The SigLIP tower,
the Q-Former projectors, the word embeddings, the norms and the
language-model head stay unquantized. A projection whose calibrated scale is
``null`` (an input more than 20 times the median of its kind) stays BF16.

Weight scale ``max(amax(W) / 448, 2**-24)``; the activation scale is static,
calibrated once offline with ModelOpt ``FP8_DEFAULT_CFG`` (max) by
``calibrate_scales.py`` and read from ``fp8_activation_scales.json``. Users do
not run calibration; another checkpoint raises. Each quantized projection
becomes, between FP32 activations::

    activation -> BF16 -> Quantize -> Dequantize(bf16) -> MatMul (bf16, cast to FP32)
    FP8 weight -> Dequantize(bf16) ------------------------^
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
LANGUAGE = "model.language_model."
_DUAL_GEMM_KNOB = "peep:match_dual_gemm"
ATTENTION_PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
)
MLP_PROJECTIONS = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
PROJECTIONS = ATTENTION_PROJECTIONS + MLP_PROJECTIONS


def scale_key(text_config) -> str:
    """Key of one decoder config in the activation-scale file."""
    return (
        f"granite4_vision-h{text_config['hidden_size']}-l{text_config['num_hidden_layers']}"
        f"-i{text_config['intermediate_size']}"
    )


def final_norm_head(norm) -> list[float]:
    """The first 8 values of the final norm weight (float32), which tell checkpoints apart."""
    values = np.asarray(norm, dtype=np.float32).reshape(-1)
    return [float(value) for value in values[:IDENTITY_VALUES]]


def projection_names(layers: int) -> list[str]:
    return [f"layers.{layer}.{stem}" for layer in range(layers) for stem in PROJECTIONS]


def load_activation_scales(text_config, norm) -> dict[str, float | None]:
    """The committed FP8 activation scales of this checkpoint, or raise.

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
            f"granite4_vision has no calibrated activation scales for this checkpoint ({key}); "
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
        raise ValueError("granite4_vision weight has a nonfinite value and cannot be quantized")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = (tensor / torch.tensor(scale, dtype=torch.float32)).clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy()
    return np.ascontiguousarray(packed), scale


@dataclass
class QuantContext:
    """Static activation scale of each quantized projection (``layers.N.mlp.up_proj``)."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    def configure(self, settings) -> None:
        """Keep layer names in the plan and turn the fused gate/up kernel off.

        TensorRT 11.1 fails to compile the fused gate/up (dual GEMM) kernel
        whose output feeds an FP8 Quantize in other families; the route is set
        only when this TensorRT build lists the knob.
        """
        settings.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if _DUAL_GEMM_KNOB in getattr(settings, "all_build_routes", ""):
            settings.build_route = f"-{_DUAL_GEMM_KNOB}=off"

    def quantized(self, name) -> bool:
        """``name`` is the graph name (``model.language_model.layers.N.<stem>``)."""
        return name.startswith(LANGUAGE) and name.removeprefix(LANGUAGE) in self.input_scales

    def _scalar(self, net, value):
        array = np.asarray([value], dtype=np.float32)
        self.keep_alive.append(array)
        return net.add_constant((1,), array).get_output(0)

    def linear(self, net, x, weight, name):
        """``x @ weight.T`` for FP32 ``x`` ``[..., in]`` as an FP8 GEMM with BF16 output, cast to FP32."""
        key = name.removeprefix(LANGUAGE)
        out_features, in_features = np.shape(weight)
        shape = tuple(x.shape)
        rows = net.add_shuffle(x)
        rows.reshape_dims = (-1, in_features)
        value = net.add_cast(rows.get_output(0), trt.bfloat16).get_output(0)
        packed, weight_scale = quantize_fp8_weight(weight)
        # trt.Weights keep raw pointers: the bytes must outlive the build.
        self.keep_alive.append(packed)
        constant = net.add_constant(
            packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        w = net.add_dequantize(constant, self._scalar(net, weight_scale), trt.bfloat16).get_output(
            0
        )
        a_scale = self._scalar(net, self.input_scales[key])
        q = net.add_quantize(value, a_scale, trt.DataType.FP8).get_output(0)
        a = net.add_dequantize(q, a_scale, trt.bfloat16).get_output(0)
        y = net.add_matrix_multiply(
            a, trt.MatrixOperation.NONE, w, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        restored = net.add_shuffle(net.add_cast(y, trt.float32).get_output(0))
        restored.reshape_dims = shape[:-1] + (out_features,)
        return restored.get_output(0)


def decoder_quantization(text_config, norm, quantization: str) -> QuantContext:
    """The recipe for this checkpoint: one activation scale per quantized projection."""
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"granite4_vision quantization must be none or fp8, not {quantization!r}")
    scales = load_activation_scales(text_config, norm)
    input_scales = {}
    for name in projection_names(text_config["num_hidden_layers"]):
        if name not in scales:
            raise ValueError(f"granite4_vision activation scale file has no entry for {name}")
        scale = scales[name]
        if scale is None:
            continue
        if isinstance(scale, bool) or not (
            isinstance(scale, (int, float)) and np.isfinite(scale) and scale > 0
        ):
            raise ValueError(
                f"granite4_vision activation scale of {name} must be finite and positive"
            )
        input_scales[name] = float(scale)
    return QuantContext(input_scales)
