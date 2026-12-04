# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the GLM-OCR text decoder.

``quantization="fp8"`` quantizes the original BF16 checkpoint at build time, because no
ModelOpt FP8 checkpoint of GLM-OCR exists. Quantized, in each of the decoder layers of the
prefill and decode engines: ``self_attn.q_proj``, ``k_proj``, ``v_proj``, ``mlp.gate_up_proj``
(gate and up halves) and ``mlp.down_proj``. Each one becomes::

    activation -> Quantize -> Dequantize(bf16) -> MatMul (weight transposed)
    FP8 weight -> Dequantize(bf16) ---------------^

The weight scale is per tensor, ``max(abs(weight)) / 448`` (448 is the largest finite e4m3
value), computed at build time for each weight (the gate and up halves of ``gate_up_proj`` each
have their own); nothing FP8 is stored. The input scale is static and per tensor: ModelOpt
``FP8_DEFAULT_CFG`` (max calibration) over teacher-forced FUNSD training pages, stored in
``fp8_activation_scales.json`` by ``calibrate_fp8_scales.py``. Users do not run calibration.

Kept in BF16 on purpose: ``self_attn.o_proj`` (TensorRT 11.4 cannot compile an FP8 Quantize
right after the fused attention), the token embedding, norms, the attention core, ``lm_head``
and the whole vision tower and merger (FP8 vision lowers the image-feature cosine against the
BF16 model from 0.995 to 0.957 and doubles the text error, see README).

A projection whose input scale is more than 20 times the median of the same projection in the
other layers has a massive activation: its entry is ``null`` and it stays BF16 on purpose. A
projection missing from the file is an error.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
SUPPORTED = ("fp8",)
PREFIX = "model.language_model.layers"
PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "mlp.gate_up_proj",
    "mlp.down_proj",
)
# TensorRT 11.1 fails to compile the fused gate/up kernel with FP8 inputs (11.4 compiles it);
# this build-route knob turns that fusion off.
_DUAL_GEMM_KNOB = "peep:match_dual_gemm"


def projection_names(num_layers: int) -> list[str]:
    """Names of every quantized decoder projection of a model with ``num_layers`` layers."""
    return [f"{PREFIX}.{layer}.{stem}" for layer in range(num_layers) for stem in PROJECTIONS]


def _abs_sum(array: np.ndarray) -> float:
    return float(np.abs(np.asarray(array, dtype=np.float32)).sum(dtype=np.float64))


def scale_key(config, checkpoint) -> str:
    """Key of this checkpoint's entry in the scale file.

    Every text config value that changes the activation ranges, plus the weight sums (5
    significant digits) of the first layer's q and down projections, so another checkpoint of
    the same architecture does not reuse the table.
    """
    t = config.text
    return (
        f"glm-ocr-text-h{t.hidden_size}-l{t.num_hidden_layers}-i{t.intermediate_size}"
        f"-n{t.num_attention_heads}-kv{t.num_key_value_heads}-v{t.vocab_size}"
        f"-w{_abs_sum(checkpoint.get(f'{PREFIX}.0.self_attn.q_proj.weight')):.4e}"
        f"-{_abs_sum(checkpoint.get(f'{PREFIX}.0.mlp.down_proj.weight')):.4e}"
    )


def load_activation_scales(key: str) -> dict[str, float | None]:
    """The committed input scales of this checkpoint, or raise when none exist."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    if key not in table:
        raise NotImplementedError(
            f"no calibrated FP8 activation scales for {key!r}; available: {sorted(table)}. "
            "Run calibrate_fp8_scales.py for this checkpoint."
        )
    return table[key]


def quantize_fp8_weight(weight: np.ndarray) -> tuple[np.ndarray, float]:
    """Raw fp8_e4m3 bytes of one weight and its per-tensor scale ``max(abs(weight)) / 448``."""
    weight = np.asarray(weight, dtype=np.float32)
    amax = float(np.abs(weight).max())
    if not np.isfinite(amax) or amax <= 0:
        raise ValueError("weight tensor has no finite positive amax to scale from")
    scale = amax / FP8_E4M3_MAX
    packed = np.clip(weight / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX).astype(ml_dtypes.float8_e4m3fn)
    return np.ascontiguousarray(packed.view(np.uint8)), scale


def _scale(net, value: float) -> trt.ITensor:
    array = np.asarray([value], dtype=np.float32)
    net._keep.append(array)
    return net.network.add_constant((1,), trt.Weights(array)).get_output(0)


@dataclass
class DecoderFP8:
    """Input scale of every quantized decoder projection (``None`` keeps it BF16)."""

    scales: dict[str, float]
    used: list[str] = field(default_factory=list)

    def linear(self, net, rows: trt.ITensor, weight: np.ndarray, name: str) -> trt.ITensor:
        """``rows @ weight^T`` with FP8 Q/DQ when ``name`` is quantized, else ``net.linear``."""
        input_scale = self.scales.get(name)
        if input_scale is None:
            return net.linear(rows, weight)
        network = net.network
        out_features, in_features = weight.shape
        packed, weight_scale = quantize_fp8_weight(weight)
        net._keep.append(packed)
        stored = network.add_constant(
            (out_features, in_features),
            trt.Weights(trt.DataType.FP8, packed.ctypes.data, out_features * in_features),
        ).get_output(0)
        dequantized_weight = network.add_dequantize(
            stored, _scale(net, weight_scale), net.dtype
        ).get_output(0)
        act_scale = _scale(net, input_scale)
        quantized = network.add_quantize(rows, act_scale, trt.DataType.FP8).get_output(0)
        dequantized = network.add_dequantize(quantized, act_scale, net.dtype).get_output(0)
        self.used.append(name)
        return network.add_matrix_multiply(
            dequantized, trt.MatrixOperation.NONE, dequantized_weight, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)


def configure_build(trt_config) -> None:
    """Turn off the fused gate/up GEMM, which some TensorRT releases cannot compile with FP8 inputs.

    Used only for a retry after a failed build (see ``decoder_engine.build_decoder_engines``);
    the route is set only when this TensorRT build lists the knob.
    """
    if _DUAL_GEMM_KNOB in getattr(trt_config, "all_build_routes", ""):
        trt_config.build_route = f"-{_DUAL_GEMM_KNOB}=off"


def decoder_fp8_context(
    config, checkpoint, quantization: str, precision: str, model_dir: Path
) -> DecoderFP8:
    """Pair every decoder projection with its committed input scale, after the checks."""
    if quantization not in SUPPORTED:
        raise NotImplementedError(
            f"glm_ocr supports quantization {list(SUPPORTED)} or none; got {quantization!r}"
        )
    if precision != "bf16":
        raise ValueError(f"glm_ocr FP8 needs precision bf16 (the BF16 graph), got {precision!r}")
    raw = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    if raw.get("quantization_config") or raw.get("text_config", {}).get("quantization_config"):
        raise ValueError(
            "the checkpoint is already quantized; FP8 self-quantization needs the BF16 original"
        )
    table = load_activation_scales(scale_key(config, checkpoint))
    names = projection_names(config.text.num_hidden_layers)
    unexpected = sorted(set(table) - set(names))
    if unexpected:
        raise ValueError(
            f"{ACTIVATION_SCALES_FILENAME} has scales for projections that are not quantized, "
            f"for example {unexpected[0]}; run calibrate_fp8_scales.py"
        )
    scales: dict[str, float] = {}
    for name in names:
        if name not in table:
            raise ValueError(
                f"{name} has no activation scale in {ACTIVATION_SCALES_FILENAME}; "
                "run calibrate_fp8_scales.py"
            )
        value = table[name]
        if value is None:
            continue  # massive activation, left in BF16 by the calibration
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"activation scale of {name} must be finite and positive")
        scales[name] = float(value)
    if not scales:
        raise RuntimeError("glm_ocr FP8 self-quantization matched no projection")
    return DecoderFP8(scales=scales)
