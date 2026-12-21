# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the MiniCPM-OCR text decoder.

No FP8 or NVFP4 checkpoint of MiniCPM-OCR exists, so ``quantization="fp8"`` quantizes the BF16 release while the
decoder engine is built, one projection at a time. FP8 weights are never stored.

Recipe (W8A8, per-tensor scales; the language-model-only VLM recipe of ModelOpt): ``in_proj_qkv``, ``in_proj_z`` and
``out_proj`` of the Gated DeltaNet layers, ``q_proj`` (query and output-gate halves), ``k_proj``, ``v_proj`` and
``o_proj`` of the full-attention layers, and ``gate_proj``, ``up_proj`` and ``down_proj`` of every layer. The vision
tower, the merger, the token embedding and tied LM head, the norms, the depthwise convolution, the tiny
``in_proj_a`` and ``in_proj_b`` (16 outputs each) and the attention core keep the build precision.

Weight scale ``max(amax(W) / 448, 2**-24)``; the activation scale is static, calibrated once offline with ModelOpt
``FP8_DEFAULT_CFG`` (max) by ``calibrate_fp8_scales.py`` and read from ``fp8_activation_scales.json``. Users do not
run calibration; a checkpoint without scales raises. Each quantized projection becomes::

    activation -> Quantize -> Dequantize(fp16) -> MatMul (fp16 output, FP32 accumulation)
    FP8 weight -> Dequantize(fp16) -------------^
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
# Smallest weight scale: an all-zero weight never gets scale 0.
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
QUANTIZATIONS = ("fp8",)
IDENTITY_VALUES = 8
LAYERS = "model.language_model.layers"
# Projections per layer kind, as Hugging Face module stems under ``model.language_model.layers.N.``.
LINEAR_ATTENTION = ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj")
FULL_ATTENTION = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
MLP = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def projection_names(layer_types) -> list[str]:
    """Hugging Face module names of every quantized projection, in layer order."""
    names = []
    for layer, kind in enumerate(layer_types):
        mixer = LINEAR_ATTENTION if kind == "linear_attention" else FULL_ATTENTION
        names += [f"{LAYERS}.{layer}.{stem}" for stem in (*mixer, *MLP)]
    return names


def scale_key(text) -> str:
    """Key of one text-decoder config in the activation-scale file."""
    return f"minicpm_ocr-h{text.hidden_size}-l{text.num_layers}-i{text.intermediate_size}"


def final_norm_head(norm) -> list[float]:
    """The first 8 values of the final norm weight (float32), which tell checkpoints apart."""
    values = np.asarray(norm, dtype=np.float32).reshape(-1)
    return [float(value) for value in values[:IDENTITY_VALUES]]


def load_activation_scales(text, norm, path: Path | None = None) -> dict[str, float]:
    """The committed FP8 activation scales of this checkpoint, or raise.

    Fine-tunes share the decoder config but not the activation ranges, so an entry also stores the first values of
    the final norm weight of the calibrated checkpoint, and another checkpoint is refused.
    """
    path = path or Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(text)
    entry = table.get(key)
    if entry is None or entry["final_norm_head"] != final_norm_head(norm):
        raise NotImplementedError(
            f"minicpm_ocr has no calibrated FP8 activation scales for this checkpoint ({key}); calibrated configs: "
            f"{sorted(table)}. Run calibrate_fp8_scales.py for it."
        )
    return entry["scales"]


def quantize_fp8_weight(weight) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` and its per-tensor scale ``max(amax / 448, 2**-24)``."""
    values = np.asarray(weight, dtype=np.float32)
    amax = float(np.abs(values).max()) if values.size else 0.0
    if not np.isfinite(amax):
        raise ValueError("minicpm_ocr: a weight has a nonfinite value and cannot be quantized")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = np.clip(values / np.float32(scale), -FP8_E4M3_MAX, FP8_E4M3_MAX)
    return np.ascontiguousarray(scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)), scale


@dataclass
class QuantContext:
    """Static FP8 activation scale (``amax / 448``) of each quantized projection, by module name."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    def quantized(self, name: str | None) -> bool:
        return name is not None and name in self.input_scales

    def linear(self, g, x, weight_in_out: np.ndarray, name: str):
        """``x [.., in] @ W [in, out]`` as an FP8 GEMM with FP16 operands' dequantize; result in FP16."""
        network = g.network
        rank = len(tuple(x.shape))
        width_in, width_out = weight_in_out.shape
        packed, weight_scale = quantize_fp8_weight(weight_in_out)
        # trt.Weights keep raw pointers: the bytes must outlive the build.
        self.keep_alive.append(packed)
        constant = network.add_constant(
            (1,) * (rank - 2) + (width_in, width_out),
            trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size),
        ).get_output(0)
        weight = network.add_dequantize(
            constant, g.constant(np.array([weight_scale], np.float32)), trt.float16
        )
        a_scale = g.constant(np.array([self.input_scales[name]], np.float32))
        quantized = network.add_quantize(
            g.cast(x, trt.float16), a_scale, trt.DataType.FP8
        ).get_output(0)
        activation = network.add_dequantize(quantized, a_scale, trt.float16).get_output(0)
        return network.add_matrix_multiply(
            activation, trt.MatrixOperation.NONE, weight.get_output(0), trt.MatrixOperation.NONE
        ).get_output(0)


def decoder_quantization(text, norm, quantization: str, path: Path | None = None) -> QuantContext:
    """The FP8 recipe for this checkpoint: one activation scale per quantized projection."""
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"minicpm_ocr quantization must be none or fp8, not {quantization!r}")
    scales = load_activation_scales(text, norm, path)
    input_scales = {}
    for name in projection_names(text.layer_types):
        if name not in scales:
            raise ValueError(f"minicpm_ocr activation scale file has no entry for {name}")
        scale = scales[name]
        if scale is None:
            continue
        if isinstance(scale, bool) or not (
            isinstance(scale, (int, float)) and np.isfinite(scale) and scale > 0
        ):
            raise ValueError(f"minicpm_ocr activation scale of {name} must be finite and positive")
        input_scales[name] = float(scale)
    return QuantContext(input_scales)
