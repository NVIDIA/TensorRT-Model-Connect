# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LightOnOCR FP8 self-quantization of the Qwen3 decoder projections.

No FP8 or NVFP4 LightOnOCR checkpoint exists, so ``quantization="fp8"`` quantizes the
original BF16 checkpoint at build time. Each weight gets one scale,
``max(abs(weight)) / 448`` (448 is the largest finite e4m3 value); the FP8 bytes go to
the engine as a constant and are never stored. The static input scale of each projection
was calibrated once offline with ``calibrate_fp8_scales.py`` (``max(abs(input)) / 448``
over OCRBench document pages and scene-text photos, prompt and generated tokens) and is
read from ``fp8_activation_scales.json``. A projection whose calibrated input range is
more than 20 times the median of its kind (an outlier channel, ``mlp.down_proj`` of layer
2 in LightOnOCR-2-1B) is stored as ``null`` and stays at the build precision.

Quantized: ``q_proj``, ``k_proj``, ``v_proj``, ``o_proj``, ``gate_proj``, ``up_proj`` and
``down_proj`` of the decoder layers except the first and last ``EDGE_LAYERS`` (2 + 2 of
28; with them quantized as well, the mean character error rate of greedy OCR on 16
OCRBench pages rose from 0.09 to 0.16) and except the ``null`` entries. Recipes for vision-language models quantize only the language
model, as here. Each
becomes ``input -> Quantize -> Dequantize -> MatMul <- Dequantize <- FP8 weight`` in the
build precision. The attention is decomposed, so its output projection quantizes as well.
The Pixtral vision encoder, the projector, the norms, the embeddings and the tied output
head stay at the build precision.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
PROJECTIONS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
               "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
OUTLIER_RATIO = 20.0
EDGE_LAYERS = 2
_DUAL_GEMM_KNOB = "peep:match_dual_gemm"


def projection_names(config) -> list[str]:
    """Decoder weight names (without ``.weight``) of the projections the scale table lists."""
    layers = config.text_config["num_hidden_layers"]
    return [f"layers.{layer}.{stem}" for layer in range(EDGE_LAYERS, layers - EDGE_LAYERS) for stem in PROJECTIONS]


def scale_key(config) -> str:
    """Model-config key of this checkpoint's entry in the activation-scale file."""
    text = config.text_config
    return (f"lighton_ocr-h{text['hidden_size']}-l{text['num_hidden_layers']}"
            f"-i{text['intermediate_size']}-v{text['vocab_size']}")


def _to_e4m3(values: np.ndarray) -> np.ndarray:
    """Round finite FP32 values in [-448, 448] to e4m3 bytes (nearest, ties to even)."""
    import torch

    tensor = torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32))
    return tensor.to(torch.float8_e4m3fn).view(torch.uint8).numpy()


def quantize_fp8_weight(weight: np.ndarray) -> tuple[np.ndarray, float]:
    """Return the e4m3 bytes of ``weight`` and its scale ``max(abs(weight)) / 448``."""
    weight = np.asarray(weight, dtype=np.float32)
    amax = float(np.abs(weight).max())
    if not np.isfinite(amax) or amax <= 0:
        raise ValueError("weight tensor has no finite positive amax to scale from")
    scale = amax / FP8_E4M3_MAX
    scaled = np.clip(weight / np.float32(scale), -FP8_E4M3_MAX, FP8_E4M3_MAX)
    return np.ascontiguousarray(_to_e4m3(scaled)), scale


def load_activation_scales(config, path: Path | None = None) -> dict[str, float]:
    """Committed activation scales of one model config without its ``null`` (unquantized) entries."""
    key = scale_key(config)
    path = path or Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    if key not in table:
        raise NotImplementedError(
            f"no calibrated LightOnOCR FP8 activation scales for {key!r}; available: {sorted(table)}. "
            "Run calibrate_fp8_scales.py for this checkpoint."
        )
    scales = table[key]
    expected = set(projection_names(config))
    if set(scales) != expected:
        raise ValueError(f"LightOnOCR FP8 scale table for {key!r} does not list exactly the decoder projections: "
                         f"missing {sorted(expected - set(scales))[:4]}, unknown {sorted(set(scales) - expected)[:4]}")
    for name, value in scales.items():
        if value is not None and not (isinstance(value, float) and np.isfinite(value) and value > 0):
            raise ValueError(f"LightOnOCR FP8 activation scale {name} must be a positive float or null")
    return {name: scales[name] for name in projection_names(config) if scales[name] is not None}


@dataclass
class QuantContext:
    """Routes the quantized decoder projections through FP8 Q/DQ."""

    scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    def should_quantize(self, name: str) -> bool:
        return name in self.scales

    def configure(self, options) -> None:
        """Keep layer names for kernel inspection and turn off the dual-GEMM route."""
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if _DUAL_GEMM_KNOB in getattr(options, "all_build_routes", ""):
            options.build_route = f"-{_DUAL_GEMM_KNOB}=off"

    def matmul(self, net, activation, weight, name: str):
        """``activation @ weight.T`` with an FP8 weight and a static FP8 input scale."""
        packed, weight_scale = quantize_fp8_weight(weight)
        self.keep_alive.append(packed)
        rows, columns = packed.shape
        dtype = activation.dtype
        constant = net.add_constant(
            (rows, columns), trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        weight_value = net.add_dequantize(constant, self._scale(net, weight_scale), dtype).get_output(0)
        input_scale = self._scale(net, self.scales[name])
        quantized = net.add_quantize(activation, input_scale, trt.DataType.FP8).get_output(0)
        restored = net.add_dequantize(quantized, input_scale, dtype).get_output(0)
        return net.add_matrix_multiply(
            restored, trt.MatrixOperation.NONE, weight_value, trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)

    def _scale(self, net, value: float):
        data = np.asarray([value], dtype=np.float32)
        self.keep_alive.append(data)
        return net.add_constant((1,), trt.Weights(data)).get_output(0)


def refuse_quantized_checkpoint(model_dir: Path) -> None:
    """FP8 self-quantization reads original weights; a quantized checkpoint is refused."""
    if (model_dir / "hf_quant_config.json").is_file():
        raise ValueError(f"{model_dir} is already quantized (hf_quant_config.json)")
    if "quantization_config" in json.loads((model_dir / "config.json").read_text("utf-8")):
        raise ValueError(f"{model_dir} is already quantized (quantization_config)")


def quant_context(config, quantization: str, scales: dict[str, float] | None = None) -> QuantContext:
    """Pair the committed activation scales with this model config."""
    if quantization != "fp8":
        raise NotImplementedError(f"lighton_ocr supports quantization fp8 or none, not {quantization}")
    return QuantContext(load_activation_scales(config) if scales is None else dict(scales))
