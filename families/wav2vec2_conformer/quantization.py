# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Wav2Vec2 Conformer FP8 self-quantization of the encoder projections.

No FP8 or NVFP4 Wav2Vec2 Conformer checkpoint exists, so ``quantization="fp8"``
quantizes the original FP32 checkpoint at build time on the fp16 graph. Each weight
gets one scale, ``max(abs(weight)) / 448`` (448 is the largest finite e4m3 value); the
FP8 bytes go to the engine as a constant and are never stored. The static input scale
of each projection was calibrated once offline with ``calibrate_fp8_scales.py``
(``max(abs(input)) / 448`` over LibriSpeech validation clips) and is read from
``fp8_activation_scales.json``.

Quantized projections (short names, ``N`` is the layer index): ``layer.N.ffn1_fc1``,
``ffn1_fc2``, ``q``, ``k``, ``v``, ``o`` (the attention output), ``pw1`` and ``pw2``
(the pointwise convolutions), ``ffn2_fc1`` and ``ffn2_fc2`` of every encoder layer.
Each becomes ``input -> Quantize -> Dequantize(fp16) -> MatMul <- Dequantize(fp16) <-
FP8 weight``. The feature-encoder convolutions, the feature projection, the depthwise
convolution, the norms and the CTC head stay at the build precision.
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
STEMS = ("ffn1_fc1", "ffn1_fc2", "q", "k", "v", "o", "pw1", "pw2", "ffn2_fc1", "ffn2_fc2")
_DUAL_GEMM_KNOB = "peep:match_dual_gemm"


def projection_names(layers: int) -> list[str]:
    """Short names of every quantized projection."""
    return [f"layer.{layer}.{stem}" for layer in range(layers) for stem in STEMS]


def scale_key(config, weights) -> str:
    """Key of this checkpoint's entry in the activation-scale file.

    The model config and the first three CTC head biases tell checkpoints apart.
    """
    head = np.asarray(weights["lm_head.bias"], dtype=np.float32).reshape(-1)[:3]
    fingerprint = "_".join(f"{value:+.4f}" for value in head)
    return (f"wav2vec2_conformer-h{config['hidden_size']}-l{config['num_hidden_layers']}"
            f"-v{config['vocab_size']}-{fingerprint}")


def quantize_fp8_weight(weight: np.ndarray) -> tuple[np.ndarray, float]:
    """Return the e4m3 bytes of ``weight`` and its scale ``max(abs(weight)) / 448``."""
    weight = np.asarray(weight, dtype=np.float32)
    amax = float(np.abs(weight).max())
    if not np.isfinite(amax) or amax <= 0:
        raise ValueError("weight tensor has no finite positive amax to scale from")
    scale = amax / FP8_E4M3_MAX
    scaled = np.clip(weight / scale, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    return np.ascontiguousarray(scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)), scale


def load_activation_scales(key: str, layers: int, path: Path | None = None) -> dict[str, float]:
    """Committed activation scales of one checkpoint; raise when the table has none."""
    path = path or Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    if key not in table:
        raise NotImplementedError(
            f"no calibrated Wav2Vec2 Conformer FP8 activation scales for {key!r}; "
            f"available: {sorted(table)}. Run calibrate_fp8_scales.py for this checkpoint."
        )
    scales = table[key]
    names = projection_names(layers)
    missing = set(names) - set(scales)
    if missing:
        raise ValueError(f"Wav2Vec2 Conformer FP8 scale table misses {sorted(missing)}")
    for name, value in scales.items():
        if not (isinstance(value, float) and np.isfinite(value) and value > 0):
            raise ValueError(f"Wav2Vec2 Conformer FP8 activation scale {name} must be a positive float")
    return {name: float(scales[name]) for name in names}


@dataclass
class QuantContext:
    """Routes the quantized projections of the graph through FP8 Q/DQ."""

    scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    def should_quantize(self, name: str | None) -> bool:
        return name is not None and name in self.scales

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
        weight_value = net.add_dequantize(constant, self._scale(net, weight_scale), dtype)
        input_scale = self._scale(net, self.scales[name])
        quantized = net.add_quantize(activation, input_scale, trt.DataType.FP8).get_output(0)
        restored = net.add_dequantize(quantized, input_scale, dtype).get_output(0)
        return net.add_matrix_multiply(
            restored,
            trt.MatrixOperation.NONE,
            weight_value.get_output(0),
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)

    def _scale(self, net, value: float):
        data = np.asarray([value], dtype=np.float32)
        self.keep_alive.append(data)
        return net.add_constant((1,), data).get_output(0)


def refuse_quantized_checkpoint(model_dir: Path) -> None:
    """FP8 self-quantization reads original weights; a quantized checkpoint is refused."""
    if (model_dir / "hf_quant_config.json").is_file():
        raise ValueError(f"{model_dir} is already quantized (hf_quant_config.json)")
    if "quantization_config" in json.loads((model_dir / "config.json").read_text("utf-8")):
        raise ValueError(f"{model_dir} is already quantized (quantization_config)")


def quant_context(config, weights, quantization: str, path: Path | None = None) -> QuantContext:
    """Pair the committed activation scales with this checkpoint."""
    if quantization != "fp8":
        raise NotImplementedError(f"wav2vec2_conformer supports quantization fp8 or none, not {quantization}")
    key = scale_key(config, weights)
    return QuantContext(load_activation_scales(key, config["num_hidden_layers"], path))
