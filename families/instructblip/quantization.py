# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the InstructBLIP Flan-T5 language model.

No ModelOpt FP8 or NVFP4 checkpoint of InstructBLIP exists, so
``quantization="fp8"`` quantizes the original checkpoint while the engines are
built, one projection at a time. FP8 weights are never stored.

Recipe (the ModelOpt VLM recipe: language model only, W8A8 with per-tensor
scales): the projections listed in ``PROJECTIONS`` of every T5 encoder and
decoder block. The attention output projections, the vision transformer, the
Q-Former, the language projection, the embeddings, the head and the norms keep
the work precision. A projection whose calibrated scale is ``null`` (an input
more than 20 times the median of its kind) stays unquantized.

Weight scale ``max(amax(W) / 448, 2**-24)``; the activation scale is static,
calibrated once offline with ModelOpt ``FP8_DEFAULT_CFG`` (max) by
``calibrate_scales.py`` and read from ``fp8_activation_scales.json``. Users do
not run calibration; a checkpoint without scales raises. Each quantized
projection becomes::

    activation -> Quantize -> Dequantize(bf16) -> MatMul (bf16 output)
    FP8 weight -> Dequantize(bf16) -------------^

bf16, not fp16, because FP8 GEMM outputs of the T5 feed-forward can exceed the
fp16 range.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

import ml_dtypes
import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
# Smallest weight scale: an all-zero or near-zero weight never gets scale 0.
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
QUANTIZATIONS = ("fp8",)
IDENTITY_VALUES = 8
PREFIX = "language_model."
# The first values of this tensor tell checkpoints of the same config apart.
IDENTITY_TENSOR = PREFIX + "encoder.block.0.layer.1.DenseReluDense.wi_0.weight"
# Scale-file stem -> Hugging Face module under ``language_model.``; N is the block.
PROJECTIONS = {
    "encoder.q": "encoder.block.{}.layer.0.SelfAttention.q",
    "encoder.k": "encoder.block.{}.layer.0.SelfAttention.k",
    "encoder.v": "encoder.block.{}.layer.0.SelfAttention.v",
    "encoder.wi_0": "encoder.block.{}.layer.1.DenseReluDense.wi_0",
    "encoder.wi_1": "encoder.block.{}.layer.1.DenseReluDense.wi_1",
    "encoder.wo": "encoder.block.{}.layer.1.DenseReluDense.wo",
    "decoder.q": "decoder.block.{}.layer.0.SelfAttention.q",
    "decoder.k": "decoder.block.{}.layer.0.SelfAttention.k",
    "decoder.v": "decoder.block.{}.layer.0.SelfAttention.v",
    "cross.q": "decoder.block.{}.layer.1.EncDecAttention.q",
    "cross.k": "decoder.block.{}.layer.1.EncDecAttention.k",
    "cross.v": "decoder.block.{}.layer.1.EncDecAttention.v",
    "decoder.wi_0": "decoder.block.{}.layer.2.DenseReluDense.wi_0",
    "decoder.wi_1": "decoder.block.{}.layer.2.DenseReluDense.wi_1",
    "decoder.wo": "decoder.block.{}.layer.2.DenseReluDense.wo",
}


def scale_key(text_config: dict) -> str:
    """Key of one Flan-T5 language-model config in the activation-scale file."""
    return (
        f"instructblip-t5-d{text_config['d_model']}-l{text_config['num_layers']}"
        f"-f{text_config['d_ff']}"
    )


def scale_name(stem: str, block: int) -> str:
    """``<stem>.<block>``, the scale-file name of one projection."""
    return f"{stem}.{block}"


def module_names(text_config: dict) -> dict[str, str]:
    """Scale-file name -> full checkpoint module name, for every projection in the recipe."""
    names = {}
    for stem, module in PROJECTIONS.items():
        blocks = text_config[
            "num_decoder_layers" if not stem.startswith("encoder") else "num_layers"
        ]
        for block in range(blocks):
            names[scale_name(stem, block)] = PREFIX + module.format(block)
    return names


def identity(tensor) -> list[float]:
    """The first 8 values (float32) of ``IDENTITY_TENSOR``, which tell checkpoints apart."""
    values = np.asarray(tensor, dtype=np.float32).reshape(-1)
    return [float(value) for value in values[:IDENTITY_VALUES]]


def load_activation_scales(text_config: dict, tensor, path: Path | None = None) -> dict:
    """The committed FP8 activation scales of this checkpoint, or raise.

    Fine-tunes share the language-model config but not the activation ranges, so
    an entry also stores the first values of ``IDENTITY_TENSOR`` of the calibrated
    checkpoint, and another checkpoint is refused.
    """
    path = path or Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(text_config)
    entry = table.get(key)
    if entry is None or entry["identity"] != identity(tensor):
        raise NotImplementedError(
            f"InstructBLIP has no calibrated FP8 activation scales for this checkpoint ({key}); "
            f"calibrated configs: {sorted(table)}. Run calibrate_scales.py for it."
        )
    return entry["scales"]


def quantize_fp8_weight(weight) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` ``[out, in]`` and its per-tensor scale."""
    weight = np.asarray(weight, dtype=np.float32)
    amax = float(np.abs(weight).max())
    if not np.isfinite(amax):
        raise ValueError("InstructBLIP weight has a nonfinite value and cannot be quantized")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = np.clip(weight / np.float32(scale), -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    return np.ascontiguousarray(packed), scale


@dataclass
class QuantContext:
    """Static FP8 activation scale of each quantized projection (full module name)."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    def configure(self, options) -> None:
        """Keep per-layer names in the plan, so the FP8 kernels can be inspected."""
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

    def _scalar(self, net, value):
        array = np.asarray([value], dtype=np.float32)
        self.keep_alive.append(array)
        return net.add_constant((1,), trt.Weights(array)).get_output(0)

    def project(self, net, x, weight, name, dtype):
        """``x @ weight.T`` as an FP8 GEMM with ``dtype`` (bf16) output."""
        packed, weight_scale = quantize_fp8_weight(weight)
        # trt.Weights keep raw pointers: the bytes must outlive the build.
        self.keep_alive.append(packed)
        constant = net.add_constant(
            packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        w = net.add_dequantize(constant, self._scalar(net, weight_scale), dtype).get_output(0)
        a_scale = self._scalar(net, self.input_scales[name])
        if x.dtype != trt.float32:
            x = net.add_cast(x, trt.float32).get_output(0)
        q = net.add_quantize(x, a_scale, trt.DataType.FP8).get_output(0)
        a = net.add_dequantize(q, a_scale, dtype).get_output(0)
        return net.add_matrix_multiply(
            a, trt.MatrixOperation.NONE, w, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)

    def matmul(self, name, weight, dtype):
        """The FP8 matmul of module ``name`` (``(network, input) -> output``), or None."""
        if name not in self.input_scales:
            return None
        if dtype != trt.bfloat16:
            raise ValueError("InstructBLIP FP8 builds the language model in bf16")
        return lambda net, x: self.project(net, x, weight, name, dtype)


def language_quantization(config: dict, weights: dict, quantization: str) -> QuantContext:
    """The FP8 recipe for this checkpoint: one activation scale per quantized projection."""
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"InstructBLIP quantization must be none or fp8, not {quantization!r}")
    if config.get("quantization_config") or config["text_config"].get("quantization_config"):
        raise ValueError(
            "InstructBLIP FP8 quantizes the original checkpoint; this checkpoint is already quantized"
        )
    text = config["text_config"]
    scales = load_activation_scales(text, weights[IDENTITY_TENSOR])
    input_scales = {}
    for name, module in module_names(text).items():
        if name not in scales:
            raise ValueError(f"InstructBLIP activation scale file has no entry for {name}")
        scale = scales[name]
        if scale is None:
            continue
        if isinstance(scale, bool) or not (
            isinstance(scale, (int, float)) and np.isfinite(scale) and scale > 0
        ):
            raise ValueError(f"InstructBLIP activation scale of {name} must be finite and positive")
        input_scales[module] = float(scale)
    return QuantContext(input_scales)
