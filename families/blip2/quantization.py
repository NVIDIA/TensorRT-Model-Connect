# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the BLIP-2 OPT language model.

No ModelOpt FP8 or NVFP4 checkpoint of BLIP-2 exists, so ``quantization="fp8"``
quantizes the original checkpoint while the decoder engine is built, one
projection at a time. FP8 weights are never stored.

Recipe (the ModelOpt VLM recipe, language model only, W8A8 with per-tensor
scales, narrowed by measurement): the attention output, ``fc1`` and ``fc2``
projections of every OPT decoder layer. The q, k and v projections stay fp16:
quantizing them raised the KL divergence to the FP32 model about 8 times (their
shared input, the attention layer-norm output, has a few channels near 50 while
most values stay below 1). The ViT, the Q-Former, the language projection, the
token and position embeddings, the tied head and the layer norms keep the work
precision as well. A projection whose calibrated scale is ``null`` (an input
more than 20 times the median of its kind) stays unquantized.

Weight scale ``max(amax(W) / 448, 2**-24)``; the activation scale is static,
calibrated once offline with ModelOpt ``FP8_DEFAULT_CFG`` (max) by
``calibrate_scales.py`` and read from ``fp8_activation_scales.json``. Users do
not run calibration; a checkpoint without scales raises. Each quantized
projection becomes::

    activation -> Quantize -> Dequantize(fp16) -> MatMul (fp16 output)
    FP8 weight -> Dequantize(fp16) -------------^

like the fp16 GEMMs of the unquantized projections, so the bias and the ReLU
stay in the GEMM epilogue.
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
DECODER = "language_model.model.decoder"
# The first values of this tensor tell checkpoints of the same config apart.
IDENTITY_TENSOR = DECODER + ".layers.0.fc1.bias"
# Hugging Face stem under ``language_model.model.decoder.layers.N.`` -> scale-file stem.
PROJECTIONS = (
    ("self_attn.out_proj", "out_proj"),
    ("fc1", "fc1"),
    ("fc2", "fc2"),
)
STEMS = dict(PROJECTIONS)


def scale_key(text_config: dict) -> str:
    """Key of one OPT language-model config in the activation-scale file."""
    return (
        f"blip2-opt-h{text_config['hidden_size']}-l{text_config['num_hidden_layers']}"
        f"-i{text_config['ffn_dim']}"
    )


def identity(tensor) -> list[float]:
    """The first 8 values (float32) of ``IDENTITY_TENSOR``, which tell checkpoints apart."""
    values = np.asarray(tensor, dtype=np.float32).reshape(-1)
    return [float(value) for value in values[:IDENTITY_VALUES]]


def load_activation_scales(text_config: dict, tensor) -> dict[str, float | None]:
    """The committed FP8 activation scales of this checkpoint, or raise.

    Fine-tunes share the language-model config but not the activation ranges, so
    an entry also stores the first values of ``IDENTITY_TENSOR`` of the calibrated
    checkpoint, and another checkpoint is refused.
    """
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(text_config)
    entry = table.get(key)
    if entry is None or entry["identity"] != identity(tensor):
        raise NotImplementedError(
            f"BLIP-2 has no calibrated FP8 activation scales for this checkpoint ({key}); "
            f"calibrated configs: {sorted(table)}. Run calibrate_scales.py for it."
        )
    return entry["scales"]


def quantize_fp8_weight(weight) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` ``[out, in]`` and its per-tensor scale."""
    weight = np.asarray(weight, dtype=np.float32)
    amax = float(np.abs(weight).max())
    if not np.isfinite(amax):
        raise ValueError("BLIP-2 weight has a nonfinite value and cannot be quantized")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = np.clip(weight / np.float32(scale), -FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    return np.ascontiguousarray(packed), scale


@dataclass
class QuantContext:
    """Static FP8 activation scale of each quantized projection (``layer.N.q_proj``)."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    def configure(self, options) -> None:
        """Keep per-layer names in the plan, so the FP8 kernels can be inspected."""
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

    def _scalar(self, net, value, dtype):
        array = np.asarray([value], dtype=np.float16 if dtype == trt.float16 else np.float32)
        self.keep_alive.append(array)
        return net.add_constant((1,), trt.Weights(array)).get_output(0)

    def project(self, net, x, weight, name):
        """``x @ weight.T`` as an FP8 GEMM in the type of ``x``."""
        dtype = x.dtype
        if dtype not in (trt.float16, trt.float32):
            raise ValueError(f"BLIP-2 FP8 needs fp16 or fp32 activations, got {dtype}")
        input_scale = self.input_scales[name]
        packed, weight_scale = quantize_fp8_weight(weight)
        # trt.Weights keep raw pointers: the bytes must outlive the build.
        self.keep_alive.append(packed)
        constant = net.add_constant(
            packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        w = net.add_dequantize(constant, self._scalar(net, weight_scale, dtype), dtype)
        a_scale = self._scalar(net, input_scale, dtype)
        q = net.add_quantize(x, a_scale, trt.DataType.FP8).get_output(0)
        a = net.add_dequantize(q, a_scale, dtype).get_output(0)
        return net.add_matrix_multiply(
            a, trt.MatrixOperation.NONE, w.get_output(0), trt.MatrixOperation.TRANSPOSE
        ).get_output(0)

    def matmul(self, name, weight):
        """The FP8 matmul of ``name`` (``(network, input) -> output``), or None."""
        if name not in self.input_scales:
            return None
        return lambda net, x: self.project(net, x, weight, name)


def decoder_quantization(config: dict, weights: dict, quantization: str) -> QuantContext:
    """The FP8 recipe for this checkpoint: one activation scale per quantized projection."""
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"BLIP-2 quantization must be none or fp8, not {quantization!r}")
    if config.get("quantization_config") or config["text_config"].get("quantization_config"):
        raise ValueError(
            "BLIP-2 FP8 quantizes the original checkpoint; this checkpoint is already quantized"
        )
    text = config["text_config"]
    scales = load_activation_scales(text, weights[IDENTITY_TENSOR])
    input_scales = {}
    for layer in range(text["num_hidden_layers"]):
        for _, stem in PROJECTIONS:
            name = f"layer.{layer}.{stem}"
            if name not in scales:
                raise ValueError(f"BLIP-2 activation scale file has no entry for {name}")
            scale = scales[name]
            if scale is None:
                continue
            if isinstance(scale, bool) or not (
                isinstance(scale, (int, float)) and np.isfinite(scale) and scale > 0
            ):
                raise ValueError(f"BLIP-2 activation scale of {name} must be finite and positive")
            input_scales[name] = float(scale)
    return QuantContext(input_scales)
