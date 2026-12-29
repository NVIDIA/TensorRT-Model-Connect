# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 self-quantization of the Emu3 causal text decoder.

No ModelOpt FP8 or NVFP4 checkpoint of Emu3-Chat exists, so
``quantization="fp8"`` quantizes the original checkpoint while the text engine
is built, one projection at a time. FP8 weights are never stored.

Recipe (W8A8, per-tensor scales): the gate, up and down projections of every
text decoder layer. The q, k and v projections stay bf16 (in FP8 they doubled
the KL divergence for 7% of the text step), and so does the attention output
projection (TensorRT 11.5 cannot build an FP8 Quantize right after its
attention layer). The VQ image encoder, the token embedding, the
language-model head and the norms keep the build precision. A projection whose
calibrated scale is ``null`` (an input more than 20 times the median of its
kind) stays unquantized.

Weight scale ``max(amax(W) / 448, 2**-24)``; the activation scale is static,
calibrated once offline over image and text requests by ``calibrate_scales.py``
and read from ``fp8_activation_scales.json``. Users do not run calibration; a
checkpoint without scales raises. Each quantized projection becomes::

    activation -> Quantize -> Dequantize(bf16) -> MatMul (bf16 output)
    FP8 weight -> Dequantize(bf16) --------------^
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
# Hugging Face stem under ``model.text_model.layers.N.`` -> scale-file stem.
PROJECTIONS = (
    ("mlp.gate_proj", "w_gate"),
    ("mlp.up_proj", "w_up"),
    ("mlp.down_proj", "w_down"),
)
STEMS = dict(PROJECTIONS)


def scale_key(config) -> str:
    """Key of one text decoder config in the activation-scale file."""
    c = config["text_config"]
    return f"emu3-h{c['hidden_size']}-l{c['num_hidden_layers']}-i{c['intermediate_size']}"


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
            f"Emu3 has no calibrated FP8 activation scales for this checkpoint ({key}); "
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
        raise ValueError("Emu3 weight has a nonfinite value and cannot be quantized")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = (tensor / torch.tensor(scale, dtype=torch.float32)).clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy()
    return np.ascontiguousarray(packed), scale


@dataclass
class QuantContext:
    """Static FP8 activation scale of each quantized projection (``layer.N.w_gate``)."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    def configure(self, options) -> None:
        """Keep per-layer names in the plan to check the FP8 kernels."""
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

    def quantized(self, name) -> bool:
        return name in self.input_scales

    def _scalar(self, net, value):
        array = np.asarray([value], dtype=np.float32)
        self.keep_alive.append(array)
        return net.add_constant((1,), array).get_output(0)

    def project(self, net, x, weight, name):
        """``x @ weight.T`` for ``x`` ``[1, rows, in]`` as an FP8 GEMM in ``x.dtype``."""
        _, rows, width = x.shape
        flat = net.add_shuffle(x)
        flat.reshape_dims = (rows, width)
        packed, weight_scale = quantize_fp8_weight(weight)
        # trt.Weights keep raw pointers: the bytes must outlive the build.
        self.keep_alive.append(packed)
        constant = net.add_constant(
            packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        w = net.add_dequantize(constant, self._scalar(net, weight_scale), x.dtype)
        scale = self._scalar(net, self.input_scales[name])
        q = net.add_quantize(flat.get_output(0), scale, trt.DataType.FP8).get_output(0)
        a = net.add_dequantize(q, scale, x.dtype)
        value = net.add_matrix_multiply(
            a.get_output(0),
            trt.MatrixOperation.NONE,
            w.get_output(0),
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)
        out = net.add_shuffle(value)
        out.reshape_dims = (1, rows, weight.shape[0])
        return out.get_output(0)


def text_quantization(config, norm, quantization: str) -> QuantContext:
    """The FP8 recipe for this checkpoint: one activation scale per quantized projection."""
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"Emu3 quantization must be none or fp8, not {quantization!r}")
    scales = load_activation_scales(config, norm)
    input_scales = {}
    for layer in range(config["text_config"]["num_hidden_layers"]):
        for _, stem in PROJECTIONS:
            name = f"layer.{layer}.{stem}"
            if name not in scales:
                raise ValueError(f"Emu3 activation scale file has no entry for {name}")
            scale = scales[name]
            if scale is None:
                continue
            if isinstance(scale, bool) or not (
                isinstance(scale, (int, float)) and np.isfinite(scale) and scale > 0
            ):
                raise ValueError(f"Emu3 activation scale of {name} must be finite and positive")
            input_scales[name] = float(scale)
    return QuantContext(input_scales)
