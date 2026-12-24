# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the PaddleOCR-VL vision encoder.

No ModelOpt FP8 checkpoint of PaddleOCR-VL exists, so ``quantization="fp8"``
quantizes the original checkpoint while the vision engine is built, one projection
at a time. FP8 weights are never stored.

Recipe (W8A8, per-tensor scales): the q, k, v, attention output, fc1 and fc2
projections of every vision encoder layer. The patch embedding, the position
table, the norms, the attention matmuls, the 2 x 2 merger and the whole decoder
keep the FP16 build precision (FP8 decoder projections lost accuracy and gave no
speed, see the README). A projection whose calibrated scale is ``null`` (an input
more than 20 times the median of its kind) stays unquantized.

Weight scale ``max(amax(W) / 448, 2**-24)``; the activation scale is static,
calibrated once offline by ``calibrate_fp8_scales.py`` and read from
``fp8_activation_scales.json``. Users do not run calibration; a checkpoint without
scales raises. Each quantized projection becomes::

    activation -> Quantize -> Dequantize(fp16) -> MatMul (fp16 output) -> + bias
    FP8 weight -> Dequantize(fp16) ------------^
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
PREFIX = "visual.vision_model.encoder.layers"
# Hugging Face stems of the quantized projections in every vision encoder layer.
PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.out_proj",
    "mlp.fc1",
    "mlp.fc2",
)
IDENTITY_TENSOR = "visual.vision_model.post_layernorm.weight"


def projection_names(layers: int) -> list[str]:
    """Checkpoint names (without ``.weight``) of every projection the recipe quantizes."""
    return [f"{PREFIX}.{layer}.{stem}" for layer in range(layers) for stem in PROJECTIONS]


def scale_key(vision) -> str:
    """Key of one vision encoder config in the activation-scale file."""
    return (
        f"paddleocr_vl-vh{vision.hidden_size}-vl{vision.num_hidden_layers}"
        f"-vi{vision.intermediate_size}"
    )


def identity_head(norm) -> list[float]:
    """The first 8 values of the vision post-layernorm weight, which tell checkpoints apart."""
    values = np.asarray(norm, dtype=np.float32).reshape(-1)
    return [float(value) for value in values[:IDENTITY_VALUES]]


def load_activation_scales(vision, norm) -> dict[str, float | None]:
    """The committed FP8 activation scales of this checkpoint, or raise.

    Fine-tunes share the model config but not the activation ranges, so an entry also
    stores the first values of the vision post-layernorm weight of the calibrated
    checkpoint, and another checkpoint is refused.
    """
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(vision)
    entry = table.get(key)
    if entry is None or entry["identity_head"] != identity_head(norm):
        raise NotImplementedError(
            f"PaddleOCR-VL has no calibrated FP8 activation scales for this checkpoint ({key}); "
            f"calibrated configs: {sorted(table)}. Run calibrate_fp8_scales.py for it."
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
        raise ValueError("PaddleOCR-VL weight has a nonfinite value and cannot be quantized")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = (tensor / torch.tensor(scale, dtype=torch.float32)).clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy()
    return np.ascontiguousarray(packed), scale


@dataclass
class QuantContext:
    """Static FP8 activation scale of each quantized projection (checkpoint name)."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    def configure(self, options) -> None:
        """Keep per-layer names in the plan, so the FP8 kernels can be inspected."""
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

    def _scalar(self, net, value):
        array = np.asarray([value], dtype=np.float32)
        self.keep_alive.append(array)
        return net.add_constant((1,), array).get_output(0)

    def quantized(self, name) -> bool:
        return name in self.input_scales

    def project(self, net, x, weight, name):
        """``x @ weight.T`` as an FP8 GEMM with an FP16 result; ``x`` is FP16."""
        if x.dtype != trt.float16:
            raise ValueError("PaddleOCR-VL FP8 projections take FP16 activations")
        input_scale = self.input_scales[name]
        packed, weight_scale = quantize_fp8_weight(weight)
        # trt.Weights keep raw pointers: the bytes must outlive the build.
        self.keep_alive.append(packed)
        constant = net.add_constant(
            packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        ).get_output(0)
        w = net.add_dequantize(constant, self._scalar(net, weight_scale), trt.float16)
        a_scale = self._scalar(net, input_scale)
        q = net.add_quantize(x, a_scale, trt.DataType.FP8).get_output(0)
        a = net.add_dequantize(q, a_scale, trt.float16).get_output(0)
        return net.add_matrix_multiply(
            a, trt.MatrixOperation.NONE, w.get_output(0), trt.MatrixOperation.TRANSPOSE
        ).get_output(0)


def vision_quantization(vision, norm, quantization: str, precision: str) -> QuantContext:
    """The FP8 recipe for this checkpoint: one activation scale per quantized projection."""
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"PaddleOCR-VL quantization must be none or fp8, not {quantization!r}")
    if precision != "fp16":
        raise ValueError("PaddleOCR-VL FP8 quantization needs the fp16 build")
    scales = load_activation_scales(vision, norm)
    input_scales = {}
    for name in projection_names(vision.num_hidden_layers):
        if name not in scales:
            raise ValueError(f"PaddleOCR-VL activation scale file has no entry for {name}")
        scale = scales[name]
        if scale is None:
            continue
        if isinstance(scale, bool) or not (
            isinstance(scale, (int, float)) and np.isfinite(scale) and scale > 0
        ):
            raise ValueError(f"PaddleOCR-VL activation scale of {name} must be finite and positive")
        input_scales[name] = float(scale)
    return QuantContext(input_scales)
