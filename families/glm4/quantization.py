# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the GLM4 decoder projections.

No ModelOpt FP8 or NVFP4 checkpoint of the supported GLM4 checkpoints exists, so
``quantization="fp8"`` quantizes the original BF16 weights while the engine is built,
one projection at a time. FP8 weights are never stored.

Recipe (W8A8, per-tensor scales): the q, k, v, o, packed gate/up and down projections
of every decoder layer, FP8 weights with one scale ``max(amax(W) / 448, 2**-24)``. The
token embedding, the language-model head and the norms keep BF16. The activation scale
is static: the largest absolute projection input over real prompts divided by 448,
measured once offline by ``calibrate_scales.py`` and stored in
``fp8_activation_scales.json``. Users do not run calibration; a checkpoint without
scales raises. A projection whose scale is ``null`` (an input more than 20 times the
median of its kind) stays BF16. Each quantized projection becomes::

    activation -> Quantize -> Dequantize(bf16) -> MatMul (bf16 output)
    FP8 weight -> Dequantize(bf16) --------------^
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .weights import BF16

FP8_E4M3_MAX = 448.0
# Smallest weight scale: an all-zero or near-zero weight never gets scale 0.
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
QUANTIZATIONS = ("fp8",)
IDENTITY_VALUES = 8
# Hugging Face stem under ``model.layers.N.`` -> scale-file stem.
PROJECTIONS = (
    ("self_attn.q_proj", "q_proj"),
    ("self_attn.k_proj", "k_proj"),
    ("self_attn.v_proj", "v_proj"),
    ("self_attn.o_proj", "o_proj"),
    ("mlp.gate_up_proj", "gate_up_proj"),
    ("mlp.down_proj", "down_proj"),
)
STEMS = dict(PROJECTIONS)


def scale_key(config) -> str:
    """Key of one decoder config in the activation-scale file."""
    return f"glm4-h{config.hidden_size}-l{config.num_hidden_layers}-i{config.intermediate_size}"


def final_norm_head(norm) -> list[float]:
    """The first 8 values of the final norm weight (float32), which tell checkpoints apart."""
    values = np.asarray(norm, dtype=np.float32).reshape(-1)
    return [float(value) for value in values[:IDENTITY_VALUES]]


def load_activation_scales(config, norm) -> dict[str, float | None]:
    """The committed activation scales of this checkpoint, or raise.

    Fine-tunes (GLM-4-32B-0414 and GLM-Z1-32B-0414) share the decoder config but
    not the activation ranges, so an entry also stores the first values of the
    final norm weight of the calibrated checkpoint, and another checkpoint is refused.
    """
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(config)
    entry = table.get(key)
    if entry is None or entry["final_norm_head"] != final_norm_head(norm):
        raise NotImplementedError(
            f"GLM4 has no calibrated activation scales for this checkpoint ({key}); "
            f"calibrated configs: {sorted(table)}. Run calibrate_scales.py for it."
        )
    return entry["scales"]


def _as_float_tensor(weight):
    """``weight`` (BF16, FP16 or FP32) as an FP32 torch tensor, on the GPU when there is one."""
    import torch

    array = np.ascontiguousarray(weight)
    if array.dtype == BF16:
        # Widen BF16 exactly: its bits are the high half of the FP32 word.
        tensor = (torch.from_numpy(array.view(np.uint16)).to(torch.int32) << 16).view(torch.float32)
    else:
        tensor = torch.from_numpy(array.astype(np.float32, copy=False))
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    return tensor


def quantize_fp8_weight(weight) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` ``[out, in]`` and its per-tensor scale."""
    import torch

    tensor = _as_float_tensor(weight)
    amax = float(tensor.abs().max())
    if not np.isfinite(amax):
        raise ValueError("GLM4 weight has a nonfinite value and cannot be quantized")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = (tensor / torch.tensor(scale, dtype=torch.float32, device=tensor.device)).clamp_(
        -FP8_E4M3_MAX, FP8_E4M3_MAX
    )
    packed = scaled.to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy()
    return np.ascontiguousarray(packed), scale


@dataclass
class QuantContext:
    """Static FP8 input scale (amax / 448) of each quantized projection (``layer.N.q_proj``)."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    def configure(self, builder_config) -> None:
        """Keep per-layer names in the plan to check the FP8 kernels."""
        import tensorrt as trt

        builder_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

    def quantized(self, name: str | None) -> bool:
        return name is not None and name in self.input_scales

    def _scalar(self, network, value: float):
        array = np.asarray([value], dtype=np.float32)
        self.keep_alive.append(array)
        return network.add_constant((1,), array).get_output(0)

    def _fp8_constant(self, network, packed: np.ndarray):
        import tensorrt as trt

        # trt.Weights keep raw pointers: the bytes must outlive the build.
        self.keep_alive.append(packed)
        weights = trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
        return network.add_constant(packed.shape, weights).get_output(0)

    def project(self, network, x, weight: np.ndarray, name: str):
        """``x @ weight.T`` for ``x`` ``[rows, in]`` as an FP8 GEMM in ``x.dtype``."""
        import tensorrt as trt

        packed, weight_scale = quantize_fp8_weight(weight)
        w = network.add_dequantize(
            self._fp8_constant(network, packed), self._scalar(network, weight_scale), x.dtype
        ).get_output(0)
        scale = self._scalar(network, self.input_scales[name])
        q = network.add_quantize(x, scale, trt.DataType.FP8).get_output(0)
        a = network.add_dequantize(q, scale, x.dtype).get_output(0)
        return network.add_matrix_multiply(
            a, trt.MatrixOperation.NONE, w, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)


def build_quantization(config, norm, quantization: str) -> QuantContext:
    """The FP8 recipe for this checkpoint: one activation scale per quantized projection."""
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"GLM4 quantization must be none or fp8, not {quantization!r}")
    scales = load_activation_scales(config, norm)
    input_scales = {}
    for layer in range(config.num_hidden_layers):
        for _, stem in PROJECTIONS:
            name = f"layer.{layer}.{stem}"
            if name not in scales:
                raise ValueError(f"GLM4 activation scale file has no entry for {name}")
            scale = scales[name]
            if scale is None:
                continue
            if isinstance(scale, bool) or not (
                isinstance(scale, (int, float)) and np.isfinite(scale) and scale > 0
            ):
                raise ValueError(f"GLM4 activation scale of {name} must be finite and positive")
            input_scales[name] = float(scale)
    return QuantContext(input_scales)
