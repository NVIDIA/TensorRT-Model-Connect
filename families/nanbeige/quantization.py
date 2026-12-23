# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the Nanbeige looped decoder.

The publisher's FP8 checkpoint (``Nanbeige/Nanbeige4.3-3B-FP8``) stores 128x128
block weight scales with dynamic per-token-group activations, which TensorRT
runs only as unfused weight-only FP8, so ``quantization="fp8"`` quantizes the
original BF16 checkpoint while the engine is built, one projection at a time.
FP8 weights are never stored.

Recipe (W8A8, per-tensor scales): the gate, up and down projections of every
physical decoder layer (70% of the decoder weights). The publisher quantizes
every decoder linear; with the attention projections (q, k, v, o) in FP8 as
well, the request is 1.05x faster but the KL divergence to the BF16 model
doubles (0.040 against 0.018), so they stay BF16 together with the embedding,
the language-model head and the norms. A loop pass reuses the FP8 weight of its
physical layer but has its own static activation scale
(``loop.L.layer.N.<stem>``), since the inputs of the passes differ. A scale
stored as ``null`` keeps that projection BF16 in that pass.

Weight scale ``max(amax(W) / 448, 2**-24)``; the activation scale is
``amax(input) / 448`` over calibration text, measured once offline by
``calibrate_scales.py`` and read from ``fp8_activation_scales.json``. Users do
not run calibration; a checkpoint without scales raises. Each quantized
projection becomes::

    activation -> Quantize -> Dequantize(bf16) -> MatMul (bf16 output)
    FP8 weight -> Dequantize(bf16) -------------^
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
_DUAL_GEMM_KNOB = "peep:match_dual_gemm"
# Hugging Face stem under ``model.layers.N.`` -> scale-file stem.
PROJECTIONS = (
    ("mlp.gate_proj", "w_gate"),
    ("mlp.up_proj", "w_up"),
    ("mlp.down_proj", "w_down"),
)
STEMS = dict(PROJECTIONS)


def scale_key(cfg) -> str:
    """Key of one decoder config in the activation-scale file."""
    return f"nanbeige-h{cfg.width}-l{cfg.layers}-x{cfg.num_loops}-i{cfg.intermediate}"


def scale_name(loop: int, layer: int, stem: str) -> str:
    """Scale-file name of one projection in one loop pass, e.g. ``loop.1.layer.3.w_up``."""
    return f"loop.{loop}.layer.{layer}.{stem}"


def _float32(values) -> np.ndarray:
    """Float32 copy of a BF16 array, also when it is stored as raw ``uint16`` bits."""
    array = np.asarray(values)
    if array.dtype == np.uint16:
        array = (array.astype(np.uint32) << 16).view(np.float32)
    return array.astype(np.float32)


def final_norm_head(norm) -> list[float]:
    """The first 8 values of the final norm weight (float32), which tell checkpoints apart."""
    return [float(value) for value in _float32(norm).reshape(-1)[:IDENTITY_VALUES]]


def load_activation_scales(cfg, norm) -> dict[str, float | None]:
    """The committed FP8 activation scales of this checkpoint, or raise.

    Fine-tunes share the decoder config but not the activation ranges, so an
    entry also stores the first values of the final norm weight of the
    calibrated checkpoint, and another checkpoint is refused.
    """
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(cfg)
    entry = table.get(key)
    if entry is None or entry["final_norm_head"] != final_norm_head(norm):
        raise NotImplementedError(
            f"Nanbeige has no calibrated FP8 activation scales for this checkpoint ({key}); "
            f"calibrated configs: {sorted(table)}. Run calibrate_scales.py for it."
        )
    return entry["scales"]


def quantize_fp8_weight(weight) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` ``[out, in]`` (BF16 bits or floats) and its per-tensor scale."""
    import torch

    tensor = torch.from_numpy(np.ascontiguousarray(_float32(weight)))
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    amax = float(tensor.abs().max())
    if not np.isfinite(amax):
        raise ValueError("Nanbeige weight has a nonfinite value and cannot be quantized")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = (tensor / torch.tensor(scale, dtype=torch.float32)).clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy()
    return np.ascontiguousarray(packed), scale


@dataclass
class QuantContext:
    """Static FP8 activation scale of each quantized projection pass (``loop.L.layer.N.w_q``)."""

    input_scales: dict[str, float]
    num_loops: int = 1
    keep_alive: list = field(default_factory=list)
    _weights: dict = field(default_factory=dict)

    def configure(self, config) -> None:
        """Build at optimization level 3, keep layer names, turn the fused gate/up kernel off.

        Level 3 makes the FP8 decode step about 1.06x faster than level 1 with
        the same logits (BF16 builds gain nothing and keep level 1). TensorRT
        11.1 fails to compile the fused gate/up (dual GEMM) kernel whose output
        feeds an FP8 Quantize in other families; the route is set only when
        this TensorRT build lists the knob.
        """
        config.builder_optimization_level = 3
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if _DUAL_GEMM_KNOB in getattr(config, "all_build_routes", ""):
            config.build_route = f"-{_DUAL_GEMM_KNOB}=off"

    def quantized(self, name: str) -> bool:
        return name in self.input_scales

    def every_pass_quantized(self, layer: int, stem: str) -> bool:
        """True when no loop pass of this physical projection needs its BF16 weight."""
        return all(self.quantized(scale_name(loop, layer, stem)) for loop in range(self.num_loops))

    def _scalar(self, net, value):
        array = np.asarray([value], dtype=np.float32)
        self.keep_alive.append(array)
        return net.add_constant((1,), array).get_output(0)

    def _weight(self, net, weight, physical: str, dtype):
        """FP8 constant -> Dequantize of a physical weight, made once and shared by the passes."""
        if physical not in self._weights:
            packed, weight_scale = quantize_fp8_weight(weight)
            # trt.Weights keep raw pointers: the bytes must outlive the build.
            self.keep_alive.append(packed)
            constant = net.add_constant(
                packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
            ).get_output(0)
            self._weights[physical] = net.add_dequantize(
                constant, self._scalar(net, weight_scale), dtype
            ).get_output(0)
        return self._weights[physical]

    def linear(self, net, x, weight, physical: str, name: str):
        """``x @ weight.T`` as an FP8 GEMM whose Dequantize writes the dtype of ``x``."""
        w = self._weight(net, weight, physical, x.dtype)
        a_scale = self._scalar(net, self.input_scales[name])
        q = net.add_quantize(x, a_scale, trt.DataType.FP8).get_output(0)
        a = net.add_dequantize(q, a_scale, x.dtype).get_output(0)
        return net.add_matrix_multiply(
            a, trt.MatrixOperation.NONE, w, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)


def decoder_quantization(cfg, norm, quantization: str) -> QuantContext:
    """The FP8 recipe for this checkpoint: one activation scale per quantized projection pass."""
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"Nanbeige quantization must be none or fp8, not {quantization!r}")
    scales = load_activation_scales(cfg, norm)
    input_scales = {}
    for loop in range(cfg.num_loops):
        for layer in range(cfg.layers):
            for _, stem in PROJECTIONS:
                name = scale_name(loop, layer, stem)
                if name not in scales:
                    raise ValueError(f"Nanbeige activation scale file has no entry for {name}")
                scale = scales[name]
                if scale is None:
                    continue
                if isinstance(scale, bool) or not (
                    isinstance(scale, (int, float)) and np.isfinite(scale) and scale > 0
                ):
                    raise ValueError(
                        f"Nanbeige activation scale of {name} must be finite and positive"
                    )
                input_scales[name] = float(scale)
    return QuantContext(input_scales, cfg.num_loops)
