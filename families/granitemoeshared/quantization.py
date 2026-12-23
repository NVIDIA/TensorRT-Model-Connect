# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the GraniteMoEShared decoder.

No FP8 or NVFP4 checkpoint of moe-7b-1b-active-shared-experts exists, so
``quantization="fp8"`` quantizes the original checkpoint while the engine is
built, one projection at a time. FP8 weights are never stored.

Recipe (W8A8, per-tensor scales): the packed gate/up (``expert_in``) and down
(``expert_out``) weights of all routed experts in every layer. The packed
weight of a layer has one scale ``amax / 448`` and its input one static scale.
A product whose calibrated scale is ``null`` (an input more than 20 times the
median of its kind) keeps the build precision. The router, the embedding (also
the tied output head), the norms and the attention core keep their build
precision. Weight scales have a ``2**-24`` floor.

The input scales are calibrated once offline by ``calibrate_scales.py``
(``max(abs(input)) / 448`` over real text, the ModelOpt ``FP8_DEFAULT_CFG`` max
statistic; for the experts over the tokens routed to them) and read from
``fp8_activation_scales.json``. Users do not run calibration; a checkpoint
without scales raises. Each quantized product becomes::

    activation -> Quantize -> Dequantize(bf16) -> MatMul (bf16) -> float32
    FP8 weight -> Dequantize(bf16) -------------^

like the BF16 weight GEMMs of the unquantized products.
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
# Builder weight stem under ``layer.N.`` -> scale-file stem, for every product the
# calibration covers.
PROJECTIONS = (
    ("q_proj", "w_q"),
    ("k_proj", "w_k"),
    ("v_proj", "w_v"),
    ("o_proj", "w_o"),
    ("expert_in", "w_expert_in"),
    ("expert_out", "w_expert_out"),
    ("shared_in", "w_shared_in"),
    ("shared_out", "w_shared_out"),
)
STEMS = dict(PROJECTIONS)
# Scale-file stems of the products the FP8 recipe quantizes.
RECIPE = ("w_expert_in", "w_expert_out")


def quantized_name(key: str) -> str | None:
    """Builder weight key ``layer.N.expert_in`` -> scale-file name ``layer.N.w_expert_in``.

    None for a weight outside the calibrated products.
    """
    prefix, _, stem = key.rpartition(".")
    return f"{prefix}.{STEMS[stem]}" if prefix and stem in STEMS else None


def scale_key(cfg) -> str:
    """Key of one decoder config in the activation-scale file."""
    return (
        f"granitemoeshared-h{cfg.hidden_size}-l{cfg.num_hidden_layers}"
        f"-e{cfg.num_local_experts}-i{cfg.intermediate_size}-s{cfg.shared_intermediate_size}"
    )


def final_norm_head(norm) -> list[float]:
    """The first 8 values of the final norm weight (float32), which tell checkpoints apart."""
    values = np.asarray(norm, dtype=np.float32).reshape(-1)
    return [float(value) for value in values[:IDENTITY_VALUES]]


def load_activation_scales(cfg, norm) -> dict[str, float | None]:
    """The committed FP8 activation scales of this checkpoint, or raise."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(cfg)
    entry = table.get(key)
    if entry is None or entry["final_norm_head"] != final_norm_head(norm):
        raise NotImplementedError(
            f"GraniteMoEShared has no calibrated FP8 activation scales for this checkpoint "
            f"({key}); calibrated configs: {sorted(table)}. Run calibrate_scales.py for it."
        )
    return entry["scales"]


def quantize_fp8_weight(weight) -> tuple[np.ndarray, float]:
    """Raw e4m3 bytes of ``weight`` and its per-tensor scale."""
    import torch

    tensor = torch.as_tensor(np.ascontiguousarray(weight).astype(np.float32))
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    amax = float(tensor.abs().max())
    if not np.isfinite(amax):
        raise ValueError("GraniteMoEShared weight has a nonfinite value and cannot be quantized")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    scaled = (tensor / scale).clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    packed = scaled.to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy()
    return np.ascontiguousarray(packed), scale


@dataclass
class QuantContext:
    """Static FP8 activation scale of each quantized product (``layer.N.w_expert_in``)."""

    input_scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    def configure(self, config) -> None:
        """Keep layer names in the plan and turn the fused gate/up kernel off when listed."""
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if _DUAL_GEMM_KNOB in getattr(config, "all_build_routes", ""):
            config.build_route = f"-{_DUAL_GEMM_KNOB}=off"

    def quantized(self, name) -> bool:
        return name in self.input_scales

    def _constant(self, network, array, dtype=None):
        array = np.ascontiguousarray(array)
        self.keep_alive.append(array)
        if dtype is None:
            return network.add_constant(array.shape, trt.Weights(array)).get_output(0)
        return network.add_constant(
            array.shape, trt.Weights(dtype, array.ctypes.data, array.size)
        ).get_output(0)

    def matmul(self, graph, x, weight, name):
        """``x @ weight.T`` over the last two axes as an FP8 GEMM, float32 result."""
        network = graph.net
        packed, weight_scale = quantize_fp8_weight(weight)
        scale = self._constant(network, np.asarray([weight_scale], np.float32))
        constant = self._constant(network, packed, trt.DataType.FP8)
        w = network.add_dequantize(constant, scale, trt.bfloat16).get_output(0)
        if len(x.shape) > weight.ndim:
            w = graph.reshape(w, (1,) * (len(x.shape) - weight.ndim) + tuple(weight.shape))
        a_scale = self._constant(network, np.asarray([self.input_scales[name]], np.float32))
        q = network.add_quantize(x, a_scale, trt.DataType.FP8).get_output(0)
        a = network.add_dequantize(q, a_scale, trt.bfloat16).get_output(0)
        product = network.add_matrix_multiply(
            a, trt.MatrixOperation.NONE, w, trt.MatrixOperation.TRANSPOSE
        )
        return graph.cast(product.get_output(0), trt.float32)


def decoder_quantization(cfg, norm, quantization: str, recipe=RECIPE) -> QuantContext:
    """The FP8 recipe for this checkpoint: one activation scale per quantized product."""
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"GraniteMoEShared quantization must be none or fp8, not {quantization!r}")
    scales = load_activation_scales(cfg, norm)
    input_scales = {}
    for layer in range(cfg.num_hidden_layers):
        for stem in recipe:
            name = f"layer.{layer}.{stem}"
            if name not in scales:
                raise ValueError(f"GraniteMoEShared activation scale file has no entry for {name}")
            scale = scales[name]
            if scale is None:
                continue
            if isinstance(scale, bool) or not (
                isinstance(scale, (int, float)) and np.isfinite(scale) and scale > 0
            ):
                raise ValueError(
                    f"GraniteMoEShared activation scale of {name} must be finite and positive"
                )
            input_scales[name] = float(scale)
    return QuantContext(input_scales)
