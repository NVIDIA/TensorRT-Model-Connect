# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 self-quantization of the routed experts of the Ling 3.0 hybrid decoder.

``quantization="fp8"`` quantizes the routed experts of the original BF16 checkpoint while
the engines are built, one layer at a time. inclusionAI's ``Ling-3.0-tiny-fp8`` checkpoint
stores 128x128 block weight scales with dynamic activations, which TensorRT cannot run as an
FP8 GEMM, so it is not used. FP8 weights are never stored in the repository or on the Hub.

Recipe (W8A8, static per-tensor scales)
    Quantized: the routed experts of every MoE layer, the stacked gate/up projection and the
    down projection. They hold about 88 % of the weights.
    Not quantized: the KDA and MLA attention projections, the shared experts, the dense MLP
    of layer 0, the router, the embedding, ``lm_head``, the norms and the KDA convolutions
    and state. The publisher checkpoint also quantizes the KDA projections, the MLA output
    projection, the shared experts and the dense MLP; with per-tensor scales each of these
    groups alone costs about as much accuracy as all routed experts, for little speed.
    A projection whose calibrated scale is ``null`` (input above ``OUTLIER_RATIO`` x the
    median of its kind) stays fp32.

Scales
    One weight scale per layer and projection, shared by all experts:
    ``max(amax(W) / 448, 2**-24)`` (per-expert weight scales measured no better). The
    activation scale of each expert input is ``amax / 448`` with ``amax`` the largest input
    any expert of the layer saw over real prompts; it was calibrated once offline with
    ``calibrate_fp8_scales.py`` and is read from ``fp8_activation_scales.json``, keyed by
    model config and the first values of the final norm. A checkpoint without scales raises.

Graph
    The selected experts are gathered with the router's top-k indices from an fp16 constant
    that holds the exact e4m3 grid values, then ``Quantize(1.0)`` and
    ``Dequantize(weight scale)``. TensorRT moves the Quantize onto the constant, so the plan
    stores the experts as FP8 and the gather copies FP8 bytes. The activation goes through
    ``Quantize``/``Dequantize`` with its static scale, so the batched expert matmuls run as
    FP8 GEMMs. Dequantize, matmul and every unquantized layer stay fp32.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
# Smallest weight scale: an all-zero or near-zero weight never gets scale 0.
WEIGHT_SCALE_FLOOR = 2.0**-24
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
# An expert input whose amax exceeds this multiple of the median of its kind stays fp32.
OUTLIER_RATIO = 20.0
IDENTITY_VALUES = 8
PROJECTIONS = ("gate_up", "down")
_QUANT_SIDE_TENSORS = ("weight_scale", "weight_scale_inv", "weight_scale_2", "input_scale")


def quantized_names(cfg: dict) -> list[str]:
    """Scale-file names of the expert projections of every MoE layer."""
    return [
        f"model.layers.{layer}.mlp.experts.{projection}"
        for layer in range(int(cfg["first_k_dense_replace"]), int(cfg["num_hidden_layers"]))
        for projection in PROJECTIONS
    ]


def scale_key(cfg: dict) -> str:
    """Key of one decoder config in the activation-scale file."""
    return (
        f"bailing_hybrid-h{int(cfg['hidden_size'])}-l{int(cfg['num_hidden_layers'])}"
        f"-e{int(cfg['num_experts'])}-i{int(cfg['moe_intermediate_size'])}"
    )


def final_norm_head(norm) -> list[float]:
    """The first 8 values of the final norm weight (float32), which tell checkpoints apart."""
    values = np.asarray(norm, dtype=np.float32).reshape(-1)
    return [float(value) for value in values[:IDENTITY_VALUES]]


def outlier_scales(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace a scale above ``OUTLIER_RATIO`` x the median of its projection with None."""
    kinds: dict[str, list[float]] = {}
    for name, value in scales.items():
        kinds.setdefault(name.rsplit(".", 1)[1], []).append(value)
    limits = {kind: OUTLIER_RATIO * statistics.median(values) for kind, values in kinds.items()}
    return {
        name: None if value > limits[name.rsplit(".", 1)[1]] else value
        for name, value in scales.items()
    }


def load_activation_scales(cfg: dict, norm, path: Path | None = None) -> dict[str, float]:
    """The committed activation scales of this checkpoint (None entries dropped), or raise."""
    path = path or Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(cfg)
    entry = table.get(key)
    if entry is None or entry["final_norm_head"] != final_norm_head(norm):
        raise NotImplementedError(
            f"Ling3 has no calibrated FP8 activation scales for this checkpoint ({key}); "
            f"calibrated configs: {sorted(table)}. Run "
            "families/bailing_hybrid/calibrate_fp8_scales.py for it."
        )
    scales = {}
    for name in quantized_names(cfg):
        if name not in entry["scales"]:
            raise ValueError(f"Ling3 FP8 scale file has no entry for {name}")
        value = entry["scales"][name]
        if value is None:
            continue
        if isinstance(value, bool) or not (
            isinstance(value, (int, float)) and np.isfinite(value) and value > 0
        ):
            raise ValueError(f"Ling3 FP8 activation scale of {name} must be finite and positive")
        scales[name] = float(value)
    return scales


def quantize_fp8_grid(stack) -> tuple[np.ndarray, float]:
    """An expert stack as fp16 e4m3 grid values and its per-tensor scale.

    Every e4m3 value is an fp16 value, so the fp16 constant holds the FP8 weights exactly;
    ``scale = max(max(abs(stack)) / 448, 2**-24)`` is the dequantize scale.
    """
    import torch

    tensor = torch.as_tensor(np.ascontiguousarray(stack, dtype=np.float32))
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    amax = float(tensor.abs().max())
    if not np.isfinite(amax):
        raise ValueError("Ling3 expert weight has a nonfinite value and cannot be quantized")
    scale = max(amax / FP8_E4M3_MAX, WEIGHT_SCALE_FLOOR)
    grid = (tensor / scale).clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return np.ascontiguousarray(grid.to(torch.float16).cpu().numpy()), scale


@dataclass
class QuantContext:
    """Static FP8 activation scale of each quantized expert projection."""

    input_scales: dict[str, float]
    weight_scales: dict[str, float] = field(default_factory=dict)

    def configure(self, config) -> None:
        """Keep layer names in the plan so the FP8 GEMMs can be inspected."""
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

    def quantized(self, name: str) -> bool:
        return name in self.input_scales

    @staticmethod
    def _constant(graph, array):
        array = np.ascontiguousarray(array)
        graph.keep_alive.append(array)
        return graph.net.add_constant(array.shape, trt.Weights(array)).get_output(0)

    def _scalar(self, graph, value: float):
        return self._constant(graph, np.asarray([value], np.float32))

    def activation(self, graph, x, name: str):
        """``Dequantize(Quantize(x))`` in fp32 with the static scale of ``name``."""
        scale = self._scalar(graph, self.input_scales[name])
        quantized = graph.net.add_quantize(x, scale, trt.DataType.FP8).get_output(0)
        return graph.net.add_dequantize(quantized, scale, trt.float32).get_output(0)

    def expert_grid(self, graph, stack, name: str):
        """The ``[experts, out, in]`` constant of e4m3 grid values (fp16) of every expert."""
        grid, weight_scale = quantize_fp8_grid(stack)
        self.weight_scales[name] = weight_scale
        return self._constant(graph, grid)

    def dequantize_experts(self, graph, picked, name: str):
        """``Dequantize(Quantize(picked, 1.0), weight scale)`` in fp32: the selected experts.

        ``picked`` holds the experts gathered from ``expert_grid``; TensorRT moves the
        ``Quantize`` onto the constant, so the plan stores the experts as FP8.
        """
        quantized = graph.net.add_quantize(
            picked, self._scalar(graph, 1.0), trt.DataType.FP8
        ).get_output(0)
        return graph.net.add_dequantize(
            quantized, self._scalar(graph, self.weight_scales[name]), trt.float32
        ).get_output(0)


def fp8_context(cfg: dict, weights) -> QuantContext:
    """The FP8 recipe of this checkpoint; refuse an already quantized checkpoint."""
    if any(name.rsplit(".", 1)[-1] in _QUANT_SIDE_TENSORS for name in weights.index):
        raise ValueError(
            "Ling3 FP8 self-quantization needs the original BF16 checkpoint; this checkpoint "
            "is already quantized"
        )
    return QuantContext(load_activation_scales(cfg, weights.read("model.norm.weight")))
