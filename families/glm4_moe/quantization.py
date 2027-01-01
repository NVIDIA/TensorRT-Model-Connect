# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM-4 MoE FP8 self-quantization of the decoder projections.

``quantization="fp8"`` quantizes the original BF16 checkpoint at build time. The published
``zai-org/GLM-4.5-Air-FP8`` checkpoint uses dynamic per-token activation scales, which a
TensorRT plan cannot use, so only its layer list is followed: every decoder linear except the
routers. FP8 weights are never stored in the repository or on the Hub.

Recipe (W8A8, static per-tensor scales)
    Quantized in every decoder layer: q/k/v and the attention output projection, the gate/up
    and down projections of the dense MLP and of the shared expert, and the gate/up and down
    projections of the routed experts. Weight scale: ``max(abs(W)) / 448`` per projection; the
    routed experts of one layer and projection share one scale. Activation scale: ``amax / 448``
    of the projection input over real prompts, calibrated once offline with
    ``calibrate_fp8_scales.py`` and read from ``fp8_activation_scales.json`` (keyed by model
    config and final-norm checksum). The routed down-projection scale covers the tokens routed
    to each expert, taking the largest over the experts. A down input whose amax is more than
    20 times the median of its kind is stored as ``null`` and stays BF16.
    Not quantized: the token embedding, the routers and their correction bias, the norms, the
    final norm and ``lm_head``.

Graph
    ``Quantize``/``Dequantize`` with the static activation scale feeds each quantized matmul.
    Dense weights are FP8 constants through ``Dequantize``. Each selected routed expert is
    picked with a dynamic slice from an fp16 constant holding the FP8 grid values, then
    ``Quantize(1.0)`` and ``Dequantize(weight scale)``; TensorRT moves the ``Quantize`` onto the
    constant, so the plan stores the experts as FP8 (TensorRT refuses a Gather on FP8
    constants). The quantized matmuls run as FP8 GEMMs with BF16 outputs.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
# A down-projection input whose amax exceeds this multiple of its kind's median stays BF16.
OUTLIER_RATIO = 20.0
# Inputs per decoder layer: q/k/v, the attention output, the MLP gate/up (dense, shared and
# routed experts share it), the dense or shared down projection and the routed down projection.
INPUTS = ("qkv", "o", "gate_up", "down", "experts_down")
_DOWN_INPUTS = ("down", "experts_down")
_QUANT_SIDE_TENSORS = ("weight_scale", "weight_scale_inv", "weight_scale_2", "input_scale")


def scale_key(config, final_norm: np.ndarray) -> str:
    """Key of a checkpoint in the scale file: model config plus final-norm checksum."""
    norm_sum = float(np.sum(np.asarray(final_norm, dtype=np.float32), dtype=np.float64))
    return (
        f"glm4_moe-h{int(config.hidden_size)}-l{int(config.num_hidden_layers)}"
        f"-e{int(config.n_routed_experts)}-i{int(config.moe_intermediate_size)}-n{norm_sum:.4f}"
    )


def scale_name(layer: int, kind: str) -> str:
    if kind not in INPUTS:
        raise ValueError(f"unknown GLM-4 MoE FP8 input {kind!r}")
    return f"layers.{layer}.{kind}"


def expected_names(config) -> list[str]:
    """Scale names a complete table holds: no routed experts in the dense first layers."""
    names = []
    for layer in range(int(config.num_hidden_layers)):
        dense = layer < int(config.first_k_dense_replace)
        names += [
            scale_name(layer, kind)
            for kind in INPUTS
            if not (dense and kind == "experts_down")
            and not (not dense and kind == "down" and int(config.n_shared_experts) == 0)
        ]
    return names


def outlier_scales(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace down-input scales above ``OUTLIER_RATIO`` x their kind's median with None."""
    result: dict[str, float | None] = dict(scales)
    for kind in _DOWN_INPUTS:
        suffix = f".{kind}"
        values = [value for name, value in scales.items() if name.endswith(suffix)]
        if not values:
            continue
        limit = OUTLIER_RATIO * statistics.median(values)
        for name, value in scales.items():
            if name.endswith(suffix) and value > limit:
                result[name] = None
    return result


def load_activation_scales(
    config, final_norm: np.ndarray, path: Path | None = None
) -> dict[str, float | None]:
    """The committed activation scales of this checkpoint; raise when none exist."""
    path = path or Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(config, final_norm)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated GLM-4 MoE FP8 activation scales for {key!r}; available: "
            f"{sorted(table)}. Run families/glm4_moe/calibrate_fp8_scales.py for this checkpoint."
        )
    scales = table[key].get("scales")
    if not isinstance(scales, dict):
        raise ValueError(f"GLM-4 MoE FP8 scale file has no scales for {key!r}")
    for name in expected_names(config):
        if name not in scales:
            raise ValueError(f"GLM-4 MoE FP8 scale file has no {name} for {key!r}")
        value = scales[name]
        if value is None and not name.endswith(_DOWN_INPUTS):
            raise ValueError(f"GLM-4 MoE FP8 scale file has no scale for {name}")
        if value is not None and not (
            isinstance(value, (int, float)) and np.isfinite(value) and value > 0
        ):
            raise ValueError(
                f"GLM-4 MoE FP8 activation scale of {name} must be finite and positive"
            )
    return scales


def _quantize(weight: np.ndarray):
    """BF16 weights as an FP8 e4m3 torch tensor and the scale ``max(abs(W)) / 448``."""
    import torch

    wide = np.ascontiguousarray(weight).view(np.uint16).astype(np.uint32) << 16
    tensor = torch.from_numpy(wide.view(np.float32))
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    amax = float(tensor.abs().max())
    if not np.isfinite(amax) or amax <= 0:
        raise ValueError("FP8 weight quantization needs a finite positive amax")
    scale = amax / FP8_E4M3_MAX
    return (tensor / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn), scale


def quantize_fp8(weight: np.ndarray) -> tuple[np.ndarray, float]:
    """FP8 e4m3 bytes of ``weight`` (uint8) and its per-tensor dequantize scale."""
    import torch

    grid, scale = _quantize(weight)
    return np.ascontiguousarray(grid.view(torch.uint8).cpu().numpy()), scale


def quantize_fp8_grid(stack: np.ndarray) -> tuple[np.ndarray, float]:
    """FP8 e4m3 values of an expert stack held in fp16 (exact) and the shared scale."""
    import torch

    grid, scale = _quantize(stack)
    return np.ascontiguousarray(grid.to(torch.float16).cpu().numpy()), scale


@dataclass
class Glm4MoeFP8Context:
    """Activation scales of one checkpoint and the Q/DQ graph helpers."""

    scales: dict[str, float | None]
    keep_alive: list = field(default_factory=list)

    def input_scale(self, layer: int, kind: str) -> float | None:
        value = self.scales.get(scale_name(layer, kind))
        return None if value is None else float(value)

    def _scalar(self, network, value: float):
        array = np.asarray([value], dtype=np.float32)
        self.keep_alive.append(array)
        return network.add_constant((1,), trt.Weights(array)).get_output(0)

    def activation(self, network, tensor, input_scale: float):
        """``Dequantize(Quantize(tensor))`` with the static per-tensor scale."""
        scale = self._scalar(network, input_scale)
        quantize = network.add_quantize(tensor, scale, trt.DataType.FP8)
        return network.add_dequantize(quantize.get_output(0), scale, tensor.dtype).get_output(0)

    def weight(self, network, weight: np.ndarray, dtype):
        """The FP8 constant of a dense ``weight`` through ``Dequantize`` to ``dtype``."""
        data, scale = quantize_fp8(weight)
        self.keep_alive.append(data)
        constant = network.add_constant(
            data.shape, trt.Weights(trt.DataType.FP8, data.ctypes.data, data.size)
        ).get_output(0)
        return network.add_dequantize(constant, self._scalar(network, scale), dtype).get_output(0)

    def expert_grid(self, network, stack: np.ndarray):
        """The fp16 constant ``[experts, out, in]`` of FP8 grid values and the weight scale."""
        grid, scale = quantize_fp8_grid(stack)
        self.keep_alive.append(grid)
        return network.add_constant(grid.shape, trt.Weights(grid)).get_output(0), scale

    def dequantize_experts(self, network, picked, scale: float, dtype):
        """``Dequantize(Quantize(picked, 1.0), scale)``: the selected experts in ``dtype``."""
        quantize = network.add_quantize(picked, self._scalar(network, 1.0), trt.DataType.FP8)
        return network.add_dequantize(
            quantize.get_output(0), self._scalar(network, scale), dtype
        ).get_output(0)


def refuse_quantized_checkpoint(names) -> None:
    if any(str(name).rsplit(".", 1)[-1] in _QUANT_SIDE_TENSORS for name in names):
        raise ValueError(
            "GLM-4 MoE FP8 self-quantization needs the original BF16 checkpoint; this "
            "checkpoint is already quantized"
        )


def quantize_glm4_moe_fp8(
    config, final_norm: np.ndarray, tensor_names, scales_path: Path | None = None
) -> Glm4MoeFP8Context:
    """The FP8 context of the original BF16 checkpoint; raise for a quantized checkpoint."""
    refuse_quantized_checkpoint(tensor_names)
    return Glm4MoeFP8Context(load_activation_scales(config, final_norm, scales_path))
