# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mellum FP8 self-quantization of the routed experts.

``quantization="fp8"`` quantizes the routed experts of the original BF16 checkpoint at build
time. No ModelOpt FP8 checkpoint of Mellum exists; the community FP8 exports use per-channel
weight scales and dynamic per-token activations (compressed-tensors), which TensorRT cannot run
as an FP8 GEMM. FP8 weights are never stored in the repository or on the Hub.

Recipe (W8A8, static per-tensor scales)
    Quantized: the fused gate/up projection of all 64 experts in every layer (about 61 % of
    the weights). One weight scale per layer, shared by all experts:
    ``scale = max(abs(weight)) / 448`` (a scale per expert would need a per-axis Dequantize on
    the expert axis, which TensorRT does not fuse into the FP8 GEMM). The activation scale is
    ``amax / 448`` with ``amax`` the largest expert input of the layer over real text and code;
    it was calibrated once offline with ``calibrate_fp8_scales.py`` and is read from
    ``fp8_activation_scales.json``, keyed by model config and final-norm checksum.
    Not quantized: the expert down projection, q/k/v/o, the router, the embedding, ``lm_head``,
    the norms and the attention core. FP8 down projections were measured and not kept: they
    raise the KL to the FP32 model from 0.029 to 0.040, the down input of the last layer has an
    amax 400 times the median of the other layers, and the extra FP8 Gather is slow on B300
    (0.79x of the bf16 build there).

Graph
    The selected experts are picked with the same Gather as in the unquantized engine, from an
    fp16 constant that holds the FP8 grid values (exact e4m3 values), then ``Quantize(1.0)``
    and ``Dequantize(weight scale)`` to bf16. TensorRT moves the ``Quantize`` onto the
    constant, so the plan stores the experts as FP8 and the Gather copies FP8 bytes. The
    activation goes through ``Quantize`` / ``Dequantize`` with its static scale, so the gate/up
    matmul runs as an FP8 GEMM.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
PROJECTION = "gate_up"
_QUANT_SIDE_TENSORS = ("weight_scale", "weight_scale_inv", "weight_scale_2", "input_scale")


def scale_key(cfg: dict, final_norm: np.ndarray) -> str:
    """Key of a checkpoint in the activation-scale file: model config plus final-norm checksum."""
    norm_sum = float(np.sum(np.asarray(final_norm, dtype=np.float32), dtype=np.float64))
    return (
        f"mellum-h{int(cfg['hidden_size'])}"
        f"-l{int(cfg['num_hidden_layers'])}"
        f"-e{int(cfg['num_experts'])}"
        f"-i{int(cfg['moe_intermediate_size'])}"
        f"-n{norm_sum:.4f}"
    )


def scale_name(layer: int) -> str:
    return f"layer.{layer}.experts.{PROJECTION}"


def load_activation_scales(cfg: dict, final_norm: np.ndarray, path: Path | None = None) -> dict:
    """The committed activation scales of this checkpoint; raise when none exist."""
    path = path or Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(cfg, final_norm)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated Mellum FP8 activation scales for {key!r}; available: "
            f"{sorted(table)}. Run families/mellum/calibrate_fp8_scales.py for this checkpoint."
        )
    scales = table[key]
    for layer in range(int(cfg["num_hidden_layers"])):
        name = scale_name(layer)
        if name not in scales:
            raise ValueError(f"Mellum FP8 scale file has no {name} for {key!r}")
        value = scales[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not (np.isfinite(value) and value > 0)
        ):
            raise ValueError(f"Mellum FP8 activation scale of {name} must be finite and positive")
    return scales


def quantize_fp8_stack(stack: np.ndarray) -> tuple[np.ndarray, float]:
    """Quantize an expert stack to FP8 e4m3 with one scale; return the grid values as fp16.

    ``stack`` holds fp32 values or bf16 bits (``np.uint16``). The fp16 values are exactly the
    e4m3 values (every e4m3 value is an fp16 value), and ``scale = max(abs(weight)) / 448`` is
    the dequantize scale.
    """
    import torch

    array = np.ascontiguousarray(stack)
    if array.dtype == np.uint16:
        tensor = torch.from_numpy(array.view(np.int16)).view(torch.bfloat16)
    else:
        tensor = torch.from_numpy(array.astype(np.float32, copy=False))
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    tensor = tensor.float()
    amax = float(tensor.abs().max())
    if not np.isfinite(amax) or amax <= 0:
        raise ValueError("expert weights have no finite positive amax to scale from")
    scale = amax / FP8_E4M3_MAX
    grid = (tensor / scale).clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return np.ascontiguousarray(grid.to(torch.float16).cpu().numpy()), scale


@dataclass(frozen=True)
class FP8Experts:
    """One expert projection of one layer, every expert, as FP8 grid values."""

    grid: np.ndarray  # [experts, out, in] float16 holding e4m3 values
    weight_scale: float
    input_scale: float


@dataclass
class MellumFP8Context:
    """FP8 experts per layer: ``{layer: {"gate_up": FP8Experts}}``."""

    experts: dict[int, dict[str, FP8Experts]]
    keep_alive: list = field(default_factory=list)

    def _scalar(self, network, value: float):
        array = np.asarray([value], dtype=np.float32)
        self.keep_alive.append(array)
        return network.add_constant((1,), trt.Weights(array)).get_output(0)

    def activation(self, network, tensor, input_scale: float, dtype):
        """``Dequantize(Quantize(tensor))`` with the static per-tensor scale, in ``dtype``."""
        scale = self._scalar(network, input_scale)
        quantize = network.add_quantize(tensor, scale, trt.DataType.FP8)
        return network.add_dequantize(quantize.get_output(0), scale, dtype).get_output(0)

    def weight_grid(self, network, experts: FP8Experts):
        """The constant ``[experts, out, in]`` of FP8 grid values (fp16) of every expert."""
        self.keep_alive.append(experts.grid)
        return network.add_constant(experts.grid.shape, trt.Weights(experts.grid)).get_output(0)

    def dequantize_weight(self, network, picked, experts: FP8Experts, dtype):
        """``Dequantize(Quantize(picked, 1.0), weight scale)``: the selected experts in ``dtype``.

        ``picked`` holds the selected experts gathered from ``weight_grid``; TensorRT moves the
        ``Quantize`` onto the constant, so the plan stores the experts as FP8.
        """
        quantize = network.add_quantize(picked, self._scalar(network, 1.0), trt.DataType.FP8)
        return network.add_dequantize(
            quantize.get_output(0), self._scalar(network, experts.weight_scale), dtype
        ).get_output(0)


def calibrate_mellum_fp8(cfg: dict, weights: dict, scales_path: Path | None = None):
    """Quantize the gate/up expert stacks of ``model.load_weights``; consumes those stacks.

    Each quantized stack is removed from ``weights`` after quantization, so the bf16 copy is
    not kept next to the FP8 one.
    """
    if cfg.get("quantization_config") is not None or any(
        str(key).rsplit(".", 1)[-1] in _QUANT_SIDE_TENSORS for key in weights
    ):
        raise ValueError(
            "Mellum FP8 self-quantization needs the original BF16 checkpoint; this checkpoint "
            "is already quantized"
        )
    scales = load_activation_scales(cfg, weights["model.norm.weight"], scales_path)
    experts: dict[int, dict[str, FP8Experts]] = {}
    for layer in range(int(cfg["num_hidden_layers"])):
        key = f"model.layers.{layer}.mlp.experts.{PROJECTION}"
        grid, weight_scale = quantize_fp8_stack(weights.pop(key))
        experts[layer] = {
            PROJECTION: FP8Experts(grid, weight_scale, float(scales[scale_name(layer)]))
        }
    return MellumFP8Context(experts)
