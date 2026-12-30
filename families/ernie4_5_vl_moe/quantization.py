# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ERNIE 4.5 VL FP8 self-quantization of the routed experts.

``quantization="fp8"`` quantizes routed experts of the original BF16 checkpoint at build time.
No FP8 checkpoint of ERNIE-4.5-VL-28B-A3B-Thinking is published, so the weights are quantized
from the BF16 checkpoint. FP8 weights are never stored in the repository or on the Hub.

Recipe (W8A8, static per-tensor scales)
    Quantized: the fused gate/up and the down projection of the routed experts of every MoE
    layer, for each expert bank listed in the scale file. One weight scale per layer, bank and
    projection (all experts of the bank share it): ``max(abs(weight)) / 448``. The activation
    scale of each expert input is ``amax / 448``, with ``amax`` the largest input any expert of
    the bank saw over real prompts. It was calibrated once offline with
    ``calibrate_fp8_scales.py`` and is read from ``fp8_activation_scales.json``, keyed by model
    config and final-norm checksum. A down projection whose input amax is more than 20 times
    the median of its bank is stored as ``null`` and stays bf16.
    Not quantized: attention, the shared experts, the dense MLP of layer 0, the routers and
    their correction bias, the vision encoder and resampler, the embedding, ``lm_head`` and the
    norms.

Graph
    Each selected expert is picked with a dynamic slice (the router's top-k index gives the
    start) from an fp16 constant that holds the FP8 grid values (exact e4m3 values), then
    ``Quantize(1.0)`` and ``Dequantize(weight scale)``. TensorRT moves the ``Quantize`` onto
    the constant, so the plan stores the experts as FP8. The expert input goes through
    ``Quantize``/``Dequantize`` with its static scale, so the expert matmuls run as FP8 GEMMs
    with bf16 outputs.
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
# A down-projection input whose amax exceeds this multiple of its bank median stays unquantized.
OUTLIER_RATIO = 20.0
PROJECTIONS = ("gate_up", "down")
BANKS = ("text", "vision")
_QUANT_SIDE_TENSORS = ("weight_scale", "weight_scale_inv", "weight_scale_2", "input_scale")


def scale_key(config, final_norm: np.ndarray) -> str:
    """Key of a checkpoint in the activation-scale file: model config plus final-norm checksum."""
    norm_sum = float(np.sum(np.asarray(final_norm, dtype=np.float32), dtype=np.float64))
    widths = "x".join(str(int(width)) for width in config.expert_widths)
    return (
        f"ernie4_5_vl_moe-h{int(config.width)}-l{int(config.layers)}"
        f"-e{int(config.experts_per_bank)}-i{widths}-n{norm_sum:.4f}"
    )


def scale_name(layer: int, bank: int, projection: str) -> str:
    return f"layer.{layer}.{BANKS[bank]}.{projection}"


def outlier_scales(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace down-projection scales above ``OUTLIER_RATIO`` x their bank median with None."""
    result: dict[str, float | None] = dict(scales)
    for bank in BANKS:
        suffix = f".{bank}.down"
        downs = [value for name, value in scales.items() if name.endswith(suffix)]
        if not downs:
            continue
        limit = OUTLIER_RATIO * statistics.median(downs)
        for name, value in scales.items():
            if name.endswith(suffix) and value > limit:
                result[name] = None
    return result


def load_activation_scales(config, final_norm: np.ndarray, path: Path | None = None) -> dict:
    """The committed activation scales of this checkpoint; raise when none exist."""
    path = path or Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(config, final_norm)
    if key not in table:
        raise NotImplementedError(
            f"no calibrated ERNIE VL FP8 activation scales for {key!r}; available: "
            f"{sorted(table)}. Run families/ernie4_5_vl_moe/calibrate_fp8_scales.py for this "
            "checkpoint."
        )
    entry = table[key]
    banks = entry.get("banks")
    scales = entry.get("scales")
    if not isinstance(banks, list) or not banks or not set(banks) <= set(BANKS):
        raise ValueError(f"ERNIE VL FP8 scale file has no valid bank list for {key!r}")
    if not isinstance(scales, dict):
        raise ValueError(f"ERNIE VL FP8 scale file has no scales for {key!r}")
    for layer in range(1, config.layers):
        for bank_name in banks:
            for projection in PROJECTIONS:
                name = scale_name(layer, BANKS.index(bank_name), projection)
                if name not in scales:
                    raise ValueError(f"ERNIE VL FP8 scale file has no {name} for {key!r}")
                value = scales[name]
                if value is None and projection == "gate_up":
                    raise ValueError(f"ERNIE VL FP8 scale file has no scale for {name}")
                if value is not None and not (np.isfinite(value) and value > 0):
                    raise ValueError(
                        f"ERNIE VL FP8 activation scale of {name} must be finite and positive"
                    )
    return {"banks": tuple(BANKS.index(name) for name in banks), "scales": scales}


def quantize_fp8_stack(stack: np.ndarray) -> tuple[np.ndarray, float]:
    """Quantize a BF16 expert stack to FP8 e4m3 with one scale; return the grid values as fp16.

    The fp16 values are exactly the e4m3 values (every e4m3 value is an fp16 value), and
    ``scale = max(abs(weight)) / 448`` is the dequantize scale.
    """
    import torch

    wide = np.ascontiguousarray(stack).view(np.uint16).astype(np.uint32) << 16
    tensor = torch.from_numpy(wide.view(np.float32))
    amax = float(tensor.abs().max())
    if not np.isfinite(amax) or amax <= 0:
        raise ValueError("expert weights have no finite positive amax to scale from")
    scale = amax / FP8_E4M3_MAX
    grid = (tensor / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return np.ascontiguousarray(grid.to(torch.float16).numpy()), scale


@dataclass(frozen=True)
class FP8Experts:
    """One expert projection of one bank and layer, every expert, as FP8 grid values."""

    grid: np.ndarray  # [experts, out, in] float16 holding e4m3 values
    weight_scale: float
    input_scale: float


@dataclass
class ErnieVLFP8Context:
    """Activation scales and the quantized banks; experts are quantized per layer on demand."""

    banks: tuple[int, ...]
    scales: dict[str, float | None]
    keep_alive: list = field(default_factory=list)

    def quantizes(self, layer: int, bank: int) -> bool:
        return layer > 0 and bank in self.banks

    def experts(self, layer: int, bank: int, packed) -> dict:
        """Quantize one packed bank (``ExpertBank`` of BF16 stacks) of one layer.

        An unquantized projection maps to None and keeps its BF16 stack under
        ``<projection>_bf16``.
        """
        result: dict = {}
        for projection, stack in (("gate_up", packed.gate_up), ("down", packed.down)):
            input_scale = self.scales[scale_name(layer, bank, projection)]
            if input_scale is None:
                result[projection] = None
                result[f"{projection}_bf16"] = stack
                continue
            grid, weight_scale = quantize_fp8_stack(stack)
            result[projection] = FP8Experts(grid, weight_scale, float(input_scale))
        return result

    def _scalar(self, network, value: float):
        array = np.asarray([value], dtype=np.float32)
        self.keep_alive.append(array)
        return network.add_constant((1,), trt.Weights(array)).get_output(0)

    def activation(self, network, tensor, input_scale: float):
        """``Dequantize(Quantize(tensor))`` with the static per-tensor scale."""
        scale = self._scalar(network, input_scale)
        quantize = network.add_quantize(tensor, scale, trt.DataType.FP8)
        return network.add_dequantize(quantize.get_output(0), scale, tensor.dtype).get_output(0)

    def weight_grid(self, network, experts: FP8Experts):
        """The constant ``[experts, out, in]`` of FP8 grid values (fp16) of every expert."""
        self.keep_alive.append(experts.grid)
        return network.add_constant(experts.grid.shape, trt.Weights(experts.grid)).get_output(0)

    def dequantize_weight(self, network, picked, experts: FP8Experts, dtype):
        """``Dequantize(Quantize(picked, 1.0), weight scale)``: the selected experts in ``dtype``.

        ``picked`` holds the selected experts sliced from ``weight_grid``; TensorRT moves the
        ``Quantize`` onto the constant, so the plan stores the experts as FP8.
        """
        quantize = network.add_quantize(picked, self._scalar(network, 1.0), trt.DataType.FP8)
        return network.add_dequantize(
            quantize.get_output(0), self._scalar(network, experts.weight_scale), dtype
        ).get_output(0)


def quantize_ernie4_5_vl_moe_fp8(weights, config, scales_path: Path | None = None):
    """The FP8 context of the original BF16 checkpoint; raise for a quantized checkpoint."""
    if any(str(key).rsplit(".", 1)[-1] in _QUANT_SIDE_TENSORS for key in weights.tensors):
        raise ValueError(
            "ERNIE VL FP8 self-quantization needs the original BF16 checkpoint; this "
            "checkpoint is already quantized"
        )
    table = load_activation_scales(config, weights["model.norm.weight"], scales_path)
    return ErnieVLFP8Context(table["banks"], table["scales"])
