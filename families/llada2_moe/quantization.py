# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 self-quantization of the LLaDA2 routed experts.

No ModelOpt FP8 checkpoint of LLaDA2.1-mini exists, so ``quantization="fp8"`` quantizes the
routed experts of the original BF16 checkpoint while the engine is built. FP8 weights are never
stored.

Recipe (W8A8, static per-tensor scales)
    Quantized: the gate, up and down projections of all 256 routed experts in the 19 MoE layers
    (about 94 % of the weights). One weight scale per layer and projection, shared by all
    experts: ``max(abs(weight)) / 448``. One input scale per layer for the gate/up input and one
    for the down input, ``amax / 448`` with ``amax`` the largest input any expert of the layer
    saw over real text (the down input only over the tokens routed to the expert), calibrated
    once offline with ``calibrate_fp8_scales.py`` and read from ``fp8_activation_scales.json``.
    Not quantized: attention, the dense first layer, the shared expert, the router, the
    embedding, ``lm_head`` and the norms (they stay in the build precision).

Graph
    The routed experts run as dense GEMMs over all experts (see ``decoder.moe``). The FP8 expert
    stack is a constant followed by ``Dequantize(weight scale)`` to bf16; the input goes through
    ``Quantize``/``Dequantize`` with its static scale, so TensorRT runs the expert products as
    FP8 GEMMs and the plan stores the experts as FP8.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np
import tensorrt as trt

FP8_E4M3_MAX = 448.0
QUANTIZATIONS = ("fp8",)
ACTIVATION_SCALES_FILENAME = "fp8_activation_scales.json"
IDENTITY_VALUES = 8
INPUTS = ("gate_up", "down")
_QUANT_SIDE_TENSORS = ("weight_scale", "weight_scale_inv", "weight_scale_2", "input_scale")


def scale_key(config) -> str:
    """Key of one model config in the activation-scale file."""
    return (
        f"llada2_moe-h{config['hidden_size']}-l{config['num_hidden_layers']}"
        f"-e{config['num_experts']}-i{config['moe_intermediate_size']}"
    )


def scale_name(layer: int, kind: str) -> str:
    return f"layer.{layer}.experts.{kind}"


def moe_layers(config) -> range:
    return range(config["first_k_dense_replace"], config["num_hidden_layers"])


def final_norm_head(norm) -> list[float]:
    """The first 8 values of the final norm weight (float32), which tell checkpoints apart."""
    values = np.asarray(norm, dtype=np.float32).reshape(-1)
    return [float(value) for value in values[:IDENTITY_VALUES]]


def load_activation_scales(config, norm, path: Path | None = None) -> dict[str, float]:
    """The committed FP8 input scales of this checkpoint, or raise."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME if path is None else path
    table = json.loads(Path(path).read_text(encoding="utf-8"))
    key = scale_key(config)
    entry = table.get(key)
    if entry is None or entry["final_norm_head"] != final_norm_head(norm):
        raise NotImplementedError(
            f"llada2_moe has no calibrated FP8 activation scales for this checkpoint ({key}); "
            f"calibrated configs: {sorted(table)}. Run calibrate_fp8_scales.py for it."
        )
    scales = {}
    for layer in moe_layers(config):
        for kind in INPUTS:
            name = scale_name(layer, kind)
            value = entry["scales"].get(name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not (np.isfinite(value) and value > 0)
            ):
                raise ValueError(
                    f"llada2_moe FP8 activation scale of {name} must be finite and positive"
                )
            scales[name] = float(value)
    return scales


def quantize_fp8_stack(stack) -> tuple[np.ndarray, float]:
    """FP8 e4m3 bytes (``np.uint8``) of an expert weight stack and its dequantize scale.

    ``scale = max(abs(weight)) / 448``; ``weight / scale`` is rounded to e4m3.
    """
    import torch

    tensor = torch.from_numpy(np.ascontiguousarray(stack, dtype=np.float32))
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    amax = float(tensor.abs().max())
    if not np.isfinite(amax) or amax <= 0:
        raise ValueError("llada2_moe expert weights have no finite positive amax to scale from")
    scale = amax / FP8_E4M3_MAX
    grid = (tensor / scale).clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return np.ascontiguousarray(grid.view(torch.uint8).cpu().numpy()), scale


@dataclass
class QuantContext:
    """Static FP8 input scales of the routed experts, ``{scale_name: scale}``.

    ``keep_alive`` holds the FP8 weight bytes and scale arrays the network points to; it must
    live until the engine build ends.
    """

    scales: dict[str, float]
    keep_alive: list = field(default_factory=list)

    def configure(self, options) -> None:
        """Keep layer names in the plan so the FP8 GEMMs can be inspected."""
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

    def _scalar(self, network, value: float):
        array = np.asarray([value], dtype=np.float32)
        self.keep_alive.append(array)
        return network.add_constant((1,), trt.Weights(array)).get_output(0)

    def activation(self, network, tensor, layer: int, kind: str):
        """``Dequantize(Quantize(tensor))`` in bf16 with the static scale of ``layer``/``kind``."""
        if tensor.dtype != trt.bfloat16:
            tensor = network.add_cast(tensor, trt.bfloat16).get_output(0)
        scale = self._scalar(network, self.scales[scale_name(layer, kind)])
        quantize = network.add_quantize(tensor, scale, trt.DataType.FP8)
        return network.add_dequantize(quantize.get_output(0), scale, trt.bfloat16).get_output(0)

    def weight(self, network, stack):
        """The FP8 constant of an expert stack, dequantized to bf16 with its weight scale."""
        grid, weight_scale = quantize_fp8_stack(stack)
        self.keep_alive.append(grid)
        constant = network.add_constant(
            grid.shape, trt.Weights(trt.DataType.FP8, grid.ctypes.data, grid.size)
        ).get_output(0)
        return network.add_dequantize(
            constant, self._scalar(network, weight_scale), trt.bfloat16
        ).get_output(0)


def refuse_quantized_checkpoint(root: Path, config) -> None:
    """Raise for a checkpoint that already holds quantized tensors or a quantization config."""
    names = json.loads((Path(root) / "model.safetensors.index.json").read_text())["weight_map"]
    if config.get("quantization_config") is not None or any(
        str(name).rsplit(".", 1)[-1] in _QUANT_SIDE_TENSORS for name in names
    ):
        raise ValueError(
            "llada2_moe FP8 self-quantization needs the original BF16 checkpoint; "
            "this checkpoint is already quantized"
        )


def experts_fp8(config, norm, scales_path: Path | None = None) -> QuantContext:
    """The quantization context of one checkpoint (``norm``: the final norm weight)."""
    return QuantContext(load_activation_scales(config, norm, scales_path))
