# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the OLMoE routed experts.

No ModelOpt FP8 checkpoint of OLMoE-1B-7B exists, so ``quantization="fp8"`` quantizes the
experts of the original BF16 checkpoint while the engine is built. FP8 weights are never stored.

Recipe (W8A8, static per-tensor scales)
    Quantized: the packed gate/up and the down projection of all 64 experts in every layer
    (about 93 % of the weights). One weight scale per layer and projection, shared by all
    experts: ``max(abs(weight)) / 448`` (a scale per expert would need a per-axis Dequantize on
    the expert axis, which TensorRT does not fuse into the FP8 GEMM; measured, it is also not
    more accurate). Each expert input has one static scale per layer, ``amax / 448`` with
    ``amax`` the largest input any expert of the layer saw over real text, calibrated once
    offline with ``calibrate_fp8_scales.py`` and read from ``fp8_activation_scales.json``.
    Not quantized: q/k/v/o (FP8 there adds 1 to 4 % decode speed and 30 to 50 % more error),
    the router, the embedding, ``lm_head``, the norms and the attention core.

Graph
    The selected experts are picked with the same dynamic slices as in the unquantized engine,
    from an fp16 constant holding the FP8 grid values (exact e4m3 values), then ``Quantize(1.0)``
    and ``Dequantize(weight scale)`` to bf16. TensorRT moves the ``Quantize`` onto the constant,
    so the plan stores the experts as FP8 and the slices copy FP8 bytes (a Gather of an FP8
    constant is refused). The activation goes through ``Quantize``/``Dequantize`` with its static
    scale, so the expert matmuls run as FP8 GEMMs.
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
PROJECTIONS = ("gate_up", "down")
_QUANT_SIDE_TENSORS = ("weight_scale", "weight_scale_inv", "weight_scale_2", "input_scale")


def scale_key(config) -> str:
    """Key of one model config in the activation-scale file."""
    return (f"olmoe-h{config['hidden_size']}-l{config['num_hidden_layers']}"
            f"-e{config['num_experts']}-i{config['intermediate_size']}")


def scale_name(layer: int, projection: str) -> str:
    return f"layer.{layer}.experts.{projection}"


def final_norm_head(norm) -> list[float]:
    """The first 8 values of the final norm weight (float32), which tell checkpoints apart."""
    values = np.asarray(norm, dtype=np.float32).reshape(-1)
    return [float(value) for value in values[:IDENTITY_VALUES]]


def load_activation_scales(config, norm, path: Path | None = None) -> dict[str, float]:
    """The committed FP8 input scales of this checkpoint, or raise."""
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME if path is None else path
    table = json.loads(path.read_text(encoding="utf-8"))
    key = scale_key(config)
    entry = table.get(key)
    if entry is None or entry["final_norm_head"] != final_norm_head(norm):
        raise NotImplementedError(
            f"olmoe has no calibrated FP8 activation scales for this checkpoint ({key}); "
            f"calibrated configs: {sorted(table)}. Run calibrate_fp8_scales.py for it.")
    scales = {}
    for layer in range(config["num_hidden_layers"]):
        for projection in PROJECTIONS:
            name = scale_name(layer, projection)
            value = entry["scales"].get(name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not (
                    np.isfinite(value) and value > 0):
                raise ValueError(f"olmoe FP8 activation scale of {name} must be finite and positive")
            scales[name] = float(value)
    return scales


def quantize_fp8_stack(stack) -> tuple[np.ndarray, float]:
    """FP8 e4m3 values of an expert stack (bf16 bits as ``np.uint16`` or float) as fp16, and its scale.

    Every e4m3 value is an fp16 value, so the fp16 array holds the FP8 grid exactly;
    ``scale = max(abs(weight)) / 448`` is the dequantize scale.
    """
    import torch

    array = np.ascontiguousarray(stack)
    tensor = torch.from_numpy(array.view(np.int16)).view(torch.bfloat16) if array.dtype == np.uint16 \
        else torch.from_numpy(array)
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    tensor = tensor.float()
    amax = float(tensor.abs().max())
    if not np.isfinite(amax) or amax <= 0:
        raise ValueError("olmoe expert weights have no finite positive amax to scale from")
    scale = amax / FP8_E4M3_MAX
    grid = (tensor / scale).clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return np.ascontiguousarray(grid.to(torch.float16).cpu().numpy()), scale


@dataclass(frozen=True)
class FP8Experts:
    """One expert projection of one layer, every expert, as FP8 grid values."""

    grid: np.ndarray  # same layout as the bf16 stack, float16 holding e4m3 values
    weight_scale: float
    input_scale: float


@dataclass
class QuantContext:
    """FP8 experts per layer: ``{layer: {"gate_up": FP8Experts, "down": FP8Experts}}``."""

    experts: dict[int, dict[str, FP8Experts]]
    keep_alive: list = field(default_factory=list)

    def configure(self, options) -> None:
        """Keep layer names in the plan so the FP8 GEMMs can be inspected."""
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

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
        """The constant of FP8 grid values (fp16) of every expert."""
        self.keep_alive.append(experts.grid)
        return network.add_constant(experts.grid.shape, trt.Weights(experts.grid)).get_output(0)

    def dequantize_weight(self, network, picked, experts: FP8Experts, dtype):
        """``Dequantize(Quantize(picked, 1.0), weight scale)``: the selected experts in ``dtype``.

        ``picked`` holds the selected experts sliced from ``weight_grid``; TensorRT moves the
        ``Quantize`` onto the constant, so the plan stores the experts as FP8.
        """
        quantize = network.add_quantize(picked, self._scalar(network, 1.0), trt.DataType.FP8)
        return network.add_dequantize(
            quantize.get_output(0), self._scalar(network, experts.weight_scale), dtype).get_output(0)


def refuse_quantized_checkpoint(root: Path, config) -> None:
    """Raise for a checkpoint that already holds quantized tensors or a quantization config."""
    index = Path(root) / "model.safetensors.index.json"
    if index.is_file():
        names = json.loads(index.read_text())["weight_map"]
    else:
        from safetensors import safe_open
        with safe_open(str(Path(root) / "model.safetensors"), framework="numpy") as reader:
            names = list(reader.keys())
    if config.get("quantization_config") is not None or any(
            str(name).rsplit(".", 1)[-1] in _QUANT_SIDE_TENSORS for name in names):
        raise ValueError("olmoe FP8 self-quantization needs the original BF16 checkpoint; "
                         "this checkpoint is already quantized")


def experts_fp8(config, weights: dict, scales_path: Path | None = None) -> QuantContext:
    """Quantize the expert stacks of ``load_weights`` output; the stacks are removed from ``weights``."""
    scales = load_activation_scales(config, weights["model.norm.weight"], scales_path)
    experts = {}
    for layer in range(config["num_hidden_layers"]):
        entry = {}
        for projection in PROJECTIONS:
            grid, weight_scale = quantize_fp8_stack(weights.pop(f"model.layers.{layer}.mlp.{projection}"))
            entry[projection] = FP8Experts(grid, weight_scale, scales[scale_name(layer, projection)])
        experts[layer] = entry
    return QuantContext(experts)
